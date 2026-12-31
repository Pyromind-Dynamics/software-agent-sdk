from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from pyromind_runtime.domain.snapshot import ExternalTaskState
from pyromind_runtime.infrastructure.file_product_store import (
    FileProductStore,
    ProductStoreError,
)
from pyromind_runtime.ports.task_monitor import (
    TaskCheck,
    TaskMonitorHost,
    TaskMonitorStore,
    TaskQueryUnavailable,
    TaskStatus,
    TaskStatusQuery,
)


logger = logging.getLogger(__name__)
_PLATFORM_KINDS = frozenset(
    {
        "workflow_run",
        "workflow_debug",
        "data_cleaning",
        "data_preparation",
        "environment_processing",
        "environment_processing_render",
        "environment_processing_aggregate",
        "graph_await",
    }
)
_TERMINAL = frozenset({"succeeded", "failed", "terminated", "stopped"})
_DEFAULT_FIRST_DELAY = 60
_EARLY_EVAL_DELAY = 20
_DEFAULT_INTERVAL = 180
_INIT_WINDOW = 6 * 60
_PROJECT_WINDOW_START = 4 * 60
_PROJECT_WINDOW_END = 10 * 60


class TaskMonitor:
    """Run bounded status checks without involving a harness or model."""

    def __init__(
        self,
        store: TaskMonitorStore,
        query: TaskStatusQuery,
        host: TaskMonitorHost,
        *,
        first_delay: float = _DEFAULT_FIRST_DELAY,
        interval: float | None = None,
        query_timeout: float = 30,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._default_interval = interval is None
        if interval is None:
            interval = _DEFAULT_INTERVAL
        if min(first_delay, interval, query_timeout) <= 0:
            raise ValueError("monitor delays and timeout must be positive")
        self.store = store
        self.query = query
        self.host = host
        self.first_delay = first_delay
        self.interval = interval
        self.query_timeout = query_timeout
        self.clock = clock
        self._routes: dict[str, asyncio.Semaphore] = {}
        self._outages: dict[str, tuple[int, float]] = {}
        self._checking = asyncio.Lock()

    @staticmethod
    def tracks(task: ExternalTaskState) -> bool:
        return task.kind in _PLATFORM_KINDS and task.status not in _TERMINAL

    def _early_eval_start(
        self, conversation_id: str, task: ExternalTaskState
    ) -> float | None:
        # Standalone signed evaluation callbacks can be short rescoring jobs.
        # Only advance a status read. Delivery still verifies the signature.
        ref = task.correlation
        if not (
            self.first_delay == _DEFAULT_FIRST_DELAY
            and task.kind == "data_preparation"
            and task.status in {"pending", "running"}
            and task.resume_auto_run
            and task.graph_run_id is None
            and task.attempt is None
            and ref
            and ref.signature
            and ref.type == "main"
            and ref.task_kind == "evaluation"
            and ref.execution is None
            and ref.conversation_id == conversation_id
            and ref.cluster
            and ref.cluster == task.x_cluster
            and ref.origin_run_id
            and ref.origin_run_id == task.run_id
        ):
            return None
        return self._submitted(task)

    @staticmethod
    def _submitted(task: ExternalTaskState) -> float | None:
        try:
            submitted = datetime.fromisoformat(task.submitted_at)
            return submitted.timestamp() if submitted.tzinfo else None
        except (ValueError, OSError, OverflowError):
            return None

    def _poll_interval(
        self, task: ExternalTaskState, now: float, *, conversation_id: str = ""
    ) -> float:
        # Only change successful read cadence. Delivery still verifies ownership.
        if (
            not self._default_interval
            or self.first_delay != _DEFAULT_FIRST_DELAY
            or task.kind != "workflow_run"
            or task.status not in {"running", "pending"}
            or task.graph_run_id is not None
            or task.attempt is not None
            or not task.x_cluster
            or not task.run_id
        ):
            return self.interval
        submitted = self._submitted(task)
        if submitted is None:
            return self.interval
        age = now - submitted
        ref = task.correlation
        if (
            0 <= age < _INIT_WINDOW
            and not task.resume_auto_run
            and ref is None
            and re.fullmatch(r"agent-evaluation-[0-9a-f]{8}", task.workflow_name or "")
        ):
            return self.first_delay
        # Short Project jobs may finish between the 4, 7 and 10 minute reads.
        # Keep long jobs on the normal cadence outside that bounded window.
        if (
            _PROJECT_WINDOW_START <= age < _PROJECT_WINDOW_END
            and task.status == "running"
            and task.resume_auto_run
            and ref
            and ref.type == "main"
            and ref.signature
            and ref.task_kind == task.kind
            and ref.execution is not None
            and ref.execution.attempt == 1
            and ref.conversation_id == conversation_id
            and ref.cluster == task.x_cluster
            and ref.origin_run_id == task.run_id
        ):
            return self.first_delay
        return self.interval

    def register(
        self, conversation_id: str, task: ExternalTaskState, *, recovered: bool = False
    ) -> None:
        if self.tracks(task):
            now = self.clock()
            due = now + self.first_delay
            start = None if recovered else self._early_eval_start(conversation_id, task)
            if start is not None and start <= now < start + _EARLY_EVAL_DELAY:
                due = start + _EARLY_EVAL_DELAY
            self.store.register(conversation_id, task.task_id, due)

    def recover(self, root: Path) -> None:
        for path in root.glob("*/product/snapshot.json"):
            try:
                snapshot = FileProductStore(path.parent.parent).load_snapshot()
                for task in snapshot.external_tasks:
                    self.register(snapshot.conversation_id, task, recovered=True)
            except (OSError, ProductStoreError):
                logger.warning("Could not recover task monitoring for %s", path.parent)

    async def check_due(self, *, limit: int = 10) -> int:
        if self._checking.locked():
            return 0
        async with self._checking:
            # Each worker claims only its own task. A stalled endpoint must not
            # consume the leases for the rest of the queue.
            remaining = iter(range(limit))

            async def worker() -> int:
                checked = 0
                for _ in remaining:
                    claimed = self.store.claim(self.clock(), self.query_timeout + 60)
                    if claimed is None:
                        break
                    checked += await self._check(claimed)
                return checked

            return sum(await asyncio.gather(*(worker() for _ in range(min(4, limit)))))

    async def _query(
        self, claimed: TaskCheck, task: ExternalTaskState
    ) -> TaskStatus | None:
        context = self.host.task_monitor_context(claimed.conversation_id)
        if context is None:
            self.store.postpone(claimed, self.clock() + self.interval, 0)
            return None
        if task.x_cluster is not None:
            if context.platform_access_key and context.x_cluster != task.x_cluster:
                self.store.postpone(claimed, self.clock() + self.interval, 0)
                return None
            context = replace(context, x_cluster=task.x_cluster)
        route = context.x_cluster or ""
        slots = self._routes.setdefault(route, asyncio.Semaphore(2))
        if slots.locked():
            self.store.postpone(claimed, self.clock() + 2, claimed.failures)
            return None
        async with slots:
            failures, due = self._outages.get(route, (0, 0.0))
            if failures and due > self.clock():
                self.store.postpone(claimed, due, claimed.failures)
                return None
            if failures:
                self._outages[route] = (
                    failures,
                    self.clock() + self.query_timeout,
                )
            try:
                result = await asyncio.wait_for(
                    self.query.query(task.task_id, context), self.query_timeout
                )
            except (TaskQueryUnavailable, TimeoutError) as exc:
                retry_after = (
                    exc.retry_after if isinstance(exc, TaskQueryUnavailable) else 0
                )
                delay = max(
                    retry_after,
                    (5, 15, 30, 60)[min(failures, 3)] * random.uniform(0.9, 1),
                )
                due = max(
                    self.clock() + delay,
                    self._outages.get(route, (0, 0))[1] if not failures else 0,
                )
                self._outages[route] = (failures + 1, due)
                self.store.postpone(claimed, due, claimed.failures + 1)
                logger.warning(
                    "Task check deferred task_id=%s error_type=%s delay=%.1f",
                    claimed.task_id,
                    type(exc.__cause__ or exc).__name__,
                    delay,
                )
                return None
            if failures:
                self._outages.pop(route, None)
        return result

    async def _check(self, claimed: TaskCheck) -> int:
        start = time.monotonic()
        try:
            task = await asyncio.to_thread(
                self.host.task_monitor_state, claimed.conversation_id, claimed.task_id
            )
            if task is None:
                self.store.remove(claimed)
                return 0
            status, error = task.status, task.error_summary
            queried = status not in _TERMINAL
            if queried:
                result = await self._query(claimed, task)
                if result is None:
                    return 0
                if result.status not in _TERMINAL | {"pending", "running"}:
                    raise ValueError("platform returned an unknown task status")
                current = await asyncio.to_thread(
                    self.host.task_monitor_state,
                    claimed.conversation_id,
                    claimed.task_id,
                )
                if current is None:
                    self.store.remove(claimed)
                    return 1
                if (
                    current.correlation != task.correlation
                    or current.run_id != task.run_id
                    or current.attempt != task.attempt
                    or current.submitted_at != task.submitted_at
                    or current.x_cluster != task.x_cluster
                ):
                    self.store.postpone(claimed, self.clock() + self.first_delay, 0)
                    return 1
                task = current
                status, error = (
                    (task.status, task.error_summary)
                    if task.status in _TERMINAL
                    else (result.status, result.error_summary)
                )
                if task.status == "running" and status == "pending":
                    status = task.status
            if not self.store.owns(claimed, self.clock()):
                return int(queried)
            if status != task.status or status in _TERMINAL:
                await self.host.deliver_external_task_status(
                    claimed.conversation_id,
                    task_id=task.task_id,
                    status=status,
                    error_summary=error,
                    auto_run=task.resume_auto_run,
                    trusted_platform=True,
                )
            if status in _TERMINAL:
                if task.resume_auto_run:
                    await self.host.resume_monitored_task(claimed.conversation_id)
                self.store.remove(claimed)
                logger.info(
                    "Task monitor terminal task_id=%s queried=%s elapsed_ms=%d",
                    task.task_id,
                    queried,
                    1000 * (time.monotonic() - start),
                )
            else:
                now = self.clock()
                due = now + self._poll_interval(
                    task, now, conversation_id=claimed.conversation_id
                )
                # An extra read must not push the regular first check out by
                # a full interval. This includes a successful retry. Failed
                # requests are still scheduled by the normal backoff path.
                submitted = self._early_eval_start(claimed.conversation_id, task)
                if (
                    submitted is not None
                    and _EARLY_EVAL_DELAY <= now - submitted < self.first_delay
                ):
                    due = submitted + self.first_delay
                self.store.postpone(claimed, due, 0)
            return int(queried)
        except asyncio.CancelledError:
            self.store.postpone(claimed, self.clock(), claimed.failures)
            raise
        except Exception as exc:
            delay = min(300, self.interval * 2 ** min(claimed.failures, 4))
            self.store.postpone(claimed, self.clock() + delay, claimed.failures + 1)
            logger.warning(
                "Task check deferred task_id=%s error_type=%s",
                claimed.task_id,
                type(exc).__name__,
            )
            return 0
