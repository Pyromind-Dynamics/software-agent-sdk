"""Collect real attempt timings for the Langfuse Stage Report observations."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass, field
from time import monotonic, time_ns
from uuid import uuid4

from harness_adapter.pi_adapter.runner import PiRunnerProcess
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import ExecutionTrace
from pyromind_runtime.ports.observability import (
    GroupedExecutionObserver,
    ObservationGroup,
)


logger = logging.getLogger(__name__)
# Allow the runtime's analysis retries and time for delivery to hand off to
# analysis. A delivery-only report still needs to become visible in Langfuse.
_ANALYSIS_IDLE_SECONDS = 10
_DELIVERY_IDLE_SECONDS = 900
_RUNNER_EXPORT_DRAIN_SECONDS = 20
_MAX_RUNNER_EXPORT_DRAINS = 16

GroupKey = tuple[str, str, int, str] | tuple[str, str, None, str, str]


@dataclass(slots=True)
class _Phase:
    span_id: str
    role: str
    start_ms: int
    end_ms: int = 0
    runners: list[JsonObject] = field(default_factory=list)
    steps: list[JsonObject] = field(default_factory=list)
    outcomes: list[JsonObject] = field(default_factory=list)


@dataclass(slots=True)
class _Report:
    trace_id: str = field(default_factory=lambda: uuid4().hex)
    span_id: str = field(default_factory=lambda: uuid4().hex[:16])
    parent: ExecutionTrace | None = None
    phases: dict[str, _Phase] = field(default_factory=dict)
    active: int = 0
    timer: asyncio.TimerHandle | None = None
    runner_exports: list[asyncio.Task[None]] = field(default_factory=list)


class StageReportObservations:
    def __init__(self) -> None:
        self.observer: GroupedExecutionObserver | None = None
        self._pending: dict[GroupKey, _Report] = {}
        self._exports: dict[asyncio.Task[None], str] = {}
        self._runner_export_count = 0

    def can_drain_runner_export(self) -> bool:
        return self._runner_export_count < _MAX_RUNNER_EXPORT_DRAINS

    def drain_runner_export(
        self, key: GroupKey, runner: PiRunnerProcess, observation: JsonObject
    ) -> None:
        self._runner_export_count += 1
        self._pending[key].runner_exports.append(
            asyncio.create_task(self._drain_runner_export(runner, observation))
        )

    async def _drain_runner_export(
        self, runner: PiRunnerProcess, observation: JsonObject
    ) -> None:
        started = monotonic()
        status = "failed"
        try:
            async with asyncio.timeout(_RUNNER_EXPORT_DRAIN_SECONDS):
                result = await runner.request("stage.observation.drain", {})
            if isinstance(result, dict) and result.get("status") == "flushed":
                status = "flushed"
        except TimeoutError:
            status = "timed_out"
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except Exception as exc:
            logger.debug(
                "Stage Report background export failed: %s", type(exc).__name__
            )
        finally:
            cleanup_started = monotonic()
            observation["background_export_status"] = status
            observation["background_export_wait_ms"] = round(
                (cleanup_started - started) * 1000
            )
            try:
                with contextlib.suppress(Exception):
                    await runner.terminate(reason="shutdown")
            finally:
                observation["background_cleanup_ms"] = round(
                    (monotonic() - cleanup_started) * 1000
                )
                self._runner_export_count -= 1

    def _parent(
        self, key: GroupKey, role: str, run_id: str | None, started_ms: int
    ) -> ExecutionTrace | None:
        if not self.observer:
            return None
        conversation, project, plan, stage = key[:4]
        kind = {
            "baseline_analysis": "init",
            "dataset_analysis": "dataset",
            "train_analysis": "train",
            "evaluation_analysis": "eval",
        }.get(role)
        if role == "checkpoint_summary" and run_id:
            group = ObservationGroup.checkpoint(run_id, stage)
        elif kind and plan is not None:
            group = ObservationGroup(kind, project, stage, plan)
        else:
            return None
        try:
            return self.observer.group_trace(
                conversation, group, started_ms * 1_000_000
            )
        except Exception:
            logger.warning("Could not attach stage report to workflow")
            return None

    def begin(
        self,
        key: GroupKey,
        phase: str,
        role: str,
        *,
        start_ms: int | None = None,
        run_id: str | None = None,
    ) -> JsonObject:
        started = start_ms if start_ms is not None else time_ns() // 1_000_000
        report = self._pending.get(key)
        if report is None:
            parent = self._parent(key, role, run_id, started)
            report = self._pending[key] = _Report(parent=parent)
            if parent:
                report.trace_id = parent.trace_id
        if report.timer:
            report.timer.cancel()
            report.timer = None
        report.active += 1
        if phase not in report.phases:
            report.phases[phase] = _Phase(uuid4().hex[:16], role, started)
        interval = report.phases[phase]
        interval.start_ms = min(interval.start_ms, started)
        return {
            "traceId": report.trace_id,
            "spanId": interval.span_id,
            **({"traceName": report.parent.trace_name} if report.parent else {}),
        }

    def finish(
        self,
        key: GroupKey,
        phase: str,
        *,
        runner: JsonObject | None = None,
        outcome: JsonObject | None = None,
        end_ms: int | None = None,
    ) -> None:
        report = self._pending[key]
        interval = report.phases[phase]
        interval.end_ms = max(
            interval.end_ms,
            interval.start_ms,
            end_ms if end_ms is not None else time_ns() // 1_000_000,
        )
        if runner is not None:
            interval.runners.append(runner)
            runner_end = runner.get("end_ms")
            if isinstance(runner_end, int):
                interval.end_ms = max(interval.end_ms, runner_end)
        if outcome is not None:
            interval.outcomes.append(outcome)
        report.active -= 1
        if report.active == 0:
            analysis = report.phases.get("Analysis")
            delay = (
                0
                if analysis
                and analysis.role != "checkpoint_summary"
                and any(
                    item.get("outcome") == "completed" for item in analysis.outcomes
                )
                else _ANALYSIS_IDLE_SECONDS
                if analysis
                else _DELIVERY_IDLE_SECONDS
            )
            report.timer = asyncio.get_running_loop().call_later(
                delay, self._flush, key
            )

    def record_step(self, key: GroupKey, phase: str, step: JsonObject) -> None:
        interval = self._pending[key].phases[phase]
        start = step.get("start_ms")
        if isinstance(start, int):
            interval.start_ms = min(interval.start_ms, start)
        end = step.get("end_ms")
        if isinstance(end, int):
            interval.end_ms = max(interval.end_ms, end)
        interval.steps.append(step)

    def record_checkpoint_reuse(
        self, conversation_id: str, project_id: str, stage_id: str, lookup_key: str
    ) -> None:
        for key, report in reversed(self._pending.items()):
            if key[:4] != (conversation_id, project_id, None, stage_id):
                continue
            phase = report.phases.get("Analysis")
            for step in reversed(phase.steps if phase is not None else []):
                output = step.get("output")
                if (
                    step.get("name") == "checkpoint.claim"
                    and isinstance(output, dict)
                    and output.get("lookup_key") == lookup_key
                    and isinstance(count := output.get("reuse_count"), int)
                ):
                    output["reuse_count"] = count + 1
                    return
        logger.info(
            "Stage Report checkpoint reuse conversation=%s stage=%s lookup=%s count=1",
            conversation_id,
            stage_id,
            lookup_key,
        )

    def _flush(self, key: GroupKey) -> None:
        report = self._pending[key]
        if report.active:
            return
        del self._pending[key]
        if report.timer:
            report.timer.cancel()
        task = asyncio.create_task(self._export_after_draining(key, report))
        self._exports[task] = key[0]
        task.add_done_callback(self._exports.pop)

    async def _export_after_draining(self, key: GroupKey, report: _Report) -> None:
        if report.runner_exports:
            await asyncio.gather(*report.runner_exports)
        await self._export(key, report)

    async def close(self, session_id: str) -> None:
        for key in tuple(self._pending):
            if key[0] == session_id:
                self._flush(key)
        await asyncio.gather(
            *(task for task, scope in self._exports.items() if scope == session_id)
        )

    @staticmethod
    async def _export(key: GroupKey, report: _Report) -> None:
        async def ignore(_value: object) -> None:
            pass

        async def deny(_method: str, _params: JsonObject) -> None:
            raise PermissionError("Stage Report observations have no tool access")

        runner = PiRunnerProcess(
            request_handler=deny, event_handler=ignore, exit_handler=ignore
        )
        conversation_id, project_id, plan_sequence, stage_id = key[:4]
        started = monotonic()
        try:
            async with asyncio.timeout(10):
                result = await runner.start(
                    {
                        "mode": "stage_report_observations",
                        "conversation_id": conversation_id,
                        "project_id": project_id,
                        "plan_sequence": plan_sequence,
                        "stage_id": stage_id,
                        "trace_id": report.trace_id,
                        "span_id": report.span_id,
                        **(
                            {
                                "parent_span_id": report.parent.parent_span_id,
                                "trace_name": report.parent.trace_name,
                            }
                            if report.parent
                            else {}
                        ),
                        "phases": [
                            {
                                "name": name,
                                "role": phase.role,
                                "start_ms": phase.start_ms,
                                "end_ms": phase.end_ms,
                                "span_id": phase.span_id,
                                "runners": phase.runners,
                                "steps": phase.steps,
                                "outcomes": phase.outcomes,
                            }
                            for name, phase in report.phases.items()
                        ],
                    }
                )
            logger.info(
                "Stage Report exporter finished: trace=%s duration_ms=%d flushed=%s",
                report.trace_id,
                round((monotonic() - started) * 1000),
                result.get("flushed") if isinstance(result, dict) else None,
            )
        except Exception as exc:
            logger.warning(
                "Stage Report export failed: trace=%s duration_ms=%d error=%s",
                report.trace_id,
                round((monotonic() - started) * 1000),
                type(exc).__name__,
            )
        finally:
            with contextlib.suppress(Exception):
                await runner.terminate(reason="shutdown")
