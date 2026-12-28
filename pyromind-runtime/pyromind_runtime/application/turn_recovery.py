"""Persistent turn supervision. Only the owner of the execution lease may dispatch."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

from pyromind_runtime.domain.commands import UserMessageCommand
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_chat import CHAT_PROFILE, MANAGER_PROFILE
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import HarnessEvent, ProductEvent
from pyromind_runtime.domain.recovery import RecoveryAction, RecoveryView, TurnRecovery
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.infrastructure.turn_recovery import ExecutionLease, RecoveryIndex


logger = logging.getLogger(__name__)
PROFILES = {CHAT_PROFILE, MANAGER_PROFILE}


def recovery_view(record: TurnRecovery | None) -> RecoveryView | None:
    if (
        not record
        or record.phase == "stopped"
        or (record.phase == "executing" and not record.attempts)
    ):
        return None
    return RecoveryView(
        recovery_id=record.recovery_id,
        revision=record.revision,
        phase=record.phase,
        reason_code=record.reason,
        step=record.step,
        attempt=record.attempts,
        next_retry_at=datetime.fromtimestamp(record.due, UTC).isoformat()
        if record.due
        else None,
        actions=("stop",)
        if record.reason in {"exhausted", "workspace_changed", "scope_changed"}
        else ("recheck", "stop")
        if record.phase in {"blocked", "waiting", "authorization"}
        else ("stop",)
        if record.phase == "checking"
        else (),
    )


def gated(snapshot: ConversationSnapshot) -> bool:
    return bool(
        snapshot.automatic_turns_suspended
        or snapshot.pending_inputs
        or snapshot.pending_permissions
        or snapshot.capabilities.read_only
    )


class ConversationRecoveryCoordinator:
    def __init__(
        self,
        root: Path,
        recover: Callable[[str, TurnRecovery], Awaitable[None]],
        access: Callable[[RequestContext], RequestContext],
    ):
        self.index = RecoveryIndex(root)
        self.recover = recover
        self.probe: Callable[[str, str], Awaitable[bool]] | None = None
        self.probe_due: dict[str, float] = {}
        self.heartbeats: dict[str, asyncio.Task[None]] = {}
        self.access = access
        self.remember: Callable[[RequestContext], None] | None = None
        self.refreshes: dict[tuple[str, str | None], asyncio.Task[None]] = {}
        self.leases: dict[str, ExecutionLease] = {}
        self.running: dict[str, str] = {}
        self.jobs: dict[str, asyncio.Task[None]] = {}
        self.users: set[str] = set()
        self.wake = asyncio.Event()
        self.worker: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self.index.root.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(self.index.rebuild)
        self.worker = asyncio.create_task(self.poll(), name="turn-recovery")

    def own(self, store: FileProductStore) -> None:
        cid = store.conversation_dir.name
        if cid not in self.leases:
            try:
                self.leases[cid] = ExecutionLease(store.directory)
            except BlockingIOError as exc:
                raise ProductRuntimeError(
                    "conversation_busy", "Another worker owns this session"
                ) from exc

    def release(self, cid: str) -> None:
        if lease := self.leases.pop(cid, None):
            lease.close()
        self.running.pop(cid, None)

    async def stop(self) -> None:
        workers = [
            *self.jobs.values(),
            *self.heartbeats.values(),
            *self.refreshes.values(),
        ]
        if self.worker:
            workers.append(self.worker)
        for job in workers:
            job.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

    def schedule(self, cid: str, at: float | None = 0) -> None:
        try:
            self.index.register(cid, at)
        except Exception:
            logger.exception("Recovery index write deferred for %s", cid)
        if at is not None:
            self.wake.set()

    def save(
        self, store: FileProductStore, old: TurnRecovery, **changes: object
    ) -> TurnRecovery | None:
        new = old.model_copy(update={**changes, "revision": old.revision + 1})
        if not store.save_recovery(old, new):
            return None
        cid = store.conversation_dir.name
        if new.phase not in {"executing", "dispatching"}:
            self.running.pop(cid, None)
            self.schedule(
                cid,
                None
                if new.phase in {"blocked", "stopped", "authorization"}
                else new.due,
            )
        logger.info(
            "recovery conversation=%s generation=%s phase=%s attempt=%s reason=%s",
            cid,
            new.generation,
            new.phase,
            new.attempts,
            new.reason,
        )
        return new

    def refresh_access(self, context: RequestContext) -> None:
        key = context.user_id, context.x_cluster
        remember = self.remember
        if (
            not remember
            or key in self.refreshes
            or not (context.cookie or context.authorization)
        ):
            return

        async def refresh() -> None:
            try:
                await asyncio.to_thread(remember, context)
            except Exception as exc:
                logger.warning(
                    "Recovery credential refresh failed: %s", type(exc).__name__
                )
            finally:
                self.refreshes.pop(key, None)

        self.refreshes[key] = asyncio.create_task(refresh())

    def plan(
        self,
        store: FileProductStore,
        context: RequestContext,
        run_id: str,
        command: UserMessageCommand | None = None,
        task_id: str | None = None,
    ) -> TurnRecovery | None:
        if context.profile_id not in PROFILES:
            return None
        snapshot = store.load_snapshot()
        if gated(snapshot) and command is None:
            return None
        old = store.recovery_record()
        if old and old.phase != "stopped":
            if command and old.phase == "executing" and old.run_id != run_id:
                return old.model_copy(
                    update={
                        "pending_commands": (*old.pending_commands, command),
                        "revision": old.revision + 1,
                    }
                )
            if old.run_id == run_id:
                return old
        return TurnRecovery(
            root_run_id=run_id,
            run_id=run_id,
            task_id=task_id,
            command=command,
            user_id=context.user_id,
            profile_id=context.profile_id or "",
            cluster=context.x_cluster or store.load_x_cluster(),
            plan_sequence=snapshot.project.plan_sequence if snapshot.project else None,
            through_seq=snapshot.through_seq,
        )

    def admitted(self, store: FileProductStore, record: TurnRecovery) -> None:
        cid = store.conversation_dir.name
        self.running[cid] = record.run_id
        self.probe_due[cid] = time.monotonic() + 10
        self.schedule(cid, time.time() + 10)

    def event(
        self, store: FileProductStore, context: RequestContext, event: ProductEvent
    ) -> None:
        if context.profile_id not in PROFILES or event.type not in {
            "status.changed",
            "input.requested",
            "permission.requested",
            "execution.policy.updated",
            "operation.started",
            "operation.completed",
            "operation.failed",
        }:
            return
        record = store.recovery_record()
        if (
            event.type in {"input.requested", "permission.requested"}
            or event.payload.get("automatic_turns_suspended") is True
        ):
            self.cancel(store)
        elif (
            event.type == "status.changed"
            and event.run_id
            and event.payload.get("status") == "running"
        ):
            if not record or (
                record.phase == "stopped" and event.run_id != record.run_id
            ):
                new = self.plan(store, context, event.run_id, task_id=event.task_id)
                if new and store.save_recovery(record, new):
                    self.admitted(store, new)
            elif (
                record.phase in {"executing", "dispatching"}
                and record.run_id == event.run_id
            ):
                if record.phase == "dispatching" or record.task_id != event.task_id:
                    self.save(
                        store,
                        record,
                        phase="executing",
                        dispatch_from_run_id=None,
                        task_id=event.task_id or record.task_id,
                        due=0,
                    )
                self.running[event.conversation_id] = event.run_id
        elif (
            record
            and record.run_id == event.run_id
            and record.phase == "executing"
            and event.type.startswith("operation.")
        ):
            op = str(event.payload.get("operation_id") or "")
            ids = set(record.operation_ids)
            if event.type == "operation.started":
                ids.add(op)
            elif event.payload.get("error_code") not in {
                "runner_restarted",
                "runner_exited",
            }:
                ids.discard(op)
            if ids != set(record.operation_ids):
                self.save(
                    store,
                    record,
                    operation_ids=tuple(sorted(ids)),
                    step=str(event.payload.get("name") or "工具")[:80],
                )

    def reject(self, store: FileProductStore, command_id: str) -> None:
        record = store.recovery_record()
        if not record:
            return
        if record.root_run_id == command_id:
            self.cancel(store)
        else:
            pending = tuple(
                c for c in record.pending_commands if c.command_id != command_id
            )
            if pending != record.pending_commands:
                self.save(store, record, pending_commands=pending)

    def cancel(self, store: FileProductStore) -> None:
        record = store.recovery_record()
        if record and record.phase != "stopped":
            self.save(
                store,
                record,
                phase="stopped",
                command=None,
                pending_commands=(),
                due=0,
                reason="cancelled",
            )

    def finish(self, store: FileProductStore, event: HarnessEvent) -> None:
        record = store.recovery_record()
        if not record or record.phase == "stopped" or event.run_id != record.run_id:
            return
        cid = event.session_id
        self.running.pop(cid, None)
        reason = event.payload.get("recoverable")
        if reason and not gated(store.load_snapshot()):
            if record.phase == "executing" or record.phase == "dispatching":
                self.defer(store, record, str(reason))
            return
        # Persist a missing admission acknowledgement before retiring the intent.
        if record.command:
            receipt = store.existing_command(record.command)
            if receipt and receipt.status == "accepted":
                store.complete_command(
                    receipt.model_copy(
                        update={
                            "status": "completed",
                            "response": {"accepted": True, "run_id": record.run_id},
                        }
                    )
                )
        if store.save_recovery(record, None):
            self.schedule(cid, None)

    def defer(self, store: FileProductStore, r: TurnRecovery, reason: str) -> None:
        now = time.time()
        since = r.since or now
        model = reason == "model_transient"
        environment = reason in {"environment", "submission_unknown"}
        limit = 900 if reason == "submission_unknown" else 86400 if environment else 600
        delays = (2, 4, 8, 16, 32) if model else (5, 15, 45)
        if now - since >= limit or (not environment and r.attempts >= len(delays)):
            self.save(
                store,
                r,
                phase="blocked",
                reason=reason if environment else "exhausted",
                due=0,
            )
            return
        delay = (
            min(60, 5 * 2 ** min(r.probes, 4)) if environment else delays[r.attempts]
        )
        self.save(
            store,
            r,
            phase="waiting",
            reason=reason,
            due=now + delay,
            since=since,
            probes=r.probes + 1,
        )

    def control(self, store: FileProductStore, action: RecoveryAction) -> TurnRecovery:
        r = store.recovery_record()
        if r and r.last_action and r.last_action.command_id == action.command_id:
            if r.last_action == action:
                return r
            raise ProductRuntimeError("command_conflict", "恢复操作编号已被使用")
        view = recovery_view(r)
        if (
            not r
            or not view
            or action.recovery_id != r.recovery_id
            or action.revision != r.revision
            or action.action not in view.actions
        ):
            raise ProductRuntimeError(
                "command_conflict", "恢复状态已变化，请刷新后重试"
            )
        new = self.save(
            store,
            r,
            last_action=action,
            due=0,
            phase="stopped" if action.action == "stop" else "waiting",
            **(
                {"command": None, "pending_commands": ()}
                if action.action == "stop"
                else {}
            ),
        )
        if not new:
            raise ProductRuntimeError("command_conflict", "恢复状态已变化")
        return new

    async def heartbeat(self, cid: str, run_id: str) -> None:
        try:
            if (
                self.probe
                and not await self.probe(cid, run_id)
                and self.running.get(cid) == run_id
            ):
                store = FileProductStore(self.index.root / cid)
                current = store.recovery_record()
                if (
                    current
                    and current.run_id == run_id
                    and current.phase in {"executing", "dispatching"}
                ):
                    self.defer(store, current, "runner_exit")
        except Exception as exc:
            logger.warning("Runner probe deferred %s %s", cid, type(exc).__name__)
        finally:
            self.heartbeats.pop(cid, None)

    async def poll(self) -> None:
        sweep = time.monotonic()
        while True:
            self.wake.clear()
            try:
                # Another worker may claim every due row. Only the lease owner
                # can probe the live runner, independent of the shared queue.
                now = time.monotonic()
                for cid in self.probe_due.keys() - self.running.keys():
                    del self.probe_due[cid]
                for cid, run_id in self.running.items():
                    if (
                        self.probe_due.setdefault(cid, now + 10) <= now
                        and cid not in self.heartbeats
                    ):
                        self.probe_due[cid] = now + 10
                        self.heartbeats[cid] = asyncio.create_task(
                            self.heartbeat(cid, run_id)
                        )
                if now - sweep > 120:
                    await asyncio.to_thread(self.index.rebuild)
                    sweep = time.monotonic()
                for cid in await asyncio.to_thread(self.index.due):
                    if len(self.jobs) >= 4:
                        break
                    if (
                        cid in self.jobs
                        or cid in self.running
                        or Path(cid).name != cid
                        or cid in {"", ".", ".."}
                    ):
                        continue
                    self.jobs[cid] = asyncio.create_task(
                        self.check(cid), name=f"recover-{cid}"
                    )
            except Exception:
                logger.exception("Turn recovery scan deferred")
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=2)
            except TimeoutError:
                pass

    async def check(self, cid: str) -> None:
        store = FileProductStore(self.index.root / cid)
        owner = None
        try:
            if store.conversation_dir.is_symlink():
                return
            r = await asyncio.to_thread(store.recovery_record)
            if not r or r.phase in {"blocked", "stopped"}:
                self.schedule(cid, None)
                return
            if r.due > time.time():
                self.schedule(cid, r.due)
                return
            if r.user_id in self.users or cid in self.running:
                return
            owner = r.user_id
            self.users.add(owner)
            await self.recover(cid, r)
        except ProductRuntimeError as exc:
            if exc.code != "conversation_busy":
                logger.warning("Turn recovery pending %s %s", cid, exc.code)
        except Exception as exc:
            logger.warning("Turn recovery deferred %s %s", cid, type(exc).__name__)
        finally:
            if owner is not None:
                self.users.discard(owner)
            self.jobs.pop(cid, None)
