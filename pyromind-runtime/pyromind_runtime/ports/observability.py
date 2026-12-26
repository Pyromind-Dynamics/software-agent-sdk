from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import (
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
    nullcontext,
)
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import monotonic, time_ns
from typing import Literal, Protocol, runtime_checkable

from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import ExecutionTrace


logger = logging.getLogger(__name__)


class ExecutionObserver(Protocol):
    def start(self, conversation_id: str, run_id: str) -> ExecutionTrace: ...

    def finish(self, conversation_id: str, run_id: str, status: str) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ObservationGroup:
    """Internal correlation only. Never serialize the keys as trace attributes."""

    stage_kind: str
    scope: str
    stage_id: str = ""
    plan_sequence: int | None = None
    training_run: str = ""
    step: int | None = None
    attempt: int | None = None

    @classmethod
    def checkpoint(
        cls, run: str, stage: str, step: int | None = None, attempt: int = 1
    ) -> ObservationGroup:
        return cls(
            "eval",
            "",
            stage,
            training_run=run,
            step=step,
            attempt=attempt if step is not None else None,
        )


@runtime_checkable
class GroupedExecutionObserver(Protocol):
    def bind_checkpoint_stage(
        self, conversation_id: str, training_run: str, stage: ObservationGroup
    ) -> None: ...

    def group_trace(
        self,
        conversation_id: str,
        group: ObservationGroup,
        started_at_ns: int | None = None,
    ) -> ExecutionTrace: ...


@dataclass(slots=True)
class ExecutionObservation:
    """Request-scoped, sanitized fields. Never include the worker payload or receipt."""

    inputs: JsonObject
    outputs: JsonObject = field(default_factory=dict)
    started: float = field(default_factory=monotonic)
    started_at_ns: int | None = None
    ended_at_ns: int | None = None
    group: ObservationGroup | None = None
    parent_run_id: str | None = None
    closes_group: bool = False


class CheckpointObservation(ExecutionObservation):
    """Only filtered checkpoint facts may enter the observation."""


@runtime_checkable
class NamedExecutionObserver(ExecutionObserver, Protocol):
    def start_named(
        self,
        conversation_id: str,
        run_id: str,
        *,
        name: str,
        stage_kind: str,
        activity_role: str = "user_turn",
        checkpoint: CheckpointObservation | None = None,
        activity: ExecutionObservation | None = None,
    ) -> ExecutionTrace: ...


@dataclass(frozen=True, slots=True)
class StageTimestamp:
    wall_ms: int
    monotonic_seconds: float

    @classmethod
    def now(cls) -> StageTimestamp:
        return cls(time_ns() // 1_000_000, monotonic())


@dataclass(slots=True)
class StageReportWork:
    record: Callable[[JsonObject], None]
    job_id: str
    run_id: str | None = None
    evidence_key: str | None = None
    attempt_index: int = 1
    retry_reason: str | None = None
    outcome: str = "completed"
    error_code: str | None = None
    finished: StageTimestamp | None = None
    active: bool = True


current_stage_report: ContextVar[StageReportWork | None] = ContextVar(
    "stage_report_work", default=None
)


def active_stage_report() -> StageReportWork | None:
    work = current_stage_report.get()
    return work if work is not None and work.active else None


@runtime_checkable
class StageReportTelemetry(Protocol):
    def stage_report_work(
        self,
        conversation_id: str,
        project_id: str,
        plan_sequence: int | None,
        stage_id: str,
        phase: Literal["Delivery", "Analysis"],
        role: str,
        started: StageTimestamp,
        *,
        job_id: str,
        run_id: str | None = None,
        evidence_key: str | None = None,
    ) -> AbstractContextManager[StageReportWork | None]: ...


def stage_report_work(
    adapter: object,
    conversation_id: str,
    project_id: str,
    plan_sequence: int | None,
    stage_id: str,
    phase: Literal["Delivery", "Analysis"],
    role: str,
    started: StageTimestamp,
    *,
    job_id: str,
    run_id: str | None = None,
    evidence_key: str | None = None,
) -> AbstractContextManager[StageReportWork | None]:
    if isinstance(adapter, StageReportTelemetry):
        return adapter.stage_report_work(
            conversation_id,
            project_id,
            plan_sequence,
            stage_id,
            phase,
            role,
            started,
            job_id=job_id,
            run_id=run_id,
            evidence_key=evidence_key,
        )
    return nullcontext()


def record_stage_step(
    name: str,
    start: StageTimestamp,
    end: StageTimestamp,
    output: JsonObject,
    *,
    parent: str | None = None,
    wall_clock: bool = False,
) -> None:
    if (work := active_stage_report()) is None:
        return
    try:
        work.record(
            {
                "name": name,
                "start_ms": start.wall_ms,
                "end_ms": max(start.wall_ms, end.wall_ms),
                "duration_ms": max(0, end.wall_ms - start.wall_ms)
                if wall_clock
                else max(
                    0, round((end.monotonic_seconds - start.monotonic_seconds) * 1000)
                ),
                "start_monotonic_seconds": None
                if wall_clock
                else start.monotonic_seconds,
                "end_monotonic_seconds": None if wall_clock else end.monotonic_seconds,
                "attempt_index": work.attempt_index,
                "retry_reason": work.retry_reason,
                "parent": parent,
                "output": output,
            }
        )
    except Exception as exc:
        logger.debug(
            "Could not record Stage Report step %s: %s", name, type(exc).__name__
        )


_tool_timings: ContextVar[dict[str, int] | None] = ContextVar(
    "tool_timings", default=None
)


@contextmanager
def tool_timings() -> Iterator[dict[str, int]]:
    """Collect stage durations on the current call, including asyncio.to_thread."""
    timings: dict[str, int] = {}
    token = _tool_timings.set(timings)
    try:
        yield timings
    finally:
        _tool_timings.reset(token)


@contextmanager
def stage_step(
    name: str, *, start: StageTimestamp | None = None, parent: str | None = None
) -> Iterator[JsonObject]:
    output: JsonObject = {"outcome": "completed"}
    timings = _tool_timings.get()
    if active_stage_report() is None and timings is None:
        yield output
        return
    started = start or StageTimestamp.now()
    try:
        yield output
    except asyncio.CancelledError:
        output["outcome"] = "cancelled"
        raise
    except Exception as exc:
        output.update(outcome="error", error_code=type(exc).__name__)
        raise
    finally:
        ended = StageTimestamp.now()
        if timings is not None:
            elapsed = round(
                (ended.monotonic_seconds - started.monotonic_seconds) * 1000
            )
            timings[name] = timings.get(name, 0) + max(0, elapsed)
        record_stage_step(name, started, ended, output, parent=parent)


@asynccontextmanager
async def stage_slot(
    capacity: asyncio.Semaphore, name: str, enqueued: StageTimestamp
) -> AsyncIterator[None]:
    with stage_step(name, start=enqueued):
        await capacity.acquire()
    try:
        yield
    finally:
        capacity.release()
