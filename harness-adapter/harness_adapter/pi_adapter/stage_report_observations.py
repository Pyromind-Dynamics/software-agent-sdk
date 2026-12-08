"""Collect real attempt timings for the Langfuse Stage Report observations."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass, field
from time import time_ns
from uuid import uuid4

from harness_adapter.pi_adapter.runner import PiRunnerProcess
from pyromind_runtime.domain.content import JsonObject


logger = logging.getLogger(__name__)
# Allow the runtime's analysis retries and time for delivery to hand off to
# analysis. A delivery-only report still needs to become visible in Langfuse.
_ANALYSIS_IDLE_SECONDS = 10
_DELIVERY_IDLE_SECONDS = 900

GroupKey = tuple[str, str, int, str] | tuple[str, str, None, str, str]


@dataclass(slots=True)
class _Phase:
    span_id: str
    role: str
    start_ms: int
    end_ms: int = 0
    runners: list[JsonObject] = field(default_factory=list)


@dataclass(slots=True)
class _Report:
    trace_id: str = field(default_factory=lambda: uuid4().hex)
    span_id: str = field(default_factory=lambda: uuid4().hex[:16])
    phases: dict[str, _Phase] = field(default_factory=dict)
    active: int = 0
    timer: asyncio.TimerHandle | None = None


class StageReportObservations:
    def __init__(self) -> None:
        self._pending: dict[GroupKey, _Report] = {}
        self._exports: dict[asyncio.Task[None], str] = {}

    def begin(
        self, key: GroupKey, phase: str, role: str, *, start_ms: int | None = None
    ) -> JsonObject:
        report = self._pending.get(key)
        if report is None:
            report = self._pending[key] = _Report()
        if report.timer:
            report.timer.cancel()
            report.timer = None
        report.active += 1
        started = start_ms if start_ms is not None else time_ns() // 1_000_000
        if phase not in report.phases:
            report.phases[phase] = _Phase(uuid4().hex[:16], role, started)
        interval = report.phases[phase]
        interval.start_ms = min(interval.start_ms, started)
        return {"traceId": report.trace_id, "spanId": interval.span_id}

    def finish(
        self, key: GroupKey, phase: str, *, runner: JsonObject | None = None
    ) -> None:
        report = self._pending[key]
        interval = report.phases[phase]
        interval.end_ms = max(
            interval.end_ms, interval.start_ms, time_ns() // 1_000_000
        )
        if runner is not None:
            interval.runners.append(runner)
        report.active -= 1
        if report.active == 0:
            delay = (
                _ANALYSIS_IDLE_SECONDS
                if "Analysis" in report.phases
                else _DELIVERY_IDLE_SECONDS
            )
            report.timer = asyncio.get_running_loop().call_later(
                delay, self._flush, key
            )

    def _flush(self, key: GroupKey) -> None:
        report = self._pending[key]
        if report.active:
            return
        del self._pending[key]
        if report.timer:
            report.timer.cancel()
        task = asyncio.create_task(self._export(key, report))
        self._exports[task] = key[0]
        task.add_done_callback(self._exports.pop)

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
        try:
            async with asyncio.timeout(10):
                await runner.start(
                    {
                        "mode": "stage_report_observations",
                        "conversation_id": conversation_id,
                        "project_id": project_id,
                        "plan_sequence": plan_sequence,
                        "stage_id": stage_id,
                        "trace_id": report.trace_id,
                        "span_id": report.span_id,
                        "phases": [
                            {
                                "name": name,
                                "role": phase.role,
                                "start_ms": phase.start_ms,
                                "end_ms": phase.end_ms,
                                "span_id": phase.span_id,
                                "runners": phase.runners,
                            }
                            for name, phase in report.phases.items()
                        ],
                    }
                )
        except Exception as exc:
            logger.warning(
                "Could not export Langfuse Stage Report: %s", type(exc).__name__
            )
        finally:
            with contextlib.suppress(Exception):
                await runner.terminate(reason="shutdown")
