import asyncio

import pytest

from harness_adapter.pi_adapter import stage_report_observations as telemetry
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.ports.observability import StageTimestamp, stage_slot, stage_step


@pytest.mark.parametrize(
    ("role", "mode", "method", "phase"),
    [
        (
            "checkpoint_evaluation",
            "checkpoint_evaluation",
            "submit_checkpoint",
            "analysis",
        ),
        (
            "checkpoint_report_validation",
            "checkpoint_report_validation",
            "validate_report",
            "delivery",
        ),
        ("checkpoint_summary", "stage_analysis", None, "analysis"),
    ],
)
async def test_checkpoint_runner_publishes_live_activity(
    monkeypatch, tmp_path, role, mode, method, phase
):
    from types import SimpleNamespace

    from harness_adapter.pi_adapter import adapter as pi
    from pyromind_agent_server.api.execution_view import execution_event
    from pyromind_runtime.application.conversation_runtime import ConversationRuntime
    from pyromind_runtime.domain.snapshot import ConversationSnapshot

    context = RequestContext(user_id="owner", profile_id="profile")
    adapter = pi.PiAdapter(tmp_path, terminal_backend="os-sandbox")
    runtime = ConversationRuntime(tmp_path, adapter)
    scope = "conversation"
    (tmp_path / scope).mkdir()
    store = runtime._store(scope)
    store.create(
        ConversationSnapshot(conversation_id=scope, capabilities=pi.PI_CAPABILITIES),
        user_id=context.user_id,
        profile_id=context.profile_id,
    )
    adapter.set_checkpoint_training_handlers(
        runtime.configure_checkpoint_watch,
        runtime.checkpoint_training_task,
        runtime.checkpoint_training_graph,
        runtime.checkpoint_evaluation_changed,
        activity=runtime.checkpoint_subagent_activity,
    )
    session = SimpleNamespace(
        context=context, config={"model": {}}, model_configuration={"api_key": "test"}
    )
    monkeypatch.setattr(adapter, "_session", lambda _: session)

    class Runner:
        start_response_at = None

        def __init__(self, *, request_handler, **kwargs):
            assert mode != "checkpoint_report_validation"
            self.request = request_handler

        async def start(self, config):
            (active,) = (await runtime.get_snapshot(scope, context)).active_subagents
            assert (active.role, active.phase, active.tool) == (role, phase, None)
            assert active.started_at is not None and active.tool_started_at is None
            assert active.job_id == config["runner_attempt_id"]
            if method:
                return await self.request(method, {})
            return {"accepted": True}

        async def close(self):
            pass

    async def tool(name, _params):
        (active,) = (await runtime.get_snapshot(scope, context)).active_subagents
        assert active.tool == name == method
        assert active.started_at and active.tool_started_at
        assert active.started_at <= active.tool_started_at
        raise ValueError("Eval rejected the report")

    monkeypatch.setattr(pi, "PiRunnerProcess", Runner)
    try:
        call = adapter._stage_runner(scope, role, {"step": 18}, context, tool, mode)
        if method:
            with pytest.raises(ValueError, match="Eval rejected"):
                await call
        else:
            assert await call == {"accepted": True}
        assert not (await runtime.get_snapshot(scope, context)).active_subagents
        events = tuple(store.replay())
        activities = [
            execution_event(event).payload["activity"]
            for event in events
            if event.type == "subagent.activity"
        ]
        assert isinstance(activities[0], dict)
        assert activities[0]["task_name"] == "Checkpoint step 18"
        assert all(
            activity["started_at"] == activities[0]["started_at"]
            and bool(activity.get("tool_started_at")) == bool(activity["tool"])
            for activity in activities
            if isinstance(activity, dict)
        )
        assert activities[-1] is None
        tools = [
            activity["tool"]
            for activity in activities
            if isinstance(activity, dict) and activity["tool"]
        ]
        assert tools == ([method] if method else [])
        assert not any(event.type.startswith("message.") for event in events)
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_stage_report_waits_for_active_attempts_and_exports_single_phase(
    monkeypatch,
):
    reports = telemetry.StageReportObservations()
    key = ("conversation", "project", 1, "data")
    started = asyncio.Event()
    exported = []

    async def export(group, report):
        assert group == key
        exported.append(report)
        started.set()

    monkeypatch.setattr(reports, "_export", export)
    monkeypatch.setattr(telemetry, "_DELIVERY_IDLE_SECONDS", 0)
    first = reports.begin(key, "Delivery", "dataset_analysis", start_ms=100)
    first_runner: JsonObject = {
        "start_ms": 100,
        "end_ms": 200,
        "outcome": "error",
        "timeout_source": "runner_deadline",
    }
    reports.finish(key, "Delivery", runner=first_runner)
    assert reports.begin(key, "Delivery", "dataset_analysis") == first
    await reports.close(key[0])
    assert exported == []

    reports.finish(key, "Delivery")
    await asyncio.wait_for(started.wait(), timeout=1)
    (report,) = exported
    (phase,) = report.phases.values()
    assert report.trace_id == first["traceId"]
    assert phase.span_id == first["spanId"]
    assert phase.start_ms == 100
    assert phase.end_ms >= 200
    assert phase.runners == [first_runner]
    await reports.close(key[0])
    assert len(exported) == 1


@pytest.mark.parametrize(
    "scenario", ["deadline", "rpc_error", "superseded", "deferred", "deferred_failed"]
)
async def test_stage_runner_retains_host_terminal_observation(
    monkeypatch, tmp_path, scenario
):
    from time import monotonic
    from types import SimpleNamespace

    from harness_adapter.pi_adapter import adapter as pi
    from harness_adapter.pi_adapter.runner import PiRunnerError

    context = RequestContext(user_id="owner", profile_id="profile")
    adapter = pi.PiAdapter(tmp_path, terminal_backend="os-sandbox")
    session = SimpleNamespace(
        context=context, config={"model": {}}, model_configuration={"api_key": "test"}
    )
    monkeypatch.setattr(adapter, "_session", lambda _: session)
    reports = []
    release_export = asyncio.Event()
    terminated = asyncio.Event()

    async def export(key, report):
        expected_scope = (
            (1, "data") if scenario == "superseded" else (None, "checkpoint")
        )
        assert key[:4] == ("conversation", "project", *expected_scope)
        reports.append(report)

    class Runner:
        start_response_at = None
        start_response_wall_ms = None

        def __init__(self, *, request_handler, **kwargs):
            self.host_request = request_handler

        async def start(self, config):
            assert config["stage_observation_grouped"]
            if scenario == "deadline":
                await asyncio.Future()
            parent = await self.host_request("stage.observation.begin", {})
            assert parent["traceId"]
            deferred = scenario.startswith("deferred")
            outcome = (
                "completed"
                if deferred
                else "error"
                if scenario == "rpc_error"
                else "superseded"
            )
            code = (
                "analysis_error" if scenario == "rpc_error" else "delivery_superseded"
            )
            await self.host_request(
                "stage.observation.end",
                {
                    "outcome": outcome,
                    "error_code": code if not deferred else None,
                    "attempt_span_id": "1234567890abcdef",
                    "model_call_count": 1,
                    "tool_call_count": 0,
                },
            )
            await self.host_request(
                "stage.observation.export",
                {"status": "budget_exceeded" if deferred else "flushed"},
            )
            self.start_response_at = monotonic()
            self.start_response_wall_ms = StageTimestamp.now().wall_ms
            if scenario == "rpc_error":
                raise PiRunnerError("bad runner result")
            return {"accepted": deferred}

        async def close(self):
            assert not scenario.startswith("deferred")

        async def request(self, method, params):
            assert method == "stage.observation.drain"
            await release_export.wait()
            return {"status": "failed" if scenario == "deferred_failed" else "flushed"}

        async def terminate(self, *, reason):
            terminated.set()

    async def deny(*args):
        raise AssertionError("No business tool expected")

    monkeypatch.setattr(pi, "PiRunnerProcess", Runner)
    monkeypatch.setattr(pi, "_stage_trace_env_enabled", lambda: True)
    monkeypatch.setattr(adapter._stage_report_observations, "_export", export)
    with monkeypatch.context() as patch:
        if scenario == "deadline":
            timeout = asyncio.timeout
            patch.setattr(asyncio, "timeout", lambda _: timeout(0.01))
        if scenario == "superseded":
            call = adapter._stage_runner(
                "conversation",
                "dataset_analysis",
                {
                    "project_id": "project",
                    "plan_sequence": 1,
                    "stage_id": "data",
                    "report_evidence_key": "evidence",
                },
                context,
                deny,
                "stage_delivery",
            )
        else:
            call = adapter._stage_runner(
                "conversation",
                "checkpoint_summary",
                {"reports": []},
                context,
                deny,
                "stage_analysis",
                observation_key="evidence",
                checkpoint_scope=("project", "checkpoint"),
            )
        if scenario == "deadline":
            with pytest.raises(TimeoutError):
                await call
        elif scenario == "rpc_error":
            with pytest.raises(PiRunnerError, match="bad runner result"):
                await call
        elif scenario.startswith("deferred"):
            assert await asyncio.wait_for(call, timeout=0.2) == {"accepted": True}
            closing = asyncio.create_task(
                adapter._stage_report_observations.close("conversation")
            )
            await asyncio.sleep(0)
            assert not reports and not terminated.is_set()
            release_export.set()
            await asyncio.wait_for(closing, timeout=1)
        else:
            assert await call == {"accepted": False}
    await adapter._stage_report_observations.close("conversation")
    (report,) = reports
    phase = "Delivery" if scenario == "superseded" else "Analysis"
    (runner,) = report.phases[phase].runners
    assert runner["evidence_key"] == "evidence"
    assert runner["runner_attempt_id"]
    if scenario == "deadline":
        assert runner["timeout_source"] == "runner_deadline"
        assert runner["export_wait_ms"] is None
        assert runner["ready_ms"] is None
        assert runner["startup_end_ms"] >= runner["start_ms"]
    elif scenario.startswith("deferred"):
        assert terminated.is_set()
        assert runner["outcome"] == "completed"
        assert runner["export_result"] == "budget_exceeded"
        assert runner["cleanup_deferred"] is True
        assert runner["attempt_span_id"] == "1234567890abcdef"
        assert runner["model_call_count"] == 1
        assert runner["background_export_status"] == (
            "failed" if scenario == "deferred_failed" else "flushed"
        )
    else:
        assert runner["outcome"] == (
            "error" if scenario == "rpc_error" else "superseded"
        )
        assert runner["export_wait_ms"] is not None
        assert runner["export_result"] == "flushed"
        assert runner["error_code"] == (
            "analysis_error" if scenario == "rpc_error" else "delivery_superseded"
        )


async def test_stage_report_exports_cancelled_queue_and_registration_in_one_trace(
    monkeypatch,
    tmp_path,
):
    from harness_adapter.pi_adapter import adapter as pi

    adapter = pi.PiAdapter(tmp_path, terminal_backend="os-sandbox")
    reports = []

    async def export(key, report):
        assert key == ("conversation", "project", 1, "data")
        reports.append(report)

    monkeypatch.setattr(pi, "_stage_trace_env_enabled", lambda: True)
    monkeypatch.setattr(adapter._stage_report_observations, "_export", export)
    queue_started = asyncio.Event()
    enqueued = StageTimestamp.now()

    async def analysis():
        with adapter.stage_report_work(
            "conversation",
            "project",
            1,
            "data",
            "Analysis",
            "dataset_analysis",
            enqueued,
            job_id="analysis",
        ):
            queue_started.set()
            async with stage_slot(
                asyncio.Semaphore(0), "analysis.queue_wait", enqueued
            ):
                pytest.fail("A cancelled job must not acquire capacity")

    queued = asyncio.create_task(analysis())
    await queue_started.wait()
    with adapter.stage_report_work(
        "conversation",
        "project",
        1,
        "data",
        "Delivery",
        "dataset_analysis",
        StageTimestamp.now(),
        job_id="delivery",
        run_id="run",
        evidence_key="evidence",
    ):
        with stage_step("delivery.register_artifacts") as output:
            output["report_version_id"] = "version"
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    await adapter._stage_report_observations.close("conversation")
    (report,) = reports
    delivery, analysis_phase = report.phases["Delivery"], report.phases["Analysis"]
    assert analysis_phase.start_ms == enqueued.wall_ms
    assert analysis_phase.runners == delivery.runners == []
    assert analysis_phase.steps[0]["output"] == {"outcome": "cancelled"}
    assert analysis_phase.outcomes[0]["outcome"] == "cancelled"
    assert delivery.steps[0]["evidence_key"] == "evidence"
    assert delivery.steps[0]["output"] == {
        "outcome": "completed",
        "report_version_id": "version",
    }


async def test_checkpoint_reuse_is_counted_without_creating_a_trace(monkeypatch):
    observations = telemetry.StageReportObservations()
    key = ("conversation", "project", None, "eval", "checkpoint")
    exported = []

    async def export(_, report):
        exported.append(report)

    monkeypatch.setattr(observations, "_export", export)
    observations.record_checkpoint_reuse("conversation", "project", "eval", "lookup")
    assert not observations._pending
    observations.begin(key, "Analysis", "checkpoint_summary")
    observations.record_step(
        key,
        "Analysis",
        {
            "name": "checkpoint.claim",
            "output": {"lookup_key": "lookup", "reuse_count": 0},
        },
    )
    observations.record_checkpoint_reuse("conversation", "project", "eval", "unrelated")
    observations.record_checkpoint_reuse("conversation", "project", "eval", "lookup")
    observations.finish(key, "Analysis")
    await observations.close("conversation")
    (report,) = exported
    assert report.phases["Analysis"].steps[0]["output"] == {
        "lookup_key": "lookup",
        "reuse_count": 1,
    }


async def test_ineligible_checkpoint_reuses_only_unchanged_evidence(
    tmp_path, monkeypatch
):
    from unittest.mock import AsyncMock, Mock

    from harness_adapter.pi_adapter import adapter as pi
    from harness_adapter.pi_adapter.persistence import PiSessionFiles
    from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
        CheckpointEvaluations,
    )

    monkeypatch.setattr(pi, "_stage_trace_env_enabled", lambda: True)
    reports = [{"status": "failed", "attempt_id": "bad", "reason": "first error"}]
    monkeypatch.setattr(pi, "comparison_evidence", lambda *_: reports.copy())
    adapter = pi.PiAdapter(tmp_path, terminal_backend="os-sandbox")
    adapter._checkpoint_comparison_criteria = AsyncMock(
        return_value={"baseline": {"version": "approved"}}
    )
    ledger = CheckpointEvaluations(tmp_path)
    finish = Mock(wraps=ledger.finish_summary)
    monkeypatch.setattr(ledger, "finish_summary", finish)
    session = pi._PiSession(
        "conversation",
        tmp_path,
        PiSessionFiles(tmp_path),
        {},
        RequestContext(user_id="u"),
    )
    watch = {
        "owner": "u",
        "conversation": "conversation",
        "project": "project",
        "route": "route",
        "training_run": "train",
        "config": {"managed": True, "node_id": "eval"},
    }
    exported = []

    async def export(_, report):
        exported.append(report)

    monkeypatch.setattr(adapter._stage_report_observations, "_export", export)
    await adapter._summarize_checkpoint_watch(session, ledger, watch, Mock(), {1})
    await adapter._summarize_checkpoint_watch(session, ledger, watch, Mock(), {1})
    assert finish.call_count == 1
    reports[0] = {**reports[0], "reason": "updated error"}
    await adapter._summarize_checkpoint_watch(session, ledger, watch, Mock(), {1})
    await adapter._stage_report_observations.close("conversation")
    assert finish.call_count == 2
    previous = ledger.summary(watch)
    assert previous is not None and previous["reports"] == reports
    claims = [report.phases["Analysis"].steps[0]["output"] for report in exported]
    assert all(claim["outcome"] == "ineligible" for claim in claims)
    assert [claim["reuse_count"] for claim in claims] == [1, 0]


def test_checkpoint_summary_fences_replaced_and_expired_workers(tmp_path, monkeypatch):
    from pyromind_runtime.infrastructure import sqlite_checkpoint_evaluations as sqlite

    now = 1_000.0
    monkeypatch.setattr(sqlite, "time", lambda: now)
    first = sqlite.CheckpointEvaluations(tmp_path)
    second = sqlite.CheckpointEvaluations(tmp_path)
    watch = {
        "owner": "owner",
        "conversation": "conversation",
        "project": "project",
        "route": "route",
        "training_run": "run",
        "config": {"node_id": "eval"},
    }
    a = first.claim_summary(watch, "evidence-A", 1)
    assert a is not None
    assert first.reserve_summary_attempt(watch, a, 180_000) == 1
    assert second.claim_summary(watch, "evidence-A", 2) is None
    b = second.claim_summary(watch, "evidence-B", 3)
    assert b is not None
    assert second.reserve_summary_attempt(watch, b, 180_000) == 1
    assert first.claim_summary(watch, "old-evidence", 2) is None
    assert not first.finish_summary(watch, a, {"summary": "late A"})
    assert second.finish_summary(watch, b, {"summary": "B"})
    assert first.summary(watch) == {"summary": "B"}

    c = second.claim_summary(watch, "evidence-C", 4)
    assert c is not None
    assert second.reserve_summary_attempt(watch, c, 45_000) == 1
    assert second.defer_summary_retry(watch, c, now + 80)
    assert second.reserve_summary_attempt(watch, c, 45_000) is None
    now += 111
    recovered = first.claim_summary(watch, "evidence-C", 5)
    assert recovered is not None and recovered.budget_until == c.budget_until
    assert first.reserve_summary_attempt(watch, recovered, 45_000) == 2
    assert first.reserve_summary_attempt(watch, recovered, 45_000) is None
    assert not second.finish_summary(watch, c, {"summary": "late C"})
    assert first.finish_summary(watch, recovered, {"summary": "recovered"})
    assert second.summary(watch) == {"summary": "recovered"}


@pytest.mark.parametrize("reason", ["provider", "model_deadline"])
async def test_stage_analysis_reuses_evidence_and_retries_only_the_failed_operation(
    tmp_path, monkeypatch, reason
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from pyromind_runtime.application import conversation_runtime
    from pyromind_runtime.application.versions import Versions, VersionSnapshotError
    from pyromind_runtime.domain.stage_analysis import StageAnalysisJob
    from pyromind_runtime.infrastructure.file_artifact_snapshots import (
        FileArtifactSnapshots,
    )
    from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore
    from pyromind_runtime.ports.harness import SessionSpec, StageAnalysisModelError

    from .fake_adapter import FakeAdapter

    context = RequestContext(user_id="owner")
    versions = Versions(
        SQLiteVersionStore(tmp_path / "versions.db"),
        FileArtifactSnapshots(tmp_path / "artifacts"),
    )
    adapter = FakeAdapter()
    model = AsyncMock(
        side_effect=[
            StageAnalysisModelError(
                reason,
                first_response_received=False,
                deadline_ms=45_000,
                provider_status=503 if reason == "provider" else None,
            ),
            {"summary": "Review completed", "findings": []},
        ]
    )
    monkeypatch.setattr(adapter, "analyze_project_stage", model, raising=False)
    evidence = {"reports": [], "artifacts": []}
    prepare = Mock(return_value=evidence)
    save = Mock(
        side_effect=[
            VersionSnapshotError("temporary write error", retryable=True),
            SimpleNamespace(id="report"),
        ]
    )
    monkeypatch.setattr(
        conversation_runtime, "existing_stage_analysis", Mock(return_value=None)
    )
    monkeypatch.setattr(conversation_runtime, "stage_analysis_evidence", prepare)
    monkeypatch.setattr(conversation_runtime, "save_stage_analysis", save)
    runtime = conversation_runtime.ConversationRuntime(
        tmp_path / "sessions", adapter, versions=versions
    )
    monkeypatch.setattr(runtime, "_publish_artifacts", AsyncMock())
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id="session",
                user_id="owner",
                workspace_root=str(tmp_path / "sessions/session"),
            ),
            context,
        )
        project = versions.project("session", context)
        assert project is not None
        job = StageAnalysisJob(
            job_id="job",
            project_id=project.id,
            plan_sequence=1,
            stage_id="dataset",
            role="dataset_analysis",
            run_ids=(),
            artifact_ids=(),
            report_ids=(),
        )
        store = runtime._store("session")
        await runtime._complete_stage_analysis(
            runtime._active["session"], store, job, versions, project
        )
        (completed,) = store.load_snapshot().stage_analyses
        prepare.assert_called_once()
        if reason == "provider":
            assert completed.status == "ready"
            assert model.call_count == save.call_count == 2
            assert all(call.args[2] is evidence for call in model.call_args_list)
            assert save.call_args_list[0].args[1] is save.call_args_list[1].args[1]
        else:
            assert completed.status == "failed" and completed.failure_step == "model"
            model.assert_awaited_once()
            save.assert_not_called()
    finally:
        await runtime.close()
