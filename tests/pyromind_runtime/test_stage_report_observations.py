import asyncio
import json

import pytest

from harness_adapter.pi_adapter import stage_report_observations as telemetry
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.ports.observability import StageTimestamp, stage_slot, stage_step


@pytest.mark.parametrize(
    ("role", "mode", "method", "phase", "succeeds"),
    [
        (
            "checkpoint_evaluation",
            "checkpoint_evaluation",
            "submit_checkpoint",
            "analysis",
            False,
        ),
        (
            "checkpoint_evaluation",
            "checkpoint_evaluation",
            "submit_checkpoint",
            "analysis",
            True,
        ),
        (
            "checkpoint_report_validation",
            "checkpoint_report_validation",
            "validate_report",
            "delivery",
            False,
        ),
        (
            "checkpoint_report_validation",
            "checkpoint_report_validation",
            "validate_report",
            "delivery",
            True,
        ),
        (
            "checkpoint_preflight",
            "checkpoint_evaluation",
            "submit_checkpoint",
            "analysis",
            True,
        ),
        (
            "checkpoint_preflight",
            "checkpoint_evaluation",
            "submit_checkpoint",
            "analysis",
            False,
        ),
        ("checkpoint_summary", "stage_analysis", None, "analysis", True),
    ],
)
async def test_checkpoint_runner_publishes_live_activity(
    monkeypatch, tmp_path, role, mode, method, phase, succeeds
):
    from types import SimpleNamespace

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from harness_adapter.pi_adapter import adapter as pi
    from pyromind_agent_server.api.execution_view import execution_event
    from pyromind_agent_server.observability import LangfuseExecutionObserver
    from pyromind_runtime.application.conversation_runtime import ConversationRuntime
    from pyromind_runtime.domain.snapshot import ConversationSnapshot

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    context = RequestContext(user_id="owner", profile_id="echomind")
    adapter = pi.PiAdapter(tmp_path, terminal_backend="os-sandbox")
    runtime = ConversationRuntime(
        tmp_path, adapter, observer=LangfuseExecutionObserver(provider)
    )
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
                return await self.request(method, {"script_content": "secret-text"})
            return {"accepted": True}

        async def close(self):
            pass

    async def tool(name, _params):
        (active,) = (await runtime.get_snapshot(scope, context)).active_subagents
        assert active.tool == name == method
        assert active.started_at and active.tool_started_at
        assert active.started_at <= active.tool_started_at
        if succeeds:
            return receipt
        raise pi.InvalidEvaluationHtml("Eval rejected a message image: secret-text")

    monkeypatch.setattr(pi, "PiRunnerProcess", Runner)
    receipt = (
        {
            "engine": "chromium",
            "browser_version": "159.0.8154.6",
            "sha256": {"hosted": "secret-text", "local": "secret-text"},
            "sample_count": 50,
            "verified_message_images": {"hosted": 100, "local": 100, "secret-text": 1},
            "extra": "secret-text",
        }
        if method == "validate_report"
        else {"phase": "submitted", "run_id": 789, "extra": "secret-text"}
    )
    evidence = {
        "kind": "checkpoint",
        "step": 18,
        "attempt": 2,
        "script_exists": False,
        "report_type": "final",
        "has_local": True,
        "scored_sample_count": 220,
        "preview_sample_count": 50,
        "storage_asset_count": 100,
        "hosted_asset_count": 100,
        "dataset_examples": ["secret-text"],
    }
    if role == "checkpoint_preflight":
        evidence.update(preflight=True)
        receipt = {"phase": "preflight_ready", "sample_count": 7}
    try:
        runner_role = (
            "checkpoint_evaluation" if role == "checkpoint_preflight" else role
        )
        call = adapter._stage_runner(scope, runner_role, evidence, context, tool, mode)
        if not succeeds:
            with pytest.raises(pi.InvalidEvaluationHtml, match="Eval rejected"):
                await call
        else:
            assert await call == (receipt if method else {"accepted": True})
        assert not (await runtime.get_snapshot(scope, context)).active_subagents
        events = tuple(store.replay())
        activities = [
            execution_event(event).payload["activity"]
            for event in events
            if event.type == "subagent.activity"
        ]
        assert isinstance(activities[0], dict)
        assert activities[0]["task_name"] == "Checkpoint step 18"
        assert "checkpoint_step" not in activities[0]
        spans = exporter.get_finished_spans()
        if role == "checkpoint_summary":
            assert not spans
        else:
            (span,) = spans
            action = {
                "checkpoint_evaluation": "Scoring Script Preparation and Submission",
                "checkpoint_preflight": "Scoring Script Preflight",
                "checkpoint_report_validation": "Report Browser Validation",
            }[role]
            assert span.name == f"Eval · {action}"
            assert span.attributes
            assert span.attributes["langfuse.trace.name"] == span.name
            assert span.attributes["langfuse.trace.metadata.checkpoint_step"] == 18
            assert (
                span.attributes["langfuse.observation.metadata.run_id"]
                == activities[0]["job_id"]
            )
            attrs = span.attributes
            assert attrs["langfuse.trace.input"] == attrs["langfuse.observation.input"]
            assert (
                attrs["langfuse.trace.output"] == attrs["langfuse.observation.output"]
            )
            assert "secret-text" not in str(dict(attrs))
            inputs = json.loads(str(attrs["langfuse.observation.input"]))
            output = json.loads(str(attrs["langfuse.observation.output"]))
            assert inputs["step"] == 18 and inputs["evaluation_kind"] == "checkpoint"
            assert output.pop("elapsed_ms") >= 0
            assert output.pop("status") == ("completed" if succeeds else "error")
            if not succeeds:
                assert attrs["langfuse.observation.level"] == "ERROR"
            if role == "checkpoint_preflight":
                assert inputs["preflight"] is True
                assert output.pop("adapter_ready_ms") >= 0
                assert output.pop("adapter_validation_ms") >= 0
                assert output.pop("adapter_chars") == len("secret-text")
                if succeeds:
                    assert output == receipt
            elif method == "validate_report":
                assert inputs["views"] == ["hosted", "local"]
                assert inputs["report_type"] == "final"
                assert inputs["preview_sample_count"] == 50
                assert inputs["scored_sample_count"] == 220
                if succeeds:
                    assert output == {
                        "passed": True,
                        "engine": "chromium",
                        "browser_version": "159.0.8154.6",
                        "verified_views": ["hosted", "local"],
                        "preview_sample_count": 50,
                        "verified_message_images": {"hosted": 100, "local": 100},
                    }
                else:
                    assert output == {"passed": False, "error_category": "report_media"}
                    assert (
                        attrs["langfuse.observation.status_message"] == "report_media"
                    )
            else:
                assert inputs["attempt"] == 2 and inputs["script_exists"] is False
                if succeeds:
                    assert output == {"phase": "submitted", "run_id": 789}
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


@pytest.mark.parametrize(
    "reason",
    [
        "provider",
        "model_deadline",
        "invalid_response",
        "output_limit",
        "numbers",
        "repeated_numbers",
    ],
)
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
    if reason in {"numbers", "repeated_numbers"}:
        model.side_effect = [
            {"summary": "Loss was 3.14159", "findings": []},
            {
                "summary": "Loss fell" if reason == "numbers" else "Loss was 3.14",
                "findings": [],
            },
        ]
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
        if reason in {"numbers", "repeated_numbers"}:
            assert model.await_count == 2
            assert model.await_args_list[0].args[2] is evidence
            assert model.await_args_list[1].args[2] == {
                **evidence,
                "qualitative_retry": True,
            }
            assert "qualitative_retry" not in evidence
            if reason == "numbers":
                assert completed.status == "ready"
                assert save.call_args.args[1].summary == "Loss fell"
            else:
                assert (
                    completed.status == "failed"
                    and completed.failure_step == "validation"
                )
                save.assert_not_called()
        elif reason in {"provider", "invalid_response"}:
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


async def test_slot_wait_spans_use_persisted_times_across_restart(tmp_path):
    from types import SimpleNamespace
    from typing import cast

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from harness_adapter.pi_adapter import adapter as pi
    from pyromind_agent_server.observability import LangfuseExecutionObserver
    from pyromind_runtime.application.conversation_runtime import ConversationRuntime

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    adapter = pi.PiAdapter(tmp_path, terminal_backend="os-sandbox")
    runtime = ConversationRuntime(
        tmp_path, adapter, observer=LangfuseExecutionObserver(provider)
    )
    adapter.set_checkpoint_training_handlers(
        runtime.configure_checkpoint_watch,
        runtime.checkpoint_training_task,
        runtime.checkpoint_training_graph,
        runtime.checkpoint_evaluation_changed,
        activity=runtime.checkpoint_subagent_activity,
    )
    session = cast(
        pi._PiSession,
        SimpleNamespace(
            session_id="c", eval_progress_seen=set(), eval_progress_since=100
        ),
    )
    row = dict(
        phase="capacity",
        status="waiting",
        step=12,
        attempt=1,
        reason="evaluation_capacity",
        started_at=101.0,
        ended_at=None,
    )
    try:
        adapter._observe_checkpoint_progress(session, row)
        adapter._observe_checkpoint_progress(session, row)
        session.eval_progress_seen.clear()
        session.eval_progress_since = 105
        adapter._observe_checkpoint_progress(session, row)
        row.update(status="completed", ended_at=120.5)
        adapter._observe_checkpoint_progress(session, row)
        adapter._observe_checkpoint_progress(session, row)
        start, end = exporter.get_finished_spans()
        assert start.name == "Eval · Evaluation Slot Wait Update"
        assert end.name == "Eval · Evaluation Slot Wait"
        assert end.start_time == 101_000_000_000
        assert end.end_time == 120_500_000_000
        first = json.loads(str((start.attributes or {})["langfuse.trace.output"]))
        last = json.loads(str((end.attributes or {})["langfuse.trace.output"]))
        assert first["status"] == "waiting"
        assert last["elapsed_ms"] == 19500 and last["status"] == "completed"
        assert last["reason"] == "evaluation_capacity"
    finally:
        await runtime.close()


async def test_checkpoint_tree_coalesces_polling_and_links_browsers_and_comparison(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from typing import cast

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from harness_adapter.pi_adapter import adapter as pi
    from pyromind_agent_server.observability import LangfuseExecutionObserver
    from pyromind_runtime.application.conversation_runtime import ConversationRuntime
    from pyromind_runtime.ports.observability import (
        CheckpointObservation,
        ExecutionObservation,
        ObservationGroup,
    )

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    observer = LangfuseExecutionObserver(provider)
    adapter = pi.PiAdapter(tmp_path, terminal_backend="os-sandbox")
    runtime = ConversationRuntime(tmp_path, adapter, observer=observer)
    adapter.set_checkpoint_training_handlers(
        runtime.configure_checkpoint_watch,
        runtime.checkpoint_training_task,
        runtime.checkpoint_training_graph,
        runtime.checkpoint_evaluation_changed,
        activity=runtime.checkpoint_subagent_activity,
    )
    adapter.set_stage_observer(observer)
    session = cast(
        pi._PiSession,
        SimpleNamespace(
            session_id="c",
            context=RequestContext(user_id="owner", x_cluster="route"),
            config={"resource_scope": "project"},
            eval_progress_seen=set(),
            eval_progress_since=100,
            eval_wait_reasons={},
        ),
    )
    root = ObservationGroup("eval", "project", "selection", 3)
    observer.bind_checkpoint_stage("c", "secret-training-run", root)
    checkpoint = ObservationGroup.checkpoint("secret-training-run", "selection", 66)
    receipt = {
        "run_id": 7,
        "submission_timings_ms": {"create_job": 2000, "private": "omit"},
        "execution_timings_ms": {"completion_observed": 38000, "secret": 310},
        "worker_timings_ms": {"inference": 15000, "secret": "omit"},
        "request_counts": {
            "samples": 225,
            "retried_samples": 4,
            "retries": 8,
            "rate_limited": 1,
            "private": 2,
        },
        "envelope_timings_ms": {"submit_to_worker": 21000, "secret": 120},
        "platform_timings_ms": {
            "created_to_start": 500,
            "start_to_node_18": 1200,
            "node_18": 16500,
            "node_18_to_10": 3400,
            "node_10": 14900,
            "node_10_to_finish": 700,
            "private": 69,
            "task": True,
        },
        "report_timings_ms": {
            "storage_write": 550,
            "secret": 124,
            "atif_read_total": 2500,
        },
        "secret": "omit",
    }

    def progress(phase, start, end=None, reason=None):
        row = dict(
            training_run="secret-training-run",
            stage="selection",
            step=66,
            attempt=1,
            phase=phase,
            status="completed" if end else "waiting",
            run_id=7,
            reason=reason,
            started_at=start,
            ended_at=end,
        )
        for _ in range(2):
            adapter._observe_checkpoint_progress(session, row, receipt)

    def browser(kind, start):
        child = CheckpointObservation(
            {"step": 66, "report_type": kind},
            {"passed": True, "engine": "chromium"},
            group=checkpoint,
            started_at_ns=start * 10**9,
            ended_at_ns=(start + 1) * 10**9,
        )
        observer.start_named(
            "c",
            kind,
            name="Eval · Report Browser Validation",
            stage_kind="eval",
            activity_role="checkpoint_report_validation",
            checkpoint=child,
        )
        observer.finish("c", kind, "completed")

    try:
        progress("merge", 101, 104)
        # The submission is already running when the observer resumes. Its first
        # notification was missed, but the browser still has the correct parent.
        session.eval_progress_since = 104.5
        lookups = []

        def lookup(*args):
            lookups.append(args)
            row = dict(
                training_run="secret-training-run",
                stage="selection",
                step=66,
                attempt=1,
                phase="submission",
                status="running",
                started_at=104,
                ended_at=None,
            )
            return [{**row, "attempt": 2}, {**row, "step": 132}, row]

        monkeypatch.setattr(
            adapter, "_checkpoint_store", SimpleNamespace(progress=lookup)
        )
        await adapter._observe_browser_parent(session, checkpoint, placeholder=True)
        await adapter._observe_browser_parent(session, checkpoint, placeholder=True)
        assert lookups == [("owner", "c", "project", "route")]
        browser("placeholder", 105)
        progress("submission", 104, 107)
        progress("execution", 107)
        progress("execution", 107, 145)
        progress("verified", 145, 148)
        progress("publish", 148, reason="ATIF not available")
        progress("publish", 148, reason="private message")
        browser("final", 151)
        progress("publish", 148, 155)
        reports = adapter._stage_report_observations
        key = ("c", "project", None, "selection", "compare")
        saved = []

        async def export(k, report):
            saved.append(report)

        monkeypatch.setattr(reports, "_export", export)
        parent = reports.begin(
            key, "Analysis", "checkpoint_summary", run_id="secret-training-run"
        )
        reports.finish(key, "Analysis")
        await reports.close("c")
        observer.start_named(
            "c",
            "register",
            name="Eval · Register Task Results",
            stage_kind="eval",
            activity_role="workflow_transition",
            activity=ExecutionObservation(
                {"attempt": 1},
                {"selected_step": 66},
                group=root,
                closes_group=True,
                ended_at_ns=160 * 10**9,
            ),
        )
        observer.finish("c", "register", "completed")
        spans = exporter.get_finished_spans()
        assert len(spans) == 10
        assert not any("Update" in s.name for s in spans)
        (top,) = [s for s in spans if s.parent is None]
        assert top.context and top.name == "Eval · Evaluation Workflow"
        assert top.start_time == 101 * 10**9 and top.end_time == 160 * 10**9
        assert parent["traceId"] == f"{top.context.trace_id:032x}" == saved[0].trace_id
        assert parent["traceName"] == top.name
        assert saved[0].parent.parent_span_id == f"{top.context.span_id:016x}"
        (branch,) = [s for s in spans if s.name == "Eval · Checkpoint 66"]
        assert (
            branch.parent == top.context
            and branch.start_time == 101 * 10**9
            and branch.end_time == 155 * 10**9
        )
        by_id = {s.context.span_id: s.name for s in spans if s.context}
        owners = []
        for span in spans:
            attrs = span.attributes or {}
            assert attrs["langfuse.trace.name"] == top.name and "secret" not in str(
                attrs
            )
            assert "private message" not in str(attrs)
            data = json.loads(str(attrs["langfuse.observation.output"]))
            assert data and json.loads(str(attrs["langfuse.observation.input"]))
            if span is top:
                assert (
                    json.loads(str(attrs["langfuse.trace.output"]))["selected_step"]
                    == 66
                )
                continue
            assert (
                "langfuse.trace.input" not in attrs
                and "langfuse.trace.output" not in attrs
            )
            assert span.parent and span.parent.trace_id == top.context.trace_id
            if span.name.endswith("Browser Validation"):
                owners.append(by_id[span.parent.span_id])
            elif span.name.endswith("Report Publication"):
                assert span.parent == branch.context and data["elapsed_ms"] == 7000
                assert data["report_timings_ms"] == {
                    "storage_write": 550,
                    "atif_read_total": 2500,
                }
                assert data["wait_reasons"] == ["ATIF not available"]
            elif span.name.endswith("Platform Submission"):
                assert data["submission_timings_ms"] == {"create_job": 2000}
            elif span.name.endswith("Platform Execution"):
                assert data["execution_timings_ms"] == {"completion_observed": 38000}
            elif span.name.endswith("Scoring Verified"):
                assert data["worker_timings_ms"] == {"inference": 15000}
                assert data["request_counts"] == {
                    "samples": 225,
                    "retried_samples": 4,
                    "retries": 8,
                    "rate_limited": 1,
                }
                assert data["envelope_timings_ms"] == {"submit_to_worker": 21000}
                assert data["platform_timings_ms"] == {
                    "created_to_start": 500,
                    "start_to_node_18": 1200,
                    "node_18": 16500,
                    "node_18_to_10": 3400,
                    "node_10": 14900,
                    "node_10_to_finish": 700,
                }
        assert owners == ["Eval · Platform Submission", "Eval · Report Publication"]
    finally:
        await runtime.close()


def test_execution_breakdown_is_numeric_and_scoped_to_one_verified_run():
    from pyromind_runtime.application.project_observations import (
        checkpoint_progress_with_timings,
    )

    event = dict(
        training_run="train",
        stage="eval",
        step=66,
        attempt=2,
        phase="execution",
        status="completed",
        run_id=8,
    )
    receipt = {
        "run_id": 8,
        "scoring_verified": True,
        "execution_timings_ms": {"completion_observed": 301000},
        "envelope_timings_ms": {
            "submit_to_worker": 209500,
            "worker_end_to_completion_observed": 20200,
        },
        "worker_timings_ms": {"total": 71300, "inference": 69550, "raw": "private"},
    }
    row = dict(
        training_run="train",
        node="eval",
        kind="checkpoint",
        step=66,
        attempt=2,
        receipt=receipt,
    )
    others = [
        {**event, k: v}
        for k, v in {
            "training_run": "next",
            "stage": "another",
            "step": 22,
            "attempt": 1,
            "phase": "publish",
            "status": "failed",
            "run_id": 9,
        }.items()
    ]
    first, *rest = checkpoint_progress_with_timings([event, *others], [row])
    assert first["execution_breakdown_ms"] == {
        "submit_to_worker": 209500,
        "inference": 69550,
        "worker_other": 1750,
        "worker_end_to_completion_observed": 20200,
    }
    from pyromind_runtime.application.echomind_notices import evaluation_timing_notice

    assert "execution_breakdown_ms" not in event
    assert not evaluation_timing_notice([first], {"other"})
    assert not evaluation_timing_notice(rest, {"train"})
    notice = evaluation_timing_notice(
        [
            {
                **first,
                "execution_breakdown_ms": {
                    **first["execution_breakdown_ms"],
                    "finish_to_observed": 17,
                    "internal": 11,
                },
            }
        ],
        {"train"},
    )
    assert '"evaluation_execution_ms": 301000' in notice
    assert '"inference": 69550' in notice and '"run_id": 8' in notice
    assert "internal" not in notice and "finish_to_observed" not in notice
    studio = {
        "task": 293000,
        "created_to_start": 2000,
        "start_to_node_18": 3000,
        "node_18": 191000,
        "node_18_to_10": 10000,
        "node_10": 83000,
        "node_10_to_finish": 6000,
    }
    data = {**receipt, "platform_timings_ms": {**studio, "private": 42}}
    measured, *other_runs = checkpoint_progress_with_timings(
        [event, *others], [{**row, "receipt": data}]
    )
    assert measured == {**first, "platform_timings_ms": studio}
    assert other_runs == others
    # Studio timestamps remain meaningful without a usable worker clock.
    older = {
        "task": 293000,
        "node_18": 191000,
        "node_18_to_10": 10000,
        "node_10": 83000,
    }
    legacy = {"run_id": 8, "scoring_verified": True, "platform_timings_ms": older}
    [only] = checkpoint_progress_with_timings([event], [{**row, "receipt": legacy}])
    assert only == {**event, "platform_timings_ms": older}
    for invalid in (
        {"scoring_verified": False},
        {"platform_timings_ms": {**studio, "task": True}},
        {"platform_timings_ms": {**studio, "task": 292999}},
        {"platform_timings_ms": {**studio, "node_18_to_10": 1}},
    ):
        bad = {**row, "receipt": {**legacy, **invalid}}
        assert checkpoint_progress_with_timings([event], [bad]) == [event]
    for gap in (0, 5800, 20200, 20201, -1, "private", True):
        enriched = {
            **receipt,
            "platform_timings_ms": {"finish_to_observed": gap, "private": 2},
        }
        [extra] = checkpoint_progress_with_timings(
            [event], [{**row, "receipt": enriched}]
        )
        expected = first["execution_breakdown_ms"].copy()
        if type(gap) is int and 0 <= gap <= 20200:
            expected["finish_to_observed"] = gap
        assert extra["execution_breakdown_ms"] == expected
    assert rest == others
    for patch in [
        {"scoring_verified": False},
        {"envelope_timings_ms": {}},
        {"execution_timings_ms": {"completion_observed": 1}},
        {"worker_timings_ms": {"total": 71300, "inference": 71400}},
        {"worker_timings_ms": {"total": 71300, "inference": True}},
    ]:
        changed = {**row, "receipt": {**receipt, **patch}}
        assert checkpoint_progress_with_timings([event], [changed]) == [event]


def test_summary_draft_never_blocks_publication_after_a_restart(tmp_path, monkeypatch):
    from pyromind_runtime.infrastructure import sqlite_checkpoint_evaluations as sqlite

    watch = {
        "owner": "owner",
        "conversation": "conversation",
        "project": "project",
        "route": "route",
        "training_run": "run",
        "config": {"node_id": "eval"},
    }
    first = sqlite.CheckpointEvaluations(tmp_path)
    second = sqlite.CheckpointEvaluations(tmp_path)
    now = 1000.0
    monkeypatch.setattr(sqlite, "time", lambda: now)
    current = first.claim_summary(watch, "prior", 1)
    assert current
    assert second.reserve_summary_draft(watch, "pending")
    assert not first.reserve_summary_draft(watch, "pending")
    assert first.finish_summary(watch, current, {"selected_step": 1})
    now += 500
    final = second.claim_summary(watch, "pending", 2)
    assert final and final.draft_reserved
    assert second.summary(watch) == {"selected_step": 1}
    assert first.claim_summary(watch, "pending", 3) is None
    assert second.reserve_summary_attempt(watch, final, 180_000) == 2
    assert second.reserve_summary_attempt(watch, final, 5_000) is None
    assert second.finish_summary(watch, final, {"selected_step": 2})
    assert not first.reserve_summary_draft(watch, "pending")


def test_iteration_quality_uses_bound_counts_only():
    from pyromind_runtime.application.echomind_notices import checkpoint_quality_notice

    proof = {"run_id": 1070, "training_run": "train", "stage": "eval", "step": 2}
    metrics = {
        "num_samples": 16,
        "num_inference_failures": 0,
        "format_error_count": 16,
        "sample": "private",
    }
    receipt = {
        "verified_execution": proof,
        "aggregate_metrics": metrics,
        "run_id": 1070,
        "phase": "report_ready",
        "scoring_verified": True,
        "expected_sample_count": 16,
        "expected_sample_ids_sha256": "same",
        "verified_sample_ids_sha256": "same",
    }
    row = {
        "kind": "checkpoint",
        "status": "completed",
        "training_run": "train",
        "node": "eval",
        "step": 2,
        "receipt": receipt,
    }
    result = checkpoint_quality_notice([row], {"train"})
    assert (
        "unparsed lines or individual anomalies with affected sample counts" in result
    )
    assert '"format_error_count": 16' in result
    assert '"num_inference_failures": 0' in result
    assert "private" not in result
    assert not checkpoint_quality_notice([row], {"other"})
    for change in (
        {"step": 1},
        {"status": "failed"},
        {"kind": "test"},
        {"node": "other"},
        {"receipt": {**receipt, "run_id": 1071}},
        {"receipt": {**receipt, "verified_sample_ids_sha256": "other"}},
        {"receipt": {**receipt, "scoring_verified": False}},
        {
            "receipt": {
                **receipt,
                "aggregate_metrics": {
                    "num_samples": 16,
                    "num_inference_failures": True,
                    "format_error_count": 17,
                },
            }
        },
    ):
        assert not checkpoint_quality_notice([{**row, **change}], {"train"})
