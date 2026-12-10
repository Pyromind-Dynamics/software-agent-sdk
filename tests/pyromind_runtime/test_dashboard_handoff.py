from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.dashboards import report_dashboard_query
from pyromind_runtime.application.plan_execution import plan_executions
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.stage_analysis import StageAnalysisJob
from pyromind_runtime.domain.versions import SaveVersion, SnapshotSource
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore

from .fake_adapter import FakeAdapter


@pytest.fixture
async def dashboard_handoff(tmp_path, request, monkeypatch):
    stage = request.param
    context = RequestContext(user_id="owner", profile_id="echomind")
    versions = Versions(
        SQLiteVersionStore(tmp_path / "versions.db"),
        FileArtifactSnapshots(tmp_path / "storage"),
    )
    project = ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": "conversation",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {
                "stages": [{"id": "stage", "kind": stage, "name": stage}],
                "tasks": [{"id": "execute", "stage_id": "stage", "name": stage}],
            },
        }
    )
    (run,) = plan_executions(
        project,
        [
            {
                "id": "execute",
                "stage_id": "stage",
                "attempt": 1,
                "business_status": "completed",
            }
        ],
    )
    version_project = versions.project("conversation", context)
    assert version_project is not None
    report = versions.save(
        version_project,
        "report",
        SaveVersion(
            kind="report",
            logical_key="stage/report",
            summary={"plan_execution": [1, run.run_id]},
            source=SnapshotSource(text='{"summary":"Verified result"}'),
        ),
        context,
    )
    run = run.model_copy(
        update={
            "state": "succeeded",
            "report_required": True,
            "report_state": "ready",
            "artifacts": ({"artifact_id": report.id},),
        }
    )
    snapshot = ConversationSnapshot.model_validate(
        {
            "conversation_id": "conversation",
            "capabilities": {},
            "project": project,
            "experiment_executions": [run],
        }
    )
    root = tmp_path / "conversations"
    (root / "conversation").mkdir(parents=True)
    FileProductStore(root / "conversation").create(
        snapshot, user_id="owner", profile_id="echomind"
    )
    runtime = ConversationRuntime(root, FakeAdapter(), versions=versions)
    runtime._record_execution(runtime._store("conversation"), run)
    monkeypatch.setattr(
        runtime, "_load_saved_snapshot", AsyncMock(return_value=snapshot)
    )
    try:
        yield runtime, context, snapshot, report
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    "dashboard_handoff", ["dataset", "train", "eval"], indirect=True
)
async def test_report_delivery_automatically_requests_current_stage_dashboard(
    dashboard_handoff,
    monkeypatch,
):
    runtime, context, snapshot, report = dashboard_handoff
    schedule = Mock()
    monkeypatch.setattr(runtime, "_schedule_dashboard_authoring", schedule)
    instruction = await runtime._report_handoff_instruction(
        "conversation", report.id, "Stage complete", context
    )
    assert instruction is not None
    assert "Automatically maintain" not in instruction
    assert "inspect_dashboard" not in instruction
    assert "register_dashboard" not in instruction
    query = report_dashboard_query(snapshot, report.id)
    assert query is not None
    schedule.assert_called_once_with("conversation", query, context)
    assert query.project_node_id == "stage"
    assert query.run_id == snapshot.experiment_executions[0].run_id
    assert query.report_version_id == report.id
    assert "Verified result" in instruction
    assert "register business outputs" in instruction
    store = runtime._store("conversation")
    for _ in range(2):
        await runtime._queue_report_handoffs(store, (report,))
    assert len(store.load_snapshot().experiment_queue or ()) == 1


@pytest.mark.parametrize("dashboard_handoff", ["dataset"], indirect=True)
async def test_stale_or_readonly_report_does_not_revise_current_dashboard(
    dashboard_handoff,
):
    _, _, snapshot, report = dashboard_handoff
    assert snapshot.project is not None
    old_plan = snapshot.model_copy(
        update={"project": snapshot.project.model_copy(update={"plan_sequence": 2})}
    )
    run = snapshot.experiment_executions[0]
    newer = run.model_copy(
        update={"run_id": "project:execute:2", "plan_attempt": 2, "artifacts": ()}
    )
    old_attempt = snapshot.model_copy(update={"experiment_executions": (run, newer)})
    readonly = snapshot.model_copy(
        update={
            "capabilities": snapshot.capabilities.model_copy(update={"read_only": True})
        }
    )
    for changed in (old_plan, old_attempt, readonly):
        assert report_dashboard_query(changed, report.id) is None
    assert report_dashboard_query(snapshot, "unregistered-report") is None


@pytest.mark.parametrize("dashboard_handoff", ["eval"], indirect=True)
async def test_analysis_handoff_uses_current_analysis_selection(dashboard_handoff):
    _, _, snapshot, report = dashboard_handoff
    run = snapshot.experiment_executions[0]
    job = StageAnalysisJob(
        job_id="analysis",
        project_id="project",
        plan_sequence=1,
        stage_id="stage",
        role="eval_analysis",
        run_ids=(run.run_id,),
        artifact_ids=(report.id,),
        report_ids=(report.id,),
        status="ready",
        report_version_id="analysis-report",
    )
    snapshot = snapshot.model_copy(update={"stage_analyses": (job,)})
    query = report_dashboard_query(snapshot, "analysis-report")
    assert query is not None and query.analysis_job_id == job.job_id


@pytest.mark.parametrize("dashboard_handoff", ["init"], indirect=True)
async def test_baseline_report_retains_existing_delivery_only(dashboard_handoff):
    runtime, context, snapshot, report = dashboard_handoff
    assert report_dashboard_query(snapshot, report.id) is None
    instruction = await runtime._report_handoff_instruction(
        "conversation", report.id, "Baseline complete", context
    )
    assert instruction is not None
    assert "Verified result" in instruction
    assert "inspect_dashboard" not in instruction


@pytest.mark.parametrize("dashboard_handoff", ["dataset"], indirect=True)
async def test_dashboard_context_failure_preserves_business_report_handoff(
    dashboard_handoff, monkeypatch
):
    runtime, context, _, report = dashboard_handoff
    monkeypatch.setattr(
        runtime,
        "_load_saved_snapshot",
        AsyncMock(side_effect=ProductRuntimeError("plan_store_unavailable", "Retry")),
    )
    instruction = await runtime._report_handoff_instruction(
        "conversation", report.id, "Stage complete", context
    )
    assert instruction is not None and "Verified result" in instruction
    assert "inspect_dashboard" not in instruction
