import json
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.dashboards import (
    observation_dashboard_query,
    report_dashboard_query,
)
from pyromind_runtime.application.echomind_notices import report_handoff_instruction
from pyromind_runtime.application.plan_execution import (
    CHECKPOINT_SELECTION_PENDING,
    plan_executions,
)
from pyromind_runtime.application.project_observations import project_observations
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
    "dashboard_handoff", ["init", "dataset", "train", "eval"], indirect=True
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


@pytest.mark.parametrize("dashboard_handoff", ["train"], indirect=True)
async def test_train_analysis_handoff_distinguishes_snapshot_from_eval(
    dashboard_handoff,
):
    _, _, snapshot, report = dashboard_handoff
    job = StageAnalysisJob(
        job_id="analysis",
        project_id="project",
        plan_sequence=1,
        stage_id="stage",
        role="train_analysis",
        run_ids=(snapshot.experiment_executions[0].run_id,),
        artifact_ids=("train",),
        report_ids=("train",),
        status="ready",
        report_version_id=report.id,
    )

    def instruction_for(**updates):
        return report_handoff_instruction(
            "Train",
            report,
            '{"summary":"Trained"}',
            (report,),
            snapshot=snapshot.model_copy(
                update={"stage_analyses": (job.model_copy(update=updates),)}
            ),
        )

    instruction = instruction_for()
    assert "snapshot at Train analysis time" in instruction
    assert "preparing from ready" in instruction
    assert "Do not call the training output the selected model" in instruction
    for case in (
        {"plan_sequence": 2},
        {"project_id": "other"},
        {"status": "queued"},
        {"role": "eval_analysis"},
        {"report_version_id": "another"},
    ):
        assert "snapshot at Train analysis time" not in instruction_for(**case)


@pytest.mark.parametrize("dashboard_handoff", ["eval"], indirect=True)
async def test_checkpoint_dashboard_discovery_and_delivery_share_final_selection(
    dashboard_handoff,
):
    _, _, snapshot, report = dashboard_handoff
    run = snapshot.experiment_executions[0]
    (node,) = project_observations(snapshot, "project").nodes
    assert node.report_version_ids == (report.id,)
    default = observation_dashboard_query(snapshot, node)
    assert default and default.run_id is None
    pending = run.model_copy(
        update={
            "state": "waiting_analysis",
            "blockers": (CHECKPOINT_SELECTION_PENDING,),
        }
    )
    waiting = snapshot.model_copy(update={"experiment_executions": (pending,)})
    assert observation_dashboard_query(waiting, node) is None
    other = node.model_copy(update={"current_run_ids": ("other",)})
    assert observation_dashboard_query(waiting, other) == default
    model = "/workspace/public_data/model"
    selected = run.model_copy(
        update={
            "report_evidence_key": "proof",
            "delivery_outputs": {"selected": model},
            "metrics": {
                "checkpoint_comparison": {"selected_step": 1, "selected_model": model}
            },
        }
    )
    state = snapshot.model_copy(update={"experiment_executions": (selected,)})
    query = observation_dashboard_query(state, node)
    assert query == report_dashboard_query(state, report.id)
    assert query and query.report_version_id == report.id
    assert (
        observation_dashboard_query(
            state, node.model_copy(update={"report_version_ids": ("other",)})
        )
        == default
    )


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


@pytest.mark.parametrize("dashboard_handoff", ["eval"], indirect=True)
async def test_handoff_only_includes_current_registered_selection(dashboard_handoff):
    _, _, snapshot, report = dashboard_handoff
    model = "/workspace/models/checkpoint-396/merged"
    selection = {"selected_step": 396, "selected_model": model}
    run = snapshot.experiment_executions[0].model_copy(
        update={
            "report_evidence_key": "proof",
            "delivery_outputs": {"chosen": model},
            "metrics": {"checkpoint_comparison": selection},
        }
    )
    version = report.model_copy(
        update={
            "registration_key": f"checkpoint-comparison:{run.run_id}:proof",
            "manifest": report.manifest.model_copy(
                update={"summary": {**report.manifest.summary, "selected_step": 396}}
            ),
        }
    )
    winner = {
        "step": 396,
        "model_path": model,
        "status": "completed",
        "verified_execution": {"run_id": 817, "step": 396, "model_path": model},
        "metrics": {"micro_f1": 0.74386, "num_samples": 225, "debug": "private"},
    }
    body = {**selection, "reports": [winner], "ranking_order": ["micro_f1"]}

    def evidence(record=run, artifact=version, raw=body, state=snapshot):
        instruction = report_handoff_instruction(
            "Eval",
            artifact,
            json.dumps(raw),
            (artifact,),
            snapshot=state.model_copy(update={"experiment_executions": (record,)}),
        )
        assert "private" not in instruction
        return json.loads(instruction.rsplit("\n", 1)[-1])["results"].get("selection")

    assert evidence() == {
        "selected_step": 396,
        "model_path": model,
        "run_id": 817,
        "metrics": {"micro_f1": 0.74386, "num_samples": 225},
    }
    proof = {
        "script_sha256": "1" * 64,
        "dataset_sha256": "2" * 64,
        "verified_sample_ids_sha256": "3" * 64,
    }
    replay = {
        "scoring_status": "scored",
        "scoring_source": "checkpoint_replay",
        "script_sha256": proof["script_sha256"],
        "dataset_sha256": proof["dataset_sha256"],
        "sample_ids_sha256": proof["verified_sample_ids_sha256"],
        "num_samples": 225,
        "metrics": [{"label": "micro_f1", "value": 0.0}],
        "predictions_path": "private",
    }
    from pyromind_runtime.application.echomind_notices import (
        checkpoint_comparison_metrics,
    )

    comparison = {**body, "reports": [{**winner, **proof}], "baseline": replay}
    projected = checkpoint_comparison_metrics(comparison)
    assert projected == {
        **selection,
        "run_id": 817,
        "init_replay": evidence(raw=comparison)["init_replay"],
    }
    for changed in (
        {"failed_steps": [1]},
        {"error": "invalid_response"},
        {"reports": [winner, winner]},
        {"selected_model": "other"},
    ):
        assert "init_replay" not in checkpoint_comparison_metrics(
            {**comparison, **changed}
        )
    aggregate = {
        "micro_precision": 0.82,
        "micro_recall": 0.68,
        "tp": 122,
        "fp": 27,
        "fn": 57,
        "format_error_count": 0,
        "per_class": {"pin-hole": {"precision": 0.7, "recall": 0.7, "f1": 0.7}},
    }
    measured = {
        **winner,
        **proof,
        "metrics": {
            **winner["metrics"],
            **aggregate,
            "mean_sample_f1": 1.6,
            "format_error_line_count": True,
            "raw": "private",
        },
    }
    full = {**comparison, "reports": [measured]}
    assert evidence(raw=full)["detection_metrics"] == aggregate
    assert checkpoint_comparison_metrics(full)["detection_metrics"] == aggregate
    assert "detection_metrics" not in checkpoint_comparison_metrics(
        {**full, "failed_steps": [3]}
    )
    for invalid in (
        {"bad/label": {}},
        {"good": {"precision": 0, "recall": 1, "f1": -1}},
        {str(i): {} for i in range(13)},
    ):
        measured["metrics"]["per_class"] = invalid
        assert "per_class" not in evidence(raw=full)["detection_metrics"]
    assert evidence(raw=comparison)["init_replay"] == {
        "init_value": 0.0,
        "selected_value": 0.74386,
        "metric": "micro_f1",
        "unit": "ratio",
        "num_samples": 225,
    }
    for patch in (
        {"scoring_status": "unscored"},
        {"scoring_source": None},
        {"script_sha256": "4" * 64},
        {"dataset_sha256": "5" * 64},
        {"sample_ids_sha256": "6" * 64},
        {"num_samples": 224},
        {"metrics": replay["metrics"] * 2},
        {"metrics": [{"label": "micro_f1", "value": False}]},
        {"metrics": [{"label": "micro_f1", "value": None}]},
    ):
        degraded = {**comparison, "baseline": {**replay, **patch}}
        assert "init_replay" not in evidence(raw=degraded)
        assert "init_replay" not in checkpoint_comparison_metrics(degraded)
    assert evidence(raw={**body, "selected_step": 330}) is None
    assert evidence(raw={**body, "selected_model": "/workspace/other"}) is None
    assert evidence(raw={**body, "reports": [winner, winner]}) is None
    assert evidence(raw={**body, "failed_steps": [330]}) is None
    assert evidence(raw={}) is None
    assert evidence(run.model_copy(update={"delivery_outputs": {}})) is None
    assert evidence(run.model_copy(update={"report_state": "failed"})) is None
    assert evidence(run.model_copy(update={"plan_sequence": 2})) is None
    assert evidence(artifact=report) is None
    assert evidence(artifact=version.model_copy(update={"id": "v0"})) is None
    for invalid in (
        "/workspace/../outside",
        "/target-workspace/model",
        "relative",
        "https://other",
    ):
        assert (
            run.model_copy(
                update={
                    "metrics": {
                        "checkpoint_comparison": {
                            **selection,
                            "selected_model": invalid,
                        }
                    },
                    "delivery_outputs": {"chosen": invalid},
                }
            ).registered_checkpoint_model
            is None
        )
