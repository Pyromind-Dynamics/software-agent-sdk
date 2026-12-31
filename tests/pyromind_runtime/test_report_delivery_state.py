import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.report_agent import prepare_report_outputs
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import ExperimentTask
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore
from pyromind_runtime.ports.harness import ProjectReportAgent, SessionSpec
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationUploadLoginRequired,
)

from .fake_adapter import FakeAdapter


@pytest.fixture
async def report_delivery_setup(tmp_path, monkeypatch):
    class DeliveryAgent(FakeAdapter):
        prepare_project_report = AsyncMock()

    runtime = ConversationRuntime(
        tmp_path / "sessions",
        DeliveryAgent(),
        versions=Versions(
            SQLiteVersionStore(tmp_path / "versions.db"),
            FileArtifactSnapshots(tmp_path / "storage"),
        ),
    )
    register = AsyncMock()
    monkeypatch.setattr(runtime, "_register_plan_delivery", register)
    monkeypatch.setattr(runtime, "_schedule_stage_analysis_recheck", Mock())
    context = RequestContext(user_id="42", authorization="Bearer test-only")
    task = ExperimentTask.model_validate(
        {
            "id": "evaluate",
            "stage_id": "eval",
            "name": "Evaluate",
            "outputs": [
                {"name": "predictions", "kind": "trajectory"},
                {"name": "eval_report", "kind": "report"},
            ],
        }
    )
    run = ExperimentExecutionView(
        project_id="project",
        plan_sequence=1,
        plan_attempt=2,
        stage_id="eval",
        stage_snapshot={"kind": "eval"},
        run_id="project:evaluate:2",
        task_id="evaluate",
        task_name="Evaluate",
        role_id="main",
        platform_task_id="2095",
        platform_task_ids=("2095",),
        state="preparing",
        report_state="not_started",
    )
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id="session",
                user_id="42",
                workspace_root=str(tmp_path / "sessions/session"),
            ),
            context,
        )
        yield (
            runtime,
            runtime._store("session"),
            runtime._active["session"],
            task,
            run,
            register,
        )
    finally:
        await runtime.close()


@pytest.mark.parametrize("state", ["registering", "registration_failed"])
async def test_missing_evidence_preserves_the_existing_report_state(
    report_delivery_setup, state
):
    runtime, store, active, task, run, register = report_delivery_setup
    previous = run.model_copy(
        update={
            "report_state": state,
            "report_evidence_key": "known-evidence",
            "delivery_error": "missing_output"
            if state == "registration_failed"
            else None,
            "delivery_error_field": "verified_outputs.predictions"
            if state == "registration_failed"
            else None,
        }
    )
    result = runtime._schedule_plan_delivery(
        active, store, task, run, {}, previous, retry=False
    )
    assert result == previous
    assert not runtime._stage_analysis_workers
    register.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    [
        {"run_id": "project:evaluate:3", "plan_attempt": 3},
        {"platform_task_id": "2096"},
        {"platform_task_ids": ("2095", "2096")},
    ],
)
async def test_missing_evidence_does_not_inherit_another_execution_failure(
    report_delivery_setup, change
):
    runtime, store, active, task, run, register = report_delivery_setup
    previous = run.model_copy(
        update={
            "report_state": "registration_failed",
            "delivery_error": "missing_output",
            "delivery_error_field": "verified_outputs.predictions",
        }
    )
    current = run.model_copy(update=change)
    result = runtime._schedule_plan_delivery(
        active, store, task, current, {}, previous, retry=False
    )
    assert result == current
    assert not runtime._stage_analysis_workers
    register.assert_not_awaited()


@pytest.mark.parametrize("field", ["execution_outputs", "delivery_outputs"])
async def test_bound_outputs_start_report_delivery_without_ledger_evidence(
    report_delivery_setup, field
):
    runtime, store, active, task, run, register = report_delivery_setup
    ready = run.model_copy(
        update={field: {"predictions": "/workspace/eval/predictions.jsonl"}}
    )
    pending = runtime._schedule_plan_delivery(
        active, store, task, ready, {}, None, retry=False
    )
    assert pending.report_state == "registering"
    assert pending.state == "succeeded"
    assert pending.report_evidence_key
    await asyncio.gather(*runtime._stage_analysis_workers.values())
    register.assert_awaited_once()


async def test_new_bound_outputs_retry_once_without_looping_on_unchanged_evidence(
    report_delivery_setup,
):
    runtime, store, active, task, run, register = report_delivery_setup
    ready = run.model_copy(
        update={"execution_outputs": {"predictions": "/workspace/eval/first.jsonl"}}
    )
    pending = runtime._schedule_plan_delivery(
        active, store, task, ready, {}, None, retry=False
    )
    await asyncio.gather(*runtime._stage_analysis_workers.values())
    failed = pending.model_copy(
        update={
            "report_state": "registration_failed",
            "delivery_error": "missing_output",
            "delivery_error_field": "verified_outputs.predictions",
        }
    )
    assert (
        runtime._schedule_plan_delivery(
            active, store, task, ready, {}, failed, retry=False
        )
        == failed
    )
    assert register.await_count == 1
    assert not runtime._stage_analysis_workers

    updated = ready.model_copy(
        update={"execution_outputs": {"predictions": "/workspace/eval/second.jsonl"}}
    )
    retried = runtime._schedule_plan_delivery(
        active, store, task, updated, {}, failed, retry=False
    )
    assert retried.report_state == "registering"
    assert retried.report_evidence_key != failed.report_evidence_key
    assert retried.delivery_error is None and retried.delivery_error_field is None
    await asyncio.gather(*runtime._stage_analysis_workers.values())
    assert register.await_count == 2


@pytest.mark.parametrize("timeout_after_write", [False, True, "unknown", "login"])
async def test_missing_predictions_feedback_can_be_corrected_with_existing_evidence(
    report_delivery_setup, tmp_path, timeout_after_write
):
    _, _, active, task, run, _ = report_delivery_setup
    snapshots = FileArtifactSnapshots(tmp_path / "evidence")
    source = "/workspace/eval/predictions.jsonl"
    prediction = snapshots.path("/eval/predictions.jsonl", active.context)
    prediction.parent.mkdir(parents=True)
    original = b'{"prediction":"pass","reference":"pass"}\n'
    prediction.write_bytes(original)
    written = []

    uploads = []

    def write(path, payload):
        uploads.append(path)
        if timeout_after_write == "login":
            raise EvaluationUploadLoginRequired("Expired", retryable=False)
        target = snapshots.path(path, active.context)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        written.append(target)
        if timeout_after_write == "unknown":
            raise TimeoutError

    storage = Mock(
        spec=EvaluationStorage,
        read=lambda path: snapshots.path(path, active.context).read_bytes(),
        list=lambda path: {
            child.name for child in snapshots.path(path, active.context).iterdir()
        },
        write=write,
    )

    async def prepare(handle, role, evidence, context, tool):
        assert evidence["unresolved_output_names"] == ["predictions"]
        inspected = await tool("read_evidence", {"path": source})
        assert inspected["text"] == original.decode()
        body = {
            "schema_version": 1,
            "summary": "One prediction verified.",
            "metrics": [{"label": "accuracy", "value": 1, "unit": "ratio"}],
        }
        feedback = await tool("submit_report", {"report": body})
        assert feedback["error"] == "missing_output"
        assert feedback["field"] == "verified_outputs.predictions"
        assert feedback["unresolved_output_names"] == ["predictions"]
        assert "submit_report again with outputs mapping" in feedback["expected"]
        assert not written
        args = {"report": body, "outputs": {"predictions": source}}
        result = await tool("submit_report", args)
        if timeout_after_write == "login":
            assert result["error"] == "credentials_required"
            assert (await tool("submit_report", args))[
                "error"
            ] == "credentials_required"
            return
        if timeout_after_write == "unknown":
            assert result["error"] == "storage_unavailable"
            assert (await tool("submit_report", args))[
                "error"
            ] == "report_submission_unconfirmed"
            raise TimeoutError
        assert result == {"accepted": True}
        if timeout_after_write:
            raise TimeoutError

    delivery = prepare_report_outputs(
        Mock(spec=ProjectReportAgent, prepare_project_report=prepare),
        active.handle,
        active.context,
        storage,
        task,
        run,
        {"evidence_paths": [source]},
        (),
        lambda _: None,
    )
    if timeout_after_write == "login":
        with pytest.raises(ValueError, match="^credentials_required$"):
            await delivery
        assert len(uploads) == 1
        assert not written
        return
    if timeout_after_write == "unknown":
        from pyromind_runtime.application.plan_artifact_delivery import (
            InvalidPlanDelivery,
        )

        with pytest.raises(InvalidPlanDelivery) as error:
            await delivery
        assert error.value.code == "report_submission_unconfirmed"
        assert len(written) == 1
        return
    outputs = await delivery
    assert outputs is not None and outputs["predictions"] == source
    assert len(written) == 1
    assert json.loads(written[0].read_bytes())["source"] == {"platform_task_id": "2095"}
    assert prediction.read_bytes() == original


async def test_training_report_uses_only_bound_terminal_numeric_evidence(
    report_delivery_setup,
):
    from pyromind_runtime.application.report_agent import (
        training_report_counters,
        training_review_notice,
    )
    from pyromind_runtime.domain.snapshot import ExternalTaskState, TimelineOperation
    from pyromind_runtime.domain.task_correlation import (
        ProjectTaskReference,
        TaskCorrelation,
    )

    _, store, _, _, base, _ = report_delivery_setup
    run = base.model_copy(
        update=dict(
            state="succeeded",
            stage_snapshot={"kind": "train"},
            execution_outputs={"final_model": "/run/final_model"},
        )
    )
    ref = store.issue_task_correlation(
        TaskCorrelation(
            conversation_id="session",
            task_kind="workflow_run",
            cluster="c",
            origin_run_id="origin",
            execution=ProjectTaskReference(
                project_id="project", task_id="evaluate", attempt=2, plan_sequence=1
            ),
        )
    )
    task = ExternalTaskState(
        task_id="2095",
        kind="workflow_run",
        status="succeeded",
        x_cluster="c",
        correlation=ref,
        submitted_at="a",
        updated_at="b",
    )
    ck = dict(
        path="/run/checkpoint-2",
        step=2,
        complete=True,
        trainer_state=dict(global_step=2, max_steps=2, epoch=0.125, private="ignore"),
        training_log_summary=dict(
            reward=dict(count=2, mean=0, max=0, zero=2, private="ignore"),
            loss=dict(count=1, zero=0, mean="bad", max=0),
        ),
    )
    node: dict = dict(output_path="/run", checkpoints=[ck])
    op = TimelineOperation(
        name="training_analysis",
        item_id="inspection",
        started_seq=1,
        task_id="2095",
        status="completed",
        run_id="callback:2095:succeeded:receipt",
        arguments={"operation": "artifacts", "task_id": "2095"},
        details={
            "operation": "artifacts",
            "result": {"task_id": "2095", "training_nodes": [node]},
        },
    )
    snap = store.load_snapshot().model_copy(
        update=dict(external_tasks=(task,), timeline=(op,))
    )

    def facts(s=snap, r=run, cluster="c"):
        return training_report_counters(r, s, cluster, store.verify_task_correlation)

    assert facts() == dict(
        platform_task_id="2095",
        trainer_state=dict(global_step=2, max_steps=2, epoch=0.125),
        training_log_summary=dict(reward=dict(count=2, zero=2, mean=0, max=0)),
    )
    review = snap.model_copy(update=dict(experiment_executions=(run,)))
    notice = training_review_notice(
        review, {run.run_id}, "c", store.verify_task_correlation
    )
    assert json.loads(notice.splitlines()[-1]) == [facts()]
    assert not training_review_notice(
        review, {"other"}, "c", store.verify_task_correlation
    )
    assert not training_review_notice(review, {run.run_id}, "c", lambda _: False)
    pending = snap.model_copy(update=dict(timeline=()))
    ledger = Mock()
    ledger.trainer_observation.return_value = ck
    assert (
        training_report_counters(
            run, pending, "c", store.verify_task_correlation, ledger, "owner"
        )
        == facts()
    )
    ledger.trainer_observation.assert_called_once_with(
        "owner", snap.conversation_id, run.project_id, "c", run.run_id
    )
    for wrong in (
        dict(path="/other/checkpoint-2"),
        dict(step=3),
        dict(trainer_state={"global_step": 2, "max_steps": 3}),
    ):
        ledger.trainer_observation.return_value = {**ck, **wrong}
        assert (
            training_report_counters(
                run, pending, "c", store.verify_task_correlation, ledger, "owner"
            )
            is None
        )
    assert facts(cluster="other") is None
    for change in [
        dict(plan_attempt=1),
        dict(execution_outputs={"final_model": "/other/final_model"}),
        dict(plan_sequence=2),
        dict(state="failed"),
    ]:
        assert facts(r=run.model_copy(update=change)) is None
    assert (
        facts(
            snap.model_copy(
                update=dict(timeline=(op, op.model_copy(update=dict(status="failed"))))
            )
        )
        is None
    )
    node["checkpoints"] = [{**ck, "complete": False}]
    invalid = op.model_copy(
        update={
            "details": {
                "operation": "artifacts",
                "result": dict(task_id="2095", training_nodes=[node]),
            }
        }
    )
    assert facts(snap.model_copy(update=dict(timeline=(invalid,)))) is None
