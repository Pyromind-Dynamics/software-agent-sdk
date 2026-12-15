import pytest

from pyromind_runtime.application.plan_execution import (
    independent_plan_steps,
    model_evaluation_retry,
    plan_continuation_id,
    plan_delivery_source,
    platform_results_ready,
    resumable_plan_execution,
    with_platform_states,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import PlanInput, PlanOutput
from pyromind_runtime.domain.reward_bundle import RewardBundle
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    ExternalTaskState,
    TaskRunProgress,
)
from pyromind_runtime.domain.versions import SnapshotResult

from .test_model_evaluation_plan import _post_training_project


RECEIPTS = {
    "first": ("/workspace/run/checkpoint-10", "/workspace/validation.jsonl"),
    "second": ("/workspace/run/checkpoint-20", "/workspace/validation.jsonl"),
}


@pytest.fixture
def selection():
    project = _post_training_project("final_model", ("validation",))
    train, task = project.plan.tasks
    task = task.model_copy(
        update={
            "outputs": (
                PlanOutput(name="selected_model", kind="model"),
                PlanOutput(name="selection_report", kind="report"),
            )
        }
    )
    project = project.model_copy(
        update={
            "plan": project.plan.model_copy(update={"tasks": (train, task)}),
            "reward_bundle": RewardBundle(
                approval_id="approved",
                manifest_digest="a" * 64,
                snapshot=SnapshotResult(storage_ref="/reward"),
                cluster="test",
            ),
        }
    )
    run = ExperimentExecutionView(
        run_id="project:validation:1",
        project_id=project.project_id,
        plan_sequence=project.plan_sequence,
        task_id=task.id,
        task_name=task.name,
        role_id="main",
        state="waiting_platform",
        report_state="not_started",
        platform_task_id="second",
        platform_task_ids=tuple(RECEIPTS),
    )
    return ConversationSnapshot(
        conversation_id=project.conversation_id,
        capabilities=HarnessCapabilities(),
        project=project,
        experiment_executions=(run,),
        external_tasks=tuple(
            ExternalTaskState(
                task_id=identity,
                kind="workflow_run",
                status="succeeded",
                submitted_at="2026-01-01",
                updated_at="2026-01-01",
            )
            for identity in RECEIPTS
        ),
    )


def test_holdout_waits_for_registered_selection_even_with_a_model_path(selection):
    project = selection.project
    train, task = project.plan.tasks
    test = task.model_copy(
        update={
            "id": "independent_test",
            "inputs": (
                PlanInput(name="model", task_id=task.id, output_name="selected_model"),
                PlanInput(name="dataset", resource_id="holdout"),
            ),
        }
    )
    project = project.model_copy(
        update={
            "plan": project.plan.model_copy(update={"tasks": (train, task, test)}),
        }
    )
    (run,) = selection.experiment_executions
    trained = run.model_copy(
        update={
            "task_id": train.id,
            "state": "succeeded",
            "platform_task_id": None,
            "platform_task_ids": (),
            "run_id": "project:train:1",
        }
    )
    selected = run.model_copy(
        update={
            "state": "succeeded",
            "report_state": "registering",
            "execution_outputs": {"selected_model": RECEIPTS["second"][0]},
        }
    )

    def ready(producer):
        snapshot = selection.model_copy(
            update={"experiment_executions": (trained, producer)}
        )
        return list(
            independent_plan_steps(
                project, snapshot, [], completed_native_evaluations={producer.run_id}
            )
        )

    assert not ready(selected)
    registered = selected.model_copy(
        update={
            "report_state": "ready",
            "artifacts": ({"artifact_id": "v1"},),
        }
    )
    [(next_task, inputs, _)] = ready(registered)
    assert next_task.id == test.id
    assert inputs["model"] == RECEIPTS["second"][0]
    assert inputs["dataset"] == "/workspace/holdout.jsonl"


def test_immediate_continuation_only_rebinds_an_interrupted_queue_entry(selection):
    project = selection.project
    (run,) = selection.experiment_executions
    queued = run.model_copy(
        update={
            "state": "queued",
            "platform_task_id": None,
            "platform_task_ids": (),
        }
    )
    snapshot = selection.model_copy(
        update={
            "status": "idle",
            "experiment_executions": (queued,),
        }
    )
    assert resumable_plan_execution(project, snapshot) is None
    turn = TaskRunProgress(
        task_id=plan_continuation_id(project, run.task_id, 1), status="paused", seq=1
    )
    snapshot = snapshot.model_copy(update={"task_runs": {"prior": turn}})
    assert resumable_plan_execution(project, snapshot) == queued
    later = turn.model_copy(update={"status": "idle", "seq": 2})
    snapshot = snapshot.model_copy(update={"task_runs": {"prior": turn, "next": later}})
    assert resumable_plan_execution(project, snapshot) is None


def test_comparison_keeps_both_candidates_while_single_model_keeps_latest(selection):
    (run,) = selection.experiment_executions
    assert plan_delivery_source(run, RECEIPTS, checkpoint_candidates=True) == run
    assert plan_delivery_source(run, RECEIPTS).platform_task_ids == ("second",)
    tasks = {item.task_id: item for item in selection.external_tasks}
    first = run.model_copy(update={"platform_task_id": "first"})
    assert (
        model_evaluation_retry(first, tasks, {}, RECEIPTS, checkpoint_candidates=True)
        is None
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    [("running", "waiting_platform"), ("failed", "failed"), ("stopped", "cancelled")],
)
def test_success_does_not_hide_another_candidate(selection, status, expected):
    first, second = selection.external_tasks
    snapshot = selection.model_copy(
        update={"external_tasks": (first.model_copy(update={"status": status}), second)}
    )
    view = with_platform_states(snapshot, {"validation"}, sdk_receipts=RECEIPTS)
    assert view.experiment_executions
    assert view.experiment_executions[0].state == expected


def test_retry_replaces_only_failed_matching_checkpoint_and_split(selection):
    (run,) = selection.experiment_executions
    run = run.model_copy(
        update={
            "state": "failed",
            "platform_task_id": "first",
            "platform_task_ids": ("first", "second", "retry"),
        }
    )
    first, second = selection.external_tasks
    tasks = {
        "first": first.model_copy(update={"status": "failed"}),
        "second": second,
        "retry": second.model_copy(update={"task_id": "retry"}),
    }
    statuses = {key: task.status for key, task in tasks.items()}
    for paths in (RECEIPTS, {**RECEIPTS, "retry": ("/run/checkpoint-10", "/test")}):
        source = plan_delivery_source(
            run, paths, statuses=statuses, checkpoint_candidates=True
        )
        assert not platform_results_ready(source, statuses)
    paths = {**RECEIPTS, "retry": ("/run/checkpoint-10", "/validation.jsonl")}
    source = plan_delivery_source(
        run, paths, statuses=statuses, checkpoint_candidates=True
    )
    assert source.platform_task_ids == ("second", "retry")
    assert source.platform_task_id == "retry"
    assert platform_results_ready(source, statuses)
    retry = model_evaluation_retry(run, tasks, {}, paths, checkpoint_candidates=True)
    assert retry == tasks["retry"]
    snapshot = selection.model_copy(
        update={
            "experiment_executions": (run,),
            "external_tasks": tuple(tasks.values()),
        }
    )
    view = with_platform_states(snapshot, {"validation"}, sdk_receipts=paths)
    assert view.experiment_executions
    projected = view.experiment_executions[0]
    assert projected.state == "waiting_analysis"
    assert projected.platform_task_ids == run.platform_task_ids


def test_comparison_waits_for_non_primary_inference_receipt(selection):
    view = with_platform_states(
        selection, {"validation"}, sdk_receipts={"second": RECEIPTS["second"]}
    )
    assert view.experiment_executions
    projected = view.experiment_executions[0]
    assert projected.state == "waiting_receipt"
    assert projected.platform_task_id == "second"
