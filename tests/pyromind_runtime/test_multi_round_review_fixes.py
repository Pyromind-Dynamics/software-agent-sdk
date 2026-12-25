from __future__ import annotations

import json
import subprocess
import sys
from unittest.mock import AsyncMock

import pytest
import sqlalchemy as sa

from pyromind_common.platform.evaluation_jobs import (
    CheckpointEvalRequest,
    validate_inference_metrics,
)
from pyromind_common.platform.training_data import VERIFIER, TrainingDataSpec
from pyromind_runtime.application.plan_execution import (
    dataset_oversampling_policy,
    resolved_training_data,
)
from pyromind_runtime.application.project_observations import project_observations
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.dashboards import DashboardQuery
from pyromind_runtime.domain.experiment_execution import (
    DelegatedTask,
    ExperimentExecutionView,
)
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    ExperimentStage,
    ExperimentTask,
    PlanInput,
    PlanOutput,
)
from pyromind_runtime.domain.preparation import (
    DelegateExperimentTask,
    PreparationState,
    ProjectPlanRevision,
    ProjectView,
    RewardBundle,
)
from pyromind_runtime.domain.snapshot import ConversationSnapshot, ExternalTaskState
from pyromind_runtime.domain.versions import SnapshotResult
from pyromind_runtime.infrastructure.sql_preparation import SQLPreparationStore

from .test_sdk_task_callbacks import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
    sdk_project_runtime as sdk_project_runtime,
)


def _minimal_plan(goal: str, stage_id: str, task_id: str) -> ExperimentContext:
    return ExperimentContext(
        goal=goal,
        stages=(ExperimentStage(id=stage_id, kind="train", name=goal),),
        tasks=(
            ExperimentTask(
                id=task_id,
                kind="train_run",
                stage_id=stage_id,
                name=goal,
                outputs=(PlanOutput(name="model", kind="model"),),
            ),
        ),
    )


def test_pending_iteration_plan_does_not_clear_active_rubric_reward_bundle(tmp_path):
    store = SQLPreparationStore(
        sa.create_engine(f"sqlite:///{tmp_path / 'prep.sqlite3'}")
    )
    r1_plan = _minimal_plan("Round 1 Rubric RL", "train_r1", "train_task_r1")
    r2_plan = _minimal_plan("Round 2 Rule RL", "train_r2", "train_task_r2")
    entry_r1 = DelegateExperimentTask(
        request_id="req-r1",
        role_id="main",
        task=DelegatedTask(name="train_task_r1", instruction="Run R1"),
    )
    entry_r2 = DelegateExperimentTask(
        request_id="req-r2",
        role_id="main",
        task=DelegatedTask(name="train_task_r2", instruction="Run R2"),
    )
    reward = RewardBundle(
        approval_id="appr-1",
        manifest_digest="a" * 64,
        snapshot=SnapshotResult(storage_ref="/.pyromind-agent/conv-1/rubric/r1"),
        cluster="cn-east-1#pre2",
    )
    state = PreparationState(
        revision=3,
        phase="ready",
        project_id="proj-1",
        plan=r2_plan,
        entry_task=entry_r2,
        training_method="rule_rl",
        route_evidence="unconfirmed training strategy",
        plan_history=(
            ProjectPlanRevision(
                plan_sequence=2,
                plan=r1_plan,
                entry_task=entry_r1,
                training_method="rubric_rl",
                reward_bundle=reward,
            ),
        ),
    )
    row = {
        "project_id": "proj-1",
        "name": "Demo",
        "conversation_id": "conv-1",
        "cluster": "cn-east-1#pre2",
        "creation_command_id": "cmd-1",
    }
    active = store._project(row, state)
    assert active.plan_sequence == 2
    assert active.plan.goal == "Round 1 Rubric RL"
    assert active.reward_bundle == reward
    assert active.route_evidence is None


@pytest.mark.parametrize(
    "val_name",
    [
        "training_validation",
        "validation_data",
        "validation_dataset",
        "val_data",
        "val_dataset",
        "dev",
        "dev_data",
        "dev_dataset",
        "validation",
        "val",
    ],
)
def test_resolved_training_data_updates_all_validation_and_dataset_names(val_name):
    plan = ExperimentContext(
        goal="SFT",
        stages=(
            ExperimentStage(id="ds", kind="dataset", name="Dataset"),
            ExperimentStage(id="tr", kind="train", name="Train"),
        ),
        tasks=(
            ExperimentTask(
                id="ds_task",
                kind="clean_label",
                stage_id="ds",
                name="Dataset",
                training_data=TrainingDataSpec(
                    splits={
                        "train": "/planned/train.jsonl",
                        "val": "/planned/val.jsonl",
                    },
                    train_fields={
                        "user_prompt_field": "q",
                        "assistant_response_field": "a",
                    },
                    split_unit="record",
                    allow_train_oversampling=True,
                ),
                outputs=(
                    PlanOutput(name="train_out", kind="dataset"),
                    PlanOutput(name="val_out", kind="dataset"),
                ),
            ),
            ExperimentTask(
                id="tr_task",
                kind="train_run",
                stage_id="tr",
                name="Train",
                training_data=TrainingDataSpec(
                    splits={
                        "train": "/planned/train.jsonl",
                        "val": "/planned/val.jsonl",
                    },
                    train_fields={
                        "user_prompt_field": "q",
                        "assistant_response_field": "a",
                    },
                    split_unit="record",
                ),
                inputs=(
                    PlanInput(
                        name="dataset", task_id="ds_task", output_name="train_out"
                    ),
                    PlanInput(name=val_name, task_id="ds_task", output_name="val_out"),
                ),
            ),
        ),
    )
    project = ProjectView(
        project_id="p1",
        conversation_id="c1",
        plan_sequence=1,
        plan=plan,
        creation_command_id="cmd-1",
    )
    registered = (
        ExperimentExecutionView(
            run_id="p1:ds_task:1",
            project_id="p1",
            plan_sequence=1,
            stage_id="ds",
            task_id="ds_task",
            task_name="Dataset",
            role_id="main",
            state="succeeded",
            report_state="ready",
            delivery_outputs={
                "train_out": "/studio/train.jsonl",
                "val_out": "/studio/val.jsonl",
            },
        ),
    )
    resolved = resolved_training_data(project, plan.tasks[1], registered)
    assert resolved is not None
    assert resolved.splits["train"] == "/studio/train.jsonl"
    assert resolved.splits["val"] == "/studio/val.jsonl"
    assert resolved.allow_train_oversampling is False
    assert dataset_oversampling_policy(plan, "ds_task") is False


def test_dataset_policy_follows_the_same_output_alias_as_training():
    dataset = ExperimentTask(
        id="source",
        name="Export",
        kind="clean_label",
        stage_id="ds",
        outputs=(PlanOutput(name="training_dataset", kind="dataset"),),
    )
    train = ExperimentTask(
        id="fit",
        name="Fit",
        kind="train_run",
        stage_id="tr",
        training_data=TrainingDataSpec(
            splits={"train": "/planned/train.jsonl"},
            train_fields={"user_prompt_field": "q", "assistant_response_field": "a"},
            split_unit="record",
            allow_train_oversampling=True,
        ),
        inputs=(
            PlanInput(
                name="examples", task_id=dataset.id, output_name="training_dataset"
            ),
        ),
    )
    plan = ExperimentContext(
        goal="Classification",
        stages=(
            ExperimentStage(id="ds", kind="dataset", name="Data"),
            ExperimentStage(id="tr", kind="train", name="Fit"),
        ),
        tasks=(dataset, train),
    )
    assert dataset_oversampling_policy(plan, dataset.id) is True


def test_unrelated_dataset_does_not_inherit_another_tasks_oversampling(monkeypatch):
    from pyromind_common.platform.scene_options import PipelineOptions

    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        json.dumps(
            [
                {"is_current_turn": True, "requires_dataset_studio": True},
                {"requires_dataset_studio": True, "allow_train_oversampling": True},
            ]
        ),
    )
    options = PipelineOptions(
        script_path="pipeline.py", input_path="/workspace/source.jsonl"
    )
    assert options.allow_train_oversampling is False


def test_validate_inference_metrics_rejects_nested_reuse_and_wrong_checkpoint():
    req = CheckpointEvalRequest(
        operation="submit",
        training_run="p1:tr:1",
        node_id="eval",
        checkpoint="/workspace/ckpt-100",
        model_path="/workspace/ckpt-100",
        step=100,
        recipe="r1",
        rubric="score",
        sample_data="/workspace/dev.jsonl",
        gpu_product="NVIDIA-H20",
    )
    with pytest.raises(ValueError, match="reused prior predictions"):
        validate_inference_metrics(
            {"metrics": {"accuracy": 0.99, "prediction_source": "reused"}}, req
        )
    with pytest.raises(ValueError, match="different model"):
        validate_inference_metrics(
            {"metrics": {"accuracy": 0.99, "checkpoint_path": "/workspace/wrong"}}, req
        )


def test_oversampling_verifier_rejects_conflicting_labels_in_dataset_stage(tmp_path):
    source = tmp_path / "source.jsonl"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    r1 = {"question": "Is A left of B?", "answer": "True"}
    r2 = {"question": "Is C above D?", "answer": "False"}
    source.write_text(json.dumps(r1) + "\n" + json.dumps(r2) + "\n", encoding="utf-8")
    # Same question repeated in train with conflicting answers True vs False.
    (out_dir / "train_messages.jsonl").write_text(
        json.dumps(r1)
        + "\n"
        + json.dumps({"question": "Is A left of B?", "answer": "False"})
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "val_messages.jsonl").write_text(json.dumps(r2) + "\n", encoding="utf-8")
    fields = json.dumps(
        {"user_prompt_field": "question", "assistant_response_field": "answer"}
    )
    res = subprocess.run(
        [
            sys.executable,
            str(VERIFIER),
            "--source-batch",
            str(source),
            "--output-dir",
            str(out_dir),
            "--train-fields",
            fields,
            "--allow-train-oversampling",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 1
    assert "Conflicting supervision labels" in res.stderr


async def test_project_observations_supports_historical_plan_sequence(
    sdk_project_runtime, monkeypatch
):
    r1_plan = _minimal_plan("Round 1", "train_r1", "tr1")
    r2_plan = _minimal_plan("Round 2", "train_r2", "tr2")
    project = ProjectView(
        project_id="p1",
        conversation_id="c1",
        plan_sequence=2,
        plan=r2_plan,
        plan_history=(
            ProjectPlanRevision(
                plan_sequence=1,
                plan=r1_plan,
                entry_task=DelegateExperimentTask(
                    request_id="req1",
                    role_id="main",
                    task=DelegatedTask(name="tr1", instruction="run"),
                ),
            ),
        ),
        creation_command_id="cmd-1",
    )
    snapshot = ConversationSnapshot(
        conversation_id="c1",
        status="idle",
        capabilities=HarnessCapabilities(),
        project=project,
        experiment_executions=(
            ExperimentExecutionView(
                run_id="p1:tr1:1",
                platform_task_id="888",
                project_id="p1",
                plan_sequence=1,
                stage_id="train_r1",
                task_id="tr1",
                task_name="Round 1",
                role_id="main",
                state="succeeded",
                report_state="ready",
            ),
        ),
    )
    obs_r2 = project_observations(snapshot, "p1")
    assert [n.id for n in obs_r2.nodes] == ["train_r2"]
    obs_r1 = project_observations(snapshot, "p1", plan_sequence=1)
    assert [n.id for n in obs_r1.nodes] == ["train_r1"]
    runtime, context, _ = sdk_project_runtime
    snapshot = snapshot.model_copy(
        update={
            "external_tasks": (
                ExternalTaskState(
                    task_id="888",
                    kind="workflow_run",
                    status="succeeded",
                    submitted_at="2026-12-15T00:00:00Z",
                    updated_at="2026-12-15T00:00:00Z",
                ),
            )
        }
    )
    monkeypatch.setattr(
        runtime, "_observation_snapshot", AsyncMock(return_value=snapshot)
    )
    historical = await runtime.get_project_observations(
        "c1", "p1", context, plan_sequence=1
    )
    assert historical.plan_sequence == 1
    assert [binding.task_id for binding in historical.bindings] == ["888"]
    assert [node.id for node in historical.nodes] == ["train_r1"]
    read_series = AsyncMock()
    monkeypatch.setattr(runtime, "get_bound_training_series", read_series)
    await runtime.get_project_training_series(
        "c1", "p1", "train_r1", "p1:tr1:1", (), None, 10, context
    )
    assert read_series.await_args is not None
    assert read_series.await_args.kwargs["binding"].task_id == "888"
    assert read_series.await_args.kwargs["panel"].project_node_id == "train_r1"
    assert read_series.await_args.kwargs["config_version"] == historical.config_version
    view = await runtime.get_project_dashboard(
        "c1",
        "p1",
        DashboardQuery(project_node_id="train_r1", run_id="p1:tr1:1"),
        context,
    )
    assert view.context.plan_sequence == 1
    assert view.context.task_id == "888"
    assert "getMetrics" in view.context.capabilities


@pytest.mark.parametrize("allowed", [False, True])
def test_dataset_options_inherit_confirmed_training_policy(monkeypatch, allowed):
    from pyromind_common.platform.scene_options import PipelineOptions

    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        json.dumps(
            [
                {
                    "task_id": "prepare",
                    "requires_dataset_studio": True,
                    "is_current_turn": True,
                    "allow_train_oversampling": allowed,
                }
            ]
        ),
    )
    assert (
        PipelineOptions(
            script_path="pipeline.py", input_path="/workspace/source.jsonl"
        ).allow_train_oversampling
        is allowed
    )
    assert (
        PipelineOptions(
            script_path="pipeline.py",
            input_path="/workspace/source.jsonl",
            allow_train_oversampling=allowed,
        ).allow_train_oversampling
        is allowed
    )
    with pytest.raises(ValueError, match="confirmed Train policy"):
        PipelineOptions(
            script_path="pipeline.py",
            input_path="/workspace/source.jsonl",
            allow_train_oversampling=not allowed,
        )


def test_unknown_historical_round_is_not_replaced_with_current_plan():
    project = ProjectView(
        project_id="p",
        conversation_id="c",
        plan_sequence=2,
        plan=_minimal_plan("Current", "train", "current"),
        creation_command_id="create",
    )
    snapshot = ConversationSnapshot(
        conversation_id="c", capabilities=HarnessCapabilities(), project=project
    )
    with pytest.raises(FileNotFoundError, match="plan sequence"):
        project_observations(snapshot, "p", plan_sequence=999)


def test_historical_round_does_not_list_other_round_reports():
    plan = ExperimentContext(
        stages=(ExperimentStage(id="eval", kind="eval", name="Eval"),),
        tasks=(ExperimentTask(id="score", stage_id="eval", name="Score"),),
    )
    project = ProjectView(
        project_id="p",
        conversation_id="c",
        plan_sequence=2,
        plan=plan,
        creation_command_id="create",
        plan_history=(
            ProjectPlanRevision(
                plan_sequence=1,
                plan=plan,
                entry_task=DelegateExperimentTask(
                    request_id="start",
                    role_id="main",
                    task=DelegatedTask(name="score", instruction="run"),
                ),
            ),
        ),
    )
    snapshot = ConversationSnapshot(
        conversation_id="c",
        capabilities=HarnessCapabilities(),
        project=project,
        experiment_executions=tuple(
            ExperimentExecutionView(
                run_id=f"p:score:{sequence}",
                project_id="p",
                plan_sequence=sequence,
                stage_id="eval",
                task_id="score",
                task_name="Score",
                role_id="main",
                state="succeeded",
                report_state="ready",
                stage_snapshot={"kind": "eval", "name": "Eval"},
                artifacts=({"artifact_id": f"v{sequence}"},),
            )
            for sequence in (1, 2)
        ),
    )
    for sequence in (1, 2):
        node = project_observations(snapshot, "p", plan_sequence=sequence).nodes[0]
        assert node.report_version_ids == (f"v{sequence}",)
        assert node.historical_report_version_ids == ()


@pytest.mark.parametrize("name,role", [("train_messages", None), ("examples", "train")])
def test_training_uses_unique_formal_dataset_split(name, role):
    dataset = ExperimentTask(
        id="ds",
        stage_id="d",
        kind="clean_label",
        name="Export",
        outputs=(PlanOutput(name=name, kind="dataset", training_split=role),),
    )
    source = PlanInput(name="source_batch", task_id="ds", output_name=name)
    reader = TrainingDataSpec(
        splits={"train": "/planned/train.jsonl"},
        train_fields={"user_prompt_field": "q", "assistant_response_field": "a"},
    )
    train = ExperimentTask(
        id="tr",
        stage_id="t",
        kind="train_run",
        name="Fit",
        inputs=(source,),
        training_data=reader,
    )
    plan = ExperimentContext(
        goal="SFT",
        tasks=(dataset, train),
        stages=(
            ExperimentStage(id="d", kind="dataset", name="Data"),
            ExperimentStage(id="t", kind="train", name="Train"),
        ),
    )
    project = ProjectView(
        project_id="p",
        conversation_id="c",
        plan_sequence=5,
        plan=plan,
        creation_command_id="create",
    )
    run = ExperimentExecutionView(
        run_id="p:ds:1",
        project_id="p",
        plan_sequence=5,
        task_id="ds",
        stage_id="d",
        task_name="Export",
        role_id="main",
        state="succeeded",
        report_state="not_started",
        execution_outputs={name: "/formal/train.jsonl"},
    )
    sources = {}
    assert resolved_training_data(
        project, train, (run,), sources=sources
    ) == reader.model_copy(update={"splits": {"train": "/formal/train.jsonl"}})
    assert sources["train"]["task_id"] == "ds"
    assert sources["train"]["output_name"] == name
    assert dataset_oversampling_policy(plan, "ds") is False
    assert (
        resolved_training_data(
            project, train, (run.model_copy(update={"plan_sequence": 4}),)
        )
        == reader
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        resolved_training_data(
            project, train, (run, run.model_copy(update={"run_id": "other"}))
        )
    with pytest.raises(ValueError, match="Review the split"):
        resolved_training_data(
            project,
            train.model_copy(
                update={"inputs": (source.model_copy(update={"name": "val_dataset"}),)}
            ),
            (run,),
        )
    raw = train.model_copy(
        update={"inputs": (PlanInput(name="source_batch", resource_id="raw"),)}
    )
    assert resolved_training_data(project, raw, (run,)) == reader
