from uuid import uuid4

import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_eval_stage_id,
    checkpoint_evaluation_task,
    has_checkpoint_eval_stage,
    model_evaluation_tasks,
    submission_paths,
    validate_evaluation_inputs,
)
from pyromind_runtime.application.plan_execution import (
    plan_executions,
    with_platform_states,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.experiment_plans import PlanInput, PlanOutput
from pyromind_runtime.domain.pipeline import PipelineRun
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot


def test_legacy_model_eval_and_local_analysis_have_distinct_completion_evidence():
    tasks = [
        {
            "id": "train",
            "kind": "train_run",
            "stage_id": "train",
            "name": "Train",
            "outputs": [{"name": "merged_model"}],
        },
        {
            "id": "evaluate",
            "kind": "checkpoint_eval",
            "stage_id": "eval",
            "name": "Evaluate",
            "inputs": [
                {"name": "model", "task_id": "train", "output_name": "merged_model"},
                {"name": "val_dataset", "resource_id": "val"},
            ],
        },
        {"id": "analyze", "kind": "analysis", "stage_id": "eval", "name": "Analyze"},
        {
            "id": "select",
            "kind": "checkpoint_eval",
            "stage_id": "eval",
            "name": "Select",
            "inputs": [{"name": "predictions", "resource_id": "pred"}],
        },
    ]
    project = ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": "chat",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {
                "tasks": tasks,
                "stages": [{"id": k, "kind": k, "name": k} for k in ("train", "eval")],
                "resources": [
                    {
                        "id": "val",
                        "name": "Validation",
                        "storage_path": "/workspace/data/val.jsonl",
                    },
                    {"id": "pred", "name": "Training predictions"},
                ],
            },
        }
    )
    required = model_evaluation_tasks(
        project, ECHOMIND_PRODUCT_PROFILE.preparation_policy
    )
    assert required == {"evaluate"}
    assert has_checkpoint_eval_stage(
        project, ECHOMIND_PRODUCT_PROFILE.preparation_policy, "train", "eval"
    )
    assert (
        checkpoint_eval_stage_id(
            project, ECHOMIND_PRODUCT_PROFILE.preparation_policy, "train", "evaluate"
        )
        == "eval"
    )
    assert (
        checkpoint_eval_stage_id(
            project, ECHOMIND_PRODUCT_PROFILE.preparation_policy, "train", "predictions"
        )
        is None
    )
    candidate = project.plan.tasks[1]
    bindings = {candidate.id: "train"}
    assert candidate.report_output is None
    assert checkpoint_evaluation_task(project, bindings, "eval", "train") == candidate
    assert checkpoint_evaluation_task(project, bindings, "eval", "other") is None
    assert checkpoint_evaluation_task(project, bindings, "other", "train") is None
    second = candidate.model_copy(update={"id": "compare_second_checkpoint"})
    two_candidates = project.model_copy(
        update={
            "plan": project.plan.model_copy(
                update={"tasks": (*project.plan.tasks, second)}
            )
        }
    )
    bindings[second.id] = "train"
    assert checkpoint_evaluation_task(two_candidates, bindings, "eval", "train") is None
    assert (
        checkpoint_evaluation_task(
            two_candidates, bindings, "eval", "train", node_id=second.id
        )
        == second
    )
    comparison = project.plan.tasks[2].model_copy(
        update={
            "inputs": (
                PlanInput(name="scores", task_id=candidate.id, output_name="scores"),
            ),
            "outputs": (PlanOutput(name="report", kind="report"),),
        }
    )
    owners = {
        comparison.id: comparison,
        candidate.id: candidate.model_copy(
            update={"outputs": (PlanOutput(name="scores", kind="report"),)}
        ),
    }
    with_comparison = two_candidates.model_copy(
        update={
            "plan": two_candidates.plan.model_copy(
                update={
                    "tasks": tuple(
                        owners.get(task.id, task) for task in two_candidates.plan.tasks
                    )
                }
            )
        }
    )
    assert (
        checkpoint_evaluation_task(
            with_comparison, bindings, "eval", "train", node_id=second.id
        )
        == second
    )
    assert has_checkpoint_eval_stage(
        two_candidates, ECHOMIND_PRODUCT_PROFILE.preparation_policy, "train", "eval"
    )
    second_data = second.inputs[1].model_copy(update={"resource_id": "pred"})
    second = second.model_copy(update={"inputs": (second.inputs[0], second_data)})
    different_datasets = project.model_copy(
        update={
            "plan": project.plan.model_copy(
                update={"tasks": (*project.plan.tasks, second)}
            )
        }
    )
    assert not has_checkpoint_eval_stage(
        different_datasets, ECHOMIND_PRODUCT_PROFILE.preparation_policy, "train", "eval"
    )
    assert (
        checkpoint_eval_stage_id(
            different_datasets,
            ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            "train",
            "eval",
        )
        is None
    )
    assert (
        checkpoint_eval_stage_id(
            different_datasets,
            ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            "train",
            "evaluate",
        )
        == "eval"
    )
    rows = [
        {"id": t["id"], "stage_id": t["stage_id"], "business_status": "completed"}
        for t in tasks
    ]
    rows[0]["verified_outputs"] = {"merged_model": "/workspace/models/merged"}
    task = project.plan.tasks[1]
    dataset = "/data/val.jsonl"
    validate_evaluation_inputs(project, task, rows, "/models/merged", dataset)
    for model, data, error in [
        ("/models/base", dataset, "merged"),
        ("/models/merged", "/data/train.jsonl", "val.jsonl"),
    ]:
        with pytest.raises(ValueError, match=error):
            validate_evaluation_inputs(project, task, rows, model, data)
    with pytest.raises(ValueError, match="Verify train.merged_model"):
        validate_evaluation_inputs(project, task, [], "/models/merged", dataset)
    custom = task.model_copy(
        update={
            "inputs": tuple(
                item.model_copy(
                    update={
                        "name": "weights" if item.task_id else "records",
                        "evaluation_role": "model" if item.task_id else "dataset",
                    }
                )
                for item in task.inputs
            )
        }
    )
    validate_evaluation_inputs(
        project, custom, rows, "/models/merged", dataset, require_bindings=True
    )
    with pytest.raises(ValueError, match="records"):
        validate_evaluation_inputs(
            project, custom, rows, "/models/merged", "/other", require_bindings=True
        )
    selected_task = task.model_copy(
        update={
            "inputs": tuple(
                item.model_copy(update={"output_name": "policy"})
                if item.task_id
                else item
                for item in task.inputs
            )
        }
    )
    selected = "/workspace/models/run/actor/best"
    training = {
        **rows[0],
        "verified_outputs": {
            "policy": "/workspace/models/run",
            "selected_checkpoint": selected,
        },
    }
    validate_evaluation_inputs(project, selected_task, [training], selected, dataset)
    validate_evaluation_inputs(
        project, selected_task, [training], "/models/run", dataset
    )
    for wrong in (
        "/workspace/models/run/actor/other",
        "/workspace/models/other/checkpoint-6",
    ):
        with pytest.raises(ValueError, match="requires"):
            validate_evaluation_inputs(
                project, selected_task, [training], wrong, dataset
            )
    with pytest.raises(ValueError, match="requires"):
        validate_evaluation_inputs(
            project, selected_task, [training], selected, "/data/train.jsonl"
        )
    score = PipelineRun(
        run_id=uuid4(),
        conversation_id="chat",
        task_id="1272",
        definition={"kind": "prediction_evaluation", "input_path": "/training"},
        fingerprint="test",
        output_dir="/result",
    )
    resume: JsonObject = {
        "operation": "resume",
        "resume_run_id": str(score.run_id),
        "input_path": dataset,
    }
    with pytest.raises(ValueError, match="inference"):
        submission_paths("df_submit_evaluation", resume, {str(score.run_id): score})
    runs = tuple(plan_executions(project, rows))
    snapshot = ConversationSnapshot(
        conversation_id="chat",
        capabilities=HarnessCapabilities(),
        experiment_executions=runs,
    )
    unbound = with_platform_states(snapshot, required).experiment_executions
    assert unbound and unbound[1].state == "needs_input"
    linked = runs[1].model_copy(update={"platform_task_id": "1272"})
    snapshot = snapshot.model_copy(
        update={"experiment_executions": (runs[0], linked, *runs[2:])}
    )
    views = with_platform_states(snapshot, required, [score]).experiment_executions
    assert views and [r.state for r in views] == [
        "succeeded",
        "needs_input",
        "succeeded",
        "succeeded",
    ]
    inference = score.model_copy(
        update={
            "definition": {
                "inference": {"model_path": "/models/merged"},
                "input_path": dataset,
            }
        }
    )
    assert submission_paths(
        "df_submit_evaluation", resume, {str(inference.run_id): inference}
    ) == ("/models/merged", dataset)
    completed = with_platform_states(
        snapshot, required, [inference]
    ).experiment_executions
    assert completed and completed[1].state == "succeeded"
