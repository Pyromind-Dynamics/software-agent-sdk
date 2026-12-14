from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_common.platform.evaluation_jobs import CheckpointEvalRequest
from pyromind_runtime.application.model_evaluation_plan import checkpoint_watch_task
from pyromind_runtime.application.native_evaluation_delivery import (
    completed_model_evaluations,
)
from pyromind_runtime.domain.session_policy import SessionPolicy

from .test_native_evaluation_delivery import _project
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_sdk_task_callbacks import sdk_project_runtime as sdk_project_runtime


@pytest.fixture
async def evaluation_project(sdk_project_runtime, monkeypatch):
    runtime, context, original = sdk_project_runtime
    project = _project(
        {
            **original.model_dump(),
            "plan": {
                "resources": [
                    {"id": "base", "storage_path": "/workspace/base"},
                    {"id": "test", "storage_path": "/workspace/test.jsonl"},
                ],
                "stages": [
                    {"id": "dataset", "kind": "dataset"},
                    {"id": "train", "kind": "train"},
                    {"id": "eval", "kind": "eval"},
                ],
                "tasks": [
                    {
                        "id": "data",
                        "kind": "clean_label",
                        "stage_id": "dataset",
                        "outputs": [{"name": "val", "kind": "dataset"}],
                    },
                    {
                        "id": "train",
                        "kind": "train_run",
                        "stage_id": "train",
                        "inputs": [
                            {
                                "name": "validation",
                                "task_id": "data",
                                "output_name": "val",
                            }
                        ],
                        "outputs": [{"name": "checkpoints", "kind": "model"}],
                    },
                    {
                        "id": "select",
                        "kind": "model_eval",
                        "stage_id": "eval",
                        "inputs": [
                            {
                                "name": "model",
                                "task_id": "train",
                                "output_name": "checkpoints",
                            },
                            {
                                "name": "dataset",
                                "task_id": "data",
                                "output_name": "val",
                            },
                        ],
                        "outputs": [
                            {"name": "selected_model", "kind": "model"},
                            {"name": "report", "kind": "report"},
                        ],
                    },
                    {
                        "id": "control",
                        "kind": "model_eval",
                        "stage_id": "eval",
                        "inputs": [
                            {"name": "model", "resource_id": "base"},
                            {"name": "dataset", "resource_id": "test"},
                        ],
                        "outputs": [{"name": "evaluation", "kind": "evaluation"}],
                    },
                ],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    store = runtime._store(project.conversation_id)
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval",),
        )
    )
    for task_id, outputs in [
        ("data", {"val": "/workspace/val.jsonl"}),
        ("train", {"checkpoints": "/workspace/train"}),
    ]:
        run = runtime._ensure_plan_attempt(store, project, task_id)
        runtime._record_execution(
            store,
            run.model_copy(
                update={
                    "state": "succeeded",
                    "report_state": "ready",
                    "execution_outputs": outputs,
                }
            ),
        )
    return runtime, replace(context, x_cluster=project.cluster), project, store


@pytest.mark.parametrize(
    "case", ["valid", "wrong_train", "wrong_model", "wrong_dataset"]
)
async def test_base_control_uses_current_training_group_and_its_own_model_binding(
    evaluation_project, case
):
    runtime, _, project, store = evaluation_project
    train = runtime._plan_attempt(store.load_snapshot(), project, "train")
    config = {
        "training_run": "old-train" if case == "wrong_train" else train.run_id,
        "model_path": "/workspace/other"
        if case == "wrong_model"
        else "/workspace/base",
        "sample_data": "/workspace/other.jsonl"
        if case == "wrong_dataset"
        else "/workspace/test.jsonl",
        "step": None,
    }
    identity = {
        "run_id": 42,
        "training_run": config["training_run"],
        "stage": "control",
        "step": None,
        "checkpoint": "/workspace/base",
        "model_path": config["model_path"],
    }
    row = {
        "id": "saved",
        "kind": "test",
        "node": "control",
        "checkpoint": "/workspace/base",
        "config": config,
        "status": "completed",
        "receipt": {
            "phase": "report_ready",
            "run_id": 42,
            "verified_sample_ids_sha256": "ids",
            "verified_execution": identity,
            "report_path": "/report.html",
            "metrics_path": "/metrics.json",
            "predictions_path": "/predictions.jsonl",
        },
    }
    result = completed_model_evaluations(
        project, store.preparation_policy(), store.load_snapshot(), [row]
    )
    assert set(result) == ({"control"} if case == "valid" else set())


async def test_watch_can_resolve_upstream_dataset_task_without_guessing_a_static_path(
    evaluation_project,
):
    _, _, project, store = evaluation_project
    watch = {
        "training_node": "train",
        "config": {"node_id": "eval", "sample_data": "/workspace/val.jsonl"},
    }
    task = checkpoint_watch_task(project, store.preparation_policy(), watch)
    assert task is not None and task.id == "select"


@pytest.mark.parametrize("dataset", ["/workspace/test.jsonl", "/workspace/other.jsonl"])
async def test_submission_checks_dataset_before_any_platform_job(
    evaluation_project, dataset
):
    runtime, context, project, store = evaluation_project
    train = runtime._plan_attempt(store.load_snapshot(), project, "train")
    request = CheckpointEvalRequest(
        operation="submit",
        kind="test",
        checkpoint="/workspace/base",
        model_path="/workspace/base",
        training_run=train.run_id,
        node_id="control",
        sample_data=dataset,
        recipe="exact",
        rubric="Exact match",
        gpu_product="NVIDIA-H20",
    )
    if dataset.endswith("other.jsonl"):
        with pytest.raises(ValueError, match="requires dataset"):
            await runtime.validate_native_evaluation_submission(
                project.conversation_id, context, request
            )
    else:
        await runtime.validate_native_evaluation_submission(
            project.conversation_id, context, request
        )


@pytest.mark.parametrize("changed", [False, True])
async def test_plan_write_rejects_unreadable_goal_before_file_is_changed(
    evaluation_project, changed
):
    import json

    runtime, context, project, _ = evaluation_project
    document = {
        "plan": {"goal": "rewritten goal" if changed else project.plan.goal},
        "runtime": {"tasks": {"select": {"status": "pending"}}},
    }
    if changed:
        with pytest.raises(ValueError, match="approved project goal"):
            await runtime.validate_plan_content(
                project.conversation_id, json.dumps(document), context
            )
    else:
        await runtime.validate_plan_content(
            project.conversation_id, json.dumps(document), context
        )


@pytest.mark.parametrize("changed", [None, "recipe", "rubric", "layout"])
async def test_checkpoint_submit_rejects_protocol_drift_before_creation(
    evaluation_project, changed, tmp_path
):
    from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
        CheckpointEvaluations,
    )

    runtime, context, project, store = evaluation_project
    train = runtime._plan_attempt(store.load_snapshot(), project, "train")
    assert train is not None
    ledger = CheckpointEvaluations(tmp_path)
    runtime.checkpoint_evaluations = ledger
    frozen = {
        "node_id": "eval",
        "recipe": "exact",
        "rubric": "Strict match",
        "layout": "multimodal",
        "sample_data": "/workspace/val.jsonl",
    }
    ledger.watch(
        context.user_id,
        project.conversation_id,
        project.project_id,
        project.cluster,
        train.run_id,
        "train",
        "/workspace/train",
        frozen,
    )
    values = {
        **frozen,
        "node_id": "select",
        "kind": "checkpoint",
        "operation": "submit",
        "training_run": train.run_id,
        "checkpoint": "/workspace/train/checkpoint-8",
        "model_path": "/workspace/train/checkpoint-8/merged",
        "step": 8,
        "gpu_product": "NVIDIA-H20",
    }
    if changed:
        values[changed] = "single-turn" if changed == "layout" else "changed"
    request = CheckpointEvalRequest.model_validate(values)
    if changed:
        with pytest.raises(ValueError, match="frozen Watch"):
            await runtime.validate_native_evaluation_submission(
                project.conversation_id, context, request
            )
    else:
        await runtime.validate_native_evaluation_submission(
            project.conversation_id, context, request
        )
    assert not ledger.attempts(
        context.user_id, project.conversation_id, project.project_id, project.cluster
    )


@pytest.mark.parametrize("combined", [False, True])
async def test_checkpoint_submit_uses_only_latest_training_outputs(
    evaluation_project, monkeypatch, combined
):
    runtime, context, project, store = evaluation_project
    if combined:
        data, train, select, control = project.plan.tasks
        train = train.model_copy(
            update={
                "inputs": (
                    train.inputs[0].model_copy(update={"name": "validation_data"}),
                )
            }
        )
        select = select.model_copy(
            update={
                "kind": "analysis",
                "inputs": (
                    select.inputs[0].model_copy(
                        update={"name": "candidate_checkpoints"}
                    ),
                    select.inputs[1],
                ),
            }
        )
        plan = project.plan.model_copy(update={"tasks": (data, train, select, control)})
        project = project.model_copy(update={"plan": plan})
        monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    first = runtime._plan_attempt(store.load_snapshot(), project, "train")
    assert first is not None
    second = first.model_copy(
        update={
            "run_id": f"{project.project_id}:train:2",
            "plan_attempt": 2,
            "execution_outputs": {"checkpoints": "/workspace/retry"},
        }
    )
    runtime._record_execution(store, second)
    request = CheckpointEvalRequest(
        node_id="eval",
        training_run=second.run_id,
        checkpoint="/workspace/retry/checkpoint-8",
        model_path="/workspace/retry/checkpoint-8/merged",
        step=8,
        recipe="exact",
        rubric="Exact",
        sample_data="/workspace/val.jsonl",
        gpu_product="NVIDIA-H20",
    )
    submit = runtime.validate_native_evaluation_submission
    await submit(project.conversation_id, context, request)
    for change in (
        {"training_run": first.run_id},
        {"model_path": "/workspace/retry/checkpoint-9/merged"},
        {
            "checkpoint": "/workspace/train/checkpoint-8",
            "model_path": "/workspace/train/checkpoint-8/merged",
        },
    ):
        with pytest.raises(ValueError, match="training"):
            await submit(
                project.conversation_id, context, request.model_copy(update=change)
            )
