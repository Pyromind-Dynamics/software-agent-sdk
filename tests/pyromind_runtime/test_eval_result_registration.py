import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_common.platform.evaluation_jobs import (
    CheckpointEvalRequest,
    CheckpointEvalWatch,
)
from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.application.checkpoint_ready import suggested_checkpoint_directory
from pyromind_runtime.application.model_evaluation_plan import checkpoint_watch_task
from pyromind_runtime.application.native_evaluation_delivery import (
    completed_model_evaluations,
)
from pyromind_runtime.application.plan_execution import plan_evidence_instruction
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)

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


def test_watch_directory_is_scoped_to_train_attempt():
    candidate = suggested_checkpoint_directory("chat", "project:train:1")
    assert candidate.startswith("/workspace/.pyromind-agent/chat/public_data/training/")
    assert suggested_checkpoint_directory("chat", "project:train:1") == candidate
    assert candidate not in {
        suggested_checkpoint_directory("chat", "project:train:2"),
        suggested_checkpoint_directory("chat", "project:other:1"),
        suggested_checkpoint_directory("chat", "revised:train:1"),
        suggested_checkpoint_directory("other", "project:train:1"),
    }
    assert ".." not in suggested_checkpoint_directory("chat", "project:../train:1")


async def test_sft_sdk_rechecks_only_active_inputs_without_digest_transcription(
    evaluation_project, monkeypatch
):
    runtime, context, project, store = evaluation_project
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval", "sdk_query", "terminal"),
        )
    )
    spec = TrainingDataSpec(
        splits={"train": "/workspace/train.jsonl"},
        train_fields={"messages_field": "messages"},
    )
    tasks = tuple(
        task.model_copy(update={"training_data": spec, "inputs": ()})
        if task.id == "train"
        else task
        for task in project.plan.tasks
    )
    verified = {
        "train": {
            "media_sha256": "a" * 64,
            "splits": {"train": {"sha256": "b" * 64, "n_records": 101}},
        },
        "other": {"media_sha256": "c" * 64},
    }
    project = project.model_copy(
        update={
            "plan": project.plan.model_copy(update={"tasks": tasks}),
            "training_data_checks": verified,
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    scope = project.conversation_id
    assert not project.reward_bundle
    assert "sdk_rechecks" in plan_evidence_instruction(project)
    assert "inspect_training_model(model_path)" in plan_evidence_instruction(project)
    read = await runtime.platform_sdk_read_scope(
        scope, context, "sdk_query", "context", None
    )
    row = next(item for item in read["executions"] if item["task_id"] == "train")
    assert row["sdk_rechecks"] == ["media", "train"]
    assert "a" * 64 not in json.dumps(row) and "b" * 64 not in json.dumps(row)
    sdk = await runtime.platform_sdk_context(scope, context)
    executions = json.loads(sdk["PYROMIND_PROJECT_EXECUTIONS"])
    bound = {
        item["task_id"]: item["training_digests"]
        for item in executions
        if "training_digests" in item
    }
    assert bound == {"train": {"train": "b" * 64, "media": "a" * 64}}


async def test_train_context_gives_exact_sdk_arguments_without_signed_addresses(
    evaluation_project,
    tmp_path,
):
    runtime, context, project, store = evaluation_project
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval", "sdk_query", "terminal"),
        )
    )
    scope = project.conversation_id
    train = runtime._plan_attempt(store.load_snapshot(), project, "train")
    assert train
    runtime._record_execution(store, train.model_copy(update={"state": "preparing"}))

    async def read(expected_watch):
        data = await runtime.platform_sdk_read_scope(
            scope,
            replace(context, x_cluster=project.cluster),
            "sdk_query",
            "context",
            None,
        )
        assert "out_ids" not in str(data)
        rows = [item for item in data["executions"] if item.get("checkpoint_watch")]
        assert len(rows) == 1
        assert rows[0]["checkpoint_watch"] == {
            "training_run": train.run_id,
            "mode": "explicit",
            **expected_watch,
        }
        return {
            r["task_id"]: r["project_task_out_id_args"]
            for r in data["executions"]
            if "project_task_out_id_args" in r
        }

    assert "training_run=checkpoint_watch.training_run" in plan_evidence_instruction(
        project
    )
    fresh = {
        "suggested_directory": suggested_checkpoint_directory(scope, train.run_id),
        "sample_data": "/workspace/val.jsonl",
    }
    assert await read(fresh) == {
        "train": {
            "project_id": project.project_id,
            "task_id": "train",
            "attempt": 1,
            "task_kind": "workflow_run",
        }
    }
    assert "task_kind='workflow_run'" in plan_evidence_instruction(project)
    instruction = plan_evidence_instruction(project)
    assert "PyroMindAPIClient(max_retries=0)" in instruction
    assert (
        "submit_validated_workflow(client, validated_workflow_path, "
        "dsl_path=dsl_path, out_id=out_id)" in instruction
    )
    assert "reconcile the receipt before any retry" in instruction
    assert "checkpoint_watch.suggested_directory" in instruction
    assert "checkpoint_watch.sample_data" in instruction
    assert "baseline_manifest_path" in instruction
    assert "previous_criteria" in instruction
    ledger = CheckpointEvaluations(tmp_path)
    runtime.checkpoint_evaluations = ledger
    criteria = {
        "recipe": "boxes",
        "rubric": "match by IoU",
        "sample_data": "/workspace/val.jsonl",
    }
    for key, path in [
        ("different", "/workspace/test.jsonl"),
        ("same", "/workspace/val.jsonl"),
        ("conflict", "/workspace/val.jsonl"),
    ]:
        ledger.watch(
            context.user_id,
            scope,
            project.project_id,
            project.cluster,
            key,
            "prior",
            "/workspace/" + key,
            {
                **criteria,
                "managed": True,
                "node_id": "old_eval",
                "sample_data": path,
                "rubric": "other" if key == "conflict" else criteria["rubric"],
            },
        )
        assert await read(
            {**fresh, "previous_criteria": criteria} if key == "same" else fresh
        )
    ledger.watch(
        context.user_id,
        scope,
        project.project_id,
        project.cluster,
        train.run_id,
        "train",
        "/workspace/chosen",
        {"managed": True, "node_id": "eval", "sample_data": "/workspace/val.jsonl"},
    )
    bound = {"directory": "/workspace/chosen"}

    async def terminal_args():
        env = await runtime.platform_sdk_context(
            scope, replace(context, x_cluster=project.cluster)
        )
        return {
            row["task_id"]: row["project_task_out_id_args"]
            for row in json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])
            if "project_task_out_id_args" in row
        }

    expected = await read(bound)
    assert expected and await terminal_args() == expected
    runtime._record_execution(
        store,
        train.model_copy(
            update={"state": "waiting_platform", "platform_task_id": "123"}
        ),
    )
    assert await read(bound) == {}
    assert await terminal_args() == {}


@pytest.mark.parametrize("case", ["valid", "no_eval", "test", "unmanaged", "no_ledger"])
async def test_train_context_requires_approved_validation_watch(
    evaluation_project, case, tmp_path, monkeypatch
):
    runtime, context, project, store = evaluation_project
    if case == "no_eval":
        tasks = tuple(t for t in project.plan.tasks if t.id != "select")
        plan = project.plan.model_copy(update={"tasks": tasks})
        project = project.model_copy(update={"plan": plan})
        monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    scope = project.conversation_id
    train = runtime._plan_attempt(store.load_snapshot(), project, "train")
    request = CheckpointEvalWatch(
        operation="watch",
        training_run=train.run_id,
        training_node="train",
        directory="/workspace/new-train",
        node_id="eval",
        recipe="exact",
        rubric="Exact",
        gpu_product="NVIDIA-H20",
        sample_data="/workspace/test.jsonl"
        if case == "test"
        else "/workspace/val.jsonl",
    )
    if case in {"test", "no_eval"}:
        with pytest.raises(ValueError, match="validation artifact|approved plan"):
            await runtime.configure_checkpoint_watch(scope, context, request)
    elif case == "valid":
        assert (
            await runtime.configure_checkpoint_watch(scope, context, request) == "eval"
        )
    if case != "no_ledger":
        ledger = CheckpointEvaluations(tmp_path)
        runtime.checkpoint_evaluations = ledger
        ledger.watch(
            context.user_id,
            scope,
            project.project_id,
            project.cluster,
            train.run_id,
            "train",
            request.directory,
            {
                "managed": case != "unmanaged",
                "node_id": "eval",
                "sample_data": request.sample_data,
            },
        )
    environment = await runtime.platform_sdk_context(scope, context)
    entries = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    entry = next(row for row in entries if row["task_id"] == "train")
    assert environment["PYROMIND_EVAL_SUBAGENT_ONLY"] == "1"
    assert entry["requires_checkpoint_watch"] is True
    assert entry["checkpoint_directory"] == (
        request.directory if case == "valid" else None
    )
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval", "sdk_query", "terminal"),
        )
    )
    scope_result = await runtime.platform_sdk_read_scope(
        scope, context, "sdk_query", "context", None
    )
    task_row = next(
        row for row in scope_result["executions"] if row["task_id"] == "train"
    )
    watch = task_row.get("checkpoint_watch", {})
    assert watch.get("directory") == entry["checkpoint_directory"]
    assert "suggested_directory" not in watch  # This attempt already finished.


@pytest.mark.parametrize(
    ("sample_data", "accepted"),
    [
        ("/workspace/actual/val.jsonl", True),
        ("/workspace/planned/val.jsonl", False),
        ("/workspace/test.jsonl", False),
    ],
)
async def test_watch_and_train_share_resolved_dataset_outputs(
    evaluation_project, sample_data, accepted, tmp_path, monkeypatch
):
    runtime, context, project, store = evaluation_project
    tasks = tuple(
        task.model_copy(
            update={
                "training_data": TrainingDataSpec(
                    splits={
                        "train": "/workspace/train.jsonl",
                        "val": "/workspace/planned/val.jsonl",
                        "test": "/workspace/test.jsonl",
                    },
                    train_fields={"messages_field": "messages"},
                    split_unit="record",
                )
            }
        )
        if task.id == "train"
        else task
        for task in project.plan.tasks
    )
    project = project.model_copy(
        update={"plan": project.plan.model_copy(update={"tasks": tasks})}
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    scope = project.conversation_id
    snapshot = store.load_snapshot()
    data = runtime._plan_attempt(snapshot, project, "data")
    runtime._record_execution(
        store,
        data.model_copy(
            update={
                "report_state": "registering",
                "execution_outputs": {"val": "/workspace/actual/val.jsonl"},
            }
        ),
    )
    train = runtime._plan_attempt(snapshot, project, "train")
    request = CheckpointEvalWatch(
        operation="watch",
        training_run=train.run_id,
        training_node="train",
        node_id="eval",
        directory="/workspace/train-attempt",
        recipe="exact",
        rubric="Exact",
        gpu_product="NVIDIA-H20",
        sample_data=sample_data,
    )
    if accepted:
        assert (
            await runtime.configure_checkpoint_watch(scope, context, request) == "eval"
        )
    else:
        with pytest.raises(ValueError, match="approved Train validation artifact"):
            await runtime.configure_checkpoint_watch(scope, context, request)

    ledger = CheckpointEvaluations(tmp_path)
    runtime.checkpoint_evaluations = ledger
    ledger.watch(
        context.user_id,
        scope,
        project.project_id,
        project.cluster,
        train.run_id,
        "train",
        request.directory,
        {"managed": True, "node_id": "eval", "sample_data": sample_data},
    )
    entries = json.loads(
        (await runtime.platform_sdk_context(scope, context))[
            "PYROMIND_PROJECT_EXECUTIONS"
        ]
    )
    entry = next(row for row in entries if row["task_id"] == "train")
    assert entry["training_data"]["splits"]["val"] == "/workspace/actual/val.jsonl"
    assert entry["checkpoint_directory"] == (request.directory if accepted else None)


@pytest.mark.parametrize("changed", [False, True])
async def test_plan_write_rejects_unreadable_goal_before_file_is_changed(
    evaluation_project, changed
):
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


@pytest.mark.parametrize(
    "changed", [None, "recipe", "rubric", "layout", "kind", "unmanaged"]
)
async def test_checkpoint_submit_rejects_protocol_drift_before_creation(
    evaluation_project, changed, tmp_path
):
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
        {**frozen, "managed": changed != "unmanaged"},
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
    if changed in {"recipe", "rubric", "layout"}:
        values[changed] = "single-turn" if changed == "layout" else "changed"
    elif changed == "kind":
        values["kind"] = "test"
    request = CheckpointEvalRequest.model_validate(values)
    if changed:
        reason = {
            "kind": "every checkpoint",
            "unmanaged": "managed checkpoint Watch",
        }.get(changed, "frozen Watch")
        with pytest.raises(ValueError, match=reason):
            await runtime.validate_native_evaluation_submission(
                project.conversation_id, context, request
            )
    else:
        [watch] = ledger.watches(context.user_id, project.cluster)
        ledger.remember_watch_steps(watch, {8})
        ledger.register(
            owner=context.user_id,
            conversation=project.conversation_id,
            project=project.project_id,
            route=project.cluster,
            training_run=train.run_id,
            node="eval",
            checkpoint=values["checkpoint"],
            step=8,
            kind="checkpoint",
            attempt=1,
            config={**values, "node_id": "eval"},
        )
        await runtime.validate_native_evaluation_submission(
            project.conversation_id, context, request
        )
    attempts = ledger.attempts(
        context.user_id, project.conversation_id, project.project_id, project.cluster
    )
    assert len(attempts) == (0 if changed else 1)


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


@pytest.mark.parametrize("platform_status", ["pending", "running", "failed"])
async def test_checkpoint_submission_projects_legacy_preparing_from_platform_status(
    evaluation_project, monkeypatch, platform_status
):
    from pyromind_runtime.domain.events import ProductEvent

    runtime, context, project, store = evaluation_project
    train = runtime._plan_attempt(store.load_snapshot(), project, "train")
    runtime.register_external_task(
        project.conversation_id,
        {
            "task_id": "accepted-training",
            "kind": "workflow_run",
            "status": platform_status,
        },
    )
    legacy = train.model_copy(
        update={
            "state": "preparing",
            "platform_task_id": "accepted-training",
            "platform_task_ids": ("accepted-training",),
            "report_state": "not_started",
            "execution_outputs": {},
            "delivery_outputs": {},
        }
    )
    store.append(
        ProductEvent(
            conversation_id=project.conversation_id,
            type="experiment_execution.changed",
            payload={"execution": legacy.model_dump(mode="json")},
        )
    )
    checkpoint = "/workspace/train/checkpoint-8"
    model = checkpoint + "/merged"
    monkeypatch.setattr(
        runtime,
        "_submission_checkpoint_models",
        AsyncMock(return_value={(checkpoint, model, 8)}),
    )
    request = CheckpointEvalRequest(
        training_run=train.run_id,
        node_id="select",
        step=8,
        checkpoint=checkpoint,
        model_path=model,
        sample_data="/workspace/val.jsonl",
        recipe="exact",
        rubric="Exact match",
        gpu_product="NVIDIA-H20",
    )
    if platform_status == "failed":
        with pytest.raises(ValueError, match="approved training output"):
            await runtime.validate_native_evaluation_submission(
                project.conversation_id, context, request
            )
    else:
        await runtime.validate_native_evaluation_submission(
            project.conversation_id, context, request
        )
        with pytest.raises(ValueError, match="approved training output"):
            await runtime.validate_native_evaluation_submission(
                project.conversation_id,
                context,
                request.model_copy(
                    update={"model_path": "/workspace/unrelated/merged"}
                ),
            )


async def test_recording_accepted_training_does_not_stay_preparing(evaluation_project):
    runtime, context, project, store = evaluation_project
    train = runtime._plan_attempt(store.load_snapshot(), project, "train")
    runtime.register_external_task(
        project.conversation_id,
        {
            "task_id": "accepted-training",
            "kind": "workflow_run",
            "status": "running",
        },
    )
    runtime._record_execution(
        store,
        train.model_copy(
            update={
                "state": "preparing",
                "platform_task_id": "accepted-training",
                "platform_task_ids": ("accepted-training",),
            }
        ),
    )
    assert (
        runtime._plan_attempt(store.load_snapshot(), project, "train").state
        == "waiting_platform"
    )
    # A fresh ledger projection must not regress a known platform execution.
    runtime._record_execution(store, train.model_copy(update={"state": "preparing"}))
    assert (
        runtime._plan_attempt(store.load_snapshot(), project, "train").state
        == "waiting_platform"
    )


@pytest.mark.parametrize("producer", ["train", "train_rl"])
async def test_shared_eval_stage_binds_submission_and_receipt_to_current_producer(
    evaluation_project, monkeypatch, producer
):
    runtime, context, project, store = evaluation_project
    data, train, select, control = project.plan.tasks
    select = select.model_copy(
        update={
            "kind": "analysis",
            "inputs": (
                select.inputs[0].model_copy(update={"name": "candidate_checkpoints"}),
                select.inputs[1],
            ),
        }
    )
    rl = train.model_copy(update={"id": "train_rl"})
    select_rl = select.model_copy(
        update={
            "id": "select_rl",
            "inputs": (
                select.inputs[0].model_copy(update={"task_id": rl.id}),
                select.inputs[1],
            ),
        }
    )
    tasks = (data, train, select, rl, select_rl, control)
    project = project.model_copy(
        update={"plan": project.plan.model_copy(update={"tasks": tasks})}
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    if producer == rl.id:
        run = runtime._ensure_plan_attempt(store, project, rl.id)
        runtime._record_execution(
            store,
            run.model_copy(
                update={
                    "state": "succeeded",
                    "report_state": "ready",
                    "execution_outputs": {"checkpoints": "/workspace/train_rl"},
                }
            ),
        )
    snapshot = store.load_snapshot()
    run = runtime._plan_attempt(snapshot, project, producer)
    target, wrong = (select, select_rl) if producer == train.id else (select_rl, select)
    checkpoint = f"/workspace/{producer}/checkpoint-8"
    request = CheckpointEvalRequest(
        node_id="eval",
        training_run=run.run_id,
        step=8,
        checkpoint=checkpoint,
        model_path=checkpoint + "/merged",
        recipe="exact",
        rubric="Exact",
        sample_data="/workspace/val.jsonl",
        gpu_product="NVIDIA-H20",
    )
    submit = runtime.validate_native_evaluation_submission
    await submit(project.conversation_id, context, request)
    for change in (
        {"node_id": wrong.id},
        {"training_run": "old-attempt"},
        {"sample_data": "/workspace/test.jsonl"},
    ):
        with pytest.raises(ValueError):
            await submit(
                project.conversation_id, context, request.model_copy(update=change)
            )

    identity = {
        "run_id": 42,
        "training_run": run.run_id,
        "stage": request.node_id,
        "step": request.step,
        "checkpoint": checkpoint,
        "model_path": request.model_path,
    }
    row = {
        "id": "saved",
        "kind": "checkpoint",
        "node": request.node_id,
        "checkpoint": checkpoint,
        "step": request.step,
        "training_run": run.run_id,
        "config": request.model_dump(),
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
    assert completed_model_evaluations(
        project, store.preparation_policy(), snapshot, [row]
    ) == {target.id: row}


async def test_compact_plan_update_preserves_approved_definition_and_other_tasks(
    evaluation_project,
    monkeypatch,
):
    runtime, context, project, store = evaluation_project
    context = replace(context, profile_id="echomind")
    monkeypatch.setattr(runtime, "_authorized_store", AsyncMock(return_value=store))
    header = dict(
        project_id=project.project_id,
        conversation_id=project.conversation_id,
        plan_sequence=project.plan_sequence,
    )
    original = {
        "plan": project.plan.model_dump(mode="json"),
        "runtime": {
            **header,
            "tasks": {
                "train": {"attempt": 1, "business_status": "completed"},
                "select": {
                    "attempt": 1,
                    "business_status": "pending",
                    "verified_outputs": {"a": "/workspace/a"},
                },
            },
        },
    }
    patch: dict = dict(
        project_id=project.project_id,
        plan_sequence=project.plan_sequence,
        task_id="select",
        attempt=1,
        changes={
            "business_status": "in_progress",
            "verified_outputs": {"b": "/workspace/b"},
        },
    )
    initial = await runtime.patch_workflow_plan(
        project.conversation_id, context, "", patch
    )
    await runtime.validate_workflow_plan(project.conversation_id, context, initial)
    await runtime.validate_plan_content(project.conversation_id, initial, context)
    assert json.loads(initial) == {
        "runtime": {**header, "tasks": {"select": {**patch["changes"], "attempt": 1}}}
    }
    text = await runtime.patch_workflow_plan(
        project.conversation_id, context, json.dumps(original), patch
    )
    await runtime.validate_workflow_plan(project.conversation_id, context, text)
    await runtime.validate_plan_content(project.conversation_id, text, context)
    merged = json.loads(text)
    assert merged["plan"] == original["plan"]
    tasks = merged["runtime"]["tasks"]
    assert tasks["train"] == original["runtime"]["tasks"]["train"]
    assert tasks["select"]["verified_outputs"] == {
        "a": "/workspace/a",
        "b": "/workspace/b",
    }
    assert tasks["select"]["business_status"] == "in_progress"
    for change in (
        {"attempt": 2},
        {"attempt": True},
        {"task_id": "other"},
        {"changes": {"goal": "unapproved"}},
        {"plan_sequence": project.plan_sequence + 1},
        {"project_id": "foreign"},
    ):
        with pytest.raises(ValueError):
            await runtime.patch_workflow_plan(
                project.conversation_id, context, text, {**patch, **change}
            )
    tasks["select"]["platform_task_id"] = "pending_submission"
    updated = await runtime.patch_workflow_plan(
        project.conversation_id,
        context,
        json.dumps(merged),
        {**patch, "changes": {"actual_platform_task_id": "first"}},
    )
    with pytest.raises(ValueError, match="Conflicting"):
        await runtime.patch_workflow_plan(
            project.conversation_id,
            context,
            updated,
            {**patch, "changes": {"platform_task_id": "other"}},
        )
    tasks["select"]["platform_task_id"] = "old"
    with pytest.raises(ValueError, match="conflicting"):
        await runtime.patch_workflow_plan(
            project.conversation_id,
            context,
            json.dumps(merged),
            {**patch, "changes": {"platform_task_id": "other"}},
        )
