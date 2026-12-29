"""Bind SDK execution evidence without invoking a platform submission path."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pyromind_sdk.client.workflow import DslConverter

from pyromind_common.platform.credentials import materialize_runtime_environment
from pyromind_common.platform.llm_config import (
    dataflow_command_node,
    dataflow_llm_config,
)
from pyromind_common.platform.preparation import (
    LocalFiles,
    StagingDirectory,
    prepare_pipeline,
)
from pyromind_common.platform.recipe import (
    RecipeAsset,
    compose_recipe,
    read_prepared_dataset_recipe,
)
from pyromind_common.platform.scene_options import PipelineOptions
from pyromind_runtime.application.consolidation_evidence import (
    ConsolidationEvidence,
    ConsolidationStageEvidence,
    consolidation_definition_sha256,
    successful_dataset_recipe_runs,
)
from pyromind_runtime.application.plan_execution import (
    DATASET_STUDIO_REOPENED,
    plan_executions,
)
from pyromind_runtime.application.sdk_execution_metadata import (
    _verify_replay_command,
    bind_sdk_execution_metadata,
)
from pyromind_runtime.application.sdk_workflow_archive import SdkWorkflowArchive
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.events import ProductEvent, ProductEventType
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    TaskCorrelation,
)
from pyromind_runtime.domain.versions import (
    SaveVersion,
    SnapshotSource,
    VersionToolRequest,
)
from pyromind_runtime.domain.workflow_execution import (
    DATASET_COMMAND_TEMPLATE_MAX_LENGTH,
    DatasetRecipeReceipt,
)
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore

from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_sdk_task_callbacks import sdk_project_runtime as sdk_project_runtime
from .test_version_integration import version_runtime as version_runtime


@pytest.fixture
def sdk_recipe_factory(tmp_path, monkeypatch):
    root = tmp_path / "recipe-inputs"
    root.mkdir()
    for name in ("pipeline.py", "export.py"):
        (root / name).write_text("print('recipe')\n")
    monkeypatch.setenv(
        "PYROMIND_DATAFLOW_PROFILES",
        json.dumps(
            {
                "text": {
                    "DF_API_KEY": "sdk-test-model-secret",
                    "DF_API_URL": "https://model.test/v1/chat/completions",
                    "DF_MODEL_NAME": "model",
                }
            }
        ),
    )

    def prepare(
        task_id="123",
        parent=None,
        output_root="/workspace/jobs",
        message_media: Literal["inline", "top_level"] = "inline",
        source_fields: dict[str, str] | None = None,
    ):
        staging = StagingDirectory(tmp_path / task_id, f"{output_root}/{task_id}")
        run_id = uuid4()
        staged = prepare_pipeline(
            PipelineOptions(
                script_path="pipeline.py",
                sft_export_script_path="export.py",
                input_path=f"/workspace/batch-{task_id}.jsonl",
                replay_of_task_id=parent,
                model_profile="text",
            ),
            files=LocalFiles(root),
            staging=staging,
            runtime_dir=(
                Path(__file__).resolve().parents[2]
                / ".agents/skills/data-processing/scripts/preparation"
            ),
            run_id=run_id,
            message_media=message_media,
            source_fields=source_fields,
        )
        graph = DslConverter().from_python(staged.dsl, name=staged.name)
        graph["id"] = str(run_id)
        recipe = json.loads((staging.local / "dataset-recipe.json").read_text())
        assert recipe["uses_labeling_gateway"] is True
        return {"task_id": task_id, "workflow": graph, "dataset_recipe": recipe}

    return prepare


@pytest.fixture
def sdk_recipe_metadata(sdk_recipe_factory):
    return sdk_recipe_factory()


async def test_restore_large_dataset_recipe_binds_successful_task_output(
    sdk_project_runtime, version_runtime, sdk_recipe_metadata
):
    runtime, context, project = sdk_project_runtime
    runtime.versions = version_runtime[0].versions
    scope = project.conversation_id
    store = runtime._store(scope)
    workflow = sdk_recipe_metadata["workflow"]
    _, config = dataflow_command_node(workflow)
    # An embedded script occurs in both the declaration and its rendered command.
    config["command"] = config["command"].replace(
        "set -eu", "set -eu # " + "x" * 55_000
    )
    recipe = read_prepared_dataset_recipe(config["command"])
    assert recipe is not None and len(recipe.command_template) > 55_000
    env = await runtime.platform_sdk_context(scope, context)
    address = json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])[0]["out_ids"]
    await runtime.deliver_external_task_status(
        scope,
        task_id="123",
        status="Succeeded",
        trusted_platform=True,
        auto_run=False,
        correlation=store.resolve_task_correlation(address["data_preparation"]),
    )
    assert store.load_snapshot().external_tasks[0].output_dir is None
    reader = AsyncMock(return_value=materialize_runtime_environment(workflow))
    archive = SdkWorkflowArchive(
        reader, runtime.versions, runtime.register_external_task
    )
    runtime._sdk_workflow_archive = archive
    await runtime.get_snapshot(scope, replace(context, cookie="session=owner"))
    await asyncio.gather(*tuple(archive._workers.values()))
    task = store.load_snapshot().external_tasks[0]
    assert task.status == "succeeded" and task.output_dir == recipe.output_directory
    saved = store.load_workflow_execution_requests()["sdk:123"]
    assert saved.dataset_recipe and saved.dataset_recipe.command_template == (
        recipe.command_template
    )
    assert not version_runtime[1].submissions


def test_dataset_template_limit_is_checked_before_submission(sdk_recipe_metadata):
    _, config = dataflow_command_node(sdk_recipe_metadata["workflow"])
    template = sdk_recipe_metadata["dataset_recipe"]["command_template"]
    pad = "x" * (DATASET_COMMAND_TEMPLATE_MAX_LENGTH - len(template))
    command = config["command"].replace("set -eu", "set -eu" + pad)
    recipe = read_prepared_dataset_recipe(command)
    assert recipe is not None
    DatasetRecipeReceipt.model_validate(recipe.model_dump())
    with pytest.raises(ValueError, match="does not match"):
        read_prepared_dataset_recipe(command + "x")
    with pytest.raises(ValueError, match="template"):
        read_prepared_dataset_recipe(command.replace(pad, pad + "x"))


@pytest.mark.parametrize(
    "validation_turn", ["submission", "repair", "unrelated_repair", "reopened"]
)
async def test_dataset_registration_recovers_only_the_validated_studio_task(
    sdk_project_runtime, sdk_recipe_factory, monkeypatch, validation_turn
):
    runtime, context, active_project = sdk_project_runtime
    task = {
        "id": "label",
        "stage_id": "dataset",
        "kind": "clean_label",
        "name": "Dataset",
    }
    project = ProjectView.model_validate(
        {
            **active_project.model_dump(),
            "plan": {
                "stages": [{"id": "dataset", "kind": "dataset", "name": "Dataset"}],
                "tasks": [task],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    monkeypatch.setattr(runtime._preparations.store, "project", lambda _owner: project)
    scope = project.conversation_id
    store = runtime._store(scope)
    reopened = validation_turn == "reopened"
    attempt = 2 if validation_turn in {"repair", "unrelated_repair"} else 1
    pending = {**task, "attempt": attempt, "business_status": "in_progress"}
    rows = [pending] if reopened else [{**pending, "platform_task_id": 123}]
    (run,) = plan_executions(project, [pending])
    requirement_origin = "callback:requirement:repair-dataset:succeeded:request"
    if reopened:
        run = run.model_copy(update={"blockers": (DATASET_STUDIO_REOPENED,)})
        store.append(
            ProductEvent(
                conversation_id=scope,
                type="task.queued",
                payload={
                    "task_id": "requirement:repair-dataset",
                    "kind": "requirement",
                    "origin_turn_id": "user-repair-request",
                },
            )
        )
        store.append(
            ProductEvent(
                conversation_id=scope,
                type="status.changed",
                task_id="requirement:repair-dataset",
                run_id=requirement_origin,
                payload={"status": "running"},
            )
        )
    runtime._record_execution(store, run)
    origin = "dataset-turn"
    command = runtime._continuation_id(project, run.task_id, attempt)
    store.append(
        ProductEvent(
            conversation_id=scope,
            type="status.changed",
            task_id=command,
            run_id=origin,
            payload={"status": "running"},
        )
    )
    validation_origin = requirement_origin if reopened else origin
    if attempt > 1:
        previous = store.issue_task_correlation(
            TaskCorrelation(
                conversation_id=scope,
                task_kind="data_preparation",
                cluster=project.cluster,
                execution=ProjectTaskReference(
                    project_id=project.project_id,
                    task_id=(run.task_id if validation_turn == "repair" else "other"),
                    attempt=1,
                    plan_sequence=project.plan_sequence,
                ),
            )
        )
        runtime.register_external_task(
            scope,
            {
                "task_id": "122",
                "kind": "data_preparation",
                "status": "failed",
                "correlation": previous.model_dump(mode="json"),
            },
        )
        validation_origin = "callback:122:failed:repair-turn"
    meta = sdk_recipe_factory(
        output_root=f"/workspace/.pyromind-agent/{scope}/public_data"
    )
    graph = {**meta["workflow"], "id": "validated-dataset-graph"}
    operation: JsonObject = {
        "operation_id": "dataset-validation",
        "name": "validate_workflow_dsl",
    }
    store.append(
        ProductEvent(
            conversation_id=scope,
            run_id=validation_origin,
            type="operation.started",
            payload=operation,
        )
    )
    store.append(
        ProductEvent(
            conversation_id=scope,
            run_id=validation_origin,
            type="operation.completed",
            payload={
                **operation,
                "details": {
                    "valid": True,
                    "workflow_id": graph["id"],
                    "raw_response": {"data": {"workflow": graph}},
                },
            },
        )
    )
    accepted = materialize_runtime_environment(graph)
    if reopened:
        terminal: JsonObject = {
            "operation_id": "dataset-submission",
            "name": "terminal",
        }
        events: tuple[tuple[ProductEventType, JsonObject], ...] = (
            ("operation.started", terminal),
            (
                "operation.completed",
                {
                    **terminal,
                    "output": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "task_id": "123",
                                    "status": "Pending",
                                    "plan_task_id": run.task_id,
                                    "attempt": attempt,
                                }
                            ),
                        }
                    ],
                },
            ),
        )
        for event_type, payload in events:
            store.append(
                ProductEvent(
                    conversation_id=scope,
                    run_id=origin,
                    type=event_type,
                    payload=payload,
                )
            )
    wrong_graph = deepcopy(accepted)
    dataflow_command_node(wrong_graph)[1]["memory"] = 12345
    reader = AsyncMock(side_effect=[wrong_graph, accepted])
    monkeypatch.setattr(runtime, "_accepted_workflow_reader", reader)
    context = replace(context, x_cluster=project.cluster)
    if reopened:
        snapshot = store.load_snapshot()
        assert (
            snapshot.task_runs[requirement_origin].seq < snapshot.task_runs[origin].seq
        )
        assert (
            runtime._dataset_terminal_receipt(
                snapshot,
                {origin: snapshot.task_runs[origin].seq},
                ProjectTaskReference(
                    project_id=project.project_id,
                    plan_sequence=project.plan_sequence,
                    task_id=run.task_id,
                    attempt=attempt,
                ),
            )
            == "123"
        )

    async def recover():
        return await runtime._recover_dataset_submissions(
            store, store.load_snapshot(), project, rows, context
        )

    assert not await recover()
    assert all(item.task_id != "123" for item in store.load_snapshot().external_tasks)
    if validation_turn == "unrelated_repair":
        reader.assert_not_awaited()
        return
    if reopened:
        reader.assert_awaited_once()
    assert await recover()
    assert not await recover()
    assert reader.await_count == 2
    snapshot = store.load_snapshot()
    external = next(item for item in snapshot.external_tasks if item.task_id == "123")
    assert external.task_id == "123" and external.status == "pending"
    assert store.verify_task_correlation(external.correlation)
    assert external.correlation.origin_run_id == origin
    assert runtime._plan_attempt(snapshot, project, "label").platform_task_id == "123"


async def test_recover_signed_dataset_retry_preserves_original_callback(
    sdk_project_runtime, sdk_recipe_factory, monkeypatch
):
    runtime, context, original = sdk_project_runtime
    project = ProjectView.model_validate(
        {
            **original.model_dump(),
            "plan": {
                "stages": [{"id": "dataset", "kind": "dataset", "name": "Dataset"}],
                "tasks": [
                    {
                        "id": "prepare",
                        "name": "Prepare",
                        "kind": "clean_label",
                        "stage_id": "dataset",
                        "requires_dataset_studio": True,
                    }
                ],
            },
        }
    )
    monkeypatch.setattr(runtime._preparations.store, "project", lambda _: project)
    scope = project.conversation_id
    store = runtime._store(scope)
    context = replace(context, x_cluster=project.cluster)
    (failed,) = plan_executions(
        project,
        [
            {
                "id": "prepare",
                "stage_id": "dataset",
                "attempt": 1,
                "business_status": "failed",
            }
        ],
    )
    runtime._record_execution(store, failed.with_platform_binding("122", ("122",)))
    parent = TaskCorrelation(
        conversation_id=scope,
        task_kind="data_preparation",
        cluster=project.cluster,
        execution=ProjectTaskReference(
            project_id=project.project_id,
            plan_sequence=project.plan_sequence,
            task_id="prepare",
            attempt=1,
        ),
    )
    origin = "callback:122:failed:repair"
    retry = parent.model_copy(update={"execution": None, "origin_run_id": origin})
    for task_id, status, address in (
        ("122", "failed", parent),
        ("123", "succeeded", retry),
    ):
        runtime.register_external_task(
            scope,
            {
                "task_id": task_id,
                "kind": "data_preparation",
                "status": status,
                "correlation": store.issue_task_correlation(address).model_dump(
                    mode="json"
                ),
            },
        )
    metadata = sdk_recipe_factory(
        output_root=f"/workspace/.pyromind-agent/{scope}/public_data"
    )
    graph = {**metadata["workflow"], "id": "dataset-repair"}
    graph_validation: JsonObject = {
        "operation_id": "validate-repair",
        "name": "validate_workflow_dsl",
    }
    store.append(
        ProductEvent(
            conversation_id=scope,
            run_id=origin,
            type="operation.started",
            payload=graph_validation,
        )
    )
    store.append(
        ProductEvent(
            conversation_id=scope,
            run_id=origin,
            type="operation.completed",
            payload={
                **graph_validation,
                "details": {
                    "valid": True,
                    "workflow_id": graph["id"],
                    "raw_response": {"data": {"workflow": graph}},
                },
            },
        )
    )
    accepted = materialize_runtime_environment(graph)
    wrong = deepcopy(accepted)
    dataflow_command_node(wrong)[1]["memory"] = 12345
    reader = AsyncMock(side_effect=[wrong, accepted])
    monkeypatch.setattr(runtime, "_accepted_workflow_reader", reader)
    rows = [
        {
            "id": "prepare",
            "stage_id": "dataset",
            "attempt": 2,
            "platform_task_id": "123",
            "business_status": "completed",
        }
    ]
    original_callback = next(
        t for t in store.load_snapshot().external_tasks if t.task_id == "123"
    )

    async def recover():
        return await runtime._recover_dataset_submissions(
            store, store.load_snapshot(), project, rows, context
        )

    assert not await recover()
    assert (
        runtime._plan_attempt(store.load_snapshot(), project, "prepare").plan_attempt
        == 1
    )
    assert await recover()
    assert not await recover()
    snapshot = store.load_snapshot()
    current = runtime._plan_attempt(snapshot, project, "prepare")
    assert current.plan_attempt == 2 and current.platform_task_id == "123"
    assert any(
        run.platform_task_id == "122" and run.state == "failed"
        for run in snapshot.experiment_executions
    )
    recovered = runtime._dataset_studio_task(store, snapshot, project, current)
    assert (
        recovered is not None
        and recovered.output_dir == metadata["dataset_recipe"]["output_directory"]
    )
    assert recovered.correlation == original_callback.correlation
    assert reader.await_count == 2


async def _owned_task(runtime, context, kind="data_preparation"):
    environment = await runtime.platform_sdk_context("c", context)
    address = runtime._store("c").resolve_task_correlation(
        json.loads(environment["PYROMIND_TASK_CONTEXTS"])[kind]
    )
    await runtime.deliver_external_task_status(
        "c",
        task_id="123",
        status="Succeeded",
        correlation=address,
        trusted_platform=True,
        auto_run=False,
    )


def _create_storage_file(runtime, context, path: str) -> None:
    snapshots = runtime.versions.snapshots
    assert isinstance(snapshots, FileArtifactSnapshots)
    file = snapshots.path(path, context)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("{}\n")


async def test_sdk_recipe_binding_preserves_versions_and_consolidation_without_submit(
    version_runtime, sdk_recipe_metadata
):
    runtime, submission, context = version_runtime
    await _owned_task(runtime, context)
    project = runtime.versions.project("c", context)
    assert project is not None
    source_path = sdk_recipe_metadata["dataset_recipe"]["source_path"]
    _create_storage_file(runtime, context, source_path)
    review = runtime.versions.save(
        project,
        "review-export",
        SaveVersion(
            kind="annotation",
            logical_key="review-export",
            source=SnapshotSource(storage_ref=source_path),
        ),
        context,
    )
    request = VersionToolRequest(
        action="bind_execution_metadata", arguments=sdk_recipe_metadata
    )
    result = await runtime.version_call("c", request, "metadata", context)
    assert result["dataset_recipe_recorded"] is True
    assert result["status"] == "metadata_bound"
    store = runtime._store("c")
    receipt = store.load_workflow_execution_requests()["sdk:123"]
    assert receipt.dataset_recipe is not None
    assert receipt.input_versions == {"source_batch": review.id}
    assert receipt.dataset_recipe.uses_labeling_gateway is True
    assert dataflow_llm_config(receipt.workflow) is not None
    assert 'export DF_API_KEY="$param"' not in receipt.dataset_recipe.command_template
    stage = ConsolidationStageEvidence(
        task_id="123",
        source="workflow_execution_request",
        definition_sha256=consolidation_definition_sha256(receipt.workflow),
        revision=receipt.revision,
    )
    evidence = ConsolidationEvidence(
        conversation_id="c", dataset=stage, train=stage, eval=stage
    )
    assert successful_dataset_recipe_runs(store, evidence) == [receipt]
    before = runtime.versions.store.list_versions(project.id)
    assert await runtime.version_call("c", request, "metadata-again", context) == result
    assert runtime.versions.store.list_versions(project.id) == before
    assert submission.submissions == []
    assert all(
        b"sdk-test-model-secret" not in path.read_bytes()
        for path in store.directory.rglob("*")
        if path.is_file()
    )
    task = store.load_snapshot().external_tasks[0]
    assert task.correlation == receipt.correlation and task.status == "succeeded"
    assert task.output_dir == receipt.dataset_recipe.output_directory


@pytest.mark.parametrize("platform_archive", [False, True])
async def test_sdk_scoring_node_resolves_registered_directory(
    version_runtime, platform_archive
):
    runtime, _, context = version_runtime
    context = replace(context, x_cluster="cluster-a")
    await _owned_task(runtime, context, "evaluation")
    workflow = {
        "nodes": [
            {
                "id": "inference",
                "data": {
                    "nodeType": "VLLMInference",
                    "config": {"model_path": "/workspace/models/checkpoint"},
                },
            },
            {
                "id": "scorer",
                "node_code": "node-score",
                "data": {
                    "nodeType": "CustomCommandCPUNode",
                    "config": {
                        "command": "python3 /workspace/scripts/evaluate_inference.py "
                        "--model-reference /workspace/models/checkpoint "
                        "--dataset-path /workspace/data/eval.jsonl "
                        '--endpoint "$param" --output-dir /workspace/results/eval'
                    },
                },
            },
        ],
        "edges": [
            {
                "source": "inference",
                "sourceHandle": "endpoint",
                "target": "scorer",
                "targetHandle": "param",
            }
        ],
    }
    project = runtime.versions.project("c", context)
    assert project is not None
    _create_storage_file(runtime, context, "/models/checkpoint")
    checkpoint = runtime.versions.save(
        project,
        "checkpoint",
        SaveVersion(
            kind="model",
            logical_key="checkpoint",
            source=SnapshotSource(storage_ref="/models/checkpoint"),
        ),
        context,
    )
    metadata = {"task_id": "123", "workflow": workflow}
    if platform_archive:
        bind_sdk_execution_metadata(
            runtime._store("c"),
            runtime.versions,
            metadata,
            context,
            platform_archive=True,
        )
    else:
        result = await runtime.version_call(
            "c",
            VersionToolRequest(action="bind_execution_metadata", arguments=metadata),
            "metadata",
            context,
        )
        assert result["status"] == "metadata_bound"
    receipt = runtime._store("c").load_workflow_execution_requests()["sdk:123"]
    assert receipt.evaluation_node_code == "node-score"
    assert receipt.input_versions == {"model": checkpoint.id}
    registration = await runtime.get_evaluation_registration(
        "c", context, task_id="123", node_code="node-score"
    )
    assert registration is not None
    assert registration.result_dir == "/workspace/results/eval"
    for task, node, cluster in (
        ("123", "scorer", "cluster-a"),
        ("123", "inference", "cluster-a"),
        ("999", "node-score", "cluster-a"),
        ("123", "node-score", "cluster-b"),
    ):
        assert (
            await runtime.get_evaluation_registration(
                "c", replace(context, x_cluster=cluster), task_id=task, node_code=node
            )
            is None
        )
    with pytest.raises(PermissionError):
        await runtime.get_evaluation_registration(
            "c",
            replace(context, user_id="other"),
            task_id="123",
            node_code="node-score",
        )


async def test_sdk_training_records_only_unambiguous_consumed_dataset_versions(
    version_runtime,
):
    runtime, _, context = version_runtime
    await _owned_task(runtime, context, "workflow_run")
    project = runtime.versions.project("c", context)
    assert project is not None

    def save(name: str, path: str):
        _create_storage_file(runtime, context, path)
        return runtime.versions.save(
            project,
            name,
            SaveVersion(
                kind="dataset",
                logical_key=name,
                source=SnapshotSource(storage_ref=path),
            ),
            context,
        )

    train = save("train", "/data/train.jsonl")
    save("val-a", "/data/val.jsonl")
    save("val-b", "/workspace/data/val.jsonl")
    workflow = {
        "nodes": [
            {
                "id": "training",
                "data": {"nodeType": "ModelTrainSFTNode", "config": {}},
            },
            {
                "id": "builder",
                "data": {
                    "nodeType": "DatasetConfigBuilderNode",
                    "config": {"val_data_path": "/workspace/data/val.jsonl"},
                },
            },
            {
                "id": "path",
                "data": {
                    "nodeType": "PathJoinNode",
                    "config": {
                        "base_path": "/workspace/",
                        "subpath": "data/train.jsonl",
                    },
                },
            },
        ],
        "edges": [
            {
                "source": "path",
                "sourceHandle": "joined_path",
                "target": "builder",
                "targetHandle": "train_data_path",
            },
            {
                "source": "builder",
                "sourceHandle": "dataset_config",
                "target": "training",
                "targetHandle": "dataset_config",
            },
        ],
    }
    await runtime.version_call(
        "c",
        VersionToolRequest(
            action="bind_execution_metadata",
            arguments={"task_id": "123", "workflow": workflow},
        ),
        "metadata",
        context,
    )
    receipt = runtime._store("c").load_workflow_execution_requests()["sdk:123"]
    assert receipt.workflow == workflow
    assert receipt.input_versions == {"training.train_data_path": train.id}
    run = runtime.versions.store.list_runs(project.id)[0]
    assert run.spec.inputs["training.train_data_path"] == train.id
    assert "training.val_data_path" not in run.spec.inputs


@pytest.mark.parametrize("owned", [False, True])
async def test_sdk_metadata_requires_confirmed_owned_task(
    version_runtime, sdk_recipe_metadata, owned
):
    runtime, submission, context = version_runtime
    if owned:
        await _owned_task(runtime, context)
        context = replace(context, user_id="other")
    with pytest.raises(PermissionError):
        await runtime.version_call(
            "c",
            VersionToolRequest(
                action="bind_execution_metadata", arguments=sdk_recipe_metadata
            ),
            "metadata",
            context,
        )
    assert runtime._store("c").load_workflow_execution_requests() == {}
    assert submission.submissions == []


@pytest.mark.parametrize("change", ["facts", "credentials", "asset", "replay"])
async def test_sdk_metadata_rejects_changes_credentials_and_foreign_recipe_evidence(
    version_runtime, sdk_recipe_metadata, change
):
    runtime, submission, context = version_runtime
    await _owned_task(runtime, context)
    if change == "facts":
        await runtime.version_call(
            "c",
            VersionToolRequest(
                action="bind_execution_metadata", arguments=sdk_recipe_metadata
            ),
            "metadata",
            context,
        )
    changed = deepcopy(sdk_recipe_metadata)
    if change == "facts":
        changed["workflow"]["name"] = "different-execution"
    elif change == "credentials":
        dataflow_command_node(changed["workflow"])[1]["command"] = (
            "export DF_API_KEY=must-not-persist"
        )
    elif change == "asset":
        changed["dataset_recipe"]["assets"][0]["path"] = (
            "/workspace/foreign/recipe-assets/pipeline.py"
        )
    else:
        changed["dataset_recipe"]["replay_of_task_id"] = "999"
    with pytest.raises(ValueError):
        await runtime.version_call(
            "c",
            VersionToolRequest(action="bind_execution_metadata", arguments=changed),
            "metadata",
            context,
        )
    assert submission.submissions == []


async def test_sdk_metadata_retries_metadata_failure_without_a_second_submit(
    version_runtime, sdk_recipe_metadata, monkeypatch
):
    runtime, submission, context = version_runtime
    await _owned_task(runtime, context)
    save = FileProductStore.save_workflow_execution_request

    def unavailable(*args, **kwargs):
        raise OSError("metadata unavailable")

    request = VersionToolRequest(
        action="bind_execution_metadata", arguments=sdk_recipe_metadata
    )
    monkeypatch.setattr(
        FileProductStore, "save_workflow_execution_request", unavailable
    )
    with pytest.raises(OSError, match="metadata unavailable"):
        await runtime.version_call("c", request, "metadata", context)
    monkeypatch.setattr(FileProductStore, "save_workflow_execution_request", save)
    result = await runtime.version_call("c", request, "metadata", context)
    assert result["status"] == "metadata_bound"
    assert submission.submissions == []


@pytest.mark.parametrize("foreign", [False, True])
async def test_sdk_metadata_checks_signed_project_task_and_attempt(
    sdk_project_runtime, version_runtime, sdk_recipe_metadata, foreign
):
    runtime, context, project = sdk_project_runtime
    runtime.versions = version_runtime[0].versions
    scope = project.conversation_id
    environment = await runtime.platform_sdk_context(scope, context)
    execution = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])[0]
    address = runtime._store(scope).resolve_task_correlation(
        execution["out_ids"]["data_preparation"]
    )
    assert address.execution is not None
    if foreign:
        address = runtime._store(scope).issue_task_correlation(
            address.model_copy(
                update={
                    "execution": address.execution.model_copy(
                        update={"project_id": "foreign-project"}
                    )
                }
            )
        )
    await runtime.deliver_external_task_status(
        scope,
        task_id="123",
        status="Succeeded",
        correlation=address,
        trusted_platform=True,
        auto_run=False,
    )
    request = VersionToolRequest(
        action="bind_execution_metadata", arguments=sdk_recipe_metadata
    )
    if foreign:
        with pytest.raises(PermissionError, match="Project/task/attempt"):
            await runtime.version_call(scope, request, "metadata", context)
    else:
        result = await runtime.version_call(scope, request, "metadata", context)
        assert result["dataset_recipe_recorded"] is True


@pytest.mark.parametrize("verify_prepared_manifest", [False, True])
def test_independent_replay_accepts_frozen_recipe_with_prepare(
    verify_prepared_manifest,
):
    roles = ("pipeline", "prepare", "export", "verifier")
    receipt, command = compose_recipe(
        input_path="/workspace/batch.jsonl",
        output_dir="/workspace/jobs/121",
        assets=tuple(
            RecipeAsset(
                role=role, path=f"/workspace/jobs/121/{role}.py", sha256="1" * 64
            )
            for role in roles
        ),
        dataflow_command="python pipeline.py",
        llm_env={},
        fixed_validation_path=None,
        replay_of_task_id="120",
        prepared_gateway=False,
        verify_prepared_manifest=verify_prepared_manifest,
    )
    assert (
        "--prepared-manifest" in receipt.command_template
    ) == verify_prepared_manifest
    workflow = {
        "nodes": [
            {
                "id": "1",
                "data": {
                    "nodeType": "CustomCommandCPUNode",
                    "config": {"command": command},
                },
            }
        ],
        "edges": [],
    }
    _verify_replay_command(
        workflow, DatasetRecipeReceipt.model_validate(receipt.model_dump())
    )
    guard = next(line for line in command.splitlines() if "Replay requires 1-5" in line)
    legacy_guard = (
        "awk 'NF && ++n > 5 { exit 1 } END { if (!n) exit 1 }' "
        '"$recipe_input"'
        ' || { echo "Replay requires 1-5 manifest rows" >&2; exit 1; }'
    )
    config = workflow["nodes"][0]["data"]["config"]
    config["command"] = command.replace(guard, legacy_guard, 1)
    frozen = DatasetRecipeReceipt.model_validate(receipt.model_dump())
    _verify_replay_command(workflow, frozen)
    config["command"] = config["command"].replace("++n > 5", "++n > 6")
    with pytest.raises(ValueError):
        _verify_replay_command(workflow, frozen)


@pytest.mark.parametrize(
    "case", ["normal", "legacy", "prelabel_only", "manual_verified"]
)
async def test_project_dataset_callback_captures_recipe_and_independent_replay(
    sdk_project_runtime, version_runtime, sdk_recipe_factory, case
):
    runtime, context, project = sdk_project_runtime
    runtime.versions = version_runtime[0].versions
    scope = project.conversation_id
    context = replace(context, cookie="session=owner", x_cluster=project.cluster)
    env = await runtime.platform_sdk_context(scope, context)
    signed = json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])[0]["out_ids"]
    unscoped = json.loads(env["PYROMIND_TASK_CONTEXTS"])
    first = sdk_recipe_factory("120")
    replay = sdk_recipe_factory("121", parent="120")
    tasks = {"120": first, "121": replay}
    legacy_parent = case != "normal"
    if legacy_parent:
        dataflow_command_node(first["workflow"])[1]["command"] = "echo legacy"

    only_prelabel = {
        "nodes": [
            {
                "id": "1",
                "data": {
                    "nodeType": "CustomCommandCPUNode",
                    "config": {
                        "command": (
                            "set -eu\nexport DF_OUTPUT_SCHEMA=structured\n"
                            "python pipeline.py --output processed.jsonl"
                        )
                    },
                },
            }
        ],
        "edges": [],
    }

    async def read(task_id, _context):
        if task_id == "121" and case == "prelabel_only":
            return only_prelabel
        return materialize_runtime_environment(tasks[task_id]["workflow"])

    archive = SdkWorkflowArchive(read, runtime.versions, runtime.register_external_task)
    runtime._sdk_workflow_archive = archive
    runtime._task_contexts[scope] = context
    for task_id, origin in (("120", signed), ("121", unscoped)):
        if task_id == "121" and case == "manual_verified":
            runtime._task_contexts.pop(scope)
        await runtime.deliver_external_task_status(
            scope,
            task_id=task_id,
            status="Succeeded",
            trusted_platform=True,
            auto_run=False,
            correlation=runtime._store(scope).resolve_task_correlation(
                origin["data_preparation"]
            ),
        )
        await asyncio.gather(*tuple(archive._workers.values()))
    store = runtime._store(scope)
    if case == "prelabel_only":
        for claimed in (only_prelabel, replay["workflow"]):
            with pytest.raises(ValueError, match="未执行这份完整配方"):
                await runtime.version_call(
                    scope,
                    VersionToolRequest(
                        action="bind_execution_metadata",
                        arguments={**replay, "workflow": claimed},
                    ),
                    "manual-replay",
                    context,
                )
        assert "sdk:121" not in store.load_workflow_execution_requests()
        assert all(
            run.platform_task_id != "121"
            for run in store.load_snapshot().experiment_executions
        )
        return
    if case == "manual_verified":
        assert "sdk:121" not in store.load_workflow_execution_requests()
        await runtime.version_call(
            scope,
            VersionToolRequest(action="bind_execution_metadata", arguments=replay),
            "manual-replay",
            context,
        )
    first_receipt, second_receipt = (
        store.load_workflow_execution_requests()["sdk:" + i] for i in tasks
    )
    assert (first_receipt.dataset_recipe is None) == legacy_parent
    assert (
        second_receipt.dataset_recipe
        and second_receipt.dataset_recipe.replay_of_task_id == "120"
    )
    builder = dataflow_llm_config(second_receipt.workflow)
    assert builder is not None and builder["api_key"] == "Auto-fill"
    snapshot = store.load_snapshot()
    assert (
        next(t.output_dir for t in snapshot.external_tasks if t.task_id == "121")
        == "/workspace/jobs/121"
    )
    assert all(run.platform_task_id != "121" for run in snapshot.experiment_executions)
    assert (
        "sdk-test-model-secret"
        not in (store.directory / "workflow-execution-requests.json").read_text()
    )
    assert not version_runtime[1].submissions
    foreign = store.issue_task_correlation(
        runtime._store(scope)
        .resolve_task_correlation(unscoped["data_preparation"])
        .model_copy(update={"cluster": "other"})
    )
    runtime._sdk_workflow_archive = None
    await runtime.deliver_external_task_status(
        scope,
        task_id="122",
        status="Succeeded",
        trusted_platform=True,
        auto_run=False,
        correlation=foreign,
    )
    with pytest.raises(PermissionError, match="signed Project Dataset"):
        await runtime.version_call(
            scope,
            VersionToolRequest(
                action="bind_execution_metadata",
                arguments=sdk_recipe_factory("122", parent="120"),
            ),
            "foreign-replay",
            context,
        )


@pytest.mark.parametrize("mode", ["inline", "top_level"])
def test_frozen_recipe_media_contract_survives_server_validation(
    sdk_recipe_factory, mode
):
    from pyromind_runtime.application.sdk_execution_metadata import (
        _verify_replay_command,
    )
    from pyromind_runtime.domain.workflow_execution import DatasetRecipeReceipt

    metadata = sdk_recipe_factory(message_media=mode)
    recipe = DatasetRecipeReceipt.model_validate(metadata["dataset_recipe"])
    _verify_replay_command(metadata["workflow"], recipe)
    other = "top_level" if mode == "inline" else "inline"
    with pytest.raises(ValueError):
        _verify_replay_command(
            metadata["workflow"], recipe.model_copy(update={"message_media": other})
        )


def test_frozen_source_mapping_survives_validation_and_rejects_tampering(
    sdk_recipe_factory,
):
    from pyromind_runtime.application.sdk_execution_metadata import (
        _verify_replay_command,
    )
    from pyromind_runtime.domain.workflow_execution import DatasetRecipeReceipt

    fields = {
        "image_field": "media",
        "image_path_field": "url",
        "user_prompt_field": "prompt",
    }
    metadata = sdk_recipe_factory(source_fields=fields)
    recipe = DatasetRecipeReceipt.model_validate(metadata["dataset_recipe"])
    assert recipe.source_fields == fields
    assert "--source-fields" in recipe.command_template
    _verify_replay_command(metadata["workflow"], recipe)
    with pytest.raises(ValueError):
        _verify_replay_command(
            metadata["workflow"],
            recipe.model_copy(update={"source_fields": {"image_field": "wrong"}}),
        )
