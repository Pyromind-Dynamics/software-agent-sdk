import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_common.platform.credentials import (
    materialize_runtime_environment,
    runtime_environment_prefix,
)
from pyromind_common.platform.training_replay import training_replay_declaration
from pyromind_common.platform.workflow_replay import (
    attach_replay_declaration,
    validate_replay_binding,
)
from pyromind_runtime.application.sdk_execution_metadata import (
    bind_sdk_execution_metadata,
    portable_sdk_workflow,
)
from pyromind_runtime.application.sdk_workflow_archive import SdkWorkflowArchive
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.versions import VersionToolRequest, canonical, fingerprint
from pyromind_runtime.infrastructure.file_product_store import FileProductStore

from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_sdk_merge_evaluation_receipts import inference_graph as inference_graph
from .test_sdk_task_callbacks import sdk_project_runtime as sdk_project_runtime
from .test_version_integration import version_runtime as version_runtime


@pytest.fixture
def platform_graph():
    return {
        "name": "SFT",
        "extra": {"taskId": "21", "customType": "fromtask"},
        "nodes": [
            {
                "id": "wb",
                "properties": {"dystatus": "Succeeded"},
                "outputs_values": ["injected-private-output"],
                "data": {
                    "nodeType": "PyroMindWandbConfigBuilderNode",
                    "config": {"wandb_api_key": "A" * 40},
                },
            },
            {
                "id": "train",
                "data": {
                    "nodeType": "ModelTrainSFTNode",
                    "config": {"wandb_config": "injected-private-output"},
                },
            },
        ],
        "edges": [
            {
                "source": "wb",
                "sourceHandle": "wandb_config",
                "target": "train",
                "targetHandle": "wandb_config",
            }
        ],
    }


@pytest.mark.parametrize(
    "mode", ["callback", "restore", "renew", "notify_retry", "numeric", "auto_fill"]
)
async def test_scoped_sdk_submission_archives_platform_graph_without_agent_binding(
    sdk_project_runtime, version_runtime, platform_graph, mode
):
    runtime, context, project = sdk_project_runtime
    if mode == "auto_fill":
        platform_graph["nodes"][0]["data"]["config"]["wandb_api_key"] = "Auto-fill"
    if mode == "numeric":
        platform_graph["nodes"][0]["id"] = 1
        platform_graph["nodes"][1]["id"] = "2"
        platform_graph["edges"][0].update(source="1", target=2)
    runtime.versions = version_runtime[0].versions
    calls = []
    notifications = []

    async def read(task_id, owner):
        assert owner.user_id == context.user_id
        assert owner.x_cluster == project.cluster
        calls.append(task_id)
        if mode == "renew" and len(calls) == 1:
            raise PermissionError("expired")
        return platform_graph

    async def on_archived(store, owner, task):
        receipt = store.load_workflow_execution_requests()[f"sdk:{task.task_id}"]
        assert receipt.correlation == task.correlation
        assert owner.user_id == context.user_id
        assert owner.x_cluster == project.cluster
        notifications.append(task.task_id)
        if mode == "notify_retry" and len(notifications) == 1:
            raise RuntimeError("continuation unavailable")

    archive = SdkWorkflowArchive(
        read,
        runtime.versions,
        runtime.register_external_task,
        on_archived=on_archived,
    )
    runtime._sdk_workflow_archive = archive
    scope = project.conversation_id
    context = replace(
        context, cookie='auth_token="synthetic-owner"; browser/session=on'
    )
    env = await runtime.platform_sdk_context(scope, context)
    token = json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])[0]["out_ids"]["workflow_run"]
    correlation = runtime._store(scope).resolve_task_correlation(token)
    runtime._task_contexts[scope] = (
        replace(context, cookie=None) if mode == "restore" else context
    )
    await runtime.deliver_external_task_status(
        scope,
        task_id="21",
        status="Succeeded",
        correlation=correlation,
        trusted_platform=True,
        auto_run=False,
    )
    await asyncio.gather(*archive._workers.values())
    store = runtime._store(scope)
    assert store.load_snapshot().external_tasks[0].status == "succeeded"
    if mode in {"restore", "renew"}:
        assert "sdk:21" not in store.load_workflow_execution_requests()
        if mode == "renew":
            # A refresh with unchanged credentials is throttled.
            await runtime.get_snapshot(scope, context)
            assert calls == ["21"]
            context = replace(context, cookie="session=renewed")
        if mode == "restore":
            assert await runtime.recover_consolidation_workflow(scope, "21", context)
        else:
            await runtime.get_snapshot(scope, context)
            await asyncio.gather(*archive._workers.values())
    if mode == "notify_retry":
        assert "sdk:21" in store.load_workflow_execution_requests()
        await runtime.get_snapshot(scope, replace(context, cookie="session=renewed"))
        await asyncio.gather(*archive._workers.values())
    expected_notifications = 2 if mode == "notify_retry" else 1
    assert notifications == ["21"] * expected_notifications
    receipt = store.load_workflow_execution_requests()["sdk:21"]
    assert receipt.correlation == correlation
    before = store.load_snapshot()
    view = store.with_workflow_names(before)
    assert view.external_tasks[0].workflow_name == platform_graph["name"]
    assert store.load_snapshot() == before
    assert receipt.workflow == portable_sdk_workflow(platform_graph)
    assert receipt.summary["metadata_source"] == "studio_task"
    assert "injected-private-output" not in json.dumps(receipt.workflow)
    assert "A" * 40 not in json.dumps(receipt.workflow)
    assert receipt.workflow["nodes"][0]["data"]["config"]["wandb_api_key"] == (
        "Auto-fill" if mode == "auto_fill" else "WANDB_API_KEY"
    )
    assert receipt.workflow["nodes"][1]["data"]["config"] == {}
    if mode == "numeric":
        assert [node["id"] for node in receipt.workflow["nodes"]] == ["1", "2"]
        assert receipt.workflow["edges"][0]["source"] == "1"
        assert receipt.workflow["edges"][0]["target"] == "2"

    await runtime.get_snapshot(scope, context)
    assert not archive._workers
    assert len(calls) == (2 if mode == "renew" else 1)
    assert notifications == ["21"] * expected_notifications
    source = deepcopy(receipt.workflow)
    enriched = VersionToolRequest(
        action="bind_execution_metadata",
        arguments={"task_id": "21", "workflow": source, "code": "print('frozen')"},
    )
    await runtime.version_call(scope, enriched, "enrich", context)
    await runtime.version_call(scope, enriched, "repeat", context)
    final = store.load_workflow_execution_requests()["sdk:21"]
    assert final.revision == 2 and final.workflow == receipt.workflow
    version_project = runtime.versions.project(scope, context, create=False)
    assert version_project
    (version_run,) = runtime.versions.store.list_runs(version_project.id)
    assert version_run.source.task_id == "21"
    assert "version://" + version_run.spec.inputs["config"] == receipt.workflow_path
    assert final.workflow_path == "version://" + version_run.id
    restored_archive = SdkWorkflowArchive(
        read, runtime.versions, runtime.register_external_task, on_archived=on_archived
    )
    restored_archive.schedule(store, context, store.load_snapshot().external_tasks)
    await asyncio.gather(*restored_archive._workers.values())
    assert len(calls) == (2 if mode == "renew" else 1)
    assert notifications == ["21"] * (expected_notifications + 1)
    assert store.load_workflow_execution_requests()["sdk:21"] == final
    assert len(version_runtime[1].submissions) == 0
    source["nodes"][1]["data"]["config"]["epochs"] = 200
    with pytest.raises(ValueError, match="already frozen.*Studio.*Do not rebind"):
        await runtime.version_call(
            scope,
            VersionToolRequest(
                action="bind_execution_metadata",
                arguments={"task_id": "21", "workflow": source},
            ),
            "changed",
            context,
        )
    assert store.load_workflow_execution_requests()["sdk:21"] == final
    assert len(version_runtime[1].submissions) == 0


@pytest.mark.parametrize("existing_receipt", [False, True])
async def test_evaluation_archive_registers_output_directory_before_notification(
    sdk_project_runtime, version_runtime, inference_graph, existing_receipt
):
    runtime, context, project = sdk_project_runtime
    runtime.versions = version_runtime[0].versions
    scope = project.conversation_id
    context = replace(context, x_cluster=project.cluster, cookie="session=owner")
    environment = await runtime.platform_sdk_context(scope, context)
    entry = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])[0]
    correlation = runtime._store(scope).resolve_task_correlation(
        entry["out_ids"]["evaluation"]
    )
    await runtime.deliver_external_task_status(
        scope,
        task_id="sdk-evaluation",
        status="Succeeded",
        correlation=correlation,
        trusted_platform=True,
        auto_run=False,
    )
    output_dir = "/workspace/eval/run"
    inference_graph["nodes"][1]["data"]["config"]["command"] += (
        f" --output-dir {output_dir}"
    )
    store = runtime._store(scope)
    if existing_receipt:
        receipt, _ = bind_sdk_execution_metadata(
            store,
            runtime.versions,
            {"task_id": "sdk-evaluation", "workflow": inference_graph},
            context,
            platform_archive=True,
        )
        assert receipt.evaluation_output_dir == output_dir
    (task,) = store.load_snapshot().external_tasks
    assert task.output_dir is None
    reader = AsyncMock(return_value=inference_graph)
    register = Mock(wraps=runtime.register_external_task)
    notifications = []

    async def on_archived(archived_store, owner, archived_task):
        register.assert_called_once_with(
            scope, {"task_id": "sdk-evaluation", "output_dir": output_dir}
        )
        (registered,) = archived_store.load_snapshot().external_tasks
        assert registered.output_dir == output_dir
        assert registered.correlation == archived_task.correlation == correlation
        assert owner == context
        notifications.append(archived_task.task_id)

    archive = SdkWorkflowArchive(
        reader, runtime.versions, register, on_archived=on_archived
    )
    runtime._sdk_workflow_archive = archive
    archive.schedule(store, context, (task,))
    await asyncio.gather(*archive._workers.values())
    receipt = store.load_workflow_execution_requests()["sdk:sdk-evaluation"]
    assert receipt.evaluation_output_dir == output_dir
    assert receipt.correlation == correlation
    assert notifications == ["sdk-evaluation"]
    archive.schedule(store, context, store.load_snapshot().external_tasks)
    await asyncio.gather(*archive._workers.values())
    assert register.call_count == 1
    assert notifications == ["sdk-evaluation"]
    assert store.load_workflow_execution_requests()["sdk:sdk-evaluation"] == receipt
    if existing_receipt:
        reader.assert_not_awaited()
    else:
        reader.assert_awaited_once_with("sdk-evaluation", context)
    assert version_runtime[1].submissions == []


@pytest.mark.parametrize(
    ("node_id", "other_id", "source", "target"),
    [
        (True, 2, 1, 2),
        (" ", 2, 1, 2),
        (1.5, 2, 1, 2),
        (1, "1", 1, 1),
        (1, 2, True, 2),
        (1, 2, 1, False),
        (1, 2, "", 2),
        (1, 2, 1, None),
        (1, 2, 3, 2),
        (1, 2, 1, 3),
    ],
    ids=[
        "boolean-node",
        "blank-node",
        "float-node",
        "normalized-collision",
        "boolean-source",
        "boolean-target",
        "blank-source",
        "missing-target",
        "unknown-source",
        "unknown-target",
    ],
)
def test_portable_workflow_rejects_invalid_or_ambiguous_identities(
    platform_graph, node_id, other_id, source, target
):
    platform_graph["nodes"][0]["id"] = node_id
    platform_graph["nodes"][1]["id"] = other_id
    platform_graph["edges"][0].update(source=source, target=target)
    original = deepcopy(platform_graph)
    with pytest.raises(ValueError, match="Invalid Studio"):
        portable_sdk_workflow(platform_graph)
    assert platform_graph == original


def test_portable_workflow_discards_only_studio_task_correlation(platform_graph):
    transport = {"out_id": "old-job", "metadata": {"purpose": "benchmark"}}
    platform_graph["execution_argos"] = [transport, {"out_id": "other"}, None]
    portable = portable_sdk_workflow(platform_graph)
    assert portable["execution_argos"] == [{"metadata": {"purpose": "benchmark"}}, None]
    assert transport["out_id"] == "old-job"


async def test_concurrent_platform_archive_rejects_unsafe_graph_and_reuses_config(
    sdk_project_runtime, version_runtime, platform_graph
):
    runtime, context, project = sdk_project_runtime
    versions = version_runtime[0].versions
    scope = project.conversation_id
    context = replace(
        context, cookie='auth_token="synthetic-owner"; browser/session=on'
    )
    env = await runtime.platform_sdk_context(scope, context)
    entry = json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])[0]
    await runtime.deliver_external_task_status(
        scope,
        task_id="21",
        status="Succeeded",
        auto_run=False,
        trusted_platform=True,
        correlation=runtime._store(scope).resolve_task_correlation(
            entry["out_ids"]["workflow_run"]
        ),
    )
    store = runtime._store(scope)

    def bind(graph):
        return bind_sdk_execution_metadata(
            FileProductStore(store.conversation_dir),
            versions,
            {"task_id": "21", "workflow": graph},
            context,
            platform_archive=True,
        )[0]

    malformed = deepcopy(platform_graph)
    malformed["nodes"][0]["data"]["config"]["wandb_api_key"] = {"secret": "unexpected"}
    with pytest.raises(ValueError, match="credential reference"):
        bind(malformed)
    unsafe = deepcopy(platform_graph)
    unsafe["nodes"][1]["data"]["config"]["command"] = (
        'export WANDB_API_KEY="private-value"'
    )
    with pytest.raises(ValueError, match="Worker credentials"):
        bind(unsafe)
    leaked = deepcopy(platform_graph)
    leaked["nodes"][1]["data"]["config"]["command"] = "echo synthetic-owner"
    with pytest.raises(ValueError, match="Request credentials"):
        bind(leaked)
    platform_graph["nodes"][0]["data"]["config"]["wandb_api_key"] = (
        "secret-alias-or-unfamiliar-key-format"
    )
    result = await asyncio.gather(
        *[asyncio.to_thread(bind, platform_graph) for _ in range(3)]
    )
    assert result[0] == result[1] == result[2]
    assert len(store.load_workflow_execution_requests()) == 1
    version_project = versions.project(scope, context, create=False)
    assert (
        version_project and len(versions.store.list_versions(version_project.id)) == 1
    )
    assert '"wandb_api_key": "WANDB_API_KEY"' in json.dumps(result[0].workflow)
    serialized = (store.directory / "workflow-execution-requests.json").read_text()
    assert (
        "secret-alias-or-unfamiliar-key-format" not in serialized
        and "private-value" not in serialized
    )


async def test_platform_archive_enriches_manual_receipt_once(
    sdk_project_runtime, version_runtime
):
    runtime, context, project = sdk_project_runtime
    versions = version_runtime[0].versions
    runtime.versions = versions
    scope = project.conversation_id
    context = replace(context, x_cluster=project.cluster, cookie="session=owner")
    environment = await runtime.platform_sdk_context(scope, context)
    entry = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])[0]
    correlation = runtime._store(scope).resolve_task_correlation(
        entry["out_ids"]["workflow_run"]
    )
    await runtime.deliver_external_task_status(
        scope,
        task_id="21",
        status="Running",
        correlation=correlation,
        trusted_platform=True,
        auto_run=False,
    )
    workflow = {
        "name": "SFT",
        "nodes": [
            {
                "id": 1,
                "data": {
                    "nodeType": "DatasetConfigBuilderNode",
                    "config": {"train_data_path": "/workspace/train.jsonl"},
                },
            },
            {
                "id": 2,
                "data": {"nodeType": "LoraConfigBuilderNode", "config": {}},
            },
            {
                "id": 3,
                "data": {
                    "nodeType": "ModelTrainSFTNode",
                    "config": {
                        "output_path": "/workspace/train-output",
                        "dataset_config": "resolved-dataset",
                        "lora_config": "resolved-lora",
                    },
                },
            },
        ],
        "edges": [
            {
                "source": source,
                "sourceHandle": port,
                "target": 3,
                "targetHandle": port,
            }
            for source, port in ((1, "dataset_config"), (2, "lora_config"))
        ],
    }
    store = runtime._store(scope)
    manual, _ = bind_sdk_execution_metadata(
        store, versions, {"task_id": "21", "workflow": workflow}, context
    )
    assert manual.replay_binding is None
    assert manual.summary.get("metadata_source") is None
    version_project = versions.project(scope, context, create=False)
    assert version_project is not None
    original_versions = versions.store.list_versions(version_project.id)
    canonical_workflow = portable_sdk_workflow(workflow)
    declaration = training_replay_declaration(canonical_workflow)
    assert declaration is not None
    reader = AsyncMock(return_value=attach_replay_declaration(workflow, declaration))
    archive = SdkWorkflowArchive(reader, versions, runtime.register_external_task)
    runtime._sdk_workflow_archive = archive
    archive.schedule(store, context, store.load_snapshot().external_tasks)
    await asyncio.gather(*archive._workers.values())

    receipt = store.load_workflow_execution_requests()["sdk:21"]
    assert receipt.workflow == canonical_workflow
    assert receipt.workflow_path == manual.workflow_path
    assert receipt.input_versions == manual.input_versions
    assert receipt.correlation == manual.correlation == correlation
    assert receipt.task_id == manual.task_id == "21"
    assert receipt.revision == manual.revision + 1
    assert receipt.summary["metadata_source"] == "studio_task"
    assert receipt.replay_binding is not None
    validate_replay_binding(receipt.workflow, receipt.replay_binding)
    assert store.load_snapshot().external_tasks[0].status == "running"
    assert versions.store.list_versions(version_project.id) == original_versions
    reader.assert_awaited_once()

    await runtime.deliver_external_task_status(
        scope,
        task_id="21",
        status="Succeeded",
        correlation=correlation,
        trusted_platform=True,
        auto_run=False,
    )
    await asyncio.gather(*archive._workers.values())
    restored = SdkWorkflowArchive(reader, versions, runtime.register_external_task)
    restored.schedule(store, context, store.load_snapshot().external_tasks)
    await asyncio.gather(*restored._workers.values())
    reader.assert_awaited_once()
    assert store.load_workflow_execution_requests()["sdk:21"] == receipt
    assert versions.store.list_versions(version_project.id) == original_versions
    assert version_runtime[1].submissions == []


@pytest.mark.parametrize(
    "mode",
    [
        "durable_result",
        "artifact",
        "changed_artifact",
        "unsafe_path",
        "wrong_run",
        "mismatch",
    ],
)
async def test_legacy_dataset_archive_recovers_only_equivalent_validated_graph(
    sdk_project_runtime, version_runtime, monkeypatch, mode
):
    runtime, context, project = sdk_project_runtime
    versions = version_runtime[0].versions
    scope = project.conversation_id
    context = replace(
        context, cookie="auth_token=project-owner", x_cluster=project.cluster
    )
    env = await runtime.platform_sdk_context(scope, context)
    entry = json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])[0]
    address = runtime._store(scope).resolve_task_correlation(
        entry["out_ids"]["data_preparation"]
    )
    store = runtime._store(scope)
    task_id = "1504"
    run_id = "run:dataset"
    await runtime.deliver_external_task_status(
        scope,
        task_id=task_id,
        status="Succeeded",
        trusted_platform=True,
        auto_run=False,
        correlation=address,
    )
    runtime.register_external_task(scope, {"task_id": task_id, "run_id": run_id})
    (task,) = store.load_snapshot().external_tasks
    assert task.run_id == run_id

    secret = "ephemeral-labeling-token"
    monkeypatch.setenv(
        "PYROMIND_DATAFLOW_PROFILES",
        json.dumps(
            {
                "vision": {
                    "DF_API_KEY": secret,
                    "DF_API_URL": "https://gateway.invalid/v1",
                    "DF_MODEL_NAME": "vision-model",
                }
            }
        ),
    )
    prefix = runtime_environment_prefix(
        ["DF_API_KEY", "DF_API_URL", "DF_MODEL_NAME"], profile="vision"
    )
    graph = {
        "name": "Legacy Dataset",
        "nodes": [
            {
                "id": "cpu",
                "data": {
                    "nodeType": "CustomCommandCPUNode",
                    "config": {"command": prefix + "\npython worker.py", "cpu": 8},
                },
            }
        ],
        "edges": [],
    }
    accepted = materialize_runtime_environment(graph)
    accepted["extra"] = {"taskId": task_id, "customType": "fromtask"}
    accepted["nodes"][0]["properties"] = {"dystatus": "Succeeded"}
    assert secret in canonical(accepted)
    if mode == "mismatch":
        accepted["nodes"][0]["data"]["config"]["cpu"] = 2
    digest = fingerprint(graph)
    path = f"public_data/workflow-validation/{digest}.json"
    reference = {
        "sha256": digest,
        "validated_workflow_path": "/workspace/other/config.json"
        if mode == "unsafe_path"
        else path,
    }
    operation_id = "validate-dataset"
    start = ProductEvent(
        conversation_id=scope,
        type="operation.started",
        run_id="run:another" if mode == "wrong_run" else run_id,
        payload={"operation_id": operation_id, "name": "validate_workflow_dsl"},
    )
    details = {
        "valid": True,
        **reference,
        "raw_response": {"data": {"workflow": graph}},
    }
    artifact_mode = mode in {"artifact", "changed_artifact", "unsafe_path"}
    store.append(start)
    store.append(
        start.model_copy(
            update={
                "event_id": "op-completed",
                "type": "operation.completed",
                "payload": {
                    "operation_id": operation_id,
                    "details": {"truncated": True} if artifact_mode else details,
                    "output": [{"type": "text", "text": json.dumps(reference)}],
                },
            }
        )
    )
    before = store.load_snapshot()
    accepted_reader = AsyncMock(return_value=accepted)
    artifact_reader = AsyncMock(
        return_value=canonical(graph) + (" " if mode == "changed_artifact" else "")
    )
    archive = SdkWorkflowArchive(
        accepted_reader,
        versions,
        runtime.register_external_task,
        read_validated_workflow=artifact_reader,
    )
    try:
        restored = await archive.recover_selected(store, context, task)
    finally:
        await archive.close()
    assert restored is (mode in {"durable_result", "artifact"})
    assert store.load_snapshot() == before
    accepted_reader.assert_awaited_once_with(task_id, context)
    if mode in {"artifact", "changed_artifact"}:
        artifact_reader.assert_awaited_once_with(
            scope, path, context, max_bytes=1024 * 1024
        )
    else:
        artifact_reader.assert_not_awaited()
    receipts = store.load_workflow_execution_requests()
    if restored:
        receipt = receipts[f"sdk:{task_id}"]
        assert receipt.correlation == address
        assert receipt.workflow == graph
        assert receipt.dataset_recipe is None
        assert (
            secret
            not in (store.directory / "workflow-execution-requests.json").read_text()
        )
    else:
        assert not receipts


def test_bound_reward_archive_preserves_frozen_identity_without_transport_key():
    entry = "/workspace/frozen/content/studio_entry.py:studio_reward"
    original = {
        "name": "training",
        "nodes": [
            {
                "id": "reward",
                "data": {
                    "nodeType": "RewardItemBuilderCustomNode",
                    "config": {"entry": entry, "weight": 1.0},
                },
            }
        ],
        "edges": [],
    }
    bound = deepcopy(original)
    config = bound["nodes"][0]["data"]["config"]
    config.update(
        entry="/workspace/frozen/training-runtime/pyromind_reward_worker.py:build_reward",
        kwargs=json.dumps(
            {"entry": entry, "environment": {"DF_API_KEY": "private-transport-key"}}
        ),
    )
    portable = portable_sdk_workflow(bound)
    assert portable == portable_sdk_workflow(original)
    assert "private-transport-key" not in json.dumps(portable)
    config["weight"] = 0.5
    assert portable_sdk_workflow(bound) != portable


def test_archived_workflow_drops_callback_address_only(platform_graph):
    platform_graph["execution_argos"] = [
        {"out_id": "run-1"},
        {"execution_mode": "test"},
    ]
    archived = portable_sdk_workflow(platform_graph)
    assert archived["execution_argos"] == [{"execution_mode": "test"}]
    assert platform_graph["execution_argos"][0] == {"out_id": "run-1"}
