from unittest.mock import AsyncMock

import pytest

from pyromind_runtime.application.plan_execution import (
    delivery_rows,
    plan_delivery_source,
    plan_executions,
    with_platform_states,
)
from pyromind_runtime.application.sdk_execution_metadata import (
    has_sdk_train_graph,
    verified_plan_retries,
    verified_sdk_train_outputs,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot, ExternalTaskState
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    TaskCorrelation,
)
from pyromind_runtime.domain.workflow_execution import WorkflowExecutionRequest
from pyromind_runtime.infrastructure.file_product_store import FileProductStore


def train_graph(output_root, train_file, kind="SFT"):
    specs = {
        "reader": ("DatasetConfigBuilderMessageNode", {"messages_field": "messages"}),
        "dataset": ("DatasetConfigBuilderNode", {"train_data_path": train_file}),
        "base": ("ModelConfigBuilderNode", {"model_path": "/workspace/base"}),
        "train": (f"ModelTrain{kind}Node", {"output_path": output_root + "/adapter"}),
        "merge": (
            "ModelMergeLoraNode",
            {"model_path": "/workspace/base", "output_path": output_root + "/merged"},
        ),
    }
    links = [
        ("reader", "dataset_kind_config", "dataset", "dataset_kind_config"),
        ("dataset", "dataset_config", "train", "dataset_config"),
        ("base", "model_config", "train", "model_config"),
        ("train", "model_output_path", "merge", "lora_path"),
    ]
    if kind == "GRPO":
        specs["reader"] = (
            "DatasetConfigBuilderVisionNode",
            {
                "image_field": "images",
                "user_prompt_field": "user_prompt",
                "assistant_response_field": "gt",
            },
        )
        specs["lora"] = ("LoraConfigBuilderNode", {})
        links.insert(0, ("lora", "lora_config", "train", "lora_config"))
    if kind == "DPO":
        specs["reader"] = (
            "DatasetConfigBuilderTextNode",
            {
                "assistant_response_field": "chosen",
                "rejected_field": "rejected",
            },
        )
    return {
        "nodes": [
            {"id": key, "data": {"nodeType": kind, "config": config}}
            for key, (kind, config) in specs.items()
        ],
        "edges": [
            {"source": src, "sourceHandle": port, "target": dst, "targetHandle": slot}
            for src, port, dst, slot in links
        ],
    }


@pytest.mark.parametrize(
    ("scenario", "value"),
    [
        ("adapter", "/target-workspace/run/adapter/final_model"),
        ("grpo", "/target-workspace/run/adapter/final_model"),
        ("dpo", "/workspace/run/adapter/final_model"),
        ("grpo_full", "/workspace/run/adapter/final_model"),
        ("previous_plan", None),
        ("multiple_trainers", None),
        ("custom", None),
        ("collection", "/target-workspace/run/adapter/final_model"),
        ("collection_and_final", "/target-workspace/run/adapter/final_model"),
        ("incomplete_collection", "/target-workspace/run/adapter/final_model"),
        ("merged", "/workspace/run/merged"),
        ("invalid", "/workspace/other/adapter/final_model"),
        ("missing", "/workspace/run/adapter/final_model"),
        ("wrong_base", "/workspace/run/adapter/final_model"),
        ("empty", "/workspace/run/adapter/final_model"),
        ("failed", None),
        ("unverified", None),
        ("unarchived", None),
        ("corrupt_archive", None),
    ],
)
async def test_train_output_requires_exact_platform_port_and_storage(
    tmp_path, scenario, value
):
    names = ["checkpoints"] if "collection" in scenario else ["trained_model"]
    if scenario == "collection_and_final":
        names.append("final_model")
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "c",
            "plan_sequence": 4,
            "creation_command_id": "create",
            "cluster": "cn-east-1",
            "plan": {
                "stages": [{"id": "train", "name": "Train", "kind": "train"}],
                "tasks": [
                    {
                        "id": "train_run",
                        "stage_id": "train",
                        "name": "SFT",
                        "outputs": [{"name": name, "kind": "model"} for name in names],
                    }
                ],
            },
        }
    )
    (run,) = plan_executions(
        project,
        [{"id": "train_run", "stage_id": "train", "business_status": "in_progress"}],
    )
    run = run.with_platform_binding("1548", ("1548",))
    store = FileProductStore(tmp_path)
    snapshot = ConversationSnapshot.model_validate(
        {"conversation_id": "c", "capabilities": {}}
    )
    store.create(snapshot, user_id="owner")
    store.append(
        ProductEvent(
            conversation_id="c",
            type="experiment_execution.changed",
            payload={"execution": run.model_dump(mode="json")},
        )
    )
    corr = store.issue_task_correlation(
        TaskCorrelation(
            conversation_id="c",
            task_kind="workflow_run",
            cluster=project.cluster,
            execution=ProjectTaskReference(
                project_id="p",
                plan_sequence=3 if scenario == "previous_plan" else 4,
                task_id="train_run",
                attempt=1,
            ),
        )
    )
    terminal = ExternalTaskState(
        task_id="1548",
        kind="workflow_run",
        correlation=corr,
        status="failed" if scenario == "failed" else "succeeded",
        submitted_at="2026-11-30T10:00:00Z",
        updated_at="2026-11-30T10:01:00Z",
    )
    store.append(
        ProductEvent(
            conversation_id="c",
            type="external_task.submitted",
            payload=terminal.model_dump(mode="json"),
        )
    )
    if "collection" in scenario or scenario in {"grpo", "grpo_full"}:
        kind = "GRPO"
    else:
        kind = {"dpo": "DPO", "custom": "Custom"}.get(scenario, "SFT")
    graph = train_graph("/workspace/run", "/workspace/rows", kind)
    if scenario != "merged":
        graph["nodes"] = [n for n in graph["nodes"] if n["id"] != "merge"]
        graph["edges"].pop()
    if scenario == "multiple_trainers":
        graph["nodes"].append(
            {"id": "other", "data": {"nodeType": "ModelTrainGRPONode"}}
        )
    receipt = WorkflowExecutionRequest(
        request_id="sdk:1548",
        task_id="1548",
        correlation=corr,
        conversation_id="c",
        status="submitted",
        workflow=graph,
        workflow_path="version://1548",
        fingerprint="hash",
        summary={} if scenario == "unverified" else {"metadata_source": "studio_task"},
    )
    if scenario != "unarchived":
        store.save_workflow_execution_request(receipt, expected_revision=None)
    if scenario == "corrupt_archive":
        (store.directory / "workflow-execution-requests.json").write_text("{")
        with pytest.raises(ValueError, match="归档无法解析"):
            has_sdk_train_graph(store, run)
    else:
        assert has_sdk_train_graph(store, run) == (
            scenario not in {"custom", "unarchived"}
        )
    context = RequestContext(
        user_id="owner", cookie="session=owner", x_cluster=project.cluster
    )
    read_output = AsyncMock(return_value=value)
    if scenario == "merged":
        index = b'{"weight_map":{"layer":"model-1.safetensors"}}'
        objects = {
            "/run/merged/config.json": b'{"model_type":"qwen"}',
            "/run/merged/model.safetensors.index.json": index,
            "/run/merged/model-1.safetensors": b"model",
        }
    else:
        config = (
            b'{"base_model_name_or_path":"/other-base"}'
            if scenario == "wrong_base"
            else b'{"base_model_name_or_path":"/workspace/base"}'
        )
        objects = {
            "/run/adapter/final_model/adapter_config.json": config,
            "/run/adapter/final_model/adapter_model.safetensors": b""
            if scenario == "empty"
            else b"model",
        }
        if "collection" in scenario:
            objects["/run/adapter/checkpoint-7/adapter_config.json"] = config
            if scenario != "incomplete_collection":
                objects["/run/adapter/checkpoint-7/adapter_model.safetensors"] = (
                    b"model"
                )
    if scenario == "missing":
        objects.pop("/run/adapter/final_model/adapter_model.safetensors")
    if scenario == "grpo_full":
        objects = {
            "/run/adapter/final_model/config.json": b'{"model_type":"qwen"}',
            "/run/adapter/final_model/model.safetensors": b"model",
        }

    class Storage:
        def list(self, prefix: str) -> set[str]:
            if prefix == "/run/adapter":
                return {"checkpoint-7", "other", "final_model"}
            return {
                key.rsplit("/", 1)[1]
                for key in objects
                if key.rsplit("/", 1)[0] == prefix
            }

        def read(self, path: str) -> bytes:
            return objects[path]

        def read_evidence_range(self, path: str, offset: int, size: int) -> bytes:
            assert size <= (64 * 1024 if path.endswith(".json") else 1)
            return objects[path][offset : offset + size]

    async def resolve():
        return await verified_sdk_train_outputs(
            store, project, run, context, lambda _: Storage(), read_output
        )

    if scenario == "corrupt_archive":
        with pytest.raises(ValueError, match="归档无法解析"):
            await resolve()
        read_output.assert_not_awaited()
    elif scenario == "unarchived":
        with pytest.raises(ValueError, match="本轮训练工作流尚未归档"):
            await resolve()
        read_output.assert_not_awaited()
        store.save_workflow_execution_request(receipt, expected_revision=None)
        read_output.return_value = "/target-workspace/run/adapter/final_model"
        assert await resolve() == {
            "trained_model": "/workspace/run/adapter/final_model"
        }
    elif scenario in {
        "failed",
        "unverified",
        "previous_plan",
        "multiple_trainers",
        "custom",
    }:
        assert await resolve() is None
        read_output.assert_not_awaited()
    elif scenario == "collection":
        assert await resolve() == {"checkpoints": "/workspace/run/adapter"}
    elif scenario == "collection_and_final":
        assert await resolve() == {
            "checkpoints": "/workspace/run/adapter",
            "final_model": "/workspace/run/adapter/final_model",
        }
        read_output.assert_awaited_once()
    elif scenario in {
        "invalid",
        "missing",
        "wrong_base",
        "empty",
        "incomplete_collection",
        "grpo_full",
    }:
        with pytest.raises(
            ValueError, match="输出目录内|缺少权重|基座模型|权重为空|模型类型"
        ):
            await resolve()
    else:
        expected_path, node, port = (
            ("/workspace/run/merged", "merge", "merged_model_path")
            if scenario == "merged"
            else ("/workspace/run/adapter/final_model", "train", "model_output_path")
        )
        assert await resolve() == {"trained_model": expected_path}
        read_output.assert_awaited_once_with("1548", node, port, context)


@pytest.mark.parametrize(
    "case",
    [
        "retry",
        "retry_grpo",
        "retry_dpo",
        "changed_trainer",
        "changed_rejected_field",
        "parallel",
        "other_attempt",
        "different_input",
        "unrelated_workflow",
        "disconnected_merge",
        "overlapping_outputs",
        "two_successes",
        "unverified_graph",
    ],
)
def test_same_attempt_train_retry_requires_verified_linked_receipts(tmp_path, case):
    task = {"id": "train_run", "stage_id": "train", "name": "SFT", "kind": "train"}
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "c",
            "plan_sequence": 4,
            "creation_command_id": "create",
            "cluster": "cn-east-1",
            "plan": {
                "stages": [{"id": "train", "name": "Train", "kind": "train"}],
                "tasks": [task],
            },
        }
    )
    (run,) = plan_executions(project, [{**task, "business_status": "failed"}])
    run = run.model_copy(
        update={"platform_task_id": "1456", "platform_task_ids": ("1456", "1457")}
    )
    snapshot = ConversationSnapshot.model_validate(
        {
            "conversation_id": "c",
            "capabilities": {},
            "project": project,
            "experiment_executions": [run],
        }
    )
    store = FileProductStore(tmp_path)
    store.create(snapshot, user_id="owner")
    external = []
    for i, task_id in enumerate(run.platform_task_ids):
        origin = "callback:1456:failed:turn" if i and case != "parallel" else None
        attempt = ProjectTaskReference(
            project_id="p",
            plan_sequence=4,
            task_id=task["id"],
            attempt=2 if i and case == "other_attempt" else 1,
        )
        corr = store.issue_task_correlation(
            TaskCorrelation(
                conversation_id="c",
                task_kind="workflow_run",
                cluster=project.cluster,
                origin_run_id=origin,
                execution=attempt,
            )
        )
        external.append(
            ExternalTaskState(
                task_id=task_id,
                kind="workflow_run",
                correlation=corr,
                status="succeeded" if i or case == "two_successes" else "failed",
                submitted_at=f"2026-11-30T10:0{i * 2}:00Z",
                updated_at=f"2026-11-30T10:0{i * 2 + 1}:00Z",
            )
        )
        kind = {
            "retry_grpo": "GRPO",
            "retry_dpo": "DPO",
            "changed_rejected_field": "DPO",
            "changed_trainer": "DPO" if i else "SFT",
        }.get(case, "SFT")
        workflow = train_graph(
            "/workspace/" + ("1456" if case == "overlapping_outputs" else task_id),
            "/workspace/shard2"
            if i and case == "different_input"
            else "/workspace/rows",
            kind,
        )
        if case == "changed_trainer":
            workflow["nodes"][0]["data"] = {
                "nodeType": "DatasetConfigBuilderMessageNode",
                "config": {"messages_field": "messages"},
            }
        if i and case == "changed_rejected_field":
            workflow["nodes"][0]["data"]["config"]["rejected_field"] = "other"
        if i and case == "disconnected_merge":
            workflow["edges"].pop()
        if i and case == "unrelated_workflow":
            workflow["nodes"] = []
        receipt = WorkflowExecutionRequest.model_validate(
            {
                "request_id": "sdk:" + task_id,
                "task_id": task_id,
                "correlation": corr,
                "conversation_id": "c",
                "status": "submitted",
                "workflow": workflow,
                "workflow_path": "version://" + task_id,
                "fingerprint": "hash",
                "summary": {}
                if i and case == "unverified_graph"
                else {"metadata_source": "studio_task"},
            }
        )
        store.save_workflow_execution_request(receipt, expected_revision=None)
    snapshot = snapshot.model_copy(update={"external_tasks": tuple(external)})
    retries = verified_plan_retries(store, snapshot, project)
    if not case.startswith("retry"):
        assert not retries
        return
    winner = retries[run.run_id]
    assert winner.adapter_model_path == "/workspace/1457/adapter"
    assert winner.merged_model_path == "/workspace/1457/merged"
    assert set(winner.failed_output_dirs) == {"/1456/adapter", "/1456/merged"}
    delivery = plan_delivery_source(run, None, dataset_retry=winner)
    assert delivery.platform_task_ids == ("1457",)
    pending = {
        "id": task["id"],
        "stage_id": task["stage_id"],
        "attempt": 2,
        "business_status": "pending",
    }
    assert delivery_rows(project, [pending], (run,)) == [pending]
    effective = delivery_rows(project, [pending], (run,), verified_retries=retries)
    (recovering,) = plan_executions(project, effective, registered=(run,))
    assert recovering.run_id == run.run_id
    assert effective[0]["platform_task_id"] == winner.selected
    assert effective[0]["business_status"] == "in_progress"
    projected = with_platform_states(snapshot, dataset_retries=retries)
    assert projected.experiment_executions
    (current,) = projected.experiment_executions
    assert (current.platform_task_id, current.state) == ("1457", "waiting_analysis")
    assert current.platform_task_ids == ("1456", "1457")
    waiting = current.model_copy(update={"state": "waiting_platform"})
    restored = with_platform_states(
        snapshot.model_copy(update={"experiment_executions": (waiting,)}),
        dataset_retries=retries,
    )
    assert restored.experiment_executions == (current,)
