from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_agent_server import echomind_dataset_backend
from pyromind_agent_server.echomind_consolidation import (
    ConsolidationContext,
    _validate_credentials,
)
from pyromind_agent_server.echomind_consolidation_references import _declared_runtime
from pyromind_agent_server.echomind_consolidation_replay import dataset_recipe_runtime
from pyromind_agent_server.echomind_dataset_backend import (
    PlatformDatasetWorkflowBackend,
)
from pyromind_agent_server.echomind_dataset_runtime import (
    DatasetRuntimeError,
    DatasetWorkflowSpec,
)
from pyromind_common.platform.llm_config import (
    dataflow_command_node,
    dataflow_llm_config,
)
from pyromind_common.platform.workflow_replay import prepare_replay_binding
from pyromind_runtime.application.consolidation_evidence import (
    ConsolidationEvidence,
    ConsolidationStageEvidence,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.lineage_evidence import validate_archive_document
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.versions import check_persistable
from pyromind_runtime.domain.workflow_execution import (
    DatasetRecipeReceipt,
    WorkflowExecutionRequest,
)


@pytest.fixture
def llm_dataset():
    workflow = {
        "nodes": [
            {
                "id": "llm",
                "data": {
                    "nodeType": "LLMConfigBuilderNode",
                    "config": {
                        "source": "TokenPlan",
                        "endpoint": "https://model.example/v1",
                        "model": "reviewed-model",
                        "api_key": "Auto-fill",
                    },
                },
            },
            {
                "id": "llm-text",
                "data": {"nodeType": "AnythingToString", "config": {}},
            },
            {
                "id": "cpu",
                "data": {
                    "nodeType": "CustomCommandCPUNode",
                    "config": {
                        "command": "run /workspace/source /workspace/output",
                        "cpu": 2,
                        "memory": 8,
                    },
                },
            },
        ],
        "edges": [
            {
                "source": "llm",
                "sourceHandle": "llm_config",
                "target": "llm-text",
                "targetHandle": "anything",
            },
            {
                "source": "llm-text",
                "sourceHandle": "string",
                "target": "cpu",
                "targetHandle": "param",
            },
        ],
    }
    recipe = DatasetRecipeReceipt(
        source_path="/workspace/source",
        output_directory="/workspace/output",
        command_template="run {source_batch} {output_uri}",
        assets=(),
        uses_labeling_gateway=True,
    )
    stage = ConsolidationStageEvidence(
        task_id="123",
        source="workflow_execution_request",
        definition_sha256="abc",
        revision=1,
    )
    context = ConsolidationContext(
        project_id="project",
        evidence=ConsolidationEvidence(
            conversation_id="a" * 32, dataset=stage, train=stage, eval=stage
        ),
        source_graph_sha256="graph",
        evidence_sha256="evidence",
        source_batch="/workspace/source",
        base_model="/workspace/model",
        validation_dataset="/workspace/validation.jsonl",
    )
    return workflow, recipe, context


def test_token_plan_reference_survives_each_archive_validation(llm_dataset):
    workflow, _, _ = llm_dataset
    original = deepcopy(workflow)
    validate_persisted_payload(workflow)
    validate_archive_document(workflow)
    check_persistable(workflow)
    _validate_credentials(workflow, wandb_reference=False)
    assert workflow == original


@pytest.mark.parametrize("change", ["key", "source", "node", "nested_key"])
def test_token_plan_reference_does_not_allow_other_credentials(llm_dataset, change):
    workflow, _, _ = llm_dataset
    data = workflow["nodes"][0]["data"]
    if change == "key":
        data["config"]["api_key"] = "fixture-real-value"
    elif change == "source":
        data["config"]["source"] = "Custom"
    elif change == "node":
        data["nodeType"] = "OtherNode"
    else:
        data["config"]["other"] = {"api_key": "Auto-fill"}
    for validate in (
        validate_persisted_payload,
        validate_archive_document,
        check_persistable,
        lambda value: _validate_credentials(value, wandb_reference=False),
    ):
        with pytest.raises(ValueError):
            validate(workflow)


@pytest.mark.parametrize("source", ["TokenPlan", "Custom"])
def test_dataset_runtime_preserves_builder_and_its_input_edge(llm_dataset, source):
    workflow, recipe, context = llm_dataset
    builder = workflow["nodes"][0]["data"]["config"]
    builder["source"] = source
    if source == "Custom":
        builder.pop("api_key")
    runtime = dataset_recipe_runtime(
        workflow, recipe, context, credential_task_id="123"
    )
    index, _ = dataflow_command_node(workflow)
    assert runtime["command_binding_path"] == f"nodes[{index}].data.config.command"
    frozen = runtime["workflow"]
    assert isinstance(frozen, dict)
    assert frozen["edges"] == workflow["edges"]
    assert dataflow_llm_config(frozen) == builder
    assert "param" not in dataflow_command_node(frozen)[1]
    assert runtime.get("dataflow_credential_task_id") == (
        "123" if source == "Custom" else None
    )


def test_declared_token_plan_recipe_does_not_recover_a_historical_key(llm_dataset):
    workflow, recipe, _ = llm_dataset
    binding = prepare_replay_binding(
        workflow,
        command_binding_path=(
            f"nodes[{dataflow_command_node(workflow)[0]}].data.config.command"
        ),
        command_template=recipe.command_template,
        original_inputs={
            "source_batch": recipe.source_path,
            "output_uri": recipe.output_directory,
        },
        output_uri="/workspace/runs/{graph_run_id}/{stage_run_id}/dataset",
    )
    receipt = WorkflowExecutionRequest(
        request_id="sdk:123",
        conversation_id="a" * 32,
        workflow_path="workflow.json",
        fingerprint="fingerprint",
        workflow=workflow,
        summary={},
        dataset_recipe=recipe,
        replay_binding=binding,
        task_id="123",
    )
    result = _declared_runtime(receipt, read_asset=None)
    assert "runtime_blocker_code" not in result
    runtime = result["runtime_candidate"]
    assert isinstance(runtime, dict)
    assert "dataflow_credential_task_id" not in runtime


def test_custom_builder_key_is_bound_only_in_memory_after_graph_match(
    llm_dataset, monkeypatch
):
    workflow, _, context = llm_dataset
    workflow["nodes"][0]["data"]["config"].update(source="Custom")
    workflow["nodes"][0]["data"]["config"].pop("api_key")
    archived = WorkflowExecutionRequest(
        request_id="sdk:123",
        conversation_id="a" * 32,
        workflow_path="workflow.json",
        fingerprint="fingerprint",
        workflow=deepcopy(workflow),
        summary={},
        task_id="123",
    )
    accepted = deepcopy(workflow)
    accepted["nodes"][0]["data"]["config"]["api_key"] = "fixture-real-key"
    read = AsyncMock(return_value=accepted)
    monkeypatch.setattr(echomind_dataset_backend, "read_accepted_workflow", read)
    backend = PlatformDatasetWorkflowBackend()
    monkeypatch.setattr(
        backend, "_archived_credential_receipt", Mock(return_value=archived)
    )
    spec = DatasetWorkflowSpec(
        task_name="dataset",
        conversation_id=context.evidence.conversation_id,
        cluster="cn-east-1",
        owner_user_id="owner",
        workflow=workflow,
        output_uri="/workspace/output",
        train_filename="train_messages.jsonl",
        val_filename="val_messages.jsonl",
        dataflow_credential_task_id="123",
    )
    request = RequestContext(user_id="owner", cookie="auth_token=fixture")
    assert backend._bind_submission_credentials(
        workflow, spec=spec, request_context=request
    ) == ("fixture-real-key",)
    assert workflow["nodes"][0]["data"]["config"]["api_key"] == "fixture-real-key"
    archived_config = dataflow_llm_config(archived.workflow)
    assert archived_config is not None and "api_key" not in archived_config
    dataflow_command_node(accepted)[1]["command"] += " changed"
    target = deepcopy(archived.workflow)
    with pytest.raises(DatasetRuntimeError, match="differs from its archive"):
        backend._bind_submission_credentials(target, spec=spec, request_context=request)
