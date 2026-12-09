import json
from copy import deepcopy

import pytest

from pyromind_common.platform.llm_config import (
    dataflow_command_node,
    dataflow_llm_config,
)
from pyromind_runtime.application.sdk_execution_metadata import (
    _verify_replay_command,
    matching_dataset_recipe,
    portable_sdk_workflow,
    submitted_sdk_dataset_recipe,
)
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.versions import VersionToolRequest
from pyromind_runtime.domain.workflow_execution import DatasetRecipeReceipt

from .test_sdk_execution_metadata import (
    _owned_task,
    sdk_recipe_factory as sdk_recipe_factory,
    version_runtime as version_runtime,
)


def test_token_plan_archive_preserves_graph_and_removes_resolved_credentials(
    sdk_recipe_factory,
):
    metadata = sdk_recipe_factory()
    workflow = metadata["workflow"]
    builder = dataflow_llm_config(workflow)
    assert builder is not None and builder["api_key"] == "Auto-fill"
    accepted = deepcopy(workflow)
    accepted_builder = dataflow_llm_config(accepted)
    assert accepted_builder is not None
    accepted_builder["api_key"] = "platform-resolved-private-key"
    _, worker = dataflow_command_node(accepted)
    worker["param"] = "api_key: platform-resolved-private-key\nsource: TokenPlan"
    conversion = next(
        node
        for node in accepted["nodes"]
        if node["data"]["nodeType"] == "AnythingToString"
    )
    conversion["data"]["config"]["anything"] = worker["param"]
    for node in accepted["nodes"]:
        node["inputs_values"] = {"param": worker["param"]}
        node["outputs_values"] = {"llm_config": worker["param"]}

    portable = portable_sdk_workflow(accepted)
    assert portable == portable_sdk_workflow(workflow)
    assert portable["edges"] == workflow["edges"]
    assert "platform-resolved-private-key" not in json.dumps(portable)
    validate_persisted_payload(portable)
    recipe = matching_dataset_recipe(workflow, accepted)
    assert recipe == DatasetRecipeReceipt.model_validate(metadata["dataset_recipe"])
    unchanged = dataflow_llm_config(accepted)
    assert unchanged is not None
    assert unchanged["api_key"] == "platform-resolved-private-key"


def test_token_plan_recipe_keeps_connected_param_and_replays_complete_command(
    sdk_recipe_factory,
):
    metadata = sdk_recipe_factory()
    workflow = metadata["workflow"]
    before = deepcopy(workflow)
    recipe = submitted_sdk_dataset_recipe(workflow)
    assert recipe is not None and recipe.uses_labeling_gateway
    assert workflow == before
    _, worker = dataflow_command_node(workflow)
    assert "param" not in worker
    _verify_replay_command(workflow, recipe)


@pytest.mark.parametrize("field", ["endpoint", "model", "source"])
def test_token_plan_archive_rejects_changed_public_builder_configuration(
    sdk_recipe_factory, field
):
    workflow = sdk_recipe_factory()["workflow"]
    accepted = deepcopy(workflow)
    builder = dataflow_llm_config(accepted)
    assert builder is not None
    builder[field] = "Custom" if field == "source" else "changed-value"
    assert matching_dataset_recipe(workflow, accepted) is None


def test_token_plan_recipe_rejects_a_builder_without_its_output_connection(
    sdk_recipe_factory,
):
    workflow = sdk_recipe_factory()["workflow"]
    workflow["edges"] = []
    assert submitted_sdk_dataset_recipe(workflow) is None


@pytest.mark.parametrize("change", ["converter", "extra_edge", "output_port"])
def test_dataset_archive_rejects_changes_to_the_config_conversion_path(
    sdk_recipe_factory, change
):
    workflow = sdk_recipe_factory()["workflow"]
    accepted = deepcopy(workflow)
    converter = next(
        node
        for node in accepted["nodes"]
        if node["data"]["nodeType"] == "AnythingToString"
    )
    if change == "converter":
        converter["data"]["nodeType"] = "UnreviewedConversion"
    elif change == "extra_edge":
        accepted["edges"].append(deepcopy(accepted["edges"][0]))
    else:
        edge = next(
            edge for edge in accepted["edges"] if edge["source"] == converter["id"]
        )
        edge["sourceHandle"] = "unreviewed_output"
    assert matching_dataset_recipe(workflow, accepted) is None


def test_custom_builder_archive_removes_key_and_keeps_public_configuration(
    sdk_recipe_factory,
):
    workflow = sdk_recipe_factory()["workflow"]
    builder = dataflow_llm_config(workflow)
    assert builder is not None
    builder.update(
        source="Custom", api_key="{{pyromind.dataset-key:text:" + "a" * 64 + "}}"
    )
    accepted = deepcopy(workflow)
    actual = dataflow_llm_config(accepted)
    assert actual is not None
    actual["api_key"] = "custom-private-key"
    portable = portable_sdk_workflow(accepted)
    assert portable == portable_sdk_workflow(workflow)
    assert "custom-private-key" not in json.dumps(portable)
    clean = dataflow_llm_config(portable)
    assert clean is not None and "api_key" not in clean
    validate_persisted_payload(portable)
    assert matching_dataset_recipe(workflow, accepted) is not None


@pytest.mark.parametrize(
    "api_key", ["{{pyromind.dataset-key:text:" + "a" * 64 + "}}", "custom-private-key"]
)
async def test_custom_builder_metadata_only_accepts_public_key_reference(
    sdk_recipe_factory, version_runtime, api_key
):
    runtime, _, context = version_runtime
    await _owned_task(runtime, context)
    metadata = sdk_recipe_factory()
    builder = dataflow_llm_config(metadata["workflow"])
    assert builder is not None
    builder.update(source="Custom", api_key=api_key)
    request = VersionToolRequest(action="bind_execution_metadata", arguments=metadata)
    if api_key == "custom-private-key":
        with pytest.raises(ValueError, match="credentials cannot be persisted"):
            await runtime.version_call("c", request, "custom-metadata", context)
        return
    result = await runtime.version_call("c", request, "custom-metadata", context)
    assert result["dataset_recipe_recorded"] is True
    receipt = runtime._store("c").load_workflow_execution_requests()["sdk:123"]
    saved = dataflow_llm_config(receipt.workflow)
    assert saved is not None and "api_key" not in saved


@pytest.mark.parametrize("default", ["Auto-fill", "fixture-real-default"])
async def test_sdk_metadata_preserves_only_the_public_builder_key_schema(
    sdk_recipe_factory, version_runtime, default
):
    runtime, _, context = version_runtime
    await _owned_task(runtime, context)
    metadata = sdk_recipe_factory()
    node = next(
        node
        for node in metadata["workflow"]["nodes"]
        if node["data"]["nodeType"] == "LLMConfigBuilderNode"
    )
    definition = {
        "input": {
            "required": {
                "source": [
                    "STRING",
                    {
                        "default": "Custom",
                        "skip_enum": True,
                        "enum": ["Custom", "TokenPlan"],
                    },
                ],
                "endpoint": ["STRING", {"default": ""}],
                "model": ["STRING", {"default": ""}],
                "api_key": [
                    "STRING",
                    {"default": default, "skip_enum": True, "enum": ["Auto-fill"]},
                ],
            }
        },
        "output": ["STRING"],
        "output_name": ["llm_config"],
    }
    node["data"]["nodeDefinition"] = definition
    request = VersionToolRequest(action="bind_execution_metadata", arguments=metadata)
    if default != "Auto-fill":
        with pytest.raises(ValueError):
            await runtime.version_call("c", request, "schema-metadata", context)
        return
    result = await runtime.version_call("c", request, "schema-metadata", context)
    assert result["dataset_recipe_recorded"] is True
    receipt = runtime._store("c").load_workflow_execution_requests()["sdk:123"]
    nodes = receipt.workflow["nodes"]
    assert isinstance(nodes, list)
    saved = next(
        entry
        for entry in nodes
        if isinstance(entry, dict) and entry.get("id") == node["id"]
    )
    saved_data = saved["data"]
    assert isinstance(saved_data, dict)
    assert saved_data["nodeDefinition"] == definition
