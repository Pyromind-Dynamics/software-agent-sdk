import json
from copy import deepcopy

import pytest

from harness_adapter.pi_adapter import PiAdapter
from pyromind_agent_server.echomind_consolidation import _validate_credentials
from pyromind_common.platform.workflow_replay import get_json_path
from pyromind_runtime.application.sdk_execution_metadata import portable_sdk_workflow
from pyromind_runtime.domain.lineage_evidence import validate_archive_document
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.versions import check_persistable

from .test_sdk_validation_artifact import validation_context as validation_context


@pytest.fixture
def auto_wandb_workflow():
    return {
        "nodes": [
            {
                "id": "wandb",
                "data": {
                    "nodeType": "PyroMindWandbConfigBuilderNode",
                    "config": {
                        "wandb_api_key": "Auto-fill",
                        "wandb_project": "project",
                    },
                    "nodeDefinition": {
                        "input": {
                            "required": {
                                "wandb_api_key": [
                                    "STRING",
                                    {
                                        "default": "Auto-fill",
                                        "skip_enum": True,
                                        "enum": ["Auto-fill"],
                                    },
                                ]
                            }
                        }
                    },
                },
            }
        ],
        "edges": [],
    }


def test_wandb_autofill_persists_across_execution_and_archive_boundaries(
    auto_wandb_workflow,
):
    workflow = auto_wandb_workflow
    original = deepcopy(workflow)
    validate_persisted_payload(workflow)
    check_persistable(workflow)
    validate_archive_document(workflow)
    _validate_credentials(workflow, wandb_reference=False)
    assert portable_sdk_workflow(workflow) == workflow == original


@pytest.mark.parametrize("change", ["node", "default", "enum", "extra_field"])
def test_wandb_autofill_only_exempts_the_exact_platform_contract(
    auto_wandb_workflow, change
):
    data = auto_wandb_workflow["nodes"][0]["data"]
    options = data["nodeDefinition"]["input"]["required"]["wandb_api_key"][1]
    if change == "node":
        data["nodeType"] = "CustomCommandCPUNode"
    elif change == "default":
        options["default"] = "private-key-must-not-persist"
    elif change == "enum":
        options["enum"] = ["Auto-fill", "private-key-must-not-persist"]
    else:
        data["config"]["api_key"] = "Auto-fill"
    with pytest.raises(ValueError):
        validate_archive_document(auto_wandb_workflow)
    with pytest.raises(ValueError):
        _validate_credentials(auto_wandb_workflow, wandb_reference=False)


def test_explicit_wandb_credentials_still_use_a_reference(auto_wandb_workflow):
    workflow = auto_wandb_workflow
    workflow["nodes"][0]["data"]["config"]["wandb_api_key"] = "A" * 40
    portable = portable_sdk_workflow(workflow)
    assert (
        get_json_path(portable, "nodes[0].data.config.wandb_api_key") == "WANDB_API_KEY"
    )
    assert "A" * 40 not in json.dumps(portable)
    with pytest.raises(ValueError):
        validate_archive_document(workflow)


async def test_validation_publishes_wandb_autofill_without_a_user_supplied_key(
    validation_context, auto_wandb_workflow
):
    host = PiAdapter(
        validation_context.workspace_root, terminal_backend="os-sandbox"
    )._business_tools
    details = {"raw_response": {"data": {"workflow": auto_wandb_workflow}}}
    result = await host._publish_validated_workflow(details, validation_context)
    path = validation_context.workspace_root / result["validated_workflow_path"]
    assert json.loads(path.read_text()) == auto_wandb_workflow
