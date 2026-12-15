"""Publish the exact validated graph without persisting execution credentials."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr

from harness_adapter.pi_adapter import PiAdapter
from harness_adapter.pi_adapter.business_tool_host import ToolExecutionContext
from pyromind_common.platform.credentials import materialize_runtime_environment
from pyromind_common.sdk.conversation.secret_registry import SecretRegistry
from pyromind_common.sdk.secret import StaticSecret
from pyromind_runtime.domain.context import RequestContext

from .test_sdk_execution_metadata import sdk_recipe_factory as sdk_recipe_factory


@pytest.fixture
def validation_context(tmp_path: Path) -> ToolExecutionContext:
    secrets = SecretRegistry()
    secrets.update_secrets(
        {"SDK_KEY": StaticSecret(value=SecretStr("derived-sdk-secret"))}
    )
    secrets.get_secret_value("SDK_KEY")
    return ToolExecutionContext(
        conversation_id="validation-artifact",
        workspace_root=tmp_path,
        request_context=RequestContext(
            user_id="42", cookie="auth_token=request-secret"
        ),
        model_configuration={},
        sdk_submissions_enabled=True,
        sdk_secrets=secrets,
    )


def validated_graph(config: dict) -> dict:
    return {
        "name": "validated",
        "nodes": [
            {
                "id": "1",
                "data": {
                    "config": config,
                    "nodeDefinition": {"properties": {"api_key": {"type": "string"}}},
                },
            }
        ],
        "edges": [],
    }


async def test_validation_publishes_the_same_graph_idempotently(validation_context):
    host = PiAdapter(
        validation_context.workspace_root, terminal_backend="os-sandbox"
    )._business_tools
    graph = validated_graph({"cpu": 12, "command": "python3 evaluation.py"})
    details = {"raw_response": {"data": {"workflow": graph}}}

    first = await host._publish_validated_workflow(details, validation_context)
    second = await host._publish_validated_workflow(details, validation_context)

    assert first == second
    path = validation_context.workspace_root / first["validated_workflow_path"]
    assert json.loads(path.read_text()) == graph
    assert hashlib.sha256(path.read_bytes()).hexdigest() == first["sha256"]
    assert list(path.parent.glob("*.json")) == [path]


@pytest.mark.parametrize("also_in_command", [False, True])
async def test_validation_stores_approved_worb_key_as_a_reference(
    validation_context, also_in_command
):
    key = "A" * 40
    validation_context.sdk_secrets.update_secrets(
        {"WANDB_API_KEY": StaticSecret(value=SecretStr(key))}
    )
    host = PiAdapter(
        validation_context.workspace_root, terminal_backend="os-sandbox"
    )._business_tools
    graph = validated_graph({"wandb_api_key": key})
    data = graph["nodes"][0]["data"]
    data["nodeType"] = "PyroMindWandbConfigBuilderNode"
    if also_in_command:
        data["config"]["command"] = f"echo {key}"
    details = {"raw_response": {"data": {"workflow": graph}}}

    result = await host._publish_validated_workflow(details, validation_context)

    if also_in_command:
        assert "artifact_unavailable" in result
        assert not list(validation_context.workspace_root.rglob("*.json"))
        return
    path = validation_context.workspace_root / result["validated_workflow_path"]
    assert key not in path.read_text()
    assert key not in json.dumps(details)
    stored = json.loads(path.read_text())
    assert stored["nodes"][0]["data"]["config"]["wandb_api_key"] == "WANDB_API_KEY"
    submitted = materialize_runtime_environment(stored, {"WANDB_API_KEY": key})
    assert submitted["nodes"][0]["data"]["config"]["wandb_api_key"] == key


async def test_dataset_replay_persists_shared_model_routing(
    validation_context, sdk_recipe_factory
):
    context = replace(
        validation_context,
        model_configuration={
            "base_url": "https://model.test/v1",
            "model": "model",
            "api_key": "sdk-test-model-secret",
        },
    )
    host = PiAdapter(
        context.workspace_root, terminal_backend="os-sandbox"
    )._business_tools
    graph = sdk_recipe_factory("124", parent="123")["workflow"]
    details = {"raw_response": {"data": {"workflow": graph}}}

    result = await host._publish_validated_workflow(details, context)

    path = context.workspace_root / result["validated_workflow_path"]
    assert json.loads(path.read_text()) == graph
    assert "sdk-test-model-secret" not in path.read_text()


@pytest.mark.parametrize(
    ("source", "api_key", "allowed"),
    [
        ("Custom", "{{pyromind.dataset-key:text:" + "a" * 64 + "}}", True),
        ("Custom", "private-key-must-not-persist", False),
        ("TokenPlan", "private-key-must-not-persist", False),
    ],
)
async def test_validation_only_persists_public_llm_builder_key_references(
    validation_context, sdk_recipe_factory, source, api_key, allowed
):
    host = PiAdapter(
        validation_context.workspace_root, terminal_backend="os-sandbox"
    )._business_tools
    graph = sdk_recipe_factory()["workflow"]
    builder = next(
        node["data"]["config"]
        for node in graph["nodes"]
        if node["data"]["nodeType"] == "LLMConfigBuilderNode"
    )
    builder.update(source=source, api_key=api_key)
    details = {"raw_response": {"data": {"workflow": graph}}}
    result = await host._publish_validated_workflow(details, validation_context)
    if allowed:
        path = validation_context.workspace_root / result["validated_workflow_path"]
        assert json.loads(path.read_text()) == graph
        assert hashlib.sha256(path.read_bytes()).hexdigest() == result["sha256"]
    else:
        assert "artifact_unavailable" in result
        assert "raw_response" not in details
        assert not list(
            (
                validation_context.workspace_root / "public_data/workflow-validation"
            ).glob("*.json")
        )
        assert "private-key-must-not-persist" not in json.dumps(result)


@pytest.mark.parametrize(
    ("model_config", "protected_value"),
    [
        (
            {"base_url": "https://gateway.test/v1?token=private"},
            "https://gateway.test/v1?token=private",
        ),
        (
            {"base_url": "https://user:secret@gateway.test"},
            "https://user:secret@gateway.test",
        ),
        (
            {"base_url": "https://gateway.test/private-token"},
            "https://gateway.test/private-token",
        ),
        ({"model": "shared-value", "api_key": "shared-value"}, "shared-value"),
    ],
)
async def test_routing_metadata_cannot_exempt_credentials(
    validation_context, model_config, protected_value
):
    context = replace(validation_context, model_configuration=model_config)
    host = PiAdapter(
        context.workspace_root, terminal_backend="os-sandbox"
    )._business_tools
    graph = validated_graph({"command": f"printenv; echo {protected_value}"})
    result = await host._publish_validated_workflow(
        {"raw_response": {"data": {"workflow": graph}}}, context
    )
    assert "artifact_unavailable" in result
    assert not list(context.workspace_root.rglob("*.json"))


@pytest.mark.parametrize(
    "config",
    [
        {"api_key": "execution-secret"},
        {"command": "curl --cookie auth_token=request-secret https://example.com"},
        {"command": "curl -H X-Api-Key:derived-sdk-secret https://example.com"},
        {"input_url": "https://example.com/data?signature=execution-secret"},
    ],
)
async def test_validation_refuses_credential_graphs_without_redacting_and_saving_them(
    validation_context, config
):
    host = PiAdapter(
        validation_context.workspace_root, terminal_backend="os-sandbox"
    )._business_tools
    details = {"raw_response": {"data": {"workflow": validated_graph(config)}}}

    result = await host._publish_validated_workflow(details, validation_context)

    assert "artifact_unavailable" in result
    assert "SDK submission must stop" in result["artifact_unavailable"]
    assert "raw_response" not in details
    assert not list(validation_context.workspace_root.rglob("*.json"))
    assert "execution-secret" not in json.dumps(result)
    assert "request-secret" not in json.dumps(result)
    assert "derived-sdk-secret" not in json.dumps(result)


async def test_artifact_failure_is_an_sdk_error_without_discarding_validation(
    tmp_path: Path, monkeypatch
):
    host = PiAdapter(tmp_path, terminal_backend="os-sandbox")._business_tools

    async def validate(*args, **kwargs):
        return {
            "is_error": False,
            "content": [{"type": "text", "text": "Validation passed."}],
            "details": {
                "valid": True,
                "raw_response": {"data": {"workflow": validated_graph({"cpu": 12})}},
            },
        }

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.business_tool_host.execute_validation_tool",
        validate,
    )
    publish = AsyncMock(
        return_value={
            "artifact_unavailable": "Publishing failed; SDK submission must stop.",
            "failure_stage": "publish_validated_graph",
            "retryable": True,
        }
    )
    monkeypatch.setattr(host, "_publish_validated_workflow", publish)
    for sdk_enabled in (False, True):
        result = await host.execute(
            "validate_workflow_dsl",
            {},
            ToolExecutionContext(
                conversation_id="validation-artifact",
                workspace_root=tmp_path,
                request_context=RequestContext(user_id="42"),
                model_configuration={},
                sdk_submissions_enabled=sdk_enabled,
            ),
        )
        assert result["is_error"] is sdk_enabled
        assert result["details"]["valid"] is True
        if sdk_enabled:
            assert result["details"]["success"] is False
            assert result["details"]["failure_stage"] == "publish_validated_graph"
            assert result["details"]["retryable"] is True
            assert "artifact_unavailable" in result["details"]
            assert "SDK submission must stop" in json.dumps(result["content"])
        else:
            assert result["content"] == [{"type": "text", "text": "Validation passed."}]
    publish.assert_awaited_once()


@pytest.mark.parametrize(
    ("field", "secret"),
    [
        ("workflow", "request-secret"),
        ("workflow", "derived-sdk-secret"),
        ("workflow", "session-model-secret"),
        ("code", "managed-dataflow-secret"),
        ("code", "process-model-secret"),
    ],
)
async def test_metadata_binding_refuses_actual_credentials_before_runtime_call(
    validation_context, monkeypatch, field, secret
):
    monkeypatch.setenv("DF_API_KEY", "managed-dataflow-secret")
    monkeypatch.setenv("LLM_AUTH_TOKEN", "process-model-secret")
    context = replace(
        validation_context,
        model_configuration={"api_key": "session-model-secret"},
    )
    host = PiAdapter(
        context.workspace_root, terminal_backend="os-sandbox"
    )._business_tools
    host.version_call = AsyncMock()
    payload = {
        "task_id": "task-1",
        "workflow": validated_graph({"command": "python3 pipeline.py"}),
    }
    if field == "workflow":
        payload["workflow"] = validated_graph({"command": f"echo {secret}"})
    else:
        payload[field] = f"print({secret!r})"

    document = json.dumps(payload.pop("workflow"))
    digest = hashlib.sha256(document.encode()).hexdigest()
    payload["validated_workflow_path"] = (
        f"public_data/workflow-validation/{digest}.json"
    )
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.business_tool_host.read_workspace_text",
        lambda *_args, **_kwargs: document,
    )
    result = await host.execute(
        "product_versions",
        {
            "action": "bind_execution_metadata",
            "command_id": "bind",
            "arguments": payload,
        },
        context,
    )

    assert result["is_error"] is True
    assert "cannot contain credentials" in json.dumps(result)
    assert secret not in json.dumps(result)
    host.version_call.assert_not_awaited()
    assert not list(context.workspace_root.rglob("*.json"))


async def test_metadata_binding_preserves_runtime_credential_markers(
    validation_context,
):
    host = PiAdapter(
        validation_context.workspace_root, terminal_backend="os-sandbox"
    )._business_tools
    host.version_call = AsyncMock(return_value={"task_id": "task-1", "bound": True})
    payload = {
        "task_id": "task-1",
        "workflow": validated_graph(
            {
                "command": (
                    'export DF_API_KEY="$param"; {{PYROMIND_SECRET:LLM_AUTH_TOKEN}}'
                )
            }
        ),
        "code": 'client = PyroMindAPIClient(api_key=os.environ["PYROMIND_API_KEY"])',
    }

    receipt = await host._publish_validated_workflow(
        {"raw_response": {"data": {"workflow": payload["workflow"]}}},
        validation_context,
    )
    result = await host.execute(
        "product_versions",
        {
            "action": "bind_execution_metadata",
            "command_id": "bind",
            "arguments": {
                "task_id": payload["task_id"],
                "code": payload["code"],
                "validated_workflow_path": receipt["validated_workflow_path"],
            },
        },
        validation_context,
    )

    assert result["is_error"] is False
    assert host.version_call.await_args is not None
    assert host.version_call.await_args.args[1].arguments == payload
