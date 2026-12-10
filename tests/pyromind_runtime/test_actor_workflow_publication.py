import hashlib
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from harness_adapter.pi_adapter import PiAdapter
from harness_adapter.pi_adapter.actor_workspace import (
    ActorStartupUnconfirmed,
    ActorTransport,
    ActorWorkspace,
)
from harness_adapter.pi_adapter.business_tool_host import (
    _MAX_DETAILS_BYTES,
    PyromindBusinessToolHost,
)

from .test_sdk_validation_artifact import (
    validated_graph,
    validation_context as validation_context,
)


@pytest.fixture
def actor_publication(validation_context):
    workspace = ActorWorkspace(
        working_dir="/workspace/.pyromind-agent/validation-artifact",
        transport=ActorTransport("http://router.test", "dev/actor"),
    )
    context = replace(validation_context, workspace=workspace)
    details = {"raw_response": {"data": {"workflow": validated_graph({"cpu": 12})}}}
    return context, details


@pytest.mark.parametrize("missing_parent", [False, True])
async def test_actor_publication_only_creates_an_explicitly_missing_parent(
    actor_publication, monkeypatch, missing_parent
):
    context, details = actor_publication
    bodies = []
    mkdir = Mock(return_value="")
    monkeypatch.setattr(ActorWorkspace, "checked_command", mkdir)

    def handle(_transport, request):
        assert request.method == "PUT" and request.url.path == "/files"
        bodies.append(request.content)
        if missing_parent and len(bodies) == 1:
            return httpx.Response(
                404, json={"error": "file or parent directory not found"}
            )
        return httpx.Response(204)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    result = await PyromindBusinessToolHost._publish_validated_workflow(
        details, context
    )
    assert "validated_workflow_path" in result
    assert len(bodies) == 1 + int(missing_parent)
    assert all(body == bodies[0] for body in bodies)
    assert hashlib.sha256(bodies[0]).hexdigest() == result["sha256"]
    assert json.loads(bodies[0]) == details["raw_response"]["data"]["workflow"]
    assert mkdir.call_count == int(missing_parent)


@pytest.mark.parametrize("already_written", [False, True])
async def test_publish_recovers_the_same_graph_without_revalidating(
    actor_publication, monkeypatch, already_written
):
    context, details = actor_publication
    requests = []
    bodies = []

    def handle(_transport, request):
        requests.append(request.method)
        if request.method == "GET":
            return (
                httpx.Response(200, content=bodies[0])
                if already_written
                else httpx.Response(404)
            )
        assert request.method == "PUT"
        bodies.append(request.content)
        if len(bodies) == 1:
            raise httpx.ReadTimeout("private transport text", request=request)
        return httpx.Response(204)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    validate = AsyncMock(
        return_value={
            "is_error": False,
            "content": [{"type": "text", "text": "Validation passed."}],
            "details": {"valid": True, **details},
        }
    )
    monkeypatch.setattr(
        "harness_adapter.business_tool_host.execute_validation_tool",
        validate,
    )
    host = PiAdapter(
        context.workspace_root, terminal_backend="os-sandbox"
    )._business_tools
    result = await host.execute("validate_workflow_dsl", {}, context)
    validate.assert_awaited_once()
    assert result["is_error"] is False and result["details"]["valid"] is True
    assert requests == (["PUT", "GET"] if already_written else ["PUT", "GET", "PUT"])
    assert all(body == bodies[0] for body in bodies)


@pytest.mark.parametrize("published", [False, True])
async def test_large_graph_publication_retains_status_and_artifact_within_frame_budget(
    actor_publication, monkeypatch, published
):
    context, details = actor_publication
    graph = validated_graph({"command": "echo " + "界" * _MAX_DETAILS_BYTES})
    details["raw_response"]["data"]["workflow"] = graph
    bodies = []

    def handle(_transport, request):
        if request.method == "PUT":
            bodies.append(request.content)
        return httpx.Response(204 if published else 503)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(
        "harness_adapter.business_tool_host.execute_validation_tool",
        AsyncMock(
            return_value={
                "is_error": False,
                "content": [{"type": "text", "text": "Validation passed."}],
                "details": {"valid": True, **details},
            }
        ),
    )
    host = PiAdapter(
        context.workspace_root, terminal_backend="os-sandbox"
    )._business_tools
    result = await host.execute("validate_workflow_dsl", {}, context)
    capped = result["details"]
    assert result["is_error"] is not published
    assert capped["truncated"] is True
    assert capped["valid"] is True
    assert "raw_response" not in capped
    assert len(json.dumps(capped, ensure_ascii=False).encode()) <= _MAX_DETAILS_BYTES
    assert capped["sha256"] == hashlib.sha256(bodies[0]).hexdigest()
    if published:
        assert capped["validated_workflow_path"].endswith(f"{capped['sha256']}.json")
    else:
        assert capped["success"] is False
        assert capped["retryable"] is True
        assert capped["failure_stage"] == "publish_validated_graph"
        assert capped["error_code"] == "validated_graph_publish_failed"
        assert capped["artifact_path"].endswith(f"{capped['sha256']}.json")
        assert "validated_workflow_path" not in capped


@pytest.mark.parametrize("status", [401, 403, 404, 503])
async def test_publication_retains_safe_failure_details_without_unconditional_mkdir(
    actor_publication, monkeypatch, caplog, status
):
    context, details = actor_publication
    requests = []
    mkdir = Mock()
    monkeypatch.setattr(ActorWorkspace, "checked_command", mkdir)

    def handle(_transport, request):
        requests.append(request.method)
        return httpx.Response(status, text="private response body")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    result = await PyromindBusinessToolHost._publish_validated_workflow(
        details, context
    )
    assert result["failure_stage"] == "publish_validated_graph"
    assert result["retryable"] is (status == 503)
    assert result["publish_diagnostic"] == {
        "stage": "publish_validated_graph",
        "exception": "HTTPStatusError",
        "http_status": status,
        "method": "PUT",
        "path": "/files",
    }
    assert "validated_workflow_path" not in result
    assert result["artifact_path"].endswith(f"{result['sha256']}.json")
    mkdir.assert_not_called()
    assert requests == (["PUT", "GET", "PUT", "GET"] if status == 503 else ["PUT"])
    assert "private response body" not in json.dumps(result) + caplog.text
    diagnostic_logs = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name == "harness_adapter.business_tool_host"
    )
    assert "?path=" not in json.dumps(result) + diagnostic_logs
    assert "http://" not in json.dumps(result) + diagnostic_logs


@pytest.mark.parametrize("status", [401, 403])
async def test_publication_does_not_retry_a_rejected_readback(
    actor_publication, monkeypatch, status
):
    context, details = actor_publication
    requests = []

    def handle(_transport, request):
        requests.append(request.method)
        return httpx.Response(status if request.method == "GET" else 503)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    result = await PyromindBusinessToolHost._publish_validated_workflow(
        details, context
    )
    assert result["retryable"] is False
    assert result["publish_diagnostic"]["http_status"] == status
    assert result["publish_diagnostic"]["method"] == "GET"
    assert requests == ["PUT", "GET"]


async def test_unconfirmed_parent_creation_preserves_its_run_id(
    actor_publication, monkeypatch
):
    context, details = actor_publication
    error = ActorStartupUnconfirmed(
        "mkdir-run", httpx.ReadTimeout("private transport text")
    )
    mkdir = Mock(side_effect=error)
    monkeypatch.setattr(ActorWorkspace, "checked_command", mkdir)
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda _transport, request: httpx.Response(
            404, json={"error": "file or parent directory not found"}
        ),
    )
    result = await PyromindBusinessToolHost._publish_validated_workflow(
        details, context
    )
    assert result["retryable"] is True
    assert result["publish_diagnostic"] == {
        "stage": "publish_validated_graph",
        "exception": "ActorStartupUnconfirmed",
        "http_status": None,
        "method": "GET",
        "path": "/exec/mkdir-run",
        "run_id": "mkdir-run",
    }
    mkdir.assert_called_once()
    assert "private transport text" not in json.dumps(result)
