import httpx
import pytest
from pydantic import SecretStr

from harness_adapter.workflow_validation import (
    ResourceValidatedWorkflowDslExecutor,
    WorkflowResourceValidationObservation,
)
from pyromind_common.tools.workflow.validate_workflow_dsl import (
    ValidateWorkflowDslAction,
)
from tests.tools.workflow.test_validate_workflow_dsl import (
    _Response,
    _valid_response as _structure_valid_response,
)


VALIDATED_WORKFLOW = {
    "id": "workflow-1",
    "name": "normalized-by-server",
    "nodes": [
        {"id": "train", "data": {"nodeType": "Train", "config": {"gpu_count": 4}}}
    ],
    "edges": [],
}


def _valid_response():
    response = _structure_valid_response()
    response.json()["data"]["workflow"] = VALIDATED_WORKFLOW
    return response


def _resource_response(*, valid=False, code="WORKFLOW_RESOURCES_INSUFFICIENT"):
    return _Response(
        200,
        {
            "success": True,
            "data": {
                "valid": valid,
                "errors": []
                if valid
                else [
                    {
                        "code": code,
                        "node_id": "train",
                        "message": "资源不足",
                        "source": "k8s",
                    }
                ],
                "warnings": [],
                "available_resources": []
                if valid
                else [
                    {
                        "gpu_type": "NVIDIA-H100-NVL",
                        "max_gpu_count": 4,
                        "max_cpu_cores": 16,
                        "max_mem_gib": 64,
                        "node": "must-not-leak",
                    }
                ],
            },
        },
    )


@pytest.mark.parametrize("cpu_only", [False, True])
def test_resource_shortage_is_tool_error_and_exposes_only_selected_node_resources(
    monkeypatch,
    cpu_only,
):
    calls = []
    response = _resource_response()
    if cpu_only:
        response.json()["data"]["available_resources"][0].update(
            gpu_type=None, max_gpu_count=0
        )

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return _valid_response() if url.endswith("/dsl/validate") else response

    monkeypatch.setattr(httpx.Client, "post", staticmethod(post))
    result = ResourceValidatedWorkflowDslExecutor(
        headers={"authorization": "Bearer test"}
    )(ValidateWorkflowDslAction(dsl="train = Train()", name="demo"))
    assert len(calls) == 2
    assert calls[0][1]["json"] == {"dsl": "train = Train()", "name": "demo"}
    assert calls[1][1]["json"] == {"workflow": VALIDATED_WORKFLOW}
    assert isinstance(result, WorkflowResourceValidationObservation)
    assert result.validated_workflow == VALIDATED_WORKFLOW
    assert "validated_workflow" not in result.model_dump()
    assert "dsl" not in calls[1][1]["json"]
    assert calls[0][1]["headers"] == calls[1][1]["headers"]
    assert not result.valid and result.is_error
    assert result.failure_stage == "resources" and not result.retryable
    assert result.errors[0].node_id == "train"
    assert result.available_resources[0].max_gpu_count == (0 if cpu_only else 4)
    assert result.model_dump()["available_resources"][0]["gpu_type"] == (
        None if cpu_only else "NVIDIA-H100-NVL"
    )
    assert ("仅申请 CPU 和内存" in result.text) is cpu_only
    assert result.available_resources[0].max_cpu_cores == 16
    assert "max" in result.text and "sum" in result.text
    assert "must-not-leak" not in result.model_dump_json()
    assert "single_node_options" not in result.model_dump_json()
    assert "single_node_options" not in result.text


def test_legacy_node_options_are_not_exposed_to_agent(monkeypatch):
    response = _resource_response()
    response.json()["data"]["available_resources"][0]["single_node_options"] = [
        {"gpu_count": 4, "cpu_cores": 16, "mem_gib": 64, "node": "private-host"}
    ]
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda _client, url, **kwargs: (
            _valid_response() if url.endswith("/dsl/validate") else response
        ),
    )
    result = ResourceValidatedWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="test")
    )
    assert (
        not result.valid and result.errors[0].code == "WORKFLOW_RESOURCES_INSUFFICIENT"
    )
    assert "single_node_options" not in result.model_dump_json()
    assert "private-host" not in result.model_dump_json()
    assert "single_node_options" not in result.text


def test_structural_failure_does_not_query_resources(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        return _Response(
            200,
            {
                "success": True,
                "data": {"valid": False, "errors": [{"code": "DSL_PARSE_FAILED"}]},
            },
        )

    monkeypatch.setattr(httpx.Client, "post", staticmethod(post))
    result = ResourceValidatedWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="bad")
    )
    assert result.valid is False and len(calls) == 1


@pytest.mark.parametrize(
    "response",
    [
        _Response(503, {}, text="private-host secret-token"),
        _Response(200, {"success": False, "message": "private-host secret-token"}),
        _Response(200, {"success": True, "data": {"valid": "true"}}),
        _Response(200, {"success": True, "data": {"valid": False}}),
    ],
)
def test_resource_transport_and_malformed_results_fail_closed(monkeypatch, response):
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: response)
    result = ResourceValidatedWorkflowDslExecutor().validate_resources(
        VALIDATED_WORKFLOW
    )
    assert result.valid is False and result.is_error
    assert result.errors[0].code == "RESOURCE_CHECK_FAILED"
    assert "private-host" not in result.text and "secret-token" not in result.text


@pytest.mark.parametrize("issues", ["bad", {}, [None], ["bad"]])
def test_resource_malformed_issues_cannot_silently_pass(monkeypatch, issues):
    response = _Response(
        200, {"success": True, "data": {"valid": True, "errors": issues}}
    )
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: response)
    result = ResourceValidatedWorkflowDslExecutor().validate_resources(
        VALIDATED_WORKFLOW
    )
    assert result.is_error and result.valid is False


def test_resource_endpoint_can_be_explicitly_configured(monkeypatch):
    calls = []
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda _client, url, **kw: calls.append(url) or _valid_response(),
    )
    executor = ResourceValidatedWorkflowDslExecutor(
        endpoint_url="https://custom/schema",
        resource_endpoint_url="https://custom/resources",
    )
    result = executor(ValidateWorkflowDslAction(dsl="test"))
    assert result.valid and calls == [
        "https://custom/schema",
        "https://custom/resources",
    ]


def test_base_workflow_validator_checks_structure_only(monkeypatch):
    from pyromind_common.tools.workflow.validate_workflow_dsl import (
        ValidateWorkflowDslExecutor,
        ValidateWorkflowDslObservation,
        ValidateWorkflowDslTool,
    )

    calls = []
    monkeypatch.setattr(
        httpx, "post", lambda url, **kw: calls.append(url) or _valid_response()
    )
    tool = ValidateWorkflowDslTool.create()[0]
    assert type(tool.executor) is ValidateWorkflowDslExecutor
    assert tool.executor(ValidateWorkflowDslAction(dsl="test")).valid
    assert len(calls) == 1 and calls[0].endswith("/dsl/validate")
    assert "available_resources" not in ValidateWorkflowDslObservation.model_fields
    assert "single_node_options" not in tool.description


@pytest.mark.asyncio
@pytest.mark.parametrize("access_key", [None, SecretStr("recovery-key")])
async def test_pi_validation_uses_new_resource_checker(
    tmp_path, monkeypatch, access_key
):
    from harness_adapter.pi_adapter.business_tools import (
        execute_validation_tool,
        validation_tool_spec,
    )
    from pyromind_common.sdk.workspace.local import LocalWorkspace
    from pyromind_runtime.domain.context import RequestContext

    (tmp_path / "workflow.py").write_text("test = Train()")
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        assert kwargs["headers"].get("authorization") == (
            "Bearer recovery-key" if access_key else None
        )
        return (
            _valid_response() if url.endswith("/dsl/validate") else _resource_response()
        )

    monkeypatch.setattr(httpx.Client, "post", staticmethod(post))
    result = await execute_validation_tool(
        LocalWorkspace(working_dir=tmp_path),
        {"dsl_path": "workflow.py"},
        RequestContext(user_id="42", platform_access_key=access_key),
    )
    assert "recovery-key" not in str(result)
    assert result["is_error"] and result["details"]["valid"] is False
    assert result["details"]["available_resources"][0]["max_gpu_count"] == 4
    assert {"dsl_structure", "resources"} <= result["details"]["timings_ms"].keys()
    assert len(calls) == 2 and calls[-1].endswith("/resources/validate")
    assert "single_node_options" not in validation_tool_spec()["description"]
    assert "same machine" in validation_tool_spec()["description"]
    assert "gpu_type=null" in validation_tool_spec()["description"]
    assert "CPU/memory-only" in validation_tool_spec()["description"]
    assert "single_node_options" not in result["details"]["available_resources"][0]


@pytest.mark.parametrize("defer", [False, True])
def test_sft_tracking_default_is_in_checked_graph_and_receipt(monkeypatch, defer):
    response = _structure_valid_response()
    response.json()["data"]["workflow"] = {
        **VALIDATED_WORKFLOW,
        "nodes": [
            {
                "id": "8",
                "data": {
                    "nodeType": "PyroMindWandbConfigBuilderNode",
                    "config": {"wandb_project": "winogrande-sft"},
                },
            },
            {"id": "9", "data": {"nodeType": "ModelTrainSFTNode"}},
        ],
        "edges": [{"source": "8", "target": "9", "targetHandle": "wandb_config"}],
    }
    checked = []

    def post(url, **kwargs):
        if url.endswith("/dsl/validate"):
            return response
        checked.append(kwargs["json"]["workflow"])
        return _resource_response(valid=True)

    monkeypatch.setattr(httpx.Client, "post", staticmethod(post))
    result = ResourceValidatedWorkflowDslExecutor(defer_resource_check=defer)(
        ValidateWorkflowDslAction(dsl="workflow = server_graph()")
    )
    assert result.valid and result.raw_response is not None
    graph = result.raw_response["data"]["workflow"]
    assert graph["nodes"][0]["data"]["config"] == {
        "wandb_project": "winogrande-sft",
        "wandb_api_key": "Auto-fill",
    }
    assert checked == ([] if defer else [graph])
    assert isinstance(result, WorkflowResourceValidationObservation)
    assert result.validated_workflow == graph


@pytest.mark.parametrize("value", ["", "   ", None, 123])
def test_sft_with_empty_tracking_secret_fails_before_resource_request(
    monkeypatch, value
):
    def unexpected_post(*args, **kwargs):
        pytest.fail("Invalid SFT tracking config must fail locally")

    monkeypatch.setattr(httpx, "post", unexpected_post)
    workflow = {
        "nodes": [
            {"id": "sft", "data": {"nodeType": "ModelTrainSFTNode"}},
            {
                "id": "tracking",
                "data": {
                    "nodeType": "PyroMindWandbConfigBuilderNode",
                    "config": {"wandb_api_key": value},
                },
            },
        ],
        "edges": [
            {"source": "tracking", "target": "sft", "targetHandle": "wandb_config"}
        ],
    }
    result = ResourceValidatedWorkflowDslExecutor().validate_resources(workflow)
    assert result.is_error and result.valid is False and result.retryable is False
    assert "platform WORB API key" in result.text


@pytest.mark.parametrize("workflow", [None, "bad", {}, {"nodes": None, "edges": []}])
def test_missing_validated_workflow_fails_without_resource_request(
    monkeypatch, workflow
):
    calls = []
    response = _structure_valid_response()
    response.json()["data"]["workflow"] = workflow
    monkeypatch.setattr(
        httpx.Client, "post", lambda _client, url, **kw: calls.append(url) or response
    )
    result = ResourceValidatedWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="test")
    )
    assert result.valid is False and result.is_error
    assert result.retryable is False
    assert len(calls) == 1 and calls[0].endswith("/dsl/validate")


@pytest.mark.parametrize("test_mode", [False, True])
def test_sdk_preparation_returns_the_actual_resource_checked_graph(
    monkeypatch, test_mode
):
    checked = []

    def post(url, **kwargs):
        if url.endswith("/dsl/validate"):
            return _valid_response()
        checked.append(kwargs["json"]["workflow"])
        return _resource_response(valid=True)

    monkeypatch.setattr(httpx.Client, "post", staticmethod(post))
    result = ResourceValidatedWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="workflow = server_graph()", test_mode=test_mode)
    )
    assert result.valid and not result.is_error
    assert result.raw_response is not None
    actual = result.raw_response["data"]["workflow"]
    assert checked == [actual]
    assert actual["name"] == "normalized-by-server"
    assert (
        {"execution_mode": "test"} in actual.get("execution_argos", [])
    ) is test_mode
    assert "execution_argos" not in VALIDATED_WORKFLOW
    assert result.raw_response["data"]["valid"] is True


def test_resource_outage_is_distinct_from_invalid_workflow():
    from harness_adapter.workflow_validation import _resource_observation

    result = _resource_observation(
        {
            "success": True,
            "data": {
                "valid": False,
                "errors": [
                    {
                        "code": "RESOURCE_CHECK_FAILED",
                        "source": "k8s",
                        "message": "unavailable",
                    }
                ],
            },
        }
    )
    assert result.retryable and result.is_error and result.failure_stage == "resources"
    assert (
        "RESOURCE_CHECK_FAILED" in result.text and "DSL is invalid" not in result.text
    )


@pytest.mark.parametrize("cookie", [None, "session=original"])
def test_validation_transport_is_scoped_and_rejects_response_cookies(
    monkeypatch, cookie
):
    calls = []
    clients = []
    original = httpx.Client.send

    def send(client, request, **kwargs):
        clients.append(client)
        response = original(client, request, **kwargs)
        assert not client.cookies
        return response

    def respond(_transport, request):
        calls.append(request.url.path)
        assert request.headers.get("cookie") == cookie
        assert request.headers["authorization"] == "Bearer original"
        assert request.headers["x-cluster"] == "example#pre"
        assert set(request.extensions["timeout"].values()) == {6.25}
        return httpx.Response(
            200,
            json=_valid_response().json(),
            headers={"Set-Cookie": "session=unexpected; Path=/; Secure"},
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    headers = {"authorization": "Bearer original", "x-cluster": "example#pre"}
    if cookie:
        headers["cookie"] = cookie
    executor = ResourceValidatedWorkflowDslExecutor(
        endpoint_url="https://example.invalid/dsl/validate",
        headers=headers,
        timeout=6.25,
    )
    for _ in range(2):
        assert executor(ValidateWorkflowDslAction(dsl="test")).valid
        assert clients[-1].is_closed
    assert calls == ["/dsl/validate", "/resources/validate"] * 2
    assert clients[0] is clients[1] and clients[2] is clients[3]
    assert clients[0] is not clients[2]


@pytest.mark.parametrize("failure", ["transport", "resources"])
def test_validation_transport_error_closes_without_retry(monkeypatch, failure):
    calls = []

    def post(client, url, **kwargs):
        calls.append(client)
        if failure == "transport" or url.endswith("/resources/validate"):
            raise httpx.ReadTimeout("timeout")
        return _valid_response()

    monkeypatch.setattr(httpx.Client, "post", post)
    result = ResourceValidatedWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="test")
    )
    assert result.failure_stage == failure and result.retryable and result.is_error
    assert len(calls) == (1 if failure == "transport" else 2)
    assert all(client.is_closed for client in calls)
