import json as jsonlib
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from pydantic import SecretStr

from pyromind_common.sdk.conversation.secret_registry import SecretRegistry
from pyromind_common.sdk.secret import StaticSecret
from pyromind_common.sdk.tool import Tool
from pyromind_common.sdk.tool.registry import resolve_tool
from pyromind_common.sdk.workspace.local import LocalWorkspace
from pyromind_common.tools.workflow import (
    ValidateWorkflowDslAction,
    ValidateWorkflowDslExecutor,
    ValidateWorkflowDslObservation,
    ValidateWorkflowDslTool,
    WorkflowValidationIssue,
)
from pyromind_common.tools.workflow.validate_workflow_dsl import (
    PRE_VALIDATE_URL,
    PROD_VALIDATE_URL,
    PYROMIND_VALIDATE_AUTH_COOKIE_SECRET,
    PYROMIND_VALIDATE_HEADERS_STATE_KEY,
)


class _Response:
    def __init__(self, status_code: int, payload: Any, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _valid_response() -> _Response:
    return _Response(
        200,
        {
            "success": True,
            "data": {
                "valid": True,
                "workflow_id": "workflow-1",
                "errors": [],
                "warnings": [],
            },
            "message": None,
            "error_code": None,
        },
    )


def _fake_conversation(
    tmp_path: Path,
    *,
    secret_registry: SecretRegistry | None = None,
    agent_state: dict[str, Any] | None = None,
):
    return type(
        "FakeConversation",
        (),
        {
            "workspace": LocalWorkspace(working_dir=tmp_path),
            "state": type(
                "FakeState",
                (),
                {
                    "secret_registry": secret_registry or SecretRegistry(),
                    "agent_state": agent_state or {},
                },
            )(),
        },
    )()


@pytest.mark.parametrize(
    ("route", "endpoint", "forwarded"),
    [
        (None, PROD_VALIDATE_URL, "us-west-1"),
        ("us-west-2", PROD_VALIDATE_URL, "us-west-2"),
        ("us-west-2#pre", PRE_VALIDATE_URL, "us-west-2#pre"),
        (
            "us-west-1#pre2",
            PRE_VALIDATE_URL.replace("pre-api-portal", "pre2-api-portal"),
            "us-west-1#pre2",
        ),
    ],
)
def test_validation_uses_request_route(monkeypatch, route, endpoint, forwarded):
    calls = []

    def fake_post(url, *, headers, **kwargs):
        calls.append((url, headers["x-cluster"]))
        return _valid_response()

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setenv("APP_ENV", "pre")
    headers = {"x-cluster": route} if route else {}
    action = ValidateWorkflowDslAction(dsl="# workflow: demo\n")
    assert ValidateWorkflowDslExecutor(headers=headers)(action).valid
    assert calls[-1] == (endpoint, forwarded)

    custom = "https://validator.example/dsl/validate"
    assert ValidateWorkflowDslExecutor(endpoint_url=custom, headers=headers)(
        action
    ).valid
    assert calls[-1] == (custom, forwarded)


def _node(node_id, kind, **config):
    return {"id": node_id, "data": {"nodeType": kind, "config": config}}


def _edge(source, target, port):
    return {"source": source, "target": target, "targetHandle": port}


@pytest.mark.parametrize("debug", [False, True])
def test_grpo_reader_warns_about_empty_test_runs_without_changing_mode(
    monkeypatch, debug
):
    response = _valid_response()
    workflow = {
        "nodes": [_node("14", "ModelValidateGRPODataloaderNode", limit=2)],
        "edges": [],
    }
    response.json()["data"]["workflow"] = workflow
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: response)
    result = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="reader", test_mode=debug)
    )
    assert result.valid and not result.errors
    assert result.raw_response is not None
    graph = result.raw_response["data"]["workflow"]
    assert graph.get("execution_argos", []) == (
        [{"execution_mode": "test"}] if debug else []
    )
    if debug:
        assert [w.code for w in result.warnings] == ["GRPO_READER_TEST_MODE"]
        assert "validated_rows=0" in result.text and "workflow_run" in result.text
    else:
        assert not result.warnings


@pytest.mark.parametrize(
    ("extra", "valid"),
    [(None, False), ({}, True), ({"grpo_collator_entry": " "}, False)],
)
def test_vision_grpo_requires_connected_collator(monkeypatch, extra, valid):
    response = _valid_response()
    edges = [_edge("1", "2", "dataset_kind_config"), _edge("2", "4", "dataset_config")]
    if extra is not None:
        edges.append(_edge("3", "2", "dataset_extra_config"))
    response.json()["data"]["workflow"] = {
        "nodes": [
            _node("1", "DatasetConfigBuilderVisionNode"),
            _node("2", "DatasetConfigBuilderNode"),
            _node("3", "DatasetExtraConfigBuilderNode", **(extra or {})),
            _node("4", "ModelTrainGRPONode"),
        ],
        "edges": edges,
    }
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: response)
    result = ValidateWorkflowDslExecutor()(ValidateWorkflowDslAction(dsl="train"))
    assert result.valid is valid
    if not valid:
        (issue,) = result.errors
        assert (issue.node_id, issue.code) == ("2", "GRPO_VISION_COLLATOR_MISSING")
        assert "grpo_collator_entry" in result.text


@pytest.mark.parametrize(
    ("accum", "workers", "dynamic_batch", "valid"),
    [
        (1, 1, False, False),
        (2, 1, False, True),
        (1, 2, False, True),
        (1, 1, True, True),
    ],
)
def test_grpo_validates_connected_generation_batch(
    monkeypatch, accum, workers, dynamic_batch, valid
):
    response = _valid_response()
    edges = [_edge("6", "12", "training_config"), _edge("9", "12", "grpo_extra_config")]
    if dynamic_batch:
        edges.append(_edge("5", "6", "batch_size"))
    response.json()["data"]["workflow"] = {
        "nodes": [
            _node("5", "PrimitiveNode", value=2),
            _node("6", "TrainingConfigBuilderNode", batch_size=1, grad_accum=accum),
            _node("9", "GRPOTrainingExtraConfigBuilderNode", num_generations=2),
            _node("12", "ModelTrainGRPONode", gpu_count=workers),
            _node("13", "GRPOTrainingExtraConfigBuilderNode", num_generations=7),
        ],
        "edges": edges,
    }
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: response)
    result = ValidateWorkflowDslExecutor()(ValidateWorkflowDslAction(dsl="train"))
    assert result.valid is valid
    assert result.raw_response and result.raw_response["data"]["valid"] is valid
    if not valid:
        (issue,) = result.errors
        assert (issue.node_id, issue.code) == ("12", "GRPO_GENERATION_BATCH_MISMATCH")
        assert "generation_batch_size=1" in result.text
        assert "num_generations=2" in result.text


def test_validate_workflow_dsl_posts_payload_and_preserves_issue_fields(monkeypatch):
    calls: dict[str, Any] = {}

    def fake_post(url, *, headers, json, timeout):
        calls.update(
            {
                "url": url,
                "headers": headers,
                "json": json,
                "timeout": timeout,
            }
        )
        return _Response(
            200,
            {
                "success": True,
                "data": {
                    "valid": False,
                    "workflow_id": "8ca009ae-d7c9-4a5a-ae51-6faee07eded4",
                    "errors": [
                        {
                            "code": "NODE_NOT_FOUND",
                            "level": "error",
                            "workflow_id": ("8ca009ae-d7c9-4a5a-ae51-6faee07eded4"),
                            "node_id": "1",
                            "node_type": "CloneAndCacheModel1",
                            "node_name": "Clone model",
                            "field": "nodes[1]",
                            "message": "Node not found",
                            "source": "k8s",
                            "detail": {
                                "location": "nodes[1]",
                                "target_node_line": 4,
                                "node_code": (
                                    "n6a71806 = CloneAndCacheModel1"
                                    "(id=1, model=nfbc9d56.value)"
                                ),
                                "target_node_code": (
                                    "n6a71806 = CloneAndCacheModel1"
                                    "(id=1, model=nfbc9d56.value)"
                                ),
                            },
                        }
                    ],
                    "warnings": [],
                },
                "message": None,
                "error_code": None,
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    executor = ValidateWorkflowDslExecutor(
        endpoint_url="https://validator.test/validate",
        headers={"x-cluster": "us-west-1#pre"},
        timeout=5.0,
    )

    observation = executor(
        ValidateWorkflowDslAction(
            name="workflow",
            dsl="# workflow: clone-xyflow\nnode = CloneAndCacheModel1(id=1)\n",
        )
    )

    assert isinstance(observation, ValidateWorkflowDslObservation)
    assert not observation.is_error
    assert observation.success is True
    assert observation.valid is False
    assert observation.workflow_id == "8ca009ae-d7c9-4a5a-ae51-6faee07eded4"
    assert observation.errors[0].code == "NODE_NOT_FOUND"
    assert observation.errors[0].node_id == "1"
    assert observation.errors[0].node_name == "Clone model"
    assert observation.errors[0].detail["target_node_line"] == 4
    assert observation.errors[0].detail["node_code"].startswith("n6a71806")
    assert observation.errors[0].detail["target_node_code"].startswith("n6a71806")
    assert observation.retryable is False
    assert observation.failure_stage == "platform_schema"
    assert "line=4" in observation.text
    assert "dsl_code: n6a71806 = CloneAndCacheModel1" in observation.text
    assert calls == {
        "url": "https://validator.test/validate",
        "headers": {
            "accept": "*/*",
            "content-type": "application/json",
            "x-cluster": "us-west-1#pre",
        },
        "json": {
            "name": "workflow",
            "dsl": "# workflow: clone-xyflow\nnode = CloneAndCacheModel1(id=1)\n",
        },
        "timeout": 5.0,
    }


def test_validate_workflow_dsl_reads_workflow_file_when_dsl_omitted(
    monkeypatch, tmp_path
):
    calls: dict[str, Any] = {}

    def fake_post(url, *, headers, json, timeout):
        calls["json"] = json
        return _valid_response()

    (tmp_path / "public_data" / "workflow_canvas").mkdir(parents=True)
    (tmp_path / "public_data" / "workflow_canvas" / "workflow.py").write_text(
        "# workflow: from-file\n", encoding="utf-8"
    )
    monkeypatch.setattr(httpx, "post", fake_post)

    observation = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl_path="public_data/workflow_canvas/workflow.py"),
        cast(Any, _fake_conversation(tmp_path)),
    )

    assert not observation.is_error
    assert calls["json"] == {
        "name": "workflow",
        "dsl": "# workflow: from-file\n",
    }


@pytest.mark.parametrize("inline", [False, True])
def test_validation_rejects_json_before_contacting_platform(
    monkeypatch, tmp_path, inline
):
    source = '{"nodes": [{"id": "1"}], "edges": []}'
    path = tmp_path / "workflow.json"
    path.write_text(source, encoding="utf-8")
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("unexpected POST"))
    action = (
        ValidateWorkflowDslAction(dsl=source)
        if inline
        else ValidateWorkflowDslAction(dsl_path=path.name)
    )
    result = ValidateWorkflowDslExecutor()(
        action, cast(Any, _fake_conversation(tmp_path))
    )
    assert result.is_error
    assert "workflow.py" in result.text


def test_validate_workflow_dsl_defaults_to_canonical_workflow_path(
    monkeypatch, tmp_path
):
    calls: dict[str, Any] = {}

    def fake_post(url, *, headers, json, timeout):
        calls["json"] = json
        return _valid_response()

    (tmp_path / "public_data" / "workflow_canvas").mkdir(parents=True)
    (tmp_path / "public_data" / "workflow_canvas" / "workflow.py").write_text(
        "# workflow: default-path\n", encoding="utf-8"
    )
    monkeypatch.setattr(httpx, "post", fake_post)

    observation = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(),
        cast(Any, _fake_conversation(tmp_path)),
    )

    assert not observation.is_error
    assert calls["json"] == {
        "name": "workflow",
        "dsl": "# workflow: default-path\n",
    }


def test_validate_workflow_dsl_reports_missing_workflow_file(monkeypatch, tmp_path):
    def fake_post(url, *, headers, json, timeout):
        raise AssertionError("validation API should not be called")

    monkeypatch.setattr(httpx, "post", fake_post)

    observation = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl_path="public_data/workflow_canvas/workflow.py"),
        cast(Any, _fake_conversation(tmp_path)),
    )

    assert observation.is_error
    assert "workflow.py" in observation.text
    assert "does not exist" in observation.text


@pytest.mark.parametrize("dsl_path", ["../workflow.py", "/tmp/workflow.py"])
def test_validate_workflow_dsl_rejects_paths_outside_workspace(
    monkeypatch, tmp_path, dsl_path
):
    def fake_post(url, *, headers, json, timeout):
        raise AssertionError("validation API should not be called")

    monkeypatch.setattr(httpx, "post", fake_post)
    observation = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl_path=dsl_path),
        cast(Any, _fake_conversation(tmp_path)),
    )

    assert observation.is_error
    assert "stay inside the workspace" in observation.text


def test_validate_workflow_dsl_rejects_symlink(monkeypatch, tmp_path):
    def fake_post(url, *, headers, json, timeout):
        raise AssertionError("validation API should not be called")

    target = tmp_path / "target.py"
    target.write_text("# workflow\n", encoding="utf-8")
    link = tmp_path / "workflow.py"
    link.symlink_to(target)
    monkeypatch.setattr(httpx, "post", fake_post)

    observation = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl_path="workflow.py"),
        cast(Any, _fake_conversation(tmp_path)),
    )

    assert observation.is_error
    assert "must not contain symlinks" in observation.text


def test_validate_workflow_dsl_tool_schema_exposes_only_dsl_path():
    schema = ValidateWorkflowDslAction.model_json_schema()

    assert "dsl_path" in schema["properties"]
    assert "dsl" not in schema["properties"]


def test_validate_workflow_dsl_resolves_headers_from_conversation_secrets(
    monkeypatch,
):
    calls: dict[str, Any] = {}

    def fake_post(url, *, headers, json, timeout):
        calls["headers"] = headers
        return _Response(
            200,
            {
                "success": True,
                "data": {
                    "valid": True,
                    "workflow_id": "workflow-1",
                    "errors": [],
                    "warnings": [],
                },
                "message": None,
                "error_code": None,
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    secret_registry = SecretRegistry()
    secret_registry.update_secrets(
        {
            "PYROMIND_VALIDATE_AUTH_COOKIE": StaticSecret(
                value=SecretStr("auth_token=session-token")
            )
        }
    )
    conversation = _fake_conversation(Path("/tmp"), secret_registry=secret_registry)
    executor = ValidateWorkflowDslExecutor(
        secret_headers={"cookie": "PYROMIND_VALIDATE_AUTH_COOKIE"}
    )

    observation = executor(
        ValidateWorkflowDslAction(dsl="# workflow: demo\n"),
        cast(Any, conversation),
    )

    assert not observation.is_error
    assert calls["headers"]["cookie"] == "auth_token=session-token"


def test_validate_workflow_dsl_uses_websocket_validation_context(monkeypatch):
    calls: dict[str, Any] = {}

    def fake_post(url, *, headers, json, timeout):
        calls["headers"] = headers
        return _valid_response()

    monkeypatch.setattr(httpx, "post", fake_post)
    secret_registry = SecretRegistry()
    secret_registry.update_secrets(
        {
            PYROMIND_VALIDATE_AUTH_COOKIE_SECRET: StaticSecret(
                value=SecretStr("auth_token=websocket-token")
            )
        }
    )
    conversation = _fake_conversation(
        Path("/tmp"),
        secret_registry=secret_registry,
        agent_state={
            PYROMIND_VALIDATE_HEADERS_STATE_KEY: {"x-cluster": "websocket-cluster"}
        },
    )
    executor = ValidateWorkflowDslExecutor(headers={"x-cluster": "request-cluster"})

    observation = executor(
        ValidateWorkflowDslAction(dsl="# workflow: demo\n"),
        cast(Any, conversation),
    )

    assert not observation.is_error
    assert calls["headers"]["cookie"] == "auth_token=websocket-token"
    assert calls["headers"]["x-cluster"] == "websocket-cluster"


def test_validate_workflow_dsl_marks_api_failure_as_tool_error(monkeypatch):
    def fake_post(url, *, headers, json, timeout):
        return _Response(
            200,
            {
                "success": False,
                "data": None,
                "message": "login required",
                "error_code": "AUTH_REQUIRED",
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    observation = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="# workflow: demo\n")
    )

    assert observation.is_error
    assert observation.success is False
    assert observation.message == "login required"
    assert observation.error_code == "AUTH_REQUIRED"
    assert observation.retryable is False
    assert observation.failure_stage == "transport"
    assert "AUTH_REQUIRED" in observation.text


def test_validate_workflow_dsl_reports_transport_and_json_errors(monkeypatch):
    request = httpx.Request("POST", "https://validator.test/validate")

    def raise_connect_error(url, *, headers, json, timeout):
        raise httpx.ConnectError("network down", request=request)

    monkeypatch.setattr(httpx, "post", raise_connect_error)
    observation = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="# workflow: demo\n")
    )
    assert observation.is_error
    assert "ConnectError" in observation.text
    assert observation.retryable is True
    assert observation.failure_stage == "transport"

    def return_invalid_json(url, *, headers, json, timeout):
        return _Response(
            200,
            jsonlib.JSONDecodeError("bad json", doc="{", pos=0),
        )

    monkeypatch.setattr(httpx, "post", return_invalid_json)
    observation = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="# workflow: demo\n")
    )
    assert observation.is_error
    assert "invalid JSON" in observation.text
    assert observation.retryable is False
    assert observation.failure_stage == "transport"

    def return_service_unavailable(url, *, headers, json, timeout):
        return _Response(503, {}, text="temporarily unavailable")

    monkeypatch.setattr(httpx, "post", return_service_unavailable)
    observation = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="# workflow: demo\n")
    )
    assert observation.is_error
    assert observation.retryable is True
    assert observation.failure_stage == "transport"


def test_validate_workflow_dsl_401_scopes_retryability_to_the_request(monkeypatch):
    def return_unauthorized(url, *, headers, json, timeout):
        return _Response(401, {}, text="login required")

    monkeypatch.setattr(httpx, "post", return_unauthorized)

    observation = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="# workflow: demo\n")
    )

    assert observation.is_error
    assert observation.retryable is False
    assert observation.failure_stage == "transport"
    assert "retryable=false" in observation.text
    assert "HTTP 401" in observation.text
    assert "Stop after this call" not in observation.text
    assert "do not call validate_workflow_dsl again" not in observation.text
    assert "do not use terminal commands" in observation.text.lower()


def test_validate_workflow_dsl_classifies_deterministic_failure_stages(monkeypatch):
    issue: dict[str, Any] = {}

    def fake_post(url, *, headers, json, timeout):
        return _Response(
            200,
            {
                "success": True,
                "data": {
                    "valid": False,
                    "workflow_id": "workflow-1",
                    "errors": [issue],
                    "warnings": [],
                },
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    executor = ValidateWorkflowDslExecutor()
    action = ValidateWorkflowDslAction(dsl="# workflow: demo\n")

    issue.update(
        code="DSL_PARSE_FAILED",
        level="error",
        source="dsl",
        message="invalid syntax",
    )
    observation = executor(action)
    assert observation.failure_stage == "dsl_parse"
    assert observation.retryable is False

    issue.clear()
    issue.update(
        code="WORKFLOW_SCHEMA_INVALID",
        level="error",
        source="xyflow",
        message="invalid workflow schema",
    )
    observation = executor(action)
    assert observation.failure_stage == "sdk_schema"
    assert observation.retryable is False


def test_parser_hint_shows_only_unsupported_parameters() -> None:
    from pyromind_common.tools.workflow.validate_workflow_dsl import _format_issue

    detail = {
        "line": 1,
        "raw_error": (
            "Line 1: unsupported value type for parameter 'dataset_kind_config'; "
            "Line 1: unsupported value type for parameter 'dataset_extra_config'; "
            "Line 1: unsupported value type for parameter '/private/path'; "
            "cannot display credentials"
        ),
    }
    issue = WorkflowValidationIssue(
        code="DSL_PARSE_FAILED",
        message="invalid",
        level="error",
        source="dsl",
        detail=detail,
    )
    text = _format_issue(issue)
    assert "dataset_kind_config, dataset_extra_config" in text
    assert "separate top-level assignments" in text
    assert "private" not in text and "credentials" not in text


def test_validate_workflow_dsl_tool_is_explicitly_available() -> None:
    tool = ValidateWorkflowDslTool.create(
        endpoint_url="https://validator.test/validate",
        headers={"x-cluster": "us-west-1#pre"},
        timeout=1,
    )[0]
    assert tool.name == "validate_workflow_dsl"
    assert tool.annotations is not None
    assert tool.annotations.readOnlyHint is True
    assert tool.annotations.openWorldHint is True
    assert "when retryable=false" in tool.description
    assert "xyflow" not in tool.description.lower()
    assert "xyflow" not in jsonlib.dumps(tool.to_mcp_tool()["inputSchema"]).lower()
    assert "validated_workflow_path" in tool.description
    assert "do not use terminal commands" in tool.description
    assert "headers" not in tool.action_type.model_fields
    assert "secret_headers" not in tool.action_type.model_fields

    resolved = resolve_tool(
        Tool(
            name="validate_workflow_dsl",
            params={"endpoint_url": "https://validator.test/validate"},
        ),
        cast(Any, None),
    )
    assert isinstance(resolved[0], ValidateWorkflowDslTool)


def test_validate_workflow_dsl_output_schema_describes_api_fields() -> None:
    success_description = ValidateWorkflowDslObservation.model_fields[
        "success"
    ].description
    valid_description = ValidateWorkflowDslObservation.model_fields["valid"].description
    detail_description = WorkflowValidationIssue.model_fields["detail"].description
    source_description = WorkflowValidationIssue.model_fields["source"].description
    retryable_description = ValidateWorkflowDslObservation.model_fields[
        "retryable"
    ].description
    failure_stage_description = ValidateWorkflowDslObservation.model_fields[
        "failure_stage"
    ].description

    assert success_description is not None
    assert "BizResponse.success" in success_description
    assert valid_description is not None
    assert "WorkflowValidationResult" in valid_description
    assert detail_description is not None
    assert "1-based line numbers" in detail_description
    assert "node_code is the DSL statement for issue.node_id" in detail_description
    assert "target_node_line" in detail_description
    assert "target_node_code" in detail_description
    assert "source_node_code" in detail_description
    assert "source_node_id" in detail_description
    assert "available_inputs" in detail_description
    assert source_description is not None
    assert "dsl" in source_description
    assert "platform" in source_description
    assert "k8s" in source_description
    assert retryable_description is not None
    assert "408/429/5xx" in retryable_description
    assert failure_stage_description is not None
    assert "SDK workflow schema" in failure_stage_description


@pytest.mark.parametrize(
    "tracking", ["missing", "other", "connected", "inline", "debug"]
)
def test_grpo_tracking_warning_does_not_mutate_or_block_graph(monkeypatch, tracking):
    response = _valid_response()
    graph = {
        "nodes": [
            _node(
                "4",
                "ModelTrainGRPONode",
                **(
                    {"wandb_config": {"project": "old"}} if tracking == "inline" else {}
                ),
            ),
            _node(
                "5",
                "PyroMindWandbConfigBuilderNode",
                wandb_project="sample",
                wandb_api_key="Auto-fill",
            ),
            _node("6", "ModelTrainSFTNode"),
        ],
        "edges": [_edge("5", "4" if tracking == "connected" else "6", "wandb_config")]
        if tracking in {"connected", "other"}
        else [],
    }
    response.json()["data"]["workflow"] = graph
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: response)
    result = ValidateWorkflowDslExecutor()(
        ValidateWorkflowDslAction(dsl="grpo", test_mode=tracking == "debug")
    )
    assert result.valid and not result.errors
    assert result.raw_response is not None
    assert result.raw_response["data"]["workflow"]["edges"] == graph["edges"]
    if tracking in {"missing", "other"}:
        assert [(w.node_id, w.code) for w in result.warnings] == [
            ("4", "GRPO_TRACKING_UNBOUND")
        ]
        assert "Auto-fill" in result.text and "wandb_config" in result.text
    else:
        assert not result.warnings


@pytest.mark.parametrize(
    ("model_type", "dynamic", "warn"),
    [("auto", False, True), ("qwen3vl", False, False), ("auto", True, False)],
)
def test_vision_grpo_auto_architecture_warning(monkeypatch, model_type, dynamic, warn):
    response = _valid_response()
    edges = [_edge("1", "2", "dataset_kind_config"), _edge("2", "4", "dataset_config")]
    edges.append(_edge("5", "4", "model_config"))
    if dynamic:
        edges.append(_edge("6", "5", "model_type"))
    edges.append(_edge("3", "2", "dataset_extra_config"))
    response.json()["data"]["workflow"] = {
        "nodes": [
            _node("1", "DatasetConfigBuilderVisionNode"),
            _node("2", "DatasetConfigBuilderNode"),
            _node("3", "DatasetExtraConfigBuilderNode"),
            _node("4", "ModelTrainGRPONode"),
            _node("5", "ModelConfigBuilderNode", model_type=model_type),
            _node("6", "StringNode"),
        ],
        "edges": edges,
    }
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: response)
    result = ValidateWorkflowDslExecutor()(ValidateWorkflowDslAction(dsl="train"))
    assert result.valid
    assert any(w.code == "GRPO_VISION_AUTO_MODEL" for w in result.warnings) is warn
    if warn:
        assert "qwen3vl" in result.text
