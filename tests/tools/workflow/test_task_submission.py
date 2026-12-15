"""Tests for the shared workflow submission helper."""

from __future__ import annotations

import ssl
import subprocess
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from requests.adapters import HTTPAdapter

from pyromind_common.tools.workflow import task_submission
from pyromind_common.tools.workflow.task_submission import (
    _retry_transient,
    submit_workflow_task,
    workflow_submission_scope,
)
from pyromind_runtime.domain.task_correlation import TaskCorrelation, TaskOrigin


@pytest.mark.parametrize(
    ("headers", "route", "host"),
    [
        ({"X-Cluster": "us-west-2#pre"}, "us-west-2#pre", "pre-api-portal.pyromind.ai"),
        ({}, "us-west-1", "api-portal.pyromind.ai"),
    ],
)
def test_workflow_sdk_client_uses_request_route(monkeypatch, headers, route, host):
    monkeypatch.setenv("APP_ENV", "pre2")
    monkeypatch.setenv("PYROMIND_CLUSTER", "another-cluster")
    exchange = MagicMock(return_value="access-key")
    monkeypatch.setattr(task_submission, "get_api_key", exchange)

    client = task_submission.create_workflow_api_client(
        env=None, cluster=None, auth_token="session-token", headers=headers
    )

    assert exchange.call_args.kwargs["origin_headers"] == {"x-cluster": route}
    assert client.sandboxes.session.headers["X-Cluster"] == route
    assert client.sandboxes.base_url == f"https://{host}/api/v1"
    retry_adapter = client.studio.session.get_adapter("https://")
    assert isinstance(retry_adapter, HTTPAdapter)
    assert retry_adapter.max_retries.total == 0


class _FakeSSLError(OSError):
    """Mimics requests' SSLError (an OSError subclass) for SSL EOF."""


def test_retry_transient_recovers_after_transient_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "pyromind_common.tools.workflow.task_submission.time.sleep", MagicMock()
    )
    calls = []

    def operation() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise _FakeSSLError(
                "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in "
                "violation of protocol (_ssl.c:1028)"
            )
        return "ok"

    assert _retry_transient(operation) == "ok"
    assert len(calls) == 3


def test_retry_transient_reraises_after_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "pyromind_common.tools.workflow.task_submission.time.sleep", MagicMock()
    )
    operation = MagicMock(side_effect=ConnectionResetError("reset"))
    with pytest.raises(ConnectionResetError):
        _retry_transient(operation)
    assert operation.call_count == 3


def test_retry_transient_passes_through_non_network_errors() -> None:
    operation = MagicMock(side_effect=ValueError("bad payload"))
    with pytest.raises(ValueError, match="bad payload"):
        _retry_transient(operation)
    assert operation.call_count == 1


def test_retry_transient_covers_httpx_request_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "pyromind_common.tools.workflow.task_submission.time.sleep", MagicMock()
    )
    calls = []

    def operation() -> int:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("tls handshake failed")
        if len(calls) == 2:
            raise httpx.RemoteProtocolError("peer closed connection")
        return 42

    assert _retry_transient(operation) == 42
    assert len(calls) == 3


@pytest.mark.parametrize("retry_create", [False, True])
def test_submit_workflow_task_retries_only_when_explicitly_requested(
    monkeypatch: pytest.MonkeyPatch, retry_create: bool
) -> None:
    monkeypatch.setattr(
        "pyromind_common.tools.workflow.task_submission.time.sleep", MagicMock()
    )
    client = MagicMock()
    response = SimpleNamespace(task_id="task-1", status="Pending")
    client.studio.create.side_effect = [
        _FakeSSLError(str(ssl.SSLError("EOF occurred in violation of protocol"))),
        response,
    ]

    submit = partial(
        submit_workflow_task,
        client=client,
        workflow={"id": "w"},
        name="agent-edp",
        conversation_id="conv-1",
    )

    if retry_create:
        assert submit(retry_create=True).task_id == "task-1"
        assert client.studio.create.call_count == 2
    else:
        with workflow_submission_scope(TaskOrigin()) as scope:
            with pytest.raises(_FakeSSLError):
                submit()
            assert scope.outcome_uncertain
        assert client.studio.create.call_count == 1


@pytest.mark.parametrize("test_mode", [False, True])
def test_resource_rejection_prevents_platform_create_and_scope_registration(test_mode):
    client = MagicMock()
    workflow = {"id": "actual-frozen", "nodes": [], "edges": []}
    checked = []

    def reject(definition):
        checked.append(definition)
        raise ValueError("WORKFLOW_RESOURCES_INSUFFICIENT")

    with workflow_submission_scope(TaskOrigin(), resource_validator=reject) as scope:
        with pytest.raises(ValueError, match="WORKFLOW_RESOURCES_INSUFFICIENT"):
            submit_workflow_task(
                client=client,
                workflow=workflow,
                name="admission",
                conversation_id="c",
                test_mode=test_mode,
            )
        assert scope.submissions == {} and scope.direct_tasks == set()
        assert not scope.outcome_uncertain
    assert checked == [workflow]
    client.studio.create.assert_not_called()


def test_accepted_task_is_recorded_before_observer_failure():
    client = MagicMock()
    client.studio.create.return_value = SimpleNamespace(task_id="task-1")
    observer = MagicMock(side_effect=RuntimeError("registration failed"))

    with workflow_submission_scope(TaskOrigin(), on_submitted=observer) as scope:
        with pytest.raises(RuntimeError, match="registration failed"):
            submit_workflow_task(
                client=client, workflow={}, name="scene", conversation_id="c"
            )
        assert "task-1" in scope.submissions
        assert scope.direct_tasks == {"task-1"}
        assert scope.outcome_uncertain
    observer.assert_called_once_with("task-1", scope.submissions["task-1"])
    client.studio.create.assert_called_once()


def test_each_direct_task_checks_resources_before_create():
    client = MagicMock()
    client.studio.create.return_value = SimpleNamespace(
        task_id="task", status="Pending"
    )
    checked = []

    def admit(workflow):
        checked.append(workflow["id"])
        if len(checked) == 2:
            raise ValueError("RESOURCE_CHECK_FAILED")

    with workflow_submission_scope(TaskOrigin(), resource_validator=admit):
        submit_workflow_task(
            client=client, workflow={"id": "first"}, name="first", conversation_id="c"
        )
        with pytest.raises(ValueError, match="RESOURCE_CHECK_FAILED"):
            submit_workflow_task(
                client=client,
                workflow={"id": "second"},
                name="second",
                conversation_id="c",
            )
    assert checked == ["first", "second"]
    assert client.studio.create.call_count == 1


@pytest.mark.parametrize(
    ("cluster", "use_handler", "uses_mirror"),
    [
        ("cn-east-1", False, True),
        ("cn-east-1#pre", True, True),
        ("us-west-2", False, False),
    ],
)
def test_submit_workflow_task_applies_shanghai_pip_index(
    cluster, use_handler, uses_mirror
):
    original = (
        """sh -c 'printf "%s\\n" "$PIP_INDEX_URL" "$PIP_TRUSTED_HOST"'\n"""
        """pip() { printf "%s\\n" "$@"; }\n"""
        "pip install -i https://private.example/simple package\n"
        "exit 7"
    )
    node_types = [
        "CustomCommandCPUNode",
        "CustomCommandNode",
        "CustomCommandGPUNode",
        "ModelTrainSFTNode",
    ]
    workflow = {
        "nodes": [
            {"data": {"nodeType": node_type, "config": {"command": original}}}
            for node_type in node_types
        ]
    }
    result = SimpleNamespace(task_id="task-1", status="Pending")
    client = MagicMock()
    client.studio.cluster = cluster
    client.studio.create.return_value = result
    handler = MagicMock(return_value=result) if use_handler else None

    submit_workflow_task(
        client=client,
        workflow=workflow,
        name="test",
        conversation_id="conversation-1",
        submission_handler=handler,
        source_code="source workflow",
    )
    if handler:
        submitted, name, source_code = handler.call_args.args
        assert name == "test"
        assert source_code == "source workflow"
        client.studio.create.assert_not_called()
    else:
        submitted = client.studio.create.call_args.args[0].workflow.copy()
        submitted.pop("execution_argos")

    mirror = "http://mirrors.cloud.aliyuncs.com/pypi/simple/"
    trusted_host = "mirrors.cloud.aliyuncs.com"
    expected = (
        f"export PIP_INDEX_URL={mirror}\n"
        f"export PIP_TRUSTED_HOST={trusted_host}\n{original}"
        if uses_mirror
        else original
    )
    assert [node["data"]["config"]["command"] for node in workflow["nodes"]] == [
        original
    ] * len(node_types)
    commands = [node["data"]["config"]["command"] for node in submitted["nodes"]]
    assert commands == [expected, expected, expected, original]

    if uses_mirror:
        completed = subprocess.run(
            ["bash", "-c", commands[0]], capture_output=True, text=True, check=False
        )
        assert completed.returncode == 7
        assert completed.stdout.splitlines() == [
            mirror,
            trusted_host,
            "install",
            "-i",
            "https://private.example/simple",
            "package",
        ]
        submit_workflow_task(
            client=client,
            workflow=submitted,
            name="test",
            conversation_id="conversation-1",
        )
        repeated = client.studio.create.call_args.args[0].workflow
        (address,) = repeated["execution_argos"]
        assert (
            TaskCorrelation.model_validate_json(address["out_id"]).conversation_id
            == "conversation-1"
        )
        assert repeated == {**submitted, "execution_argos": [address]}


@pytest.mark.asyncio
async def test_concurrent_submission_scopes_keep_the_origin_and_task_kind():
    import asyncio

    from pyromind_common.tools.workflow.task_submission import workflow_submission_scope
    from pyromind_runtime.domain.task_correlation import (
        TaskOrigin,
        parse_task_correlation,
    )

    requests = {}
    admitted = []
    client = MagicMock()

    def create(request):
        requests[request.name] = request
        return SimpleNamespace(task_id=request.name, status="Pending")

    client.studio.create.side_effect = create

    async def submit(identity):
        origin = TaskOrigin(type="subagent", subagent_id=identity)
        with workflow_submission_scope(
            origin,
            resource_validator=lambda workflow: admitted.append(
                (identity, workflow["owner"])
            ),
        ) as scope:
            await asyncio.to_thread(
                submit_workflow_task,
                client=client,
                workflow={"owner": identity},
                name=identity,
                conversation_id="c",
                task_kind="data_preparation",
            )
            assert scope.submissions[identity].origin == origin
            return parse_task_correlation(
                requests[identity].workflow["execution_argos"][0]["out_id"]
            )

    first, second = await asyncio.gather(submit("worker-1"), submit("worker-2"))
    assert isinstance(first, TaskCorrelation) and isinstance(second, TaskCorrelation)
    assert first.subagent_id == "worker-1" and second.subagent_id == "worker-2"
    assert first.task_kind == second.task_kind == "data_preparation"
    assert sorted(admitted) == [("worker-1", "worker-1"), ("worker-2", "worker-2")]
    submit_workflow_task(client=client, workflow={}, name="main", conversation_id="c")
    assert len(admitted) == 2
    main = parse_task_correlation(
        requests["main"].workflow["execution_argos"][0]["out_id"]
    )
    assert isinstance(main, TaskCorrelation)
    assert main.type == "main" and main.subagent_id is None


def test_studio_receives_the_signed_runtime_reference():
    client = MagicMock()
    client.studio.create.return_value = SimpleNamespace(task_id="receipt")
    correlation = TaskCorrelation(
        conversation_id="c",
        task_kind="workflow_run",
        cluster="test",
        origin_run_id="baseline-run",
        signature="a" * 64,
    )
    submit = partial(
        submit_workflow_task,
        client=client,
        workflow={},
        name="baseline",
        correlation=correlation,
    )
    with pytest.raises(ValueError, match="return address"):
        submit(conversation_id="other")
    client.studio.create.assert_not_called()
    submit(conversation_id="c")
    assert client.studio.create.call_args.args[0].workflow["execution_argos"] == [
        {"out_id": correlation.to_out_id()}
    ]
