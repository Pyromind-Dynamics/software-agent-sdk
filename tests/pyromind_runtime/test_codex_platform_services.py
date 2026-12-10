import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from pydantic import SecretStr

from harness_adapter.actor_workspace import ActorTransport, ActorWorkspace
from harness_adapter.business_tool_host import PlatformBusinessToolHost
from harness_adapter.codex_adapter.actor_manager import ActorExecutionManager
from harness_adapter.codex_adapter.platform_executor import (
    ExecutorIdentity,
    PlatformExecutor,
    SandboxEndpoint,
)
from harness_adapter.codex_adapter.platform_services import PlatformExecutionServices
from harness_adapter.codex_adapter.product_tools import ProductHooks
from harness_adapter.codex_adapter.sdk_tunnel import SDKRequest
from harness_adapter.codex_adapter.state import CodexSessionStore, SessionRecord
from harness_adapter.codex_adapter.terminal_bridge import TerminalExecServerBridge
from harness_adapter.sandbox_runtime import SandboxExecutionManager
from harness_adapter.sandbox_workspace import SandboxWorkspace
from harness_adapter.session_files import SessionFiles
from harness_adapter.submission_ledger import (
    SubmissionReceipt,
    SubmissionRejected,
    SubmissionUncertain,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    TaskCorrelation,
)
from pyromind_runtime.ports.harness import ExternalTaskNotification, SessionSpec


@pytest.fixture
async def platform_execution(tmp_path, monkeypatch):
    spec = SessionSpec(
        conversation_id="c",
        workspace_root=str(tmp_path / "c"),
        user_id="42",
        profile_id="echomind",
        tool_allowlist=(
            "terminal",
            "business_tool",
            "df_submit_pipeline",
            "df_submit_evaluation",
        ),
    )
    context = RequestContext(user_id="42", profile_id="echomind", x_cluster="cn-east-1")
    manager = Mock(spec=SandboxExecutionManager)
    manager.stage_resources = AsyncMock()
    manager.pause = AsyncMock()
    executor = PlatformExecutor(
        manager,
        SessionFiles(tmp_path / "c", namespace="codex-tools"),
        Mock(spec=SandboxWorkspace),
        SandboxEndpoint(
            base_url="https://platform.example/api/v1",
            ws_base_url="https://cluster.example/api/v1",
            sandbox_id="sb-current",
            api_key=SecretStr("server-platform-key"),
            workspace_path="/workspace/.pyromind-agent/c",
            storage_path="/workspace",
            cluster="cn-east-1",
        ),
        ExecutorIdentity(uid=0, gid=0, home="/home/private", executable="/tmp/codex"),
    )
    monkeypatch.setattr(PlatformExecutor, "prepare", AsyncMock(return_value=executor))
    monkeypatch.setattr(
        "harness_adapter.codex_adapter.platform_services.async_fetch_token",
        AsyncMock(
            return_value=("server-http-ticket", 300, "https://cluster.example/api/v1")
        ),
    )
    bridge = Mock(spec=TerminalExecServerBridge)
    bridge.start = AsyncMock()
    bridge.close = AsyncMock()
    bridge.url = "ws://127.0.0.1:12345/"
    bridge.token = SecretStr("short-executor-ticket")
    monkeypatch.setattr(
        "harness_adapter.codex_adapter.platform_services.TerminalExecServerBridge",
        Mock(return_value=bridge),
    )
    business = Mock(spec=PlatformBusinessToolHost)
    business.specs.return_value = [
        {"name": name, "description": name, "input_schema": {"type": "object"}}
        for name in ("business_tool", "df_submit_pipeline", "df_submit_evaluation")
    ]
    business.execute = AsyncMock(
        return_value={"content": [{"type": "text", "text": "server-platform-key"}]}
    )
    services = PlatformExecutionServices(
        tmp_path,
        business_tools=business,
        skills_directory=tmp_path,
        hooks=ProductHooks(),
        platform_sdk_enabled=False,
        manager_factory=lambda _: manager,
    )
    prepared = await services.prepare(spec, context)
    try:
        yield services, spec, context, prepared, business
    finally:
        await services.release(spec, context)


async def test_native_tools_do_not_export_harness_keys_to_workers(platform_execution):
    services, spec, context, prepared, business = platform_execution
    assert [tool["name"] for tool in prepared.tools] == ["business_tool"]
    for name in ("df_submit_pipeline", "df_submit_evaluation"):
        with pytest.raises(PermissionError, match="scoped credential proxy"):
            await services.execute_tool(spec, context, name, {}, "call")
    business.execute.assert_not_awaited()
    output = await services.execute_tool(spec, context, "business_tool", {}, "call")
    assert "server-platform-key" not in json.dumps(output)
    assert "server-platform-key" not in json.dumps(prepared.environment_variables)


async def test_actor_route_preserves_established_sandbox_sessions(
    platform_execution, monkeypatch
):
    services, spec, context, _, _ = platform_execution
    monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_URL", "http://localhost:8081")
    monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_TARGET", "owner/appv15")
    assert isinstance(services._manager(spec), ActorExecutionManager)
    files = SessionFiles(services._root / spec.conversation_id, namespace="codex-tools")
    files.directory.mkdir(parents=True, exist_ok=True)
    files.sandbox_path.write_text("{}")
    state = CodexSessionStore(services._root, spec.conversation_id)
    state.save(SessionRecord(spec=spec, cluster=context.x_cluster or "cn-east-1"))
    assert isinstance(services._manager(spec), ActorExecutionManager)
    record = state.load(context)
    record.thread_id = "existing-native-thread"
    state.save(record)
    assert isinstance(services._manager(spec), SandboxExecutionManager)
    (files.directory / "actor-workspace.json").write_text("{}")
    assert isinstance(services._manager(spec), ActorExecutionManager)


async def test_actor_launcher_uses_image_python_and_preserves_empty_groups(
    platform_execution,
):
    services, spec, _, _, _ = platform_execution
    executor = services._leases[spec.conversation_id].executor
    executor.workspace = ActorWorkspace(
        working_dir="/workspace/session",
        transport=ActorTransport("http://localhost:8081", "owner/appv15"),
    )
    assert executor.control_python == "python3"
    prefix = executor.command_prefix()
    assert "--clear-groups" not in prefix
    assert "--bounding-set=-all" in prefix
    assert "--no-new-privs" in prefix


async def test_a_new_turn_cannot_submit_an_existing_project_attempt_again(
    platform_execution,
):
    services, spec, context, _, _ = platform_execution
    lease = services._leases[spec.conversation_id]
    address = TaskCorrelation(
        conversation_id=spec.conversation_id,
        task_kind="workflow_run",
        cluster="cn-east-1",
        origin_run_id="original-turn",
        execution=ProjectTaskReference(
            project_id="project", task_id="train", attempt=1, plan_sequence=1
        ),
    )
    workflow = {"nodes": [], "edges": []}
    create = AsyncMock(
        return_value=SubmissionReceipt(
            task_id="prior", name="training", status="Pending"
        )
    )
    await lease.ledger.submit(
        {"out_id": address.to_out_id(), "workflow": workflow},
        authorized_out_ids={address.to_out_id()},
        create=create,
    )
    guard = AsyncMock(return_value="prior")
    services.product_tools.hooks.plan_submission = guard
    await services._guard(lease, {"workflow": workflow}, address)
    guard.assert_awaited_with(
        spec.conversation_id, "train", 1, context, workflow=workflow
    )
    renewed = address.model_copy(update={"origin_run_id": "resumed-turn"})
    with pytest.raises(SubmissionUncertain, match="already has"):
        await services._guard(lease, {"workflow": workflow}, renewed)
    create.assert_awaited_once()
    assert len(lease.ledger.receipts()) == 1


@pytest.mark.parametrize("credential", ["private-wandb-key", None, "**********"])
async def test_wandb_reference_is_resolved_only_in_the_authorized_server_request(
    platform_execution, monkeypatch, credential
):
    services, spec, _, _, _ = platform_execution
    lease = services._leases[spec.conversation_id]
    calls = []

    def handle(request):
        calls.append(request)
        assert request.headers["authorization"] == "Bearer server-http-ticket"
        assert request.headers["x-cluster"] == "cn-east-1"
        assert request.url.host == "cluster.example"
        if request.method == "GET":
            assert request.url.params["names"] == "PyroMindWandbConfigBuilderNode"
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {
                        "nodes": [
                            {
                                "name": "PyroMindWandbConfigBuilderNode",
                                "input": {
                                    "required": {
                                        "wandb_api_key": [
                                            "STRING",
                                            {"default": credential},
                                        ]
                                    }
                                },
                            }
                        ]
                    },
                },
            )
        submitted = json.loads(request.content)
        assert submitted["workflow"]["nodes"][0]["data"]["config"] == {
            "wandb_api_key": credential
        }
        return httpx.Response(200, json={"success": True, "data": credential})

    client_type = httpx.AsyncClient
    monkeypatch.setattr(
        "harness_adapter.codex_adapter.platform_services.httpx.AsyncClient",
        lambda **kwargs: client_type(transport=httpx.MockTransport(handle), **kwargs),
    )
    request = SDKRequest(
        method="POST",
        path="/studio/tasks",
        cluster="cn-east-1",
        body={
            "workflow": {
                "nodes": [
                    {
                        "data": {
                            "nodeType": "PyroMindWandbConfigBuilderNode",
                            "config": {"wandb_api_key": "WANDB_API_KEY"},
                        }
                    }
                ]
            }
        },
    )
    if credential == "private-wandb-key":
        reply = await services._forward(lease, request)
        assert credential not in json.dumps(reply.body)
        assert credential not in json.dumps(request.body)
        assert len(calls) == 2
    else:
        with pytest.raises(SubmissionRejected):
            await services._forward(lease, request)
        assert len(calls) == 1


@pytest.mark.parametrize(
    ("conversation_id", "cluster", "allowed"),
    [
        ("c", None, True),
        ("c", "cn-east-1", True),
        ("c", "us-west-1", False),
        ("another-conversation", None, False),
    ],
)
async def test_internal_continuation_uses_the_authorized_execution_binding(
    platform_execution, conversation_id, cluster, allowed
):
    _, _, context, prepared, _ = platform_execution
    assert prepared.external_task is not None
    notification = ExternalTaskNotification(
        task_id="project-continue:2:project:train",
        kind="project_continue",
        status="succeeded",
        hidden_text="Execute the approved next attempt.",
        correlation=TaskCorrelation(
            conversation_id=conversation_id,
            task_kind="project_continue",
            cluster=cluster,
            execution=ProjectTaskReference(
                project_id="project", task_id="train", attempt=2, plan_sequence=1
            ),
        ),
    )
    if allowed:
        await prepared.external_task(notification, context)
    else:
        with pytest.raises(PermissionError, match="another execution scope"):
            await prepared.external_task(notification, context)
