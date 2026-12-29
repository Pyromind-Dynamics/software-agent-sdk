import asyncio
import base64
import json
from dataclasses import replace
from functools import partial
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from pyromind_sdk.client.sandbox import SandboxClient
from pyromind_sdk.exec_stream import SandboxExecStreamError
from pyromind_sdk.rift.errors import RiftUnavailable
from pyromind_sdk.rift.ws_client import RiftWsClient

from harness_adapter.pi_adapter.adapter import PiAdapter, _PiSession
from harness_adapter.pi_adapter.agent_workspace import (
    AgentCommandTimeout,
    AgentConnectionLost,
    AgentWorkspace,
)
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.protocol import SandboxEndpointError
from harness_adapter.pi_adapter.runner import PiRunnerProcess
from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_common.sdk.workspace.models import CommandResult
from pyromind_runtime.domain.commands import UserMessageCommand
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.ports.harness import SessionSpec
from pyromind_runtime.ports.storage import EvaluationStorageUnavailableError


@pytest.fixture
def agent_session(tmp_path, monkeypatch):
    monkeypatch.setenv("PYROMIND_SANDBOX_TYPE", "agent")
    monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_URL", "http://old-router.test")
    monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_TARGET", "dev/legacy")
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    root = tmp_path / "chat"
    files = PiSessionFiles(root)
    files.initialize({})
    session = _PiSession(
        "chat",
        root,
        files,
        {},
        RequestContext(
            user_id="42", x_cluster="cn-east-1#pre", cookie="auth_token=token"
        ),
        runner=Mock(spec=PiRunnerProcess),
    )
    return adapter, session


@pytest.mark.parametrize(("tool", "prepare_sdk"), [("terminal", True), ("read", False)])
def test_echomind_agent_prewarms_sdk_only_for_authorized_terminals(
    agent_session, monkeypatch, tool, prepare_sdk
):
    adapter, session = agent_session
    session.context = replace(session.context, profile_id="echomind")
    session.config.update(profile_id="echomind", tool_allowlist=[tool])
    prewarm = Mock()
    monkeypatch.setattr(adapter._agent_sandbox, "prewarm", prewarm)
    adapter._prewarm_sandbox(session)
    assert prewarm.call_args.kwargs == {"prepare_sdk": prepare_sdk}


@pytest.mark.parametrize("reattach", [False, True])
async def test_first_message_prewarms_an_empty_echomind_session_once(
    agent_session, monkeypatch, tmp_path, reattach
):
    adapter, session = agent_session
    context = replace(session.context, profile_id="echomind")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.adapter.PiRunnerProcess",
        Mock(return_value=session.runner),
    )
    prewarm = Mock()
    monkeypatch.setattr(adapter._agent_sandbox, "prewarm", prewarm)
    spec = SessionSpec(
        conversation_id="empty",
        workspace_root=str(tmp_path / "empty"),
        user_id=context.user_id,
        profile_id="echomind",
        tool_allowlist=("terminal",),
        user_input_enabled=True,
    )
    handle = await adapter.create_session(spec, context)
    if reattach:
        await adapter.close(handle)
        handle = await adapter.attach_session(spec.conversation_id, context)
    prewarm.assert_not_called()
    for key in ("first", "followup"):
        command = UserMessageCommand(command_id=key, content=(TextContent(text=key),))
        await adapter.send(handle, command, context)
        prewarm.assert_called_once()
        assert prewarm.call_args.kwargs == {"prepare_sdk": True}
    await adapter.close(handle)


@pytest.mark.parametrize("mode", [None, "auto"])
def test_default_sandbox_is_agent_in_every_region(tmp_path, monkeypatch, mode):
    monkeypatch.delenv("PYROMIND_SANDBOX_ACTOR_URL", raising=False)
    monkeypatch.delenv("PYROMIND_SANDBOX_ACTOR_TARGET", raising=False)
    if mode is None:
        monkeypatch.delenv("PYROMIND_SANDBOX_TYPE", raising=False)
    else:
        monkeypatch.setenv("PYROMIND_SANDBOX_TYPE", mode)
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    assert adapter._sandbox_manager(PiSessionFiles(tmp_path)) is adapter._agent_sandbox


async def test_sandbox_selection_ignores_region_and_preserves_bindings(
    agent_session, monkeypatch, tmp_path
):
    adapter, session = agent_session
    assert adapter._sandbox_for(session) is adapter._agent_sandbox
    session.context = RequestContext(user_id="42", x_cluster="us-west-1")
    assert adapter._sandbox_for(session) is adapter._agent_sandbox
    monkeypatch.setenv("PYROMIND_SANDBOX_TYPE", "custom")
    custom = PiAdapter(tmp_path, terminal_backend="sandbox")
    assert custom._sandbox_for(session) is custom._sandbox
    session.files.save_sandbox({"sandbox_id": "sb-custom"})
    assert adapter._sandbox_for(session) is adapter._sandbox
    session.files.save_sandbox(
        {
            "sandbox_type": "agent",
            "sandbox_id": "sb-chat",
            "mount_path": "/workspace",
            "storage_host_path": "/workspace",
        }
    )
    assert custom._sandbox_for(session) is custom._agent_sandbox
    assert await adapter.development_storage_proxy("chat") is None


@pytest.mark.parametrize("cold_start", [True, False])
async def test_training_verification_uses_only_the_bound_agent_workspace(
    agent_session, monkeypatch, cold_start
):
    adapter, session = agent_session
    workspace = Mock(
        spec=AgentWorkspace,
        working_dir="/workspace/.pyromind-agent/chat",
        storage_path="/workspace",
    )
    attach = AsyncMock(return_value=workspace)
    monkeypatch.setattr(adapter._agent_sandbox, "workspace", attach)
    record = {"sandbox_type": "agent", "sandbox_id": "sb-chat"}
    session.files.save_sandbox(record)
    adapter._sessions["chat"] = session
    assert await adapter.dataset_replay_reader("chat") is None
    attach.assert_not_awaited()
    if cold_start:
        session.files.clear_sandbox()
        session.running = True
    else:
        session.files.save_sandbox({**record, "workspace_ready": True})
    reader = await adapter.dataset_replay_reader("chat")
    assert reader is not None and reader.workspace is workspace
    attach.assert_awaited_once()
    spec = TrainingDataSpec(
        splits={"train": "/workspace/datasets/train.jsonl"},
        train_fields={"user_prompt_field": "prompt", "assistant_response_field": "gt"},
        split_unit="media",
    )
    receipt = {
        "splits": {
            "train": {
                "file": spec.splits["train"],
                "n_records": 1,
                "sha256": "a" * 64,
            }
        },
        "train_fields": spec.train_fields,
        "image_validation": "decoded",
        "media_sha256": "b" * 64,
    }
    workspace.execute_command.return_value = CommandResult(
        command="verify",
        exit_code=0,
        stdout=json.dumps(receipt),
        stderr="",
        timeout_occurred=False,
    )
    assert reader.verify_training_data(spec) == receipt
    assert "--decode-images" in workspace.execute_command.call_args.args[0]
    with pytest.raises(ValueError, match="source conversation"):
        reader.read("/workspace/.pyromind-agent/other/private")
    workspace.execute_command.side_effect = RuntimeError("connection lost")
    with pytest.raises(EvaluationStorageUnavailableError):
        reader.verify_training_data(spec)


async def test_agent_rpc_routes_output_and_cancellation_only_to_bound_instance(
    agent_session, monkeypatch
):
    adapter, session = agent_session
    runner = session.runner
    assert isinstance(runner, Mock)
    workspace = Mock(spec=AgentWorkspace, sandbox_id="sb-chat")
    started = asyncio.Event()

    async def stream(command, cwd, env, timeout, output):
        if command == "wait":
            started.set()
            await asyncio.Future()
        await output(b"x" * 300_000)
        return 7

    workspace.execute_stream.side_effect = stream
    monkeypatch.setattr(
        adapter._agent_sandbox, "workspace", AsyncMock(return_value=workspace)
    )
    key = str(uuid4())
    params = {
        "execution_id": key,
        "sandbox_id": "sb-chat",
        "env": {},
        "command": "run",
        "cwd": "/workspace",
        "timeout": 10,
    }

    async def execute(**overrides):
        return await adapter._runner_request(
            session, "sandbox.exec", {**params, **overrides}
        )

    with pytest.raises(SandboxEndpointError) as stale:
        await execute(sandbox_id="other")
    assert stale.value.code == "stale_sandbox_endpoint"
    workspace.execute_stream.assert_not_awaited()
    assert await execute() == {"exit_code": 7}
    chunks = []
    for method, frame in (item.args for item in runner.request.await_args_list):
        assert method == "sandbox.output"
        assert frame["execution_id"] == key
        chunks.append(base64.b64decode(frame["data"]))
    assert len(chunks) == 2 and b"".join(chunks) == b"x" * 300_000

    task = asyncio.create_task(execute(command="wait"))
    await asyncio.wait_for(started.wait(), timeout=2)
    result = await adapter._runner_request(
        session, "sandbox.cancel", {"execution_id": key}
    )
    assert result == {"cancelled": True}
    with pytest.raises(RuntimeError, match="cancelled"):
        await task


@pytest.mark.parametrize(
    ("error", "code", "reason", "retry_rift"),
    [
        (
            ConnectionResetError("wire-secret"),
            "connection_lost",
            "connection_reset",
            False,
        ),
        (
            SandboxExecStreamError(
                "exec stream closed by server before any exit event wire-secret", "4003"
            ),
            "preparation_failed",
            "handshake",
            True,
        ),
        (
            SandboxExecStreamError(
                "exec stream closed by server before any exit event wire-secret", "4004"
            ),
            "preparation_failed",
            "sandbox_unavailable",
            False,
        ),
        (
            SandboxExecStreamError(
                "exec stream closed by server before any exit event wire-secret", "1006"
            ),
            "connection_lost",
            "socket_closed",
            False,
        ),
    ],
)
async def test_agent_diagnostic_correlates_sandbox_and_execution(
    agent_session, monkeypatch, caplog, error, code, reason, retry_rift
):
    adapter, session = agent_session
    sdk = Mock(spec=SandboxClient)
    sdk.exec_command_stream.side_effect = error
    client = Mock(spec=RiftWsClient, sandbox_id="sb-chat")
    client.open_exec.side_effect = RiftUnavailable("wire-secret")
    workspace = AgentWorkspace("/workspace", client, sdk=sdk)
    monkeypatch.setattr(
        adapter._agent_sandbox, "workspace", AsyncMock(return_value=workspace)
    )
    execution_id = str(uuid4())
    result = await adapter._runner_request(
        session,
        "sandbox.exec",
        {
            "execution_id": execution_id,
            "sandbox_id": "sb-chat",
            "command": "private-command",
            "cwd": "/workspace",
            "env": {},
            "timeout": 60,
        },
    )
    assert result["error_code"] == code
    assert result["connection_reason"] == reason
    assert result["elapsed_ms"] >= 0 and result["output_bytes"] == 0
    assert "sandbox_id=sb-chat" in caplog.text
    assert "conversation_id=chat" in caplog.text
    assert f"execution_id={execution_id}" in caplog.text
    for secret in ("wire-secret", "private-command"):
        assert secret not in str(result) + caplog.text
    sdk.exec_command_stream.assert_called_once()
    if retry_rift:
        client.open_exec.assert_awaited_once()
        assert result["channel"] == "rift"
    else:
        client.open_exec.assert_not_awaited()


async def test_agent_timeout_preserves_unconfirmed_status(agent_session, monkeypatch):
    adapter, session = agent_session
    workspace = Mock(spec=AgentWorkspace, sandbox_id="sb-chat")
    workspace.execute_stream.side_effect = AgentCommandTimeout("sensitive")
    monkeypatch.setattr(
        adapter._agent_sandbox, "workspace", AsyncMock(return_value=workspace)
    )
    result = await adapter._runner_request(
        session,
        "sandbox.exec",
        {
            "execution_id": str(uuid4()),
            "sandbox_id": "sb-chat",
            "command": "data.py",
            "cwd": "/workspace",
            "env": {},
            "timeout": 55,
        },
    )
    assert result == {"error_code": "execution_timeout"}
    workspace.execute_stream.assert_awaited_once()


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (TimeoutError, "execution_timeout"),
        (AgentConnectionLost, "connection_lost"),
        (RuntimeError, "execution_unconfirmed"),
    ],
)
async def test_agent_rpc_preserves_command_failure_without_gateway_data(
    agent_session, monkeypatch, error, code
):
    adapter, session = agent_session
    workspace = Mock(spec=AgentWorkspace, sandbox_id="sb-chat")
    workspace.execute_stream.side_effect = error("private gateway payload")
    monkeypatch.setattr(
        adapter._agent_sandbox, "workspace", AsyncMock(return_value=workspace)
    )
    runner = PiRunnerProcess(
        request_handler=partial(adapter._runner_request, session),
        event_handler=AsyncMock(),
        exit_handler=AsyncMock(),
    )
    write = AsyncMock()
    monkeypatch.setattr(runner, "_write", write)
    await runner._answer_request(
        {
            "method": "sandbox.exec",
            "requestId": "test",
            "params": {
                "execution_id": str(uuid4()),
                "sandbox_id": "sb-chat",
                "env": {},
                "command": "run",
                "cwd": "/workspace",
                "timeout": 10,
            },
        }
    )
    assert write.await_args is not None
    response = write.await_args.args[0]
    assert response["error"]["code"] == code
    assert "private gateway payload" not in str(response)
    workspace.execute_stream.assert_awaited_once()
