import asyncio
import base64
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from harness_adapter.pi_adapter.adapter import PiAdapter, _PiSession
from harness_adapter.pi_adapter.agent_sandbox import AgentSandboxUnavailable
from harness_adapter.pi_adapter.agent_workspace import AgentWorkspace
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.runner import PiRunnerProcess
from pyromind_runtime.domain.context import RequestContext


@pytest.fixture
def agent_session(tmp_path, monkeypatch):
    monkeypatch.setenv("PYROMIND_SANDBOX_TYPE", "auto")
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


async def test_routing_preserves_recorded_backend_and_never_reroutes_users(
    agent_session, monkeypatch, tmp_path
):
    adapter, session = agent_session
    assert adapter._sandbox_for(session) is adapter._agent_sandbox
    session.context = RequestContext(user_id="42", x_cluster="us-west-1")
    assert adapter._sandbox_for(session) is adapter._sandbox
    monkeypatch.setenv("PYROMIND_SANDBOX_TYPE", "agent")
    explicit = PiAdapter(tmp_path, terminal_backend="sandbox")
    with pytest.raises(AgentSandboxUnavailable, match="cn-east-1"):
        await explicit._runner_request(session, "sandbox.ensure", {})
    session.files.save_sandbox({"sandbox_id": "sb-custom"})
    assert explicit._sandbox_for(session) is explicit._sandbox
    session.files.save_sandbox(
        {
            "sandbox_type": "agent",
            "sandbox_id": "sb-chat",
            "mount_path": "/workspace",
            "storage_host_path": "/workspace",
        }
    )
    assert adapter._sandbox_for(session) is adapter._agent_sandbox
    assert await adapter.development_storage_proxy("chat") is None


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

    with pytest.raises(RuntimeError, match="unconfirmed"):
        await execute(sandbox_id="other")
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


async def test_agent_timeout_preserves_unconfirmed_status(agent_session, monkeypatch):
    from harness_adapter.pi_adapter.agent_workspace import AgentCommandTimeout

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
