import base64
import shlex
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from harness_adapter.pi_adapter import adapter as pi_adapter_module
from harness_adapter.pi_adapter.actor_replay import RecordedActorReplayReader
from harness_adapter.pi_adapter.actor_workspace import ActorTransport
from harness_adapter.pi_adapter.adapter import PiAdapter
from harness_adapter.pi_adapter.business_tool_host import ToolExecutionContext
from harness_adapter.pi_adapter.fixed_actor import FixedActorExecutionManager
from harness_adapter.pi_adapter.persistence import PiSessionFiles, _atomic_json
from harness_adapter.pi_adapter.protocol import FixedActorUnavailable
from harness_adapter.pi_adapter.sandbox_runtime import SandboxExecutionManager
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.ports.harness import SessionHandle, SessionSpec


async def test_persisted_plan_reads_use_the_recorded_actor_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_URL", "http://router.test")
    monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_TARGET", "dev/sandbox")
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    assert isinstance(adapter._sandbox, FixedActorExecutionManager)
    cid = "dev-conversation"
    root = tmp_path / cid
    context = RequestContext(user_id="developer", cookie="auth_token=fixture")
    files = PiSessionFiles(root)
    files.initialize({})
    files.save_sandbox(
        {
            "sandbox_id": "platform",
            "storage_host_path": "/workspace",
            "mount_path": "/workspace",
        }
    )
    handle = SessionHandle(
        session_id=cid, adapter_session_ref=cid, capabilities=HarnessCapabilities()
    )
    read = Mock(
        return_value=SimpleNamespace(
            exit_code=0, stdout=base64.b64encode(b'{"source":"actor"}').decode()
        )
    )
    monkeypatch.setattr(ActorTransport, "execute", read)
    plan = "public_data/workflowPLAN.json"
    assert await adapter.read_persisted_workspace_text(handle, plan, context) is None
    assert await adapter.development_storage_proxy(cid) is None
    read.assert_not_called()

    monkeypatch.setattr(FixedActorExecutionManager, "_prepare", lambda *_: None)
    tool = ToolExecutionContext(
        conversation_id=cid,
        workspace_root=root,
        request_context=context,
        model_configuration={},
        extra={},
    )
    await adapter._sandbox.ensure(tool, files)
    assert (
        await adapter.read_persisted_workspace_text(
            handle, plan, context, max_bytes=128
        )
        == '{"source":"actor"}'
    )
    read.assert_called_once()
    command, cwd, timeout = read.call_args.args
    assert cwd == f"/workspace/.pyromind-agent/{cid}"
    assert timeout == 3
    assert shlex.split(command)[4:7] == ["page", f"{cwd}/{plan}", "128"]
    read.return_value = SimpleNamespace(exit_code=44, stdout="")
    assert await adapter.read_persisted_workspace_text(handle, plan, context) is None
    read.side_effect = httpx.ConnectError("gateway unavailable")
    with pytest.raises(ProductRuntimeError, match="workspace is unavailable"):
        await adapter.read_persisted_workspace_text(handle, plan, context)


async def test_pre2_routes_login_user_ids_with_os_sandbox_default(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("APP_ENV", "pre2")
    monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_URL", "https://router.test/")
    monkeypatch.setattr(FixedActorExecutionManager, "_prepare", lambda *_: None)
    start = AsyncMock()
    monkeypatch.setattr(pi_adapter_module.PiRunnerProcess, "start", start)
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    for user_id, target in (
        ("10000020", "custom-user-1000002036/appv5"),
        ("1000002036", None),
        ("10000633", "custom-user-1000063388/appv17"),
        ("1000063388", None),
    ):
        cid = f"chat-{user_id}"
        root = tmp_path / cid
        context = RequestContext(user_id=user_id)
        await adapter.create_session(
            SessionSpec(
                conversation_id=cid,
                user_id=user_id,
                workspace_root=str(root),
                model_configuration={"api_key": "fixture"},
            ),
            context,
        )
        config = PiSessionFiles(root).load_session()
        assert config.get("staging_actor_target") == target
        assert (root / "public_data").is_dir() == (target is None)
        backend = "sandbox" if target else "os-sandbox"
        assert start.call_args.args[0]["terminal_backend"] == backend
        if target:
            session = adapter._sessions[cid]
            endpoint = await adapter._runner_request(session, "sandbox.ensure", {})
            assert endpoint["base_url"] == "https://router.test"
            assert endpoint["actor_target"] == target
            restored = adapter._restored_session(
                cid, context, None, require_api_key=False
            )
            assert adapter._session_sandbox(restored) is adapter._session_sandbox(
                session
            )


async def test_pre2_keeps_existing_local_chat_on_its_original_workspace(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("APP_ENV", "pre2")
    monkeypatch.setenv("LLM_API_KEY", "fixture")
    start = AsyncMock()
    monkeypatch.setattr(pi_adapter_module.PiRunnerProcess, "start", start)
    root = tmp_path / "existing-chat"
    files = PiSessionFiles(root)
    files.initialize({"model": {"provider": "openai", "id": "gpt-5"}})
    (root / "public_data").mkdir()
    (root / "public_data/plan.txt").write_text("original")
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    context = RequestContext(user_id="10000633")
    handle = await adapter.attach_session(root.name, context)
    assert start.call_args.args[0]["terminal_backend"] == "os-sandbox"
    assert "staging_actor_target" not in files.load_session()
    assert (
        await adapter.read_persisted_workspace_text(
            handle, "public_data/plan.txt", context
        )
        == "original"
    )


@pytest.mark.parametrize("user_id", ["1001", "1002"])
async def test_pre_actor_routes_pinned_sessions_and_preserves_dynamic_sessions(
    tmp_path, monkeypatch, user_id
):
    routes = {"1001": "team-a/actor", "1002": "team-b/actor"}
    router_url = "https://router.test"
    monkeypatch.setattr(pi_adapter_module, "_PRE_ACTOR_TARGETS", routes)
    monkeypatch.setattr(pi_adapter_module, "_PRE_ACTOR_ROUTER", router_url)
    monkeypatch.setenv("APP_ENV", "pre")
    monkeypatch.setattr(FixedActorExecutionManager, "_prepare", lambda *_: None)

    cid = "pinned-conversation"
    owner = Mock(return_value=user_id)
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox", conversation_owner=owner)
    monkeypatch.setattr(adapter, "_start_runner", AsyncMock())
    existing_files = PiSessionFiles(tmp_path / "existing-conversation")
    existing_files.initialize({})
    existing_files.save_sandbox(
        {
            "sandbox_id": "sb-existing",
            "storage_host_path": "/workspace",
            "mount_path": "/workspace",
        }
    )
    assert isinstance(
        adapter._sandbox_for(existing_files, {}, user_id), SandboxExecutionManager
    )

    root = tmp_path / cid
    files = PiSessionFiles(root)
    context = RequestContext(user_id=user_id)
    await adapter.create_session(
        SessionSpec(
            conversation_id=cid,
            user_id=user_id,
            workspace_root=str(root),
            model_configuration={"api_key": "fixture"},
        ),
        context,
    )
    pinned = files.load_session()
    assert pinned["staging_actor_target"] == routes[user_id]
    manager = adapter._sandbox_for(files, pinned, user_id)
    assert isinstance(manager, FixedActorExecutionManager)
    endpoint = await manager.ensure(
        ToolExecutionContext(
            conversation_id=cid,
            workspace_root=root,
            request_context=context,
            model_configuration={},
        ),
        files,
    )
    assert endpoint["actor_target"] == routes[user_id]
    assert endpoint["base_url"] == router_url

    cold_adapter = PiAdapter(
        tmp_path, terminal_backend="sandbox", conversation_owner=owner
    )
    reader = cold_adapter.recorded_workflow_storage(cid)
    assert isinstance(reader, RecordedActorReplayReader)
    assert reader.workspace.transport.actor_target == routes[user_id]
    owner.assert_called_with(cid)

    owner.return_value = "1003"
    assert cold_adapter.recorded_workflow_storage(cid) is None
    owner.return_value = user_id

    record_path = files.directory / "actor-workspace.json"
    _atomic_json(record_path, endpoint | {"base_url": "https://other.test"})
    assert cold_adapter.recorded_workflow_storage(cid) is None
    _atomic_json(record_path, endpoint)

    monkeypatch.setattr(
        pi_adapter_module, "_PRE_ACTOR_TARGETS", routes | {user_id: "team-new/actor"}
    )
    remapped = PiAdapter(tmp_path, terminal_backend="sandbox", conversation_owner=owner)
    with pytest.raises(FixedActorUnavailable):
        remapped._sandbox_for(files, pinned, user_id)
    assert remapped.recorded_workflow_storage(cid) is None


@pytest.mark.parametrize(("app_env", "user_id"), [("pre", "1003"), ("dev", "1001")])
async def test_new_sessions_outside_pre_actor_routing_stay_dynamic(
    tmp_path, monkeypatch, app_env, user_id
):
    monkeypatch.setattr(
        pi_adapter_module, "_PRE_ACTOR_TARGETS", {"1001": "team-a/actor"}
    )
    monkeypatch.setenv("APP_ENV", app_env)
    monkeypatch.delenv("PYROMIND_SANDBOX_ACTOR_URL", raising=False)
    monkeypatch.delenv("PYROMIND_SANDBOX_ACTOR_TARGET", raising=False)
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    monkeypatch.setattr(adapter, "_start_runner", AsyncMock())
    root = tmp_path / "dynamic-conversation"
    await adapter.create_session(
        SessionSpec(
            conversation_id=root.name,
            user_id=user_id,
            workspace_root=str(root),
            model_configuration={"api_key": "fixture"},
        ),
        RequestContext(user_id=user_id),
    )
    files = PiSessionFiles(root)
    config = files.load_session()
    assert "staging_actor_target" not in config
    assert isinstance(
        adapter._sandbox_for(files, config, user_id), SandboxExecutionManager
    )
