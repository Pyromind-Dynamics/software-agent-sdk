import asyncio
import os
import subprocess
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
from pydantic import SecretStr
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.token import TokenError
from requests.exceptions import (
    ConnectionError as RequestConnectionError,
    ConnectTimeout,
    MissingSchema,
    ReadTimeout,
)
from urllib3.exceptions import MaxRetryError, NewConnectionError

from harness_adapter.pi_adapter import agent_sandbox, sandbox_lifecycle
from harness_adapter.pi_adapter.actor_replay import RecordedActorReplayReader
from harness_adapter.pi_adapter.agent_sandbox import (
    AgentSandboxExecutionManager,
    AgentSandboxUnavailable,
)
from harness_adapter.pi_adapter.agent_sandbox_client import (
    AgentSandbox,
    AgentSandboxClient,
)
from harness_adapter.pi_adapter.agent_workspace import (
    AgentConnectionLost,
    AgentConnectionUnavailable,
    AgentWorkspace,
)
from harness_adapter.pi_adapter.business_tool_host import ToolExecutionContext
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.protocol import SandboxAuthorizationRequired
from harness_adapter.pi_adapter.sandbox_lifecycle import SandboxLifecycle
from harness_adapter.pi_adapter.sandbox_runtime import SandboxExecutionManager
from pyromind_runtime.domain.context import RequestContext


@pytest.fixture
def platform(tmp_path, monkeypatch):
    monkeypatch.setenv("PYROMIND_SANDBOX_IMAGE", "registry.test/agent:1")
    monkeypatch.setattr(agent_sandbox, "_POLL_SECONDS", 0)
    monkeypatch.setattr(agent_sandbox, "prepare_actor_workspace", Mock())
    monkeypatch.setenv("PYROMIND_SANDBOX_PREWARM", "1")
    client = Mock(spec=AgentSandboxClient, base_url="https://sandbox.invalid")
    client.connect.side_effect = lambda item: SimpleNamespace(sandbox_id=item.id)
    instances = {}

    def create(name, **kwargs):
        sandbox = AgentSandbox(
            id=f"sb-{name}",
            name=name,
            status="running",
            rift_password=SecretStr("rift-secret"),
        )
        instances[sandbox.id] = sandbox
        return sandbox.model_copy(update={"status": "pending"})

    def transition(sandbox_id, interim, target):
        item = instances[sandbox_id]
        instances[sandbox_id] = item.model_copy(update={"status": target})
        return item.model_copy(update={"status": interim})

    client.create.side_effect = create
    client.get.side_effect = instances.__getitem__
    client.pause.side_effect = lambda sid: transition(sid, "stopping", "stopped")
    client.resume.side_effect = lambda sid: transition(sid, "starting", "running")
    factory = Mock(return_value=client)

    def session(cid="first", user="alice", cluster="cn-east-1", token="login-secret"):
        root = tmp_path / cid
        context = ToolExecutionContext(
            conversation_id=cid,
            workspace_root=root,
            request_context=RequestContext(
                user_id=user, x_cluster=cluster, authorization=f"Bearer {token}"
            ),
            model_configuration={},
        )
        return context, PiSessionFiles(root)

    return (
        AgentSandboxExecutionManager(client_factory=factory),
        factory,
        client,
        session,
    )


async def test_concurrent_prewarm_and_reentry_create_once_per_conversation(platform):
    manager, factory, client, session = platform
    context, files = session()
    manager.prewarm(context, files)
    warm = manager._prewarms[context.conversation_id]
    worker = AgentSandboxExecutionManager(client_factory=factory)
    async with asyncio.timeout(5):
        first, same, other, bob, _ = await asyncio.gather(
            manager.ensure(context, files),
            worker.ensure(context, files),
            manager.ensure(*session("second")),
            manager.ensure(*session("third", "bob")),
            warm,
        )
    assert same == first
    assert len({e["sandbox_id"] for e in (first, other, bob)}) == 3
    assert first["workspace_path"] == "/workspace/.pyromind-agent/first"
    assert first["storage_path"] == "/workspace"
    assert client.create.call_count == 3
    assert {c.args[0].request_context.user_id for c in factory.call_args_list} == {
        "alice",
        "bob",
    }
    for secret in ("login-secret", "rift-secret"):
        assert secret not in files.sandbox_path.read_text()
        assert secret not in str(first)


async def test_startup_recovers_credentials_and_handshake_on_one_instance(
    platform, monkeypatch, caplog
):
    manager, _, client, session = platform
    context, files = session()
    monkeypatch.setattr(agent_sandbox, "_CONNECT_DELAYS", (0, 0))
    get = client.get.side_effect

    def details(sid):
        item = get(sid)
        if client.get.call_count <= 2:
            return item.model_copy(update={"rift_password": None})
        return item

    client.get.side_effect = details
    prepare = Mock(side_effect=[AgentConnectionUnavailable("rift-secret"), None])
    monkeypatch.setattr(agent_sandbox, "prepare_actor_workspace", prepare)
    endpoint = await manager.ensure(context, files)
    assert files.load_sandbox()["workspace_ready"]
    assert [c.args[0].id for c in client.connect.await_args_list] == [
        endpoint["sandbox_id"]
    ] * 2
    assert prepare.call_count == 2
    client.create.assert_called_once()
    client.delete.assert_not_called()
    assert "stage=workspace" in caplog.text
    assert "rift-secret" not in caplog.text
    await manager.shutdown()


@pytest.mark.parametrize(
    ("error", "attempts"),
    [
        (AgentConnectionUnavailable("gateway-secret"), 3),
        (AgentConnectionLost("gateway-secret"), 1),
        (RuntimeError("gateway-secret"), 1),
    ],
)
async def test_workspace_retries_only_confirmed_handshake_failures(
    platform, monkeypatch, caplog, error, attempts
):
    manager, _, client, session = platform
    context, files = session()
    monkeypatch.setattr(agent_sandbox, "_CONNECT_DELAYS", (0, 0))
    prepare = Mock(side_effect=error)
    monkeypatch.setattr(agent_sandbox, "prepare_actor_workspace", prepare)
    with pytest.raises(AgentSandboxUnavailable) as failed:
        await manager.workspace(context, files)
    assert prepare.call_count == client.connect.await_count == attempts
    assert "stage=workspace" in str(failed.value)
    sandbox_id = files.load_sandbox()["sandbox_id"]
    assert f"sandbox_id={sandbox_id}" in str(failed.value)
    assert f"sandbox_id={sandbox_id}" in caplog.text
    assert type(error).__name__ in str(failed.value)
    assert "gateway-secret" not in str(failed.value) + caplog.text
    assert not files.load_sandbox().get("workspace_ready")
    client.create.assert_called_once()
    client.delete.assert_not_called()
    await manager.shutdown()


async def test_connection_retries_before_setup_but_never_replays_fork(
    platform, monkeypatch
):
    manager, _, client, session = platform
    context, files = session()
    files.save_pending_sandbox_staging(
        source_conversation_id="original", workflow_dsl=""
    )
    monkeypatch.setattr(agent_sandbox, "_CONNECT_DELAYS", (0, 0))
    connect = client.connect.side_effect

    def first_busy(item):
        if client.connect.await_count == 1:
            raise ConnectionRefusedError()
        return connect(item)

    client.connect.side_effect = first_busy
    prepare = Mock(side_effect=AgentConnectionUnavailable())
    monkeypatch.setattr(agent_sandbox, "prepare_actor_workspace", prepare)
    with pytest.raises(AgentSandboxUnavailable, match="stage=workspace"):
        await manager.ensure(context, files)
    assert client.connect.await_count == 2
    prepare.assert_called_once()
    assert files.load_pending_sandbox_staging()
    await manager.shutdown()


async def test_sdk_prewarm_shares_activation_without_blocking_files(
    platform, monkeypatch
):
    manager, _, _, session = platform
    context, files = session()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finish = Event()

    def activate(workspace, cluster, revision):
        loop.call_soon_threadsafe(started.set)
        assert finish.wait(timeout=5)
        return f"/tmp/{workspace.sandbox_id}/bin/python"

    prepare = Mock(side_effect=activate)
    monkeypatch.setattr(agent_sandbox, "_prepare_sdk", prepare)
    manager.prewarm(context, files, prepare_sdk=True)
    warm = manager._prewarms[context.conversation_id]
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        terminal = asyncio.create_task(manager.sdk_python(context, files))
        workspace = await asyncio.wait_for(manager.workspace(context, files), timeout=2)
        warm.cancel()
        with pytest.raises(asyncio.CancelledError):
            await warm
        assert not terminal.done()
    finally:
        finish.set()
    python = await terminal
    assert python == f"/tmp/{workspace.sandbox_id}/bin/python"
    prepare.assert_called_once_with(
        workspace, "cn-east-1", agent_sandbox._sdk_version()
    )
    assert await manager.sdk_python(context, files) == python
    assert prepare.call_count == 1

    monkeypatch.setattr(agent_sandbox, "platform_helper_version", lambda: "revised")
    assert await manager.sdk_python(context, files) == python
    assert prepare.call_count == 2
    await manager.ensure(context, files, replace=True, replace_id=workspace.sandbox_id)
    assert await manager.sdk_python(context, files) != python
    assert prepare.call_count == 3
    await manager.shutdown()


def test_recovered_sdk_requires_matching_ready_executable(tmp_path, monkeypatch):
    def probe(command):
        command = command.replace("/opt/pyromind/sdk-venv/bin/python", "/bin/sh")
        return subprocess.check_output(["/bin/bash", "-c", command], text=True)

    root = tmp_path / "current"
    (root / "bin").mkdir(parents=True)
    python = root / "bin/python"
    python.touch(mode=0o700)
    workspace = Mock(spec=agent_sandbox.AgentWorkspace)
    workspace.storage_path = str(tmp_path)
    workspace.checked_command.side_effect = probe
    activate = Mock(return_value="activated")
    monkeypatch.setattr(agent_sandbox, "prepare_actor_sdk", activate)
    monkeypatch.setattr(
        agent_sandbox, "actor_sdk_directory", lambda version: str(tmp_path / version)
    )
    assert agent_sandbox._prepare_sdk(workspace, "us", "current") == "activated"
    (root / ".ready").touch()
    assert agent_sandbox._prepare_sdk(workspace, "us", "current") == str(python)
    assert agent_sandbox._prepare_sdk(workspace, "us", "next") == "activated"
    python.chmod(0o600)
    assert agent_sandbox._prepare_sdk(workspace, "us", "current") == "activated"
    assert activate.call_count == 3


async def test_sdk_prewarm_is_optional_and_failed_activation_retries(
    platform, monkeypatch, caplog
):
    manager, _, _, session = platform
    context, files = session()
    python = "/tmp/sdk/bin/python"
    prepare = Mock(side_effect=[RuntimeError("private diagnostic"), python])
    monkeypatch.setattr(agent_sandbox, "_prepare_sdk", prepare)
    manager.prewarm(context, files)
    await manager._prewarms[context.conversation_id]
    prepare.assert_not_called()
    manager.prewarm(context, files, prepare_sdk=True)
    await manager._prewarms[context.conversation_id]
    assert "private diagnostic" not in caplog.text
    assert await manager.sdk_python(context, files) == python
    assert prepare.call_count == 2
    await manager.shutdown()


async def test_restart_and_token_rotation_check_owner_before_reuse_or_delete(platform):
    manager, factory, client, session = platform
    endpoint = await manager.ensure(*session())
    restarted = AgentSandboxExecutionManager(client_factory=factory)
    assert await restarted.ensure(*session()) == endpoint
    assert await restarted.ensure(*session(token="second-secret")) == endpoint
    assert (
        factory.call_args.args[0].request_context.authorization
        == "Bearer second-secret"
    )
    assert client.connect.await_count == 3
    client.create.assert_called_once()
    factory.reset_mock()
    for mismatch in (
        session(user="bob"),
        session(cluster="cn-east-1#pre"),
        session(cluster="us-west-1"),
    ):
        with pytest.raises(AgentSandboxUnavailable):
            await restarted.ensure(*mismatch)
        with pytest.raises(AgentSandboxUnavailable):
            await restarted.delete(*mismatch)
    with pytest.raises(SandboxAuthorizationRequired):
        await restarted.ensure(*session(user="anonymous"))
    factory.assert_not_called()


async def test_pause_resume_wait_and_delete_order(platform):
    manager, _, client, session = platform
    context, files = session()
    endpoint = await manager.ensure(context, files)
    sid = endpoint["sandbox_id"]
    client.reset_mock()
    await manager.pause(context, files)
    assert client.method_calls == [call.get(sid), call.pause(sid), call.get(sid)]
    assert files.load_sandbox()
    client.reset_mock()
    assert await manager.ensure(context, files) == endpoint
    assert client.method_calls[:3] == [call.get(sid), call.resume(sid), call.get(sid)]
    client.reset_mock()
    client.delete.side_effect = PyroMindAPIError("busy", status_code=503)
    with pytest.raises(PyroMindAPIError):
        await manager.delete(context, files)
    assert client.method_calls == [
        call.get(sid),
        call.pause(sid),
        call.get(sid),
        call.delete(sid),
    ]
    assert files.load_sandbox()
    client.delete.side_effect = None
    await manager.delete(context, files)
    assert files.load_sandbox() is None
    client.pause.assert_called_once_with(sid)


async def test_failed_start_and_transient_lookup_do_not_create_duplicates(platform):
    manager, _, client, session = platform
    context, files = session()
    get = client.get.side_effect
    client.get.side_effect = lambda sid: get(sid).model_copy(
        update={"status": "failed"}
    )
    with pytest.raises(AgentSandboxUnavailable, match="failed"):
        await manager.ensure(context, files)
    record = files.load_sandbox()
    assert record and record["sandbox_id"]
    client.get.side_effect = PyroMindAPIError(
        "private", status_code=503, error_code="private"
    )
    with pytest.raises(AgentSandboxUnavailable, match="stage=lookup") as failed:
        await manager.ensure(context, files)
    assert "503" in str(failed.value) and "private" not in str(failed.value)
    assert files.load_sandbox() == record
    client.create.assert_called_once()
    client.delete.assert_not_called()
    client.connect.assert_not_awaited()


def _transport_error(cause):
    # The SDK wraps requests exceptions without an explicit "raise ... from".
    error = PyroMindAPIError("POST /sandboxes failed: " + str(cause))
    error.__context__ = cause
    return error


@pytest.mark.parametrize(
    "error",
    [
        TokenError("token exchange failed"),
        _transport_error(MissingSchema("Invalid URL: no scheme supplied")),
        _transport_error(ConnectTimeout("offline")),
        _transport_error(
            RequestConnectionError(
                MaxRetryError(
                    Mock(), "/sandboxes", NewConnectionError(Mock(), "refused")
                )
            )
        ),
    ],
)
async def test_unsent_prewarm_retries_immediately_on_first_tool(
    platform, error, caplog
):
    manager, _, client, session = platform
    context, files = session()
    create = client.create.side_effect
    client.create.side_effect = error
    manager.prewarm(context, files)
    await manager._prewarms[context.conversation_id]
    assert files.load_sandbox() is None
    assert str(error) in caplog.text

    client.create.side_effect = create
    assert (await manager.ensure(context, files))["sandbox_id"]
    client.find_by_name.assert_not_called()
    assert client.create.call_count == 2


@pytest.mark.parametrize(
    "error",
    [
        _transport_error(ReadTimeout("response timed out")),
        PyroMindAPIError("upstream unavailable", status_code=503),
    ],
)
async def test_uncertain_prewarm_reports_original_create_error(platform, error):
    manager, factory, client, session = platform
    context, files = session()
    create = client.create.side_effect
    client.create.side_effect = error
    manager.prewarm(context, files)
    await manager._prewarms[context.conversation_id]

    worker = AgentSandboxExecutionManager(client_factory=factory)
    client.find_by_name.return_value = None
    with pytest.raises(AgentSandboxUnavailable, match="unconfirmed") as failed:
        await worker.ensure(context, files)
    assert "stage=create" in str(failed.value)
    assert str(error) in str(failed.value)
    assert ("ReadTimeout" if error.status_code is None else "503") in str(failed.value)
    client.find_by_name.return_value = create(files.load_sandbox()["name"])
    await worker.ensure(context, files)
    client.create.assert_called_once()
    assert "create_error" not in files.load_sandbox()


async def test_create_error_redacts_secrets_and_keeps_trace(platform, caplog):
    manager, _, client, session = platform
    context, files = session()
    client.create.side_effect = PyroMindAPIError(
        "busy login-secret Cookie: session=private",
        status_code=502,
        headers={"x-trace-id": "trace-123"},
    )
    with pytest.raises(AgentSandboxUnavailable, match="busy") as failed:
        await manager.ensure(context, files)
    assert "trace-123" in str(failed.value)
    output = str(failed.value) + caplog.text + files.sandbox_path.read_text()
    assert "login-secret" not in output and "private" not in output


async def test_unsent_replacement_restores_previous_binding(platform):
    manager, _, client, session = platform
    context, files = session()
    original = await manager.ensure(context, files)
    record = files.load_sandbox()
    client.create.side_effect = TokenError("exchange rejected")
    with pytest.raises(AgentSandboxUnavailable, match="exchange rejected"):
        await manager.ensure(
            context, files, replace=True, replace_id=original["sandbox_id"]
        )
    assert files.load_sandbox() == record
    assert await manager.ensure(context, files) == original
    client.delete.assert_not_called()


async def test_unconfirmed_create_recovers_only_by_recorded_name(platform):
    manager, _, client, session = platform
    context, files = session()
    create = client.create.side_effect
    client.create.side_effect = TimeoutError()
    with pytest.raises(AgentSandboxUnavailable):
        await manager.ensure(context, files)
    name = client.create.call_args.kwargs["name"]
    client.find_by_name.return_value = None
    with pytest.raises(AgentSandboxUnavailable, match="unconfirmed"):
        await manager.ensure(context, files)
    recovered = create(name)
    client.find_by_name.return_value = recovered
    endpoint = await manager.ensure(context, files)
    assert endpoint["sandbox_id"] == recovered.id
    assert client.find_by_name.call_args_list == [call(name), call(name)]
    client.create.assert_called_once()


async def test_new_sandbox_id_not_yet_visible_does_not_repeat_create(platform):
    manager, _, client, session = platform
    context, files = session()
    client.get.side_effect = PyroMindAPIError("not visible", status_code=404)
    with pytest.raises(AgentSandboxUnavailable, match="404"):
        await manager.ensure(context, files)
    record = files.load_sandbox()
    assert record["sandbox_id"]
    client.find_by_name.return_value = None
    with pytest.raises(AgentSandboxUnavailable, match="unconfirmed"):
        await manager.ensure(context, files)
    client.find_by_name.assert_called_once_with(record["name"])
    client.create.assert_called_once()


async def test_missing_sandbox_reappears_after_replacement_timeout(
    platform, monkeypatch
):
    manager, _, client, session = platform
    context, files = session()
    original = await manager.ensure(context, files)
    get = client.get.side_effect
    client.get.side_effect = PyroMindAPIError("not visible", status_code=404)
    client.create.side_effect = TimeoutError()
    with pytest.raises(AgentSandboxUnavailable, match="TimeoutError"):
        await manager.ensure(context, files, refresh=True)

    monkeypatch.setattr(agent_sandbox, "_CREATE_GRACE_SECONDS", 0)
    client.get.side_effect = get
    client.find_by_name.return_value = None
    assert await manager.ensure(context, files) == original
    assert files.load_sandbox()["sandbox_id"] == original["sandbox_id"]
    assert client.create.call_count == 2
    client.pause.assert_not_called()
    client.delete.assert_not_called()


@pytest.mark.parametrize("replace", [False, True], ids=["missing", "explicit"])
async def test_replacement_timeout_preserves_binding_until_recovery(platform, replace):
    manager, factory, client, session = platform
    context, files = session()
    old_id = (await manager.ensure(context, files))["sandbox_id"]
    old_name = files.load_sandbox()["name"]
    get = client.get.side_effect
    create = client.create.side_effect

    def lookup(sid):
        if sid == old_id and not replace:
            raise PyroMindAPIError("gone", status_code=404)
        return get(sid)

    def timeout(**kwargs):
        binding = files.load_sandbox()
        assert (binding["sandbox_id"], binding["name"]) == (old_id, old_name)
        raise TimeoutError()

    client.get.side_effect = lookup
    client.create.side_effect = timeout
    with pytest.raises(AgentSandboxUnavailable, match="TimeoutError"):
        await manager.ensure(
            context, files, refresh=True, replace=replace, replace_id=old_id
        )
    binding = files.load_sandbox()
    assert (binding["sandbox_id"], binding["name"]) == (old_id, old_name)
    client.pause.assert_not_called()
    client.delete.assert_not_called()

    name = client.create.call_args.kwargs["name"]
    assert name != old_name
    recovered = create(name)
    client.find_by_name.return_value = recovered
    restarted = AgentSandboxExecutionManager(client_factory=factory)
    endpoint = await restarted.ensure(context, files)
    assert endpoint["sandbox_id"] == recovered.id
    assert files.load_sandbox()["sandbox_id"] == recovered.id
    assert files.load_sandbox()["name"] == name
    client.find_by_name.assert_called_once_with(name)
    assert client.create.call_count == 2
    assert (
        client.pause.call_args_list
        == client.delete.call_args_list
        == ([call(old_id)] if replace else [])
    )


async def test_failed_replacement_keeps_running_sandbox(platform):
    manager, _, client, session = platform
    context, files = session()
    original = await manager.ensure(context, files)
    old_id = original["sandbox_id"]
    get = client.get.side_effect

    def lookup(sid):
        item = get(sid)
        return item if sid == old_id else item.model_copy(update={"status": "failed"})

    client.get.side_effect = lookup
    with pytest.raises(AgentSandboxUnavailable, match="failed"):
        await manager.ensure(context, files, replace=True, replace_id=old_id)
    assert files.load_sandbox()["sandbox_id"] == old_id
    assert await manager.ensure(context, files) == original
    client.pause.assert_not_called()
    assert call(old_id) not in client.delete.call_args_list
    assert client.create.call_count == 2


async def test_replacement_waits_for_workspace_before_switching(platform, monkeypatch):
    manager, _, client, session = platform
    context, files = session()
    old = (await manager.ensure(context, files))["sandbox_id"]
    prepare = Mock(side_effect=[AgentConnectionLost("offline"), None])
    monkeypatch.setattr(agent_sandbox, "prepare_actor_workspace", prepare)
    with pytest.raises(AgentSandboxUnavailable, match="stage=workspace"):
        await manager.ensure(context, files, replace=True, replace_id=old)
    assert files.load_sandbox()["sandbox_id"] == old
    client.pause.assert_not_called()
    client.delete.assert_not_called()
    new = (await manager.ensure(context, files))["sandbox_id"]
    assert new != old
    assert files.load_sandbox()["sandbox_id"] == new
    assert client.create.call_count == 2
    client.delete.assert_called_once_with(old)


@pytest.fixture
async def legacy_binding(platform):
    manager, _, client, session = platform
    context, files = session()
    await manager.ensure(context, files)
    record = files.load_sandbox()
    original = client.get.side_effect(record.pop("sandbox_id"))
    record.pop("workspace_ready")
    files.save_sandbox(record)
    expired = files.sandbox_path.stat().st_mtime - 121
    os.utime(files.sandbox_path, (expired, expired))
    client.reset_mock()
    return context, files, original


async def test_expired_creation_retries_same_name_once_after_three_misses(
    platform, legacy_binding
):
    manager, factory, client, _ = platform
    context, files, original = legacy_binding
    client.find_by_name.return_value = None
    worker = AgentSandboxExecutionManager(client_factory=factory)
    first, second = await asyncio.gather(
        manager.ensure(context, files), worker.ensure(context, files)
    )
    assert first == second
    assert client.find_by_name.call_args_list == [call(original.name)] * 3
    client.create.assert_called_once()
    assert client.create.call_args.kwargs["name"] == original.name
    assert files.load_sandbox()["sandbox_id"] == first["sandbox_id"]


async def test_unsent_retry_keeps_original_name_without_restarting_grace(
    platform, legacy_binding
):
    manager, _, client, _ = platform
    context, files, original = legacy_binding
    create = client.create.side_effect
    client.find_by_name.return_value = None
    client.create.side_effect = _transport_error(ConnectTimeout("offline"))
    with pytest.raises(AgentSandboxUnavailable, match="ConnectTimeout"):
        await manager.ensure(context, files)
    client.create.side_effect = create
    await manager.ensure(context, files)
    assert [c.kwargs["name"] for c in client.create.call_args_list] == [
        original.name
    ] * 2
    assert client.find_by_name.call_args_list == [call(original.name)] * 6


async def test_expired_creation_never_retries_post_after_lookup_error(
    platform, legacy_binding
):
    manager, _, client, _ = platform
    context, files, original = legacy_binding
    client.find_by_name.side_effect = [
        None,
        PyroMindAPIError("busy", status_code=503),
        original,
    ]
    with pytest.raises(AgentSandboxUnavailable, match="503"):
        await manager.ensure(context, files)
    assert files.load_sandbox()["name"] == original.name
    assert (await manager.ensure(context, files))["sandbox_id"] == original.id
    client.create.assert_not_called()


async def test_expired_creation_is_not_retried_by_cleanup(platform, legacy_binding):
    manager, _, client, _ = platform
    context, files, original = legacy_binding
    client.find_by_name.return_value = None
    with pytest.raises(AgentSandboxUnavailable, match="unconfirmed"):
        await manager.delete(context, files)
    client.find_by_name.assert_called_once_with(original.name)
    assert files.load_sandbox()["name"] == original.name
    client.create.assert_not_called()
    client.delete.assert_not_called()


async def test_delayed_replacement_cannot_delete_the_new_sandbox(platform):
    manager, factory, client, session = platform
    context, files = session()
    original = await manager.ensure(context, files)
    old_id = original["sandbox_id"]
    worker = AgentSandboxExecutionManager(client_factory=factory)
    replacements = await asyncio.gather(
        manager.ensure(context, files, replace=True, replace_id=old_id),
        worker.ensure(context, files, replace=True, replace_id=old_id),
    )
    assert replacements[0] == replacements[1]
    assert replacements[0]["sandbox_id"] != old_id
    client.pause.assert_called_once_with(old_id)
    client.delete.assert_called_once_with(old_id)
    assert client.create.call_count == 2


async def test_idle_pause_retries_and_resumes_the_same_sandbox(platform, monkeypatch):
    _, factory, client, session = platform
    monkeypatch.setenv("PYROMIND_AGENT_SANDBOX_IDLE_PAUSE_SECONDS", "1")
    manager = AgentSandboxExecutionManager(client_factory=factory)
    context, files = session()
    endpoint = await manager.ensure(context, files)
    assert endpoint["idle_pause_seconds"] == 1
    sid = endpoint["sandbox_id"]
    pause = client.pause.side_effect

    def transient_failure(sandbox_id):
        if client.pause.call_count == 1:
            raise PyroMindAPIError("temporary failure", status_code=503)
        return pause(sandbox_id)

    client.pause.side_effect = transient_failure
    await asyncio.wait_for(manager._idle_tasks[context.conversation_id], timeout=5)
    assert client.pause.call_args_list == [call(sid), call(sid)]
    assert manager.execution_workspace_path(context.conversation_id) is None
    assert files.load_sandbox()["sandbox_id"] == sid
    assert await manager.ensure(context, files) == endpoint
    client.resume.assert_called_once_with(sid)
    client.create.assert_called_once()
    await manager.delete(context, files)
    assert not manager._idle_tasks
    assert files.load_sandbox() is None


async def test_old_idle_timer_skips_reattached_conversation(platform, monkeypatch):
    _, factory, client, session = platform
    context, files = session()
    monkeypatch.setenv("PYROMIND_AGENT_SANDBOX_IDLE_PAUSE_SECONDS", "1")
    first = AgentSandboxExecutionManager(client_factory=factory)
    original = await first.ensure(context, files)
    monkeypatch.setenv("PYROMIND_AGENT_SANDBOX_IDLE_PAUSE_SECONDS", "0")
    second = AgentSandboxExecutionManager(client_factory=factory)
    current = await second.ensure(context, files)
    assert current["sandbox_id"] == original["sandbox_id"]
    assert not second._idle_tasks
    await asyncio.wait_for(first._idle_tasks[context.conversation_id], timeout=4)
    client.pause.assert_not_called()
    client.delete.assert_not_called()
    await second.delete(context, files)


@pytest.mark.parametrize("cluster", ["cn-east-1#pre2", "us-west-1"])
async def test_agent_uses_deployment_image_in_every_cluster(platform, cluster):
    manager, _, client, session = platform
    context, files = session(cluster=cluster)
    context.extra["sandbox"] = {"image": "registry.test/ignored:1"}
    await manager.ensure(context, files)
    assert client.create.call_args.kwargs["image"] == "registry.test/agent:1"
    await manager.shutdown()


async def test_agent_requires_image_before_claiming_sandbox(platform, monkeypatch):
    manager, _, client, session = platform
    monkeypatch.delenv("PYROMIND_SANDBOX_IMAGE", raising=False)
    context, files = session()
    with pytest.raises(ValueError, match="PYROMIND_SANDBOX_IMAGE"):
        await manager.ensure(context, files)
    client.create.assert_not_called()
    assert files.load_sandbox() is None
    await manager.shutdown()


async def test_shutdown_reclaims_active_and_paused_but_not_new_owner(platform):
    manager, factory, client, session = platform
    active = session()
    paused = session("paused")
    moved = session("moved")
    active_id = (await manager.ensure(*active))["sandbox_id"]
    paused_id = (await manager.ensure(*paused))["sandbox_id"]
    await manager.pause(*paused)
    await manager.ensure(*moved)
    peer = AgentSandboxExecutionManager(client_factory=factory)
    await peer.ensure(*moved)
    client.reset_mock()
    await manager.shutdown()
    await manager.shutdown()
    client.pause.assert_called_once_with(active_id)
    client.delete.assert_has_calls([call(active_id), call(paused_id)], any_order=True)
    assert client.delete.call_count == 2
    assert not active[1].load_sandbox() and not paused[1].load_sandbox()
    assert moved[1].load_sandbox()
    await peer.shutdown()


async def test_shutdown_keeps_failure_for_owner_verified_recovery(platform):
    manager, _, client, session = platform
    context, files = session()
    sid = (await manager.ensure(context, files))["sandbox_id"]
    other = session("other")
    await manager.ensure(*other)

    def delete(sandbox_id):
        if sandbox_id == sid:
            raise PyroMindAPIError("busy", status_code=503)

    client.delete.side_effect = delete
    await manager.shutdown()
    assert files.load_sandbox()
    assert not other[1].load_sandbox()
    client.reset_mock()
    restarted = AgentSandboxExecutionManager()
    with pytest.raises(AgentSandboxUnavailable):
        await restarted.cleanup_recorded(client, files, "alice", "cn-east-1#pre")
    with pytest.raises(AgentSandboxUnavailable):
        await restarted.cleanup_recorded(client, files, "bob", "cn-east-1")
    client.get.assert_not_called()
    client.delete.side_effect = None
    await restarted.cleanup_recorded(client, files, "alice", "cn-east-1")
    client.delete.assert_called_once_with(sid)
    assert not files.load_sandbox()


async def test_recovery_does_not_sweep_another_live_worker(platform, tmp_path):
    manager, factory, _, session = platform
    first = SandboxLifecycle(tmp_path, manager, SandboxExecutionManager())
    access = Mock(return_value=None)
    await first.start(access)
    context, files = session()
    await manager.ensure(context, files)
    peer = SandboxLifecycle(
        tmp_path,
        AgentSandboxExecutionManager(client_factory=factory),
        SandboxExecutionManager(),
    )
    try:
        await peer.start(access)
        access.assert_not_called()
        assert files.load_sandbox()
    finally:
        await peer.shutdown()
        await first.shutdown()
    assert files.load_sandbox() is None


async def test_recovery_uses_existing_access_without_saving_secrets(
    platform, tmp_path, monkeypatch
):
    manager, factory, client, session = platform
    context, files = session()
    await manager.ensure(context, files)
    await manager.pause(context, files)
    old = files.load_sandbox()
    owner = "alice"
    no_access = SandboxLifecycle(
        tmp_path,
        AgentSandboxExecutionManager(client_factory=factory),
        SandboxExecutionManager(),
    )
    await no_access.start(lambda _: None)
    await no_access.shutdown()
    assert files.load_sandbox() == old

    api = MagicMock()
    monkeypatch.setattr(sandbox_lifecycle, "get_pyromind_api_client", api)
    monkeypatch.setattr(sandbox_lifecycle, "AgentSandboxClient", lambda _: client)
    lifecycle = SandboxLifecycle(
        tmp_path,
        AgentSandboxExecutionManager(client_factory=factory),
        SandboxExecutionManager(),
    )
    await lifecycle.start(lambda _: (owner, "cn-east-1", SecretStr("test-access")))
    await lifecycle.shutdown()
    client.delete.assert_called_once()
    assert not files.load_sandbox()
    assert api.call_args.kwargs["cluster"] == "cn-east-1"


async def test_training_uses_the_authorized_mount_across_pause_and_restart(
    platform, tmp_path, monkeypatch
):
    from dataclasses import replace

    from harness_adapter.pi_adapter.adapter import PiAdapter
    from pyromind_runtime.application.conversation_runtime import ConversationRuntime
    from pyromind_runtime.domain.capabilities import HarnessCapabilities
    from pyromind_runtime.domain.snapshot import ConversationSnapshot
    from pyromind_runtime.infrastructure.file_product_store import FileProductStore

    manager, factory, client, session = platform
    tool, files = session(cluster="cn-east-1#pre2")
    context = tool.request_context
    key = tool.conversation_id
    files.initialize({})
    store = FileProductStore(tool.workspace_root)
    store.create(
        ConversationSnapshot(conversation_id=key, capabilities=HarnessCapabilities()),
        user_id=context.user_id,
    )
    store.save_x_cluster(context.x_cluster)
    monkeypatch.setenv("PYROMIND_SANDBOX_TYPE", "agent")
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    adapter._agent_sandbox = manager
    runtime = ConversationRuntime(tmp_path, adapter)

    async def active(ctx=context):
        return await runtime.dataset_replay_reader(key, ctx, for_training=True)

    assert await runtime.dataset_replay_reader(key, context) is None
    assert runtime.recorded_workflow_storage(key, context) is None
    assert await active(replace(context, x_cluster="cn-east-1")) is None
    with pytest.raises(PermissionError):
        await active(replace(context, user_id="another"))
    with pytest.raises(ValueError, match="Sign in"):
        await active(replace(context, authorization=None))
    client.create.assert_not_called()
    reader = await active()
    assert isinstance(reader, RecordedActorReplayReader)
    workspace = manager.recorded_workspace(tool, files)
    assert workspace is not None
    assert reader.workspace is workspace
    passive = await runtime.dataset_replay_reader(key, context)
    assert isinstance(passive, RecordedActorReplayReader)
    assert passive.workspace is workspace
    workflow = runtime.recorded_workflow_storage(key, context)
    assert isinstance(workflow, RecordedActorReplayReader)
    assert workflow.workspace is workspace
    assert (
        runtime.recorded_workflow_storage(
            key, replace(context, authorization="Bearer new")
        )
        is None
    )
    with pytest.raises(ValueError, match="source conversation"):
        reader.file_sha256("/workspace/.pyromind-agent/other/train.jsonl")
    await manager.pause(tool, files)
    assert await runtime.dataset_replay_reader(key, context) is None
    client.resume.assert_not_called()
    restarted = AgentSandboxExecutionManager(client_factory=factory)
    adapter._agent_sandbox = restarted
    restored = await active()
    assert isinstance(restored, RecordedActorReplayReader)
    assert isinstance(restored.workspace, AgentWorkspace)
    assert restored.workspace.sandbox_id == workspace.sandbox_id
    client.resume.assert_called_once()
    assert client.create.call_count == 1
    changed = files.load_sandbox()
    files.save_sandbox({**changed, "attachment_id": "other"})
    assert runtime.recorded_workflow_storage(key, context) is None
    files.save_sandbox({**changed, "owner": "other"})
    with pytest.raises(AgentSandboxUnavailable, match="ownership"):
        await active()
    client.create.assert_called_once()


async def test_unconfirmed_agent_command_reattaches_without_replaying(platform):
    manager, _, client, session = platform
    tool, files = session()
    workspace = await manager.workspace(tool, files)
    client.sdk.exec_command_stream.side_effect = ConnectionError("gateway")
    with pytest.raises(RuntimeError, match="unconfirmed"):
        await asyncio.to_thread(workspace.execute_command, "true")
    client.sdk.exec_command_stream.assert_called_once()
    assert manager.recorded_workspace(tool, files) is None
    fresh = await manager.workspace(tool, files)
    assert fresh is not workspace and fresh.sandbox_id == workspace.sandbox_id
    client.create.assert_called_once()


async def test_sdk_prewarm_shared_without_blocking_local_commands(
    platform, monkeypatch
):
    manager, _, _, session = platform
    context, files = session()
    started, release = Event(), Event()

    def prepare(workspace, cluster, revision):
        started.set()
        assert release.wait(5)
        return "/opt/sdk/bin/python"

    setup = Mock(side_effect=prepare)
    monkeypatch.setattr(agent_sandbox, "_prepare_sdk", setup)
    manager.prewarm(context, files, prepare_sdk=True)
    warm = manager._prewarms[context.conversation_id]
    try:
        assert await asyncio.to_thread(started.wait, 3)
        first = asyncio.create_task(manager.sdk_python(context, files))
        await asyncio.wait_for(manager.workspace(context, files), timeout=2)
    finally:
        release.set()
    await warm
    assert await first == "/opt/sdk/bin/python"
    assert await manager.sdk_python(context, files) == "/opt/sdk/bin/python"
    setup.assert_called_once()
    await manager.ensure(context, files, refresh=True)
    assert await manager.sdk_python(context, files) == "/opt/sdk/bin/python"
    assert setup.call_count == 2
    await manager.shutdown()


async def test_failed_sdk_prewarm_can_retry_on_demand(platform, monkeypatch):
    manager, _, _, session = platform
    context, files = session()
    setup = Mock(side_effect=[RuntimeError("failed"), "/opt/sdk/python"])
    monkeypatch.setattr(agent_sandbox, "_prepare_sdk", setup)
    manager.prewarm(context, files, prepare_sdk=True)
    await manager._prewarms[context.conversation_id]
    assert await manager.sdk_python(context, files) == "/opt/sdk/python"
    assert setup.call_count == 2
    await manager.shutdown()


@pytest.mark.parametrize(
    ("diagnostic", "code"),
    [
        ("mkdir: No space left on device", "ENOSPC"),
        ("[Errno 122] Disk quota exceeded", "EDQUOT"),
        ("Permission denied", None),
    ],
)
async def test_workspace_capacity_failure_is_safe_and_not_retried(
    platform, monkeypatch, caplog, diagnostic, code
):
    manager, _, client, session = platform
    context, files = session()
    error = agent_sandbox.AgentSetupCommandError(
        1, stderr="private-command " + diagnostic
    )
    prepare = Mock(side_effect=error)
    monkeypatch.setattr(agent_sandbox, "prepare_actor_workspace", prepare)
    with pytest.raises(AgentSandboxUnavailable) as failed:
        await manager.workspace(context, files)
    message = str(failed.value)
    assert prepare.call_count == client.connect.await_count == 1
    assert "private-command" not in message + caplog.text + repr(error)
    if code:
        assert f"storage_error={code}" in message
        assert "Stop sandbox calls" in message
    else:
        assert "storage_error=" not in message
    await manager.shutdown()


@pytest.mark.parametrize("recovery", ["turn", "refresh", "expiry"])
async def test_sibling_tools_share_quota_failure_only_within_turn(
    platform, monkeypatch, recovery
):
    manager, _, client, session = platform
    context, files = session()
    files.save_inflight({"run_id": "turn-1"})
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(agent_sandbox, "monotonic", clock)
    prepare = Mock(
        side_effect=[
            agent_sandbox.AgentSetupCommandError(1, stderr="Disk quota exceeded"),
            None,
        ]
    )
    monkeypatch.setattr(agent_sandbox, "prepare_actor_workspace", prepare)
    results = await asyncio.gather(
        *(manager.workspace(context, files) for _ in range(4)), return_exceptions=True
    )
    assert all(
        isinstance(item, AgentSandboxUnavailable) and "EDQUOT" in str(item)
        for item in results
    )
    assert prepare.call_count == client.connect.await_count == 1
    if recovery == "turn":
        files.save_inflight({"run_id": "turn-2"})
    if recovery == "expiry":
        clock.return_value = 56.0
    await manager.ensure(context, files, refresh=recovery == "refresh")
    assert prepare.call_count == client.connect.await_count == 2
    assert files.load_sandbox()["workspace_ready"]
    await manager.shutdown()


def test_sandbox_sdk_combines_ready_and_exact_bundle_checks(tmp_path, monkeypatch):
    from harness_adapter.pi_adapter import fixed_actor_resources as resources

    workspace = Mock(spec=agent_sandbox.AgentWorkspace)
    workspace.storage_path = str(tmp_path)
    revision = agent_sandbox._sdk_version()
    archive = (
        tmp_path
        / resources.PYROMIND_AGENT_RESOURCES_ROOT.lstrip("/")
        / f"actor-sdk-{revision}.zip"
    )
    archive.parent.mkdir(parents=True)
    archive.touch()
    root = tmp_path / "env"
    monkeypatch.setattr(agent_sandbox, "actor_sdk_directory", lambda version: str(root))

    def execute(command, **kwargs):
        if command.startswith("if ! test"):
            test = command.replace("/opt/pyromind/sdk-venv/bin/python", "/bin/sh")
            return subprocess.check_output(["/bin/sh", "-c", test], text=True)
        if command.startswith("mkdir"):
            return "cached"
        assert str(archive) in command and "subprocess.run" in command
        return ""

    workspace.checked_command.side_effect = execute
    result = agent_sandbox._prepare_sdk(workspace, "cn-east-1", revision)
    assert result.endswith("/bin/python")
    assert workspace.checked_command.call_count == 2
    workspace.write_file.assert_not_called()


def test_sandbox_sdk_rechecks_bundle_when_revision_changes(tmp_path):
    from harness_adapter.pi_adapter import fixed_actor_resources as resources

    workspace = Mock(spec=agent_sandbox.AgentWorkspace)
    workspace.storage_path = str(tmp_path)
    workspace.checked_command.side_effect = ["cached", ""]
    resources.prepare_actor_sdk(
        workspace, cached_archive=tmp_path / "actor-sdk-stale.zip"
    )
    assert workspace.checked_command.call_count == 2
    assert "mkdir" in workspace.checked_command.call_args_list[0].args[0]
    workspace.write_file.assert_not_called()


def test_prechecked_sdk_archive_does_not_repeat_uncertain_activation(tmp_path):

    workspace = Mock(spec=AgentWorkspace)
    workspace.storage_path = str(tmp_path)
    workspace.checked_command.side_effect = ["cached", AgentConnectionLost("closed")]
    with pytest.raises(AgentConnectionLost):
        agent_sandbox._prepare_sdk(workspace, "cn-east-1", agent_sandbox._sdk_version())
    assert workspace.checked_command.call_count == 2
    workspace.write_file.assert_not_called()


@pytest.mark.parametrize("recovery", ["new_turn", "elapsed", "refresh"])
async def test_portal_connect_failure_does_not_queue_more_client_timeouts(
    platform, monkeypatch, recovery
):
    import httpx

    manager, factory, client, session = platform
    context, files = session()
    files.save_inflight({"run_id": "active"})
    factory.side_effect = [httpx.ConnectError("sensitive details"), client]
    with pytest.raises(AgentSandboxUnavailable, match="portal_connect") as failure:
        await manager.ensure(context, files)
    assert "sensitive" not in str(failure.value)
    with pytest.raises(AgentSandboxUnavailable, match="Tool did not start"):
        await manager.ensure(context, files)
    factory.assert_called_once()
    client.create.assert_not_called()
    if recovery == "new_turn":
        files.save_inflight({"run_id": "next"})
    elif recovery == "elapsed":
        later = agent_sandbox.monotonic() + 16
        monkeypatch.setattr(agent_sandbox, "monotonic", lambda: later)
    await manager.ensure(context, files, refresh=recovery == "refresh")
    client.create.assert_called_once()
