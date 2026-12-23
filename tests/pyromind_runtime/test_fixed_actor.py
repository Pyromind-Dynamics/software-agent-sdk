import asyncio
import base64
import json
import subprocess
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest

from harness_adapter.pi_adapter.actor_workspace import (
    ActorCommandFailed,
    ActorStartupUnconfirmed,
    ActorTransport,
    ActorWorkspace,
)
from harness_adapter.pi_adapter.agent_workspace import (
    AgentConnectionLost,
    AgentConnectionUnavailable,
    AgentWorkspace,
)
from harness_adapter.pi_adapter.business_tool_host import ToolExecutionContext
from harness_adapter.pi_adapter.fixed_actor import (
    _FORK_SCRIPT,
    FixedActorExecutionManager,
)
from harness_adapter.pi_adapter.fixed_actor_resources import _prepare_cached_file
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.protocol import FixedActorUnavailable
from pyromind_common.sdk.workspace.models import CommandResult
from pyromind_runtime.domain.context import RequestContext


def test_fixed_actor_requires_a_complete_trusted_route(monkeypatch):
    url, target = "PYROMIND_SANDBOX_ACTOR_URL", "PYROMIND_SANDBOX_ACTOR_TARGET"
    monkeypatch.delenv(url, raising=False)
    monkeypatch.delenv(target, raising=False)
    assert FixedActorExecutionManager.from_env() is None
    monkeypatch.setenv(target, "dev/actor")
    with pytest.raises(ValueError, match="together"):
        FixedActorExecutionManager.from_env()
    monkeypatch.setenv(url, "https://dev:password@router.test")
    with pytest.raises(ValueError, match="router HTTP"):
        FixedActorExecutionManager.from_env()
    monkeypatch.setenv(url, "http://router.test/")
    assert isinstance(FixedActorExecutionManager.from_env(), FixedActorExecutionManager)


def test_local_actor_route_requires_an_exact_private_same_account_binding(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    manager = FixedActorExecutionManager(
        ActorTransport("http://127.0.0.1:8081", "dev/original")
    )
    files = PiSessionFiles(tmp_path / "chat")
    files.directory.mkdir(parents=True)
    saved = files.directory / "actor-workspace.json"
    record = manager._endpoint(manager._workspace("chat"))
    saved.write_text(json.dumps(record))
    route = tmp_path / ".config/pyromind/actor-routes/chat.json"
    route.parent.mkdir(parents=True)
    route.write_text(json.dumps({"source": record, "target": "dev/replacement"}))
    route.chmod(0o600)
    workspace = manager.recorded_workspace("chat", files)
    assert workspace is not None
    assert workspace.transport.actor_target == "dev/replacement"
    assert json.loads(saved.read_text()) == record
    route.chmod(0o644)
    with pytest.raises(ValueError, match="private operator file"):
        manager.recorded_workspace("chat", files)
    route.chmod(0o600)
    for source, target in (
        (record, "other/actor"),
        ({**record, "workspace_path": "/different"}, "dev/replacement"),
    ):
        route.write_text(json.dumps({"source": source, "target": target}))
        with pytest.raises(ValueError, match="bound workspace"):
            manager.recorded_workspace("chat", files)


@pytest.mark.parametrize("rerouted", [False, True])
async def test_actor_interpreters_stay_on_the_bound_route_during_recovery(
    tmp_path, monkeypatch, rerouted
):
    monkeypatch.setenv("HOME", str(tmp_path))
    context = ToolExecutionContext(
        conversation_id="chat",
        workspace_root=tmp_path,
        request_context=RequestContext(user_id="owner"),
        model_configuration={},
    )
    files = PiSessionFiles(tmp_path)
    manager = FixedActorExecutionManager(
        ActorTransport("http://127.0.0.1:8081", "dev/original")
    )
    record = manager._endpoint(manager._workspace("chat"))
    files.directory.mkdir(parents=True, exist_ok=True)
    (files.directory / "actor-workspace.json").write_text(json.dumps(record))
    route = tmp_path / ".config/pyromind/actor-routes/chat.json"
    route.parent.mkdir(parents=True)
    route.write_text(json.dumps({"source": record, "target": "dev/replacement"}))
    route.chmod(0o600)
    attached = []
    probes = []

    def execute(transport, command, cwd, timeout):
        probes.append(transport.actor_target)
        if "sdk-missing" in command:
            if rerouted:
                route.unlink()
            return Mock(stdout="sdk-missing", exit_code=0)
        return Mock(stdout="", exit_code=0)

    monkeypatch.setattr(ActorTransport, "execute", execute)
    monkeypatch.setattr(
        manager,
        "_prepare",
        lambda workspace, pending: attached.append(workspace.transport.actor_target),
    )
    prepare = Mock(return_value="/tmp/sdk/bin/python")
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.fixed_actor.prepare_actor_sdk", prepare
    )
    processor = "/opt/pyromind/processor-venv/bin/python"
    assert await manager.processor_python("chat") is None
    assert await manager.sdk_python(context, files) == "/tmp/sdk/bin/python"
    assert await manager.processor_python("chat") == processor
    if rerouted:
        with pytest.raises(FixedActorUnavailable, match="route changed"):
            await manager.terminal_interpreters(context, files)
    else:
        assert await manager.terminal_interpreters(context, files) == (
            "/tmp/sdk/bin/python",
            processor,
        )
    assert probes == ["dev/replacement"] * 2
    assert attached == ["dev/replacement"] * (1 if rerouted else 2)
    assert prepare.call_count == len(attached)


def test_actor_commands_drain_output_and_files_limit_reads(monkeypatch):
    stdout = b"x" * 65536 + "好".encode()
    transport = ActorTransport("http://router.test/actor-proxy", "dev/a")
    seen = []

    def handle_request(_transport, req: httpx.Request) -> httpx.Response:
        assert req.headers["ate-target-actor"] == "dev/a"
        assert req.url.path.startswith("/actor-proxy/")
        if req.url.path.endswith("/files"):
            return httpx.Response(200, content=stdout)
        seen.append(req)
        reply = {
            "run_id": "run",
            "status": "running",
            "stdout": "",
            "stderr": "",
            "stdout_truncated": False,
            "stderr_truncated": False,
            "stdout_offset": 0,
            "stderr_offset": 0,
        }
        if req.method == "POST":
            body = json.loads(req.content)
            assert body["command"] == ["/bin/bash", "-c", "printf hello"]
            assert body["cwd"] == "/workspace/test"
        else:
            offset = int(req.url.params["stdout_offset"])
            data = stdout[offset : offset + 65536]
            reply.update(
                status="succeeded",
                exit_code=0,
                stdout=base64.b64encode(data).decode(),
                stdout_offset=offset + len(data),
            )
        return httpx.Response(200, json=reply)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    result = transport.execute("printf hello", "/workspace/test", 20)
    assert result.stdout == stdout.decode()
    assert result.exit_code == 0
    assert [req.method for req in seen] == ["POST", "GET", "GET"]
    assert transport.read_file("/workspace/data", max_bytes=len(stdout)) == stdout
    with pytest.raises(ValueError, match="size limit"):
        transport.read_file("/workspace/data", max_bytes=len(stdout) - 1)


@pytest.mark.parametrize("outage", ["connect", "launch", "poll"])
def test_actor_command_recovers_without_replaying_or_duplicating_output(
    monkeypatch, outage
):
    clock = [0.0]

    def advance(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.actor_workspace.time",
        SimpleNamespace(monotonic=lambda: clock[0], sleep=advance),
    )
    failures = 5
    attempts = 0
    launches = []
    offsets = []

    def handle_request(_transport, req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        assert req.url.path != "/readyz"
        if req.method == "POST":
            if outage == "connect":
                attempts += 1
                if attempts <= failures:
                    raise httpx.ConnectError("connection refused", request=req)
            launches.append(json.loads(req.content)["run_id"])
            if outage == "launch":
                raise httpx.ReadError("launch response lost", request=req)
            status, output, offset = "running", b"first", 5
        else:
            if outage != "connect":
                attempts += 1
                if attempts <= failures:
                    if attempts % 3 == 0:
                        raise httpx.ReadTimeout("connection stalled", request=req)
                    if attempts % 3 == 1:
                        raise httpx.ConnectError("connection lost", request=req)
                    return httpx.Response(503)
            assert req.url.path == f"/exec/{launches[0]}"
            offsets.append(int(req.url.params["stdout_offset"]))
            assert req.url.params["stderr_offset"] == "0"
            status, output, offset = (
                ("succeeded", b"firstlast", 9)
                if outage == "launch"
                else ("succeeded", b"last", 9)
            )
        return httpx.Response(
            200,
            json={
                "run_id": launches[0],
                "status": status,
                "exit_code": 0,
                "stdout": base64.b64encode(output).decode(),
                "stdout_offset": offset,
                "stderr": "",
                "stderr_offset": 0,
                "stdout_truncated": False,
                "stderr_truncated": False,
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    result = ActorTransport("http://router.test", "dev/a").execute(
        "echo firstlast", "/workspace/test", 1
    )
    assert result.stdout == "firstlast"
    assert result.exit_code == 0
    assert len(launches) == 1
    assert offsets == [0 if outage == "launch" else 5]
    assert attempts == failures + 1


@pytest.mark.parametrize(
    ("scenario", "timeout"),
    [
        ("late", 1),
        ("missing", 1),
        ("missing", 60),
        ("401", 1),
        ("403", 1),
        ("known", 1),
    ],
)
def test_actor_initial_receipt_recovery_waits_only_for_unconfirmed_registration(
    monkeypatch, scenario, timeout
):
    clock = [0.0]

    def advance(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.actor_workspace.time",
        SimpleNamespace(monotonic=lambda: clock[0], sleep=advance),
    )
    launches = []
    polls = []

    def handle_request(_transport, req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            assert req.url.path == "/exec"
            launches.append(json.loads(req.content)["run_id"])
            if scenario != "known":
                raise httpx.ReadTimeout("launch response lost", request=req)
        else:
            polls.append(req)
            assert req.url.path == f"/exec/{launches[0]}"
            if scenario != "late" or len(polls) <= 2:
                return httpx.Response(int(scenario) if scenario.isdigit() else 404)
        return httpx.Response(
            200,
            json={
                "run_id": launches[0],
                "status": "running" if scenario == "known" else "succeeded",
                "exit_code": 0,
                "stdout": "",
                "stderr": "",
                "stdout_offset": 0,
                "stderr_offset": 0,
                "stdout_truncated": False,
                "stderr_truncated": False,
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    actor = ActorTransport("http://router.test", "dev/a")
    if scenario == "late":
        assert actor.execute("echo one", "/workspace/test", timeout).exit_code == 0
        assert len(polls) == 3
    elif scenario == "missing":
        with pytest.raises(ActorStartupUnconfirmed, match="do not replay") as caught:
            actor.execute("echo one", "/workspace/test", timeout)
        assert caught.value.run_id == launches[0]
        assert caught.value.http_status == 404
        assert caught.value.method == "GET"
        assert caught.value.path == f"/exec/{launches[0]}"
        assert clock[0] == min(30, timeout + 10)
    else:
        with pytest.raises(httpx.HTTPStatusError) as rejected:
            actor.execute("echo one", "/workspace/test", timeout)
        assert rejected.value.response.status_code == (
            404 if scenario == "known" else int(scenario)
        )
        assert len(polls) == 1
    assert len(launches) == 1


@pytest.mark.parametrize(
    ("workspace_type", "error"),
    [
        (
            ActorWorkspace,
            ActorStartupUnconfirmed("run-a", httpx.ReadTimeout("unconfirmed receipt")),
        ),
        (
            ActorWorkspace,
            ActorCommandFailed(
                CommandResult(
                    command="activate",
                    exit_code=-1,
                    stdout="",
                    stderr="",
                    timeout_occurred=True,
                )
            ),
        ),
        (AgentWorkspace, AgentConnectionUnavailable("handshake")),
        (AgentWorkspace, AgentConnectionLost("stream")),
    ],
)
def test_uncertain_sdk_activation_does_not_reinstall_or_repeat_the_command(
    workspace_type, error
):
    workspace = Mock(spec=workspace_type)
    workspace.checked_command.side_effect = ["cached", error]
    content = Mock(return_value=b"wheel")
    with pytest.raises(type(error)):
        _prepare_cached_file(
            workspace, PurePosixPath("/workspace/helper.whl"), content, ["activate"]
        )
    assert workspace.checked_command.call_count == 2
    workspace.write_file.assert_not_called()
    content.assert_not_called()


@pytest.mark.parametrize("status", [401, 404, 503])
def test_actor_readiness_stops_on_rejection_or_exhausted_reconnect_budget(
    monkeypatch, status
):
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.actor_workspace._RECONNECT_TIMEOUT", 0.01
    )
    requests = []

    def handle_request(_transport, req: httpx.Request) -> httpx.Response:
        requests.append(req)
        assert req.method == "GET" and req.url.path == "/readyz"
        return httpx.Response(status)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    with pytest.raises(httpx.HTTPStatusError) as caught:
        ActorTransport("http://router.test", "dev/a").ready()
    assert caught.value.response.status_code == status
    assert len(requests) == 1


async def test_fixed_actor_stages_once_and_preserves_its_external_lifetime(
    tmp_path: Path, monkeypatch
):
    context = ToolExecutionContext(
        conversation_id="conv-a",
        workspace_root=tmp_path,
        request_context=RequestContext(user_id="u"),
        model_configuration={},
        extra={},
    )
    files = PiSessionFiles(tmp_path)
    files.save_sandbox({"sandbox_id": "old-platform-instance"})
    files.save_pending_sandbox_staging(
        source_conversation_id="conv-source", workflow_dsl="echo test"
    )
    transport = ActorTransport("http://router.test", "dev/a")
    manager = FixedActorExecutionManager(transport)
    commands = []
    writes = {}

    def execute(_transport, command, cwd, timeout):
        commands.append((command, cwd))
        return CommandResult(
            command=command,
            stdout="",
            stderr="",
            exit_code=0,
            timeout_occurred=False,
        )

    monkeypatch.setattr(ActorTransport, "execute", execute)
    monkeypatch.setattr(ActorTransport, "ready", lambda self: None)
    monkeypatch.setattr(
        ActorTransport,
        "write_file",
        lambda self, path, content: writes.update({path: content}),
    )
    with (
        patch(
            "harness_adapter.pi_adapter.fixed_actor.prepare_actor_resources",
            side_effect=RuntimeError("mount unavailable"),
        ),
        pytest.raises(FixedActorUnavailable, match="mount unavailable"),
    ):
        await manager.ensure(context, files)
    assert files.load_pending_sandbox_staging()
    assert manager.recorded_workspace("conv-a", files) is None

    endpoint = await manager.ensure(context, files)
    count = len(commands)
    assert await manager.ensure(context, files) == endpoint
    assert len(commands) == count
    assert any("conv-source" in script and "cp -a" in script for script, _ in commands)
    assert any(
        "workflow_canvas" in script and "workflow-validation" in script
        for script, _ in commands
    )
    path = "/workspace/.pyromind-agent/conv-a"
    assert writes[f"{path}/public_data/workflow_canvas/workflow.py"] == b"echo test"
    assert endpoint["workspace_path"] == path
    assert files.load_pending_sandbox_staging() is None
    with pytest.raises(FixedActorUnavailable, match="cannot be replaced"):
        await manager.ensure(context, files, replace=True)
    with patch(
        "harness_adapter.pi_adapter.fixed_actor.prepare_actor_sdk",
        return_value="/tmp/test-sdk/bin/python",
    ) as prepare:
        interpreter = await manager.sdk_python(context, files)
        assert await manager.sdk_python(context, files) == interpreter
        assert prepare.call_count == 1
        cached_commands = len(commands)
        assert await manager.sdk_python(context, files) == interpreter
        assert len(commands) == cached_commands
        assert prepare.call_count == 1
        await manager.ensure(context, files, refresh=True)
        assert await manager.sdk_python(context, files) == interpreter
        assert prepare.call_count == 2
    count = len(commands)
    await manager.pause(context, files)
    assert manager.recorded_workspace("conv-a", files)
    await manager.delete(context, files)
    restored = FixedActorExecutionManager(transport)
    assert restored.recorded_workspace("conv-a", files)
    for route in (
        ActorTransport("http://router.test", "dev/b"),
        ActorTransport("http://other-router.test", "dev/a"),
    ):
        other = FixedActorExecutionManager(route)
        assert other.recorded_workspace("conv-a", files) is None
        with pytest.raises(FixedActorUnavailable, match="already bound"):
            await other.ensure(context, files)
    assert restored.recorded_workspace("conv-a", files)
    assert files.load_sandbox() == {"sandbox_id": "old-platform-instance"}
    assert len(commands) == count
    upgraded = FixedActorExecutionManager(
        ActorTransport("http://router.test", "dev/b"), legacy_targets=("dev/a",)
    )
    assert await upgraded.ensure(context, files) == endpoint
    assert upgraded.recorded_workspace("conv-a", files) is not None
    with pytest.raises(ValueError, match="configured account"):
        FixedActorExecutionManager(transport, legacy_targets=("other/a",))


def test_retrying_an_actor_fork_reuses_only_the_recorded_target(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    target.mkdir()
    data = target / "data.txt"
    data.write_text("existing user data")
    sibling = target.with_suffix(".fork")
    sibling.mkdir()
    receipt = f"{source} -> {target}"
    argv = ["/bin/bash", "-c", _FORK_SCRIPT, "actor-fork", source, target, receipt]
    assert subprocess.run(argv, check=False).returncode == 43
    (target / ".pyromind-actor-fork").write_text(receipt)
    assert subprocess.run(argv, check=False).returncode == 0
    assert data.read_text() == "existing user data"
    assert sibling.is_dir()


@pytest.mark.parametrize("phase", ["directories", "resources"])
async def test_shared_attach_recovers_only_idempotent_setup(
    tmp_path, monkeypatch, phase
):
    context = ToolExecutionContext(
        conversation_id="reconnect",
        workspace_root=tmp_path,
        request_context=RequestContext(user_id="u"),
        model_configuration={},
    )
    files = PiSessionFiles(tmp_path)
    manager = FixedActorExecutionManager(ActorTransport("http://router.test", "dev/a"))
    ready = Mock()
    mkdir = Mock(return_value="")
    resources = Mock()
    monkeypatch.setattr(ActorTransport, "ready", ready)
    monkeypatch.setattr(ActorWorkspace, "checked_command", mkdir)
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.fixed_actor.prepare_actor_resources", resources
    )
    missing = ActorStartupUnconfirmed("lost", httpx.ReadTimeout("startup"))
    failed = mkdir if phase == "directories" else resources
    failed.side_effect = [missing, None]
    endpoints = await asyncio.gather(
        *(manager.ensure(context, files) for _ in range(2))
    )
    assert endpoints[0] == endpoints[1]
    assert endpoints[0]["actor_target"] == "dev/a"
    assert ready.call_count == 2
    assert failed.call_count == 2
    assert all(call.args[0].startswith("mkdir -p") for call in mkdir.call_args_list)
    assert manager.recorded_workspace("reconnect", files) is not None


@pytest.mark.parametrize("mode", ["persistent", "fork", "workflow", "denied"])
async def test_attach_recovery_stops_before_unsafe_replay(tmp_path, monkeypatch, mode):
    context = ToolExecutionContext(
        conversation_id="reconnect",
        workspace_root=tmp_path,
        request_context=RequestContext(user_id="u"),
        model_configuration={},
    )
    files = PiSessionFiles(tmp_path)
    manager = FixedActorExecutionManager(ActorTransport("http://router.test", "dev/a"))
    if mode in {"fork", "workflow"}:
        files.save_pending_sandbox_staging(
            source_conversation_id="original" if mode == "fork" else None,
            workflow_dsl="echo test",
        )
    pending = files.load_pending_sandbox_staging()
    monkeypatch.setattr(ActorTransport, "ready", lambda self: None)
    missing = ActorStartupUnconfirmed("lost", httpx.ReadTimeout("startup"))
    denied = httpx.HTTPStatusError(
        "denied",
        request=httpx.Request("POST", "http://router.test/exec"),
        response=httpx.Response(403),
    )
    execute = Mock(side_effect=denied if mode == "denied" else missing)
    monkeypatch.setattr(ActorTransport, "execute", execute)
    with pytest.raises(
        FixedActorUnavailable, match="denied" if mode == "denied" else "lost"
    ):
        await manager.ensure(context, files)
    assert execute.call_count == (2 if mode == "persistent" else 1)
    assert files.load_pending_sandbox_staging() == pending
    assert manager.recorded_workspace("reconnect", files) is None
    assert "reconnect" not in manager._prepared
