"""Run the real SDK's Rift transport against a local WebSocket gateway."""

from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestServer
from pyromind_sdk import PyroMindAPIClient
from pyromind_sdk.client.models import SandboxExecStreamChunk
from pyromind_sdk.client.sandbox import SandboxClient
from pyromind_sdk.rift import RiftWsClient, load_rift_config
from pyromind_sdk.rift.errors import (
    RiftMisconfigured,
    RiftPermissionDenied,
    RiftUnauthenticated,
    RiftUnavailable,
)

from harness_adapter.pi_adapter import agent_workspace
from harness_adapter.pi_adapter.agent_command import (
    COMMAND,
    METRICS,
    CommandStatus,
    command_directory,
)
from harness_adapter.pi_adapter.agent_workspace import _TRANSFER, AgentWorkspace


_SANDBOX_ID = "sb-123456789abc"


@asynccontextmanager
async def _workspace(
    handler: Callable[[web.WebSocketResponse], Awaitable[None]],
    *,
    middleware: Callable[[web.Request], Awaitable[web.WebSocketResponse]] | None = None,
) -> AsyncIterator[AgentWorkspace]:
    async def execute(request: web.Request) -> web.WebSocketResponse:
        assert request.query["sandbox_id"] == _SANDBOX_ID
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        assert await socket.receive_json() == {"type": "auth", "password": "test-cred"}
        await socket.send_json({"type": "auth_ok"})
        await handler(socket)
        return socket

    async def exchange(request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        body = await request.json()
        assert body["purpose"] in {"http", "ws-exec"}
        assert body["cluster"] == "cn-east-1#pre2"
        return web.json_response(
            {
                "data": {
                    "token": "test-ticket",
                    "expires_in": 3600,
                    "api_base_url": f"http://{request.host}/api/v1",
                    "rift_gateway": request.host if middleware is None else "",
                }
            }
        )

    async def detail(request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer test-ticket"
        return web.json_response(
            {
                "data": {
                    "sandbox_id": _SANDBOX_ID,
                    "sandbox_type": "agent",
                    "name": "agent-test",
                    "status": "Running",
                    "rift_password": "test-cred",
                    "rift_enabled": True,
                }
            }
        )

    app = web.Application()
    app.router.add_post("/api/v1/auth/token", exchange)
    app.router.add_get(f"/api/v1/sandboxes/{_SANDBOX_ID}", detail)
    app.router.add_get("/v1/exec", execute)
    if middleware is not None:
        app.router.add_get(f"/api/v1/sandboxes/{_SANDBOX_ID}/exec-stream", middleware)
    async with TestServer(app) as server:
        cfg = load_rift_config(str(server.make_url("/")), use_env_override=False)
        client = RiftWsClient(cfg, "test-cred", _SANDBOX_ID)
        api = PyroMindAPIClient(
            api_key="test-key",
            base_url=str(server.make_url("/api/v1")),
            cluster="cn-east-1#pre2",
            max_retries=0,
        )
        try:
            yield AgentWorkspace(
                "/workspace/.pyromind-agent/a", client, sdk=api.sandboxes
            )
        finally:
            api.close()
            await client.close()


async def test_agent_rift_exec_requires_exit_and_never_replays() -> None:
    commands = []
    chunks = []

    async def receive(data: bytes) -> None:
        chunks.append(data)

    async def execute(socket: web.WebSocketResponse) -> None:
        request = await socket.receive_json()
        assert request["argv"][:2] == ["/bin/bash", "-c"]
        command = request["argv"][2]
        commands.append(command)
        if command == "stream":
            assert await socket.receive_json() == {"type": "stdin_close"}
            assert request["cwd"] == "/workspace/.pyromind-agent/a/sub"
            assert request["env"] == {"VAR": "value"}
            assert "value" not in request["argv"]
        else:
            assert request["stdin"] is False
        if command == "disconnect":
            await socket.send_bytes(b"\x01partial")
            await socket.close(code=1001)
        elif command == "sensitive-command":
            await socket.send_json({"type": "error", "message": "test-cred"})
        else:
            await socket.send_bytes(b"\x01out")
            await socket.send_bytes(b"\x02err")
            await socket.send_json({"type": "exit", "code": 7})

    async with _workspace(execute) as workspace:
        result = await asyncio.to_thread(workspace.execute_command, "sync")
        assert (result.exit_code, result.stdout, result.stderr) == (7, "out", "err")
        with pytest.raises(agent_workspace.AgentSetupCommandError) as failed:
            await asyncio.to_thread(workspace.checked_command, "checked")
        assert failed.value.exit_code == 7
        assert (
            await workspace.execute_stream(
                "stream", "sub", {"VAR": "value"}, 5, receive
            )
            == 7
        )
        assert chunks == [b"out", b"err"]
        for command in ("disconnect", "sensitive-command"):
            with pytest.raises(agent_workspace.AgentConnectionLost) as exc:
                await workspace.execute_stream(command, "/workspace", {}, 5, receive)
            assert type(exc.value) is agent_workspace.AgentConnectionLost
            assert "unconfirmed" in str(exc.value)
            assert "test-cred" not in str(exc.value)
            assert command not in str(exc.value)
            assert _SANDBOX_ID in str(exc.value)
            report = exc.value.diagnostic
            assert report and report["channel"] == "rift"
            assert "test-cred" not in str(report)
            if command == "disconnect":
                assert report["connection_reason"] == "socket_closed"
                assert report["ws_close_code"] == 1001
                assert report["output_bytes"] == 7
            else:
                assert report["connection_reason"] == "rift_stream"
                assert report["output_bytes"] == 0
                assert "ws_close_code" not in report
    assert commands == ["sync", "checked", "stream", "disconnect", "sensitive-command"]


async def test_local_terminal_uses_sdk_rift_and_streams_before_exit():
    output = asyncio.Queue[bytes]()
    finish = asyncio.Event()

    async def execute(socket: web.WebSocketResponse) -> None:
        req = await socket.receive_json()
        assert req["cwd"] == "/workspace/.pyromind-agent/a/sub"
        assert req["argv"] == [
            "/usr/bin/env",
            "PYTHONDONTWRITEBYTECODE=1",
            "/bin/bash",
            "-c",
            "stream",
        ]
        await socket.send_bytes(b"\x01partial")
        await finish.wait()
        await socket.send_json({"type": "exit", "code": 7})

    async with _workspace(execute) as workspace, asyncio.timeout(5):
        sdk = workspace._sdk
        with patch.object(
            sdk, "exec_command_stream", wraps=sdk.exec_command_stream
        ) as stream:
            task = asyncio.create_task(
                workspace.execute_stream(
                    "stream", "sub", {"PYTHONDONTWRITEBYTECODE": "1"}, 3600, output.put
                )
            )
            try:
                assert await output.get() == b"partial"
                assert not task.done()
            finally:
                finish.set()
            assert await task == 7
            stream.assert_called_once()
            assert stream.call_args.kwargs["use_rift"] is True
            assert stream.call_args.kwargs["timeout"] == 3600


@pytest.mark.parametrize("partial", [False, True])
async def test_sdk_middleware_4003_uses_bound_rift_only_before_output(partial):
    calls = []
    output = asyncio.Queue[bytes]()

    async def reject(request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        assert (await socket.receive_json())["type"] == "auth"
        calls.append("middleware")
        if partial:
            await socket.receive_json()
            await socket.send_bytes(b"\x01partial")
        await socket.close(code=4003, message=b"Exec stream only for custom type")
        return socket

    async def execute(socket: web.WebSocketResponse) -> None:
        request = await socket.receive_json()
        calls.append("rift")
        assert request["cwd"] == "/workspace/.pyromind-agent/a/sub"
        assert request["argv"] == [
            "/usr/bin/env",
            "PYTHONDONTWRITEBYTECODE=1",
            "/bin/bash",
            "-c",
            "run",
        ]
        await socket.send_bytes(b"\x01result")
        await socket.send_json({"type": "exit", "code": 7})

    async with _workspace(execute, middleware=reject) as workspace, asyncio.timeout(8):
        command = workspace.execute_stream(
            "run", "sub", {"PYTHONDONTWRITEBYTECODE": "1"}, 5, output.put
        )
        if partial:
            with pytest.raises(
                agent_workspace.AgentConnectionLost, match="unconfirmed"
            ):
                await command
            assert calls == ["middleware"]
            assert output.get_nowait() == b"partial"
        else:
            assert await command == 7
            assert calls == ["middleware", "rift"]
            assert output.get_nowait() == b"result"
            assert workspace.connected
        assert output.empty()


@pytest.mark.parametrize("silent", [False, True])
async def test_slow_stream_separates_first_frame_from_output_without_payloads(
    silent, monkeypatch, caplog
):
    now = 10.0

    def chunks():
        nonlocal now
        now += 61
        if not silent:
            yield SandboxExecStreamChunk(type="stdout", data=b"private-output")
            now += 2
        yield SandboxExecStreamChunk(type="exit", returncode=0, channel="rift")

    async def forward(data):
        nonlocal now
        assert data == b"private-output"
        now += 0.25

    sdk = Mock(spec=SandboxClient)
    sdk.exec_command_stream.return_value = chunks()
    workspace = AgentWorkspace(
        "/workspace", Mock(spec=RiftWsClient, sandbox_id=_SANDBOX_ID), sdk=sdk
    )
    monkeypatch.setattr(agent_workspace, "monotonic", lambda: now)
    stream = agent_workspace._CommandStream(_SANDBOX_ID, started=9.5)
    with caplog.at_level(logging.INFO, logger=agent_workspace.__name__):
        assert await workspace._stream(
            stream, ["private-command"], "/private-directory", 300, forward
        ) == (0, b"", b"")
    sdk.exec_command_stream.assert_called_once()
    assert "channel=rift" in caplog.text
    assert "worker_wait_ms=500" in caplog.text
    assert "first_frame_ms=61000" in caplog.text
    assert f"first_frame={'exit' if silent else 'stdout'}" in caplog.text
    assert f"after_first_frame_ms={0 if silent else 2250}" in caplog.text
    assert f"forward_ms={0 if silent else 250}" in caplog.text
    assert "private-" not in caplog.text


async def test_agent_rift_cancel_returns_while_sdk_waits_for_exit() -> None:
    started = asyncio.Event()
    finish = asyncio.Event()

    async def execute(socket: web.WebSocketResponse) -> None:
        await socket.receive_json()
        started.set()
        await finish.wait()
        await socket.send_json({"type": "exit", "code": 0})

    async with _workspace(execute) as workspace, asyncio.timeout(5):
        task = asyncio.create_task(
            workspace.execute_stream(
                "wait", "/workspace", {}, 30, asyncio.Queue[bytes]().put
            )
        )
        try:
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not workspace.connected
        finally:
            finish.set()


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (TimeoutError, agent_workspace.AgentConnectionLost),
        (ConnectionError, agent_workspace.AgentConnectionLost),
        (RiftUnavailable, agent_workspace.AgentConnectionUnavailable),
        (RiftMisconfigured, agent_workspace.AgentRiftMisconfigured),
        (RiftUnauthenticated, agent_workspace.AgentRiftAccessDenied),
        (RiftPermissionDenied, agent_workspace.AgentRiftAccessDenied),
    ],
)
async def test_rift_open_failure_classifies_only_safe_retries(failure, expected):
    client = Mock(spec=RiftWsClient, sandbox_id=_SANDBOX_ID)
    client.open_exec.side_effect = failure("private gateway payload")
    workspace = AgentWorkspace("/workspace", client, sdk=Mock(spec=SandboxClient))
    with pytest.raises(expected) as exc:
        await workspace.execute_stream(
            "pwd", ".", {"VAR": "value"}, 60, asyncio.Queue[bytes]().put
        )
    assert type(exc.value) is expected
    assert exc.value.diagnostic and exc.value.diagnostic["channel"] == "rift"
    assert "private gateway payload" not in str(exc.value.diagnostic)
    assert "private gateway payload" not in str(exc.value)
    assert not workspace.connected
    client.open_exec.assert_awaited_once()


async def test_silent_command_resets_idle_deadline_on_completion(monkeypatch):
    now = 0
    monkeypatch.setattr(agent_workspace, "monotonic", lambda: now)
    started = asyncio.Event()
    finish = asyncio.Event()

    async def run(socket: web.WebSocketResponse) -> None:
        await socket.receive_json()
        started.set()
        await finish.wait()
        await socket.send_json({"type": "exit", "code": 0})

    async with _workspace(run) as workspace, asyncio.timeout(5):
        command = asyncio.create_task(
            asyncio.to_thread(workspace.checked_command, "silent")
        )
        await started.wait()
        now = 1200
        assert workspace.activity.reserve_pause(600) == 600
        finish.set()
        await command
        now += 599
        assert workspace.activity.reserve_pause(600) == 1
        now += 1
        assert workspace.activity.reserve_pause(600) == 0


async def test_agent_rift_binary_file_round_trip(tmp_path: Path) -> None:
    root = tmp_path / "mount"
    root.mkdir()
    chunks = []

    async def transfer(socket: web.WebSocketResponse) -> None:
        request = await socket.receive_json()
        argv = request["argv"]
        assert argv[:5] == ["python3", "-I", "-c", _TRANSFER, "/workspace"]
        path = root / Path(argv[5]).relative_to("/workspace")
        data = bytearray()
        if request["stdin"]:
            while (message := await socket.receive()).type == WSMsgType.BINARY:
                assert message.data[0] == 0
                chunks.append(len(message.data) - 1)
                data.extend(message.data[1:])
            assert message.json() == {"type": "stdin_close"}
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-c",
            _TRANSFER,
            root,
            path,
            *argv[6:],
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        output, _ = await process.communicate(data)
        if output:
            await socket.send_bytes(b"\x01" + output)
        await socket.send_json({"type": "exit", "code": process.returncode})

    source = tmp_path / "source"
    source.write_bytes(bytes(range(256)) * 3000)
    target = tmp_path / "result"
    async with _workspace(transfer) as workspace:
        name = "files/a 'file'"
        await asyncio.to_thread(workspace.checked_file_upload, source, name)
        assert len(chunks) > 1
        result = await asyncio.to_thread(workspace.file_download, name, target)
        assert result.success and target.read_bytes() == source.read_bytes()
        await asyncio.to_thread(workspace.write_file, name, b"")
        assert (root / ".pyromind-agent/a" / name).read_bytes() == b""
        with pytest.raises(ValueError):
            await asyncio.to_thread(workspace.write_file, "/workspace/../out", b"x")
        (root / "link").symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(
            agent_workspace.AgentSetupCommandError, match="transfer failed"
        ) as failed:
            await asyncio.to_thread(workspace.write_file, "/workspace/link/out", b"x")
        assert failed.value.exit_code == 1
        assert not (tmp_path / "out").exists()


async def test_training_verifier_round_trip_through_rift(tmp_path, monkeypatch):
    """Send the real verifier and its receipt through the SDK execution stream."""
    import json

    from PIL import Image

    from harness_adapter.pi_adapter.actor_replay import RecordedActorReplayReader
    from pyromind_common.platform.training_data import TrainingDataSpec

    root = tmp_path.resolve()
    folder = root / ".pyromind-agent/a/public_data/init"
    folder.mkdir(parents=True)
    monkeypatch.setattr(AgentWorkspace, "storage_path", property(lambda _: str(root)))
    rows = [
        {"prompt": "template", "images": ["ref.png"], "answer": "reference"},
        {"prompt": "detect", "images": ["ref.png", "target.png"], "answer": "defect"},
    ]
    (folder / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    Image.new("RGB", (2, 2), "red").save(folder / "ref.png")
    Image.new("RGB", (2, 2), "green").save(folder / "target.png")
    spec = TrainingDataSpec(
        splits={"train": "/workspace/.pyromind-agent/a/public_data/init/train.jsonl"},
        train_fields={
            "image_field": "images",
            "user_prompt_field": "prompt",
            "assistant_response_field": "answer",
        },
    )
    calls = []

    async def execute(socket: web.WebSocketResponse):
        request = await socket.receive_json()
        assert request["argv"][:2] == ["/bin/bash", "-c"]
        calls.append(request["argv"][2])
        proc = await asyncio.create_subprocess_exec(
            *request["argv"],
            cwd=folder,
            env={"PATH": "/usr/bin:/bin", "PYROMIND_SDK_PYTHON": sys.executable},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if stdout:
            await socket.send_bytes(b"\x01" + stdout)
        if stderr:
            await socket.send_bytes(b"\x02" + stderr)
        await socket.send_json({"type": "exit", "code": proc.returncode})

    async with _workspace(execute) as remote:
        workspace = AgentWorkspace(
            str(root / ".pyromind-agent/a"), remote._client, sdk=remote._sdk
        )
        reader = RecordedActorReplayReader(workspace)
        result = await asyncio.to_thread(reader.verify_training_data, spec)
        assert result["image_validation"] == "decoded"
        assert result["splits"]["train"]["n_records"] == 2
        (folder / "target.png").unlink()
        with pytest.raises(ValueError, match="target.png"):
            await asyncio.to_thread(reader.verify_training_data, spec)
        assert len(calls) == 2


@pytest.mark.parametrize("stream", [False, True])
async def test_rift_deadline_distinct_from_connection_loss(stream):
    calls = []

    async def execute(socket: web.WebSocketResponse) -> None:
        calls.append(await socket.receive_json())
        await socket.receive()

    async with _workspace(execute) as workspace, asyncio.timeout(5):
        if stream:
            with pytest.raises(agent_workspace.AgentCommandTimeout):
                await workspace.execute_stream(
                    "silent", ".", {}, 1, asyncio.Queue[bytes]().put
                )
        else:
            result = await asyncio.to_thread(
                workspace.execute_command, "silent", timeout=1
            )
            assert result.timeout_occurred and result.exit_code == -1
        assert not workspace.connected
    assert len(calls) == 1


async def test_lost_exit_reads_original_command_receipt(tmp_path: Path):
    calls = []
    directory = command_directory(str(tmp_path), str(uuid4()))
    command = 'echo "$PRIVATE"; echo checked 17 bad 1; exit 7'

    async def execute(socket: web.WebSocketResponse) -> None:
        request = await socket.receive_json()
        argv = request["argv"]
        assert "secret-value" not in str(argv)
        calls.append(argv)
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            *argv[1:],
            cwd=tmp_path,
            env=request.get("env") or {},
            stdout=asyncio.subprocess.PIPE,
        )
        output, _ = await proc.communicate()
        if command in argv:
            await socket.close(code=4500)
            return
        await socket.send_bytes(b"\x01" + output)
        await socket.send_json({"type": "exit", "code": proc.returncode})

    output = asyncio.Queue[bytes]()
    async with _workspace(execute) as workspace, asyncio.timeout(10):
        result = await workspace.execute_tracked(
            command, ".", {"PRIVATE": "secret-value"}, 6, output.put, directory
        )
    assert result == 7
    assert len(calls) == 2 and calls[1] == calls[0][:-2]
    assert b"checked 17 bad 1" in output.get_nowait()
    receipt = (Path(directory) / "status.json").read_bytes()
    assert b"secret-value" not in receipt and b"PRIVATE" not in receipt


def test_disconnected_scan_keeps_progress_and_rejects_duplicate(tmp_path: Path):
    directory = command_directory(str(tmp_path), str(uuid4()))
    command = "echo checked 42 errors 0; read -r line; echo checked 64 errors 1"
    probe = [sys.executable, "-I", "-c", COMMAND]
    launch = [command, "|".join(METRICS)]
    with subprocess.Popen(
        [*probe, directory, *launch],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        assert process.stdout and process.stdin
        assert process.stdout.readline() == b"checked 42 errors 0\n"
        process.stdout.close()
        progress = subprocess.check_output([*probe, directory], cwd=tmp_path, timeout=5)
        status = CommandStatus.model_validate_json(progress)
        assert status.running and status.progress == {"checked": 42, "errors": 0}
        other = command_directory(str(tmp_path), str(uuid4()))
        duplicate = subprocess.run(
            [*probe, other, *launch],
            cwd=tmp_path,
            capture_output=True,
            timeout=5,
        )
        assert duplicate.returncode == 75 and directory.encode() in duplicate.stdout
        process.stdin.close()
        assert process.wait(timeout=5) == 0
    result = CommandStatus.model_validate_json(
        (Path(directory) / "status.json").read_bytes()
    )
    assert result.exit_code == 0 and result.progress["checked"] == 64


async def test_checked_command_and_upload_capture_only_storage_category():
    async def execute(socket: web.WebSocketResponse) -> None:
        await socket.receive_json()
        await socket.send_bytes(b"\x02private-path: No space left on device")
        await socket.send_json({"type": "exit", "code": 1})

    async with _workspace(execute) as workspace:
        for call in (
            lambda: workspace.checked_command("mkdir -p test"),
            lambda: workspace.write_file("/workspace/test.txt", b"hello"),
        ):
            with pytest.raises(agent_workspace.AgentSetupCommandError) as failed:
                await asyncio.to_thread(call)
            assert failed.value.storage_error == "ENOSPC"
            assert "private-path" not in str(failed.value)


@pytest.mark.parametrize("case", ["transient", "persistent", "denied", "after_frame"])
async def test_ticket_retry_only_before_dispatch(case):
    from requests.exceptions import ProxyError

    sdk = Mock(spec=SandboxClient)

    def failed():
        if case == "after_frame":
            yield SandboxExecStreamChunk(type="stdout", data=b"started")
        if case == "denied":
            raise agent_workspace.TokenError("token exchange rejected (HTTP 403)")
        raise agent_workspace.TokenError(
            "token exchange request failed"
        ) from ProxyError()

    sdk.exec_command_stream.side_effect = [
        failed(),
        failed()
        if case == "persistent"
        else iter([SandboxExecStreamChunk(type="exit", returncode=0)]),
    ]
    workspace = AgentWorkspace(
        "/workspace", Mock(spec=RiftWsClient, sandbox_id=_SANDBOX_ID), sdk=sdk
    )
    if case == "transient":
        assert (
            await workspace.execute_stream("pwd", ".", {}, 60, asyncio.Queue().put) == 0
        )
    else:
        with pytest.raises(agent_workspace.AgentConnectionLost):
            await workspace.execute_stream("pwd", ".", {}, 60, asyncio.Queue().put)
    assert sdk.exec_command_stream.call_count == (
        2 if case in {"transient", "persistent"} else 1
    )
