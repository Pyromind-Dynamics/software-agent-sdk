from __future__ import annotations

import asyncio
import json
import shlex
import shutil
from contextlib import asynccontextmanager

import aiohttp
import pytest
from aiohttp import web
from pydantic import SecretStr

from harness_adapter.codex_adapter.environment import CodexEnvironment
from harness_adapter.codex_adapter.platform_executor import SandboxEndpoint
from harness_adapter.codex_adapter.rpc import CodexRpcClient, CodexRpcError
from harness_adapter.codex_adapter.settings import CodexSettings
from harness_adapter.codex_adapter.terminal_bridge import TerminalExecServerBridge
from harness_adapter.codex_adapter.terminal_channel import TerminalProcess


@asynccontextmanager
async def _server(handler):
    application = web.Application()
    application.router.add_get("/", handler)
    runner = web.AppRunner(application, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    try:
        yield f"ws://127.0.0.1:{runner.addresses[0][1]}/"
    finally:
        await runner.cleanup()


async def _handshake(socket):
    await socket.send_json({"type": "ready"})
    launch = (await socket.receive()).data.decode()
    words = shlex.split(launch)
    printf = words.index("printf")
    marker = words[printf + 2] + words[printf + 3]
    await socket.send_bytes(launch.encode())
    await socket.send_bytes(b"\r\n" + marker.encode() + b"\n")
    assert (await socket.receive()).data.startswith(b"exec ")


async def test_terminal_fetches_a_scoped_token_before_the_first_frame(monkeypatch):
    exchanges = []

    async def terminal(request):
        assert "token" not in request.query
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        assert json.loads((await socket.receive()).data) == {
            "type": "auth",
            "token": "short-terminal-ticket",
        }
        await socket.send_json({"type": "auth_ok"})
        await _handshake(socket)
        await socket.send_bytes(b'{"id":1,"result":"authenticated"}\n')
        await socket.receive()
        return socket

    async with _server(terminal) as url:

        async def fetch_token(**kwargs):
            exchanges.append(kwargs)
            return "short-terminal-ticket", url

        monkeypatch.setattr(
            "harness_adapter.codex_adapter.platform_executor.async_fetch_terminal_token",
            fetch_token,
        )
        monkeypatch.setattr(
            "harness_adapter.codex_adapter.platform_executor.build_terminal_websocket_url",
            lambda **kwargs: kwargs["base_url"],
        )
        endpoint = SandboxEndpoint(
            base_url="https://portal.example/api/v1",
            ws_base_url="https://cluster.example/api/v1",
            sandbox_id="sb-current",
            api_key=SecretStr("server-only-key"),
            workspace_path="/workspace/current",
            storage_path="/workspace",
            cluster="cn-east-1",
        )
        process = TerminalProcess(endpoint.terminal_connection, ["server"])
        assert not exchanges
        try:
            await process.start()
            assert await process.read() == {"id": 1, "result": "authenticated"}
            assert exchanges == [
                {
                    "base_url": endpoint.base_url,
                    "sandbox_id": "sb-current",
                    "api_key": "server-only-key",
                    "cluster": "cn-east-1",
                }
            ]
        finally:
            await process.close()


async def test_terminal_keepalive_uses_platform_control_frames():
    pings = []

    async def terminal(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        await _handshake(socket)
        async for message in socket:
            assert message.type == aiohttp.WSMsgType.TEXT
            pings.append(json.loads(message.data))
            await socket.send_json({"type": "pong"})
            await socket.send_bytes(b'{"id":1,"result":"ready"}\n')
        return socket

    async with _server(terminal) as url:
        process = TerminalProcess(SecretStr(url), ["server"], keepalive_interval=0.01)
        try:
            await process.start()
            assert await asyncio.wait_for(process.read(), 2) == {
                "id": 1,
                "result": "ready",
            }
            assert pings[0] == {"type": "ping"}
        finally:
            await process.close()
        assert process._pinger is None


async def test_terminal_bridge_authenticates_and_preserves_split_unicode_frames():
    received = []

    async def terminal(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        await _handshake(socket)
        message = await socket.receive()
        received.append(message.data)
        encoded = '{"id":1,"result":{"text":"中文"}}\n'.encode()
        for byte in encoded:
            await socket.send_bytes(bytes([byte]))
        await socket.receive()
        return socket

    async with _server(terminal) as terminal_url:
        bridge = TerminalExecServerBridge(
            SecretStr(terminal_url),
            command=["codex", "exec-server", "--listen", "stdio"],
        )
        await bridge.start()
        assert bridge.url is not None
        try:
            async with aiohttp.ClientSession() as client:
                with pytest.raises(aiohttp.WSServerHandshakeError) as error:
                    await client.ws_connect(bridge.url)
                assert error.value.status == 401
                async with client.ws_connect(
                    bridge.url,
                    headers={
                        "Authorization": "Bearer " + bridge.token.get_secret_value()
                    },
                ) as socket:
                    await socket.send_str('{"id":1,"method":"test"}')
                    response = await asyncio.wait_for(socket.receive_json(), 5)
                    assert response == {"id": 1, "result": {"text": "中文"}}
            assert len(received) == 1
            assert received[0].endswith(b"\n")
            assert json.loads(received[0]) == {"id": 1, "method": "test"}
        finally:
            await bridge.close()


async def _request(*args):
    return {}


async def test_terminal_connection_errors_do_not_expose_platform_credentials():
    async def reject(request):
        raise web.HTTPUnauthorized()

    async with _server(reject) as url:
        process = TerminalProcess(
            SecretStr(url + "?token=server-only-platform-marker"), ["python3"]
        )
        with pytest.raises(CodexRpcError) as failure:
            await process.start()
        assert "server-only-platform-marker" not in str(failure.value)
        assert failure.value.__suppress_context__


async def _ignore(*args) -> None:
    pass


async def test_real_native_environment_connects_through_raw_platform_pty(
    tmp_path, platform_terminal_pty
):
    executable = shutil.which("codex")
    if executable is None:
        pytest.skip("Codex CLI not installed")
    settings = CodexSettings()
    terminal_url, workspace = platform_terminal_pty
    bridge = TerminalExecServerBridge(
        SecretStr(terminal_url),
        command=[executable, "exec-server", "--listen", "stdio"],
    )
    await bridge.start()
    assert bridge.url is not None
    home = tmp_path / "app-server"
    rpc = CodexRpcClient(
        command=settings.command(),
        home=home,
        environment=settings.process_environment(home),
        request_handler=_request,
        notification_handler=_ignore,
        exit_handler=_ignore,
    )
    try:
        await rpc.start()
        environment = CodexEnvironment(
            "terminal", str(workspace), bridge.url, bridge.token
        )
        await environment.connect(rpc)
        result = await rpc.request(
            "thread/start",
            {
                "model": settings.model,
                "modelProvider": "product",
                "environments": [environment.selection()],
                "cwd": str(workspace),
                "sandbox": "workspace-write",
                "approvalPolicy": "never",
                "allowProviderModelFallback": False,
            },
        )
        assert result["model"] == settings.model
        assert result["cwd"] == str(workspace)
    finally:
        await rpc.close()
        await bridge.close()
