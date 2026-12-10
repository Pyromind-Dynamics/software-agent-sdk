from __future__ import annotations

import asyncio
import secrets
import shutil
import socket

import pytest
from pydantic import SecretStr

from harness_adapter.codex_adapter.environment import CodexEnvironment
from harness_adapter.codex_adapter.rpc import CodexRpcClient, CodexRpcError
from harness_adapter.codex_adapter.settings import CodexSettings


async def _request(*args):
    return {}


async def _ignore(*args) -> None:
    pass


@pytest.fixture
async def real_execution_server(tmp_path):
    if not shutil.which("codex"):
        pytest.skip("Codex CLI not installed")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    token = secrets.token_urlsafe(32)
    token_file = tmp_path / "executor-token"
    token_file.write_text(token)
    token_file.chmod(0o600)
    endpoint = f"ws://127.0.0.1:{port}"
    settings = CodexSettings()
    home = tmp_path / "executor-state"
    workspace = tmp_path / "execution-workspace"
    workspace.mkdir()
    process = await asyncio.create_subprocess_exec(
        "codex",
        "exec-server",
        "--listen",
        endpoint,
        "--ws-auth",
        "capability-token",
        "--ws-token-file",
        str(token_file),
        env=settings.process_environment(home),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        cwd=workspace,
    )
    try:
        async with asyncio.timeout(5):
            while True:
                if process.returncode is not None:
                    pytest.fail("Codex exec-server exited before accepting connections")
                try:
                    _, writer = await asyncio.open_connection("127.0.0.1", port)
                    writer.close()
                    await writer.wait_closed()
                    break
                except OSError:
                    await asyncio.sleep(0.02)
        yield CodexEnvironment(
            "test-executor", str(workspace), endpoint, SecretStr(token)
        )
    finally:
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 5)
            except TimeoutError:
                process.kill()
                await process.wait()


async def test_real_cli_connects_to_authenticated_execution_plane(
    tmp_path, real_execution_server
):
    settings = CodexSettings()
    home = tmp_path / "app-state"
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
        await real_execution_server.connect(rpc)
        result = await rpc.request(
            "thread/start",
            {
                "model": settings.model,
                "modelProvider": "product",
                "environments": [real_execution_server.selection()],
                "cwd": real_execution_server.cwd,
                "sandbox": "workspace-write",
                "approvalPolicy": "never",
                "allowProviderModelFallback": False,
            },
        )
        assert result["model"] == settings.model
        assert result["cwd"] == real_execution_server.cwd
        assert result["thread"]["id"]
        wrong = CodexEnvironment(
            "unauthorized",
            real_execution_server.cwd,
            real_execution_server.exec_server_url,
            SecretStr("wrong-token"),
        )
        with pytest.raises(CodexRpcError):
            await wrong.connect(rpc)
    finally:
        await rpc.close()


@pytest.mark.parametrize(
    "endpoint,cwd",
    [
        ("ws://remote.invalid:8080", "/workspace"),
        ("wss://user:secret@remote.invalid", "/workspace"),
        ("wss://remote.invalid?token=secret", "/workspace"),
        ("wss://remote.invalid", "/workspace/../other"),
        ("wss://remote.invalid", "relative/workspace"),
    ],
)
def test_invalid_execution_bindings_are_rejected(endpoint, cwd):
    with pytest.raises(ValueError):
        CodexEnvironment("test", cwd, endpoint, SecretStr("test-token"))
