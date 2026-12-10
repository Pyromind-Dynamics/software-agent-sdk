from __future__ import annotations

import asyncio
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import SecretStr

from harness_adapter.codex_adapter.rpc import CodexRpcClient, CodexRpcError
from harness_adapter.codex_adapter.settings import CodexSettings


async def _reply(*args):
    return {}


async def _ignore(*args) -> None:
    pass


@pytest.mark.parametrize("actor,expected", [(False, 30), (True, 120)])
def test_actor_rpc_budget_allows_remote_skill_discovery(monkeypatch, actor, expected):
    monkeypatch.delenv("PYROMIND_CODEX_RPC_TIMEOUT", raising=False)
    monkeypatch.delenv("PYROMIND_SANDBOX_ACTOR_TARGET", raising=False)
    if actor:
        monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_TARGET", "owner/appv15")
    assert CodexSettings.from_environment().request_timeout == expected
    monkeypatch.setenv("PYROMIND_CODEX_RPC_TIMEOUT", "45")
    assert CodexSettings.from_environment().request_timeout == 45


@pytest.mark.parametrize(
    "configuration",
    [
        {"mcp_servers": {"inherited": {"command": "unapproved-server"}}},
        {"features": {"multi_agent_v2": True}},
        {"features": {"apps": True}},
        {"model_instructions_file": "/system/replaced-prompt.md"},
        {"compact_prompt": "Custom compaction"},
    ],
)
async def test_inherited_native_capabilities_fail_closed(configuration):
    rpc = Mock(spec=CodexRpcClient)
    rpc.start = AsyncMock(
        return_value={
            "userAgent": "pyromind_harness_adapter/0.171.0-alpha.13 (fixture)"
        }
    )
    rpc.request = AsyncMock(return_value={"config": configuration})
    with pytest.raises(CodexRpcError):
        await CodexSettings().initialize(rpc)


async def test_native_cli_version_is_checked_before_starting_a_thread():
    rpc = Mock(spec=CodexRpcClient)
    rpc.start = AsyncMock(return_value={"userAgent": "pyromind_harness_adapter/other"})
    rpc.request = AsyncMock()
    with pytest.raises(CodexRpcError, match="CLI version"):
        await CodexSettings().initialize(rpc)
    rpc.request.assert_not_awaited()


@pytest.fixture
def rpc_factory(tmp_path):
    clients = []

    def create(script, **kwargs):
        entry = tmp_path / f"server-{len(clients)}.py"
        entry.write_text(script)
        client = CodexRpcClient(
            command=(sys.executable, "-u", str(entry)),
            home=tmp_path / f"private-{len(clients)}",
            environment={},
            request_handler=kwargs.pop("request_handler", _reply),
            notification_handler=kwargs.pop("notification_handler", _ignore),
            exit_handler=kwargs.pop("exit_handler", _ignore),
            **kwargs,
        )
        clients.append(client)
        return client

    yield create

    # Tests explicitly close clients so async cleanup runs on their own loop.
    assert all(not client.running for client in clients)


async def test_rpc_receives_callbacks_while_a_tool_waits(rpc_factory):
    entered = asyncio.Event()
    release = asyncio.Event()
    notifications = []

    async def request(method, params):
        assert method == "item/tool/call"
        entered.set()
        await release.wait()
        return {"text": params["text"]}

    async def notification(method, params):
        notifications.append((method, params))

    client = rpc_factory(
        """
import json, sys
for line in sys.stdin:
    r = json.loads(line)
    if r.get('method') == 'initialize':
        print(json.dumps({'id': r['id'], 'result': {}}), flush=True)
    elif r.get('method') == 'turn/start':
        print(json.dumps({'id': 'tool-1', 'method': 'item/tool/call',
            'params': {'text': '中文工具'}}), flush=True)
        print(json.dumps({'id': r['id'], 'result': {'accepted': True}}), flush=True)
    elif r.get('method') == 'turn/interrupt':
        print(json.dumps({'method': 'turn/completed',
            'params': {'cancelled': True}}), flush=True)
        print(json.dumps({'id': r['id'], 'result': {'cancelled': True}}), flush=True)
    elif r.get('id') == 'tool-1':
        print(json.dumps({'method': 'tool/finished',
            'params': r['result']}), flush=True)
""",
        request_handler=request,
        notification_handler=notification,
    )
    try:
        await client.start()
        async with asyncio.timeout(3):
            assert await client.request("turn/start", {}) == {"accepted": True}
            await entered.wait()
            assert await client.request("turn/interrupt", {}) == {"cancelled": True}
            release.set()
            while len(notifications) != 2:
                await asyncio.sleep(0)
        assert notifications == [
            ("turn/completed", {"cancelled": True}),
            ("tool/finished", {"text": "中文工具"}),
        ]
    finally:
        await client.close()


async def test_notification_can_issue_an_rpc_without_blocking_reader(rpc_factory):
    completed = asyncio.Event()

    async def notification(method, params) -> None:
        assert await client.request("thread/read", {}) == {"state": "ready"}
        completed.set()

    client: CodexRpcClient = rpc_factory(
        """
import json, sys
for line in sys.stdin:
    r = json.loads(line)
    if 'id' in r:
        print(json.dumps({'id': r['id'], 'result': {'state': 'ready'}}), flush=True)
    elif r.get('method') == 'initialized':
        print(json.dumps({'method': 'thread/started', 'params': {}}), flush=True)
""",
        notification_handler=notification,
    )
    try:
        await client.start()
        async with asyncio.timeout(3):
            await completed.wait()
    finally:
        await client.close()


@pytest.mark.parametrize("ending", ["sys.exit(4)", "print('[]', flush=True)"])
async def test_rpc_failure_cancels_pending_calls_and_waiting_tools(rpc_factory, ending):
    entered = asyncio.Event()
    cancelled = asyncio.Event()
    exited = asyncio.Event()

    async def tool(*args):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    async def on_exit():
        exited.set()

    client = rpc_factory(
        f"""
import json, sys, time
for line in sys.stdin:
    r = json.loads(line)
    if r.get('method') == 'initialize':
        print(json.dumps({{'id': r['id'], 'result': {{}}}}), flush=True)
    elif r.get('method') == 'turn/start':
        print(json.dumps({{'method': 'item/tool/call',
            'id': 77, 'params': {{}}}}), flush=True)
    elif r.get('method') == 'disconnect':
        {ending}
""",
        request_handler=tool,
        exit_handler=on_exit,
    )
    try:
        await client.start()
        async with asyncio.timeout(3):
            pending = asyncio.create_task(client.request("turn/start", {}))
            await entered.wait()
            await client.notify("disconnect", {})
            with pytest.raises(CodexRpcError, match="disconnected"):
                await pending
            await cancelled.wait()
            await exited.wait()
        assert not client.running
        assert not client._pending
        assert not client._requests
    finally:
        await client.close()


async def test_timeout_does_not_reissue_a_mutation(rpc_factory, tmp_path):
    receipt = tmp_path / "submissions"
    client = rpc_factory(
        f"""
import json, sys
for line in sys.stdin:
    r = json.loads(line)
    if r.get('method') == 'initialize':
        print(json.dumps({{'id': r['id'], 'result': {{}}}}), flush=True)
    elif r.get('method') == 'submit':
        with open({str(receipt)!r}, 'a') as f:
            f.write('submitted\\n')
""",
        timeout=0.2,
    )
    try:
        await client.start()
        with pytest.raises(CodexRpcError, match="timed out"):
            await client.request("submit", {})
        assert receipt.read_text() == "submitted\n"
        assert not client._pending
    finally:
        await client.close()


def test_process_credentials_are_private_and_not_cli_arguments(tmp_path):
    settings = CodexSettings(api_key=SecretStr("model-secret"))
    environment = settings.process_environment(
        tmp_path,
        {
            "PATH": os.defpath,
            "PYROMIND_API_KEY": "platform-secret",
            "AUTHORIZATION": "Bearer request-secret",
            "OPENAI_API_KEY": "personal-secret",
            "HOME": "/personal",
            "CODEX_HOME": "/personal/codex",
        },
    )
    assert environment == {
        "PATH": os.defpath,
        "HOME": str(tmp_path / "user"),
        "CODEX_HOME": str(tmp_path),
        "PYROMIND_CODEX_API_KEY": "model-secret",
    }
    assert "model-secret" not in repr(settings)
    assert "model-secret" not in repr(settings.command())
    assert "baseInstructions" not in repr(settings.command())
    for configuration in (
        {"model": "another-model"},
        {"base_url": "https://untrusted.invalid"},
    ):
        with pytest.raises(ValueError):
            settings.validate_model_request(configuration)


@pytest.mark.skipif(shutil.which("codex") is None, reason="Codex CLI not installed")
async def test_real_cli_initializes_with_isolated_state(tmp_path):
    settings = CodexSettings()
    client = CodexRpcClient(
        command=settings.command(),
        home=tmp_path,
        environment=settings.process_environment(tmp_path),
        request_handler=_reply,
        notification_handler=_ignore,
        exit_handler=_ignore,
    )
    try:
        result = await client.start()
        assert Path(result["codexHome"]) == tmp_path
        assert client.running
    finally:
        await client.close()
