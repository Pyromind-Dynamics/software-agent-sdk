import asyncio
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from harness_adapter.pi_adapter.actor_workspace import ActorTransport, ActorWorkspace
from harness_adapter.pi_adapter.business_tool_host import ToolExecutionContext
from harness_adapter.pi_adapter.fixed_actor import FixedActorExecutionManager
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from pyromind_runtime.domain.context import RequestContext


@pytest.fixture
def actor_sdk_cache(tmp_path, monkeypatch):
    context = ToolExecutionContext(
        conversation_id="cached-sdk",
        workspace_root=tmp_path,
        request_context=RequestContext(user_id="owner"),
        model_configuration={},
    )
    manager = FixedActorExecutionManager(ActorTransport("http://router.test", "dev/a"))
    manager._prepared[context.conversation_id] = ActorWorkspace(
        working_dir="/workspace/.pyromind-agent/cached-sdk",
        transport=manager._transport,
    )
    monkeypatch.setattr(manager, "_attach", Mock())
    return manager, context, PiSessionFiles(tmp_path)


async def test_actor_sdk_cache_skips_remote_probes_until_workspace_refresh(
    actor_sdk_cache, monkeypatch
):
    manager, context, files = actor_sdk_cache
    prepare = Mock(return_value="/tmp/sdk/bin/python")
    execute = Mock(side_effect=AssertionError("cached SDK must not probe the Actor"))
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.fixed_actor.prepare_actor_sdk", prepare
    )
    monkeypatch.setattr(ActorTransport, "execute", execute)
    assert (
        await asyncio.gather(*(manager.sdk_python(context, files) for _ in range(3)))
        == ["/tmp/sdk/bin/python"] * 3
    )
    assert prepare.call_count == 1
    execute.assert_not_called()
    await manager.workspace(context, files, refresh=True)
    assert await manager.sdk_python(context, files) == "/tmp/sdk/bin/python"
    assert prepare.call_count == 2
    await manager.pause(context, files)
    assert await manager.sdk_python(context, files) == "/tmp/sdk/bin/python"
    assert prepare.call_count == 3


async def test_actor_budget_initializes_once_but_debug_and_reset_still_sync(
    actor_sdk_cache, monkeypatch
):
    manager, context, files = actor_sdk_cache
    sync = AsyncMock(return_value="/workspace/state.json")
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.fixed_actor.sync_debug_budget", sync
    )
    await asyncio.gather(
        *(
            manager.debug_state_path(context, files, initialize_only=True)
            for _ in range(3)
        )
    )
    assert sync.await_count == 1
    await manager.debug_state_path(context, files)
    assert sync.await_count == 2 and sync.call_args.kwargs["push"] is False
    await manager.push_debug_budget(context, files)
    assert sync.await_count == 3 and sync.call_args.kwargs["push"] is True
    await manager.debug_state_path(context, files, initialize_only=True)
    assert sync.await_count == 3
    await manager.workspace(context, files, refresh=True)
    await manager.debug_state_path(context, files, initialize_only=True)
    assert sync.await_count == 4
    await manager.pause(context, files)
    await manager.debug_state_path(context, files, initialize_only=True)
    assert sync.await_count == 5


async def test_failed_actor_budget_initialization_is_not_cached(
    actor_sdk_cache, monkeypatch
):
    manager, context, files = actor_sdk_cache
    sync = AsyncMock(side_effect=[PermissionError("denied"), "/workspace/state.json"])
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.fixed_actor.sync_debug_budget", sync
    )
    with pytest.raises(PermissionError):
        await manager.debug_state_path(context, files, initialize_only=True)
    assert (
        await manager.debug_state_path(context, files, initialize_only=True)
        == "/workspace/state.json"
    )
    assert sync.await_count == 2


async def test_sdk_reconnects_once_and_shares_new_workspace(
    actor_sdk_cache, monkeypatch
):
    manager, context, files = actor_sdk_cache
    key = context.conversation_id
    original = manager._prepared.pop(key)
    manager._debug_paths[key] = "stale"
    request = httpx.Request("GET", "http://router.test/readyz")
    failure = httpx.HTTPStatusError(
        "unavailable", request=request, response=httpx.Response(502)
    )
    attach = Mock(side_effect=[failure, original])
    monkeypatch.setattr(manager, "_attach", attach)
    prepare = Mock(return_value="/tmp/sdk/bin/python")
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.fixed_actor.prepare_actor_sdk", prepare
    )
    results = await asyncio.gather(
        *(manager.sdk_python(context, files) for _ in range(3))
    )
    assert results == ["/tmp/sdk/bin/python"] * 3
    assert attach.call_count == 2
    prepare.assert_called_once_with(original)
    assert key not in manager._debug_paths


@pytest.mark.parametrize(
    "status,path,attempts",
    [(401, "readyz", 1), (403, "files", 1), (503, "exec/run", 1), (503, "files", 2)],
)
async def test_setup_retry_is_bounded_and_never_replays_a_run(
    actor_sdk_cache, monkeypatch, status, path, attempts
):
    manager, context, files = actor_sdk_cache
    request = httpx.Request(
        "PUT" if path == "files" else "GET", f"http://router.test/{path}"
    )
    failure = httpx.HTTPStatusError(
        "unavailable", request=request, response=httpx.Response(status)
    )
    prepare = Mock(side_effect=failure)
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.fixed_actor.prepare_actor_sdk", prepare
    )
    with pytest.raises(httpx.HTTPStatusError):
        await manager.sdk_python(context, files)
    assert prepare.call_count == attempts
    assert context.conversation_id not in manager._interpreters


async def test_terminal_repairs_missing_actor_sdk_before_returning_environment(
    actor_sdk_cache, monkeypatch
):
    manager, context, files = actor_sdk_cache
    key = context.conversation_id
    manager._interpreters[key] = "/tmp/removed/bin/python"
    manager._debug_paths[key] = "stale"
    probe = Mock(return_value=Mock(stdout="sdk-missing\n", exit_code=0))
    monkeypatch.setattr(ActorTransport, "execute", probe)
    prepare = Mock(return_value="/tmp/new/bin/python")
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.fixed_actor.prepare_actor_sdk", prepare
    )
    assert await manager.terminal_interpreters(context, files) == (
        "/tmp/new/bin/python",
        "/opt/pyromind/processor-venv/bin/python",
    )
    assert "/tmp/removed/.ready" in probe.call_args.args[0]
    assert key not in manager._debug_paths
    assert await manager.sdk_python(context, files) == "/tmp/new/bin/python"
    prepare.assert_called_once()


async def test_cached_terminal_reconnects_when_actor_probe_cannot_connect(
    actor_sdk_cache, monkeypatch
):
    manager, context, files = actor_sdk_cache
    manager._interpreters[context.conversation_id] = "/tmp/old/bin/python"
    monkeypatch.setattr(
        ActorTransport, "execute", Mock(side_effect=httpx.ConnectError("offline"))
    )
    prepare = Mock(return_value="/tmp/recovered/bin/python")
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.fixed_actor.prepare_actor_sdk", prepare
    )
    assert await manager.terminal_interpreters(context, files) == (
        "/tmp/recovered/bin/python",
        None,
    )
    prepare.assert_called_once()
