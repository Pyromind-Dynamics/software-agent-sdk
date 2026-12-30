from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.turn_recovery import (
    ConversationRecoveryCoordinator,
    recovery_view,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import UserMessageCommand
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_chat import (
    CHAT_PREFIX,
    CHAT_PROFILE,
    MANAGER_PROFILE,
)
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.recovery import RecoveryAction, TurnRecovery
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.infrastructure.file_product_store import (
    CommandConflictError,
    FileProductStore,
)
from pyromind_runtime.infrastructure.turn_recovery import ExecutionLease, RecoveryIndex

from .fake_adapter import FakeAdapter


def claim(
    root: Path, profile: str = MANAGER_PROFILE
) -> tuple[FileProductStore, TurnRecovery, ConversationRecoveryCoordinator]:
    directory = root / "turn"
    directory.mkdir()
    store = FileProductStore(directory)
    store.create(
        ConversationSnapshot(
            conversation_id=directory.name, capabilities=HarnessCapabilities()
        ),
        user_id="alice",
        profile_id=profile,
    )
    coordinator = ConversationRecoveryCoordinator(root, AsyncMock(), lambda c: c)
    command = UserMessageCommand(
        command_id="once", content=(TextContent(text="keep this"),)
    )
    context = RequestContext(
        user_id="alice",
        profile_id=profile,
        cookie="do-not-save",
        authorization="never-store-this",
    )
    record = coordinator.plan(store, context, command.command_id, command)
    assert record
    assert store.claim_command(command, recovery=record)[1]
    return store, record, coordinator


@pytest.mark.parametrize("profile", [MANAGER_PROFILE, CHAT_PROFILE])
async def test_restart_finds_claim_without_a_read_or_prior_index(
    tmp_path: Path, profile: str
) -> None:
    store, record, coordinator = claim(tmp_path, profile)
    path = tmp_path / "broken/product/recovery"
    path.mkdir(parents=True)
    (path / "current.json").write_text("{")
    found = asyncio.Event()

    async def recover(cid: str, current: TurnRecovery) -> None:
        assert cid == "turn" and current == record
        assert current.command and store.existing_command(current.command)
        found.set()

    coordinator.recover = recover
    await coordinator.start()
    try:
        await asyncio.wait_for(found.wait(), 2)
    finally:
        await coordinator.stop()
    data = store.recovery_path.read_text()
    assert "keep this" in data
    assert "do-not-save" not in data and "never-store-this" not in data


def test_intent_replay_checks_fingerprint_and_preserves_attempt(tmp_path: Path) -> None:
    store, record, coordinator = claim(tmp_path)
    command = record.command
    assert command
    coordinator.defer(store, record, "runner_exit")
    assert not store.claim_command(command, recovery=record)[1]
    assert store.recovery_record() != record
    with pytest.raises(CommandConflictError):
        store.existing_command(
            command.model_copy(update={"content": (TextContent(text="different"),)})
        )


def test_stopped_turn_rejects_stale_write_and_is_not_rescheduled(
    tmp_path: Path,
) -> None:
    store, record, coordinator = claim(tmp_path)
    coordinator.defer(store, record, "runner_exit")
    current = store.recovery_record()
    assert current
    action = RecoveryAction(
        recovery_id=current.recovery_id,
        revision=current.revision,
        action="stop",
        command_id="stop",
    )
    stopped = coordinator.control(store, action)
    assert stopped == coordinator.control(store, action)
    assert not store.save_recovery(current, record)
    assert stopped.command is None and recovery_view(stopped) is None
    with pytest.raises(ProductRuntimeError):
        coordinator.control(store, action.model_copy(update={"action": "recheck"}))
    index = RecoveryIndex(tmp_path)
    index.rebuild()
    assert index.due() == []


@pytest.mark.parametrize(
    ("reason", "attempts"), [("runner_exit", 3), ("model_transient", 5)]
)
def test_retry_budget_survives_restart(
    tmp_path: Path, reason: str, attempts: int
) -> None:
    store, record, coordinator = claim(tmp_path)
    current = coordinator.save(store, record, attempts=attempts)
    assert current
    coordinator.defer(store, current, reason)
    recovered = FileProductStore(store.conversation_dir).recovery_record()
    assert (
        recovered and recovered.phase == "blocked" and recovered.reason == "exhausted"
    )
    assert not coordinator.save(store, record, attempts=0)


def test_execution_lease_held_until_owner_releases(tmp_path: Path) -> None:
    first = ExecutionLease(tmp_path)
    try:
        with pytest.raises(BlockingIOError):
            ExecutionLease(tmp_path)
    finally:
        first.close()
    ExecutionLease(tmp_path).close()


async def test_runner_probe_does_not_depend_on_shared_queue(tmp_path: Path) -> None:
    store, record, coordinator = claim(tmp_path)
    coordinator.admitted(store, record)
    coordinator.probe_due["turn"] = 0
    probe = AsyncMock(return_value=False)
    coordinator.probe = probe
    assert not coordinator.index.due()
    coordinator.worker = asyncio.create_task(coordinator.poll())
    try:
        async with asyncio.timeout(2):
            while store.recovery_record() == record:
                await asyncio.sleep(0.01)
        probe.assert_awaited_once_with("turn", record.run_id)
        current = store.recovery_record()
        assert (
            current and current.phase == "waiting" and current.reason == "runner_exit"
        )
    finally:
        await coordinator.stop()


async def test_chat_head_survives_interruption_before_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    cid = CHAT_PREFIX + "manager"
    for session, profile in (("manager", MANAGER_PROFILE), (cid, CHAT_PROFILE)):
        store = runtime._store(session)
        store.conversation_dir.mkdir(parents=True, exist_ok=True)
        store.create(
            ConversationSnapshot(
                conversation_id=session, capabilities=HarnessCapabilities()
            ),
            user_id="alice",
            profile_id=profile,
        )
    coordinator = ConversationRecoveryCoordinator(tmp_path, AsyncMock(), lambda c: c)
    runtime.turn_recovery = coordinator
    monkeypatch.setattr(
        runtime, "_ensure_active", AsyncMock(side_effect=asyncio.CancelledError)
    )
    context = RequestContext(user_id="alice", profile_id=CHAT_PROFILE)
    try:
        for key in ("first", "second"):
            command = UserMessageCommand(
                command_id=key, content=(TextContent(text=key),)
            )
            with pytest.raises(asyncio.CancelledError):
                await runtime._enqueue_chat_message(cid, store, command, context)
            record = store.recovery_record()
            assert record and record.command and record.command.command_id == "first"
        index = RecoveryIndex(tmp_path)
        index.rebuild()
        assert index.due() == [cid]
    finally:
        await runtime.close()


async def test_default_cluster_intent_cannot_move_on_recovery(tmp_path: Path) -> None:
    store, record, coordinator = claim(tmp_path)
    store.save_x_cluster("different")
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    runtime.turn_recovery = coordinator
    try:
        await runtime._recover_turn("turn", record)
        current = store.recovery_record()
        assert (
            current and current.phase == "blocked" and current.reason == "scope_changed"
        )
    finally:
        await runtime.close()


async def test_other_page_can_watch_a_turn_then_send_the_next_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, record, coordinator = claim(tmp_path)
    sender = RequestContext(
        user_id="alice", profile_id=MANAGER_PROFILE, cookie="auth_token=first"
    )
    viewer = replace(sender, cookie="auth_token=other")
    adapter = FakeAdapter()
    refresh = Mock()
    monkeypatch.setattr(adapter, "can_recover_on_read", lambda ctx: True, raising=False)
    monkeypatch.setattr(adapter, "refresh_execution_context", refresh, raising=False)
    runtime = ConversationRuntime(tmp_path, adapter)
    runtime.turn_recovery = coordinator
    try:
        await runtime._ensure_active("turn", sender)
        coordinator.admitted(store, record)
        store.append(
            ProductEvent(
                conversation_id="turn",
                type="status.changed",
                run_id=record.run_id,
                payload={"status": "running"},
            )
        )
        await runtime.get_snapshot("turn", viewer)
        other_cluster = replace(viewer, x_cluster="different")
        async with aclosing(runtime.stream_events("turn", 0, other_cluster)) as events:
            await asyncio.wait_for(anext(events), 2)
        assert store.load_x_cluster() is None
        assert runtime._active["turn"].context == sender
        assert runtime.task_monitor_context("turn") == sender
        refresh.assert_not_called()

        read = AsyncMock(return_value="report")
        monkeypatch.setattr(
            adapter, "read_persisted_workspace_text", read, raising=False
        )
        assert (
            await runtime.read_workspace_text("turn", "report.md", viewer) == "report"
        )
        read.assert_awaited_once_with(
            runtime._active["turn"].handle, "report.md", viewer, max_bytes=None
        )
        assert runtime._active["turn"].context == sender
        assert runtime.task_monitor_context("turn") == sender

        coordinator.cancel(store)
        store.append(
            ProductEvent(
                conversation_id="turn",
                type="status.changed",
                run_id=record.run_id,
                payload={"status": "idle"},
            )
        )
        await runtime.get_snapshot("turn", viewer)
        assert runtime._active["turn"].context == sender
        refresh.assert_not_called()
        command = UserMessageCommand(
            command_id="next", content=(TextContent(text="continue"),)
        )
        await runtime.submit_command("turn", command, viewer)
        await runtime.get_snapshot("turn", sender)
        assert adapter.sent[-1][2].cookie == viewer.cookie
        assert runtime._active["turn"].context == viewer
        assert runtime.task_monitor_context("turn") == viewer
        refresh.assert_not_called()
    finally:
        await runtime.close()


async def test_waiting_for_authorization_can_use_a_new_login(tmp_path: Path) -> None:
    store, record, coordinator = claim(tmp_path)
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    runtime.turn_recovery = coordinator
    context = RequestContext(
        user_id="alice", profile_id=MANAGER_PROFILE, authorization="Bearer renewed"
    )
    try:
        await runtime._ensure_active(
            "turn", replace(context, authorization="Bearer old")
        )
        coordinator.save(store, record, phase="authorization", reason="authorization")
        await runtime.get_snapshot("turn", context)
        assert runtime.task_monitor_context("turn") == context
        assert coordinator.index.due() == ["turn"]
    finally:
        await runtime.close()


async def test_queued_chat_switches_login_only_at_dispatch(tmp_path: Path) -> None:
    store, record, _ = claim(tmp_path, CHAT_PROFILE)
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter)
    first = RequestContext(user_id="alice", profile_id=CHAT_PROFILE, cookie="first")
    second = replace(first, cookie="second")
    try:
        await runtime._ensure_active("turn", first)
        active = runtime._active["turn"]
        active.chat_dispatching = record.run_id
        await runtime.submit_command(
            "turn",
            UserMessageCommand(command_id="next", content=(TextContent(text="hi"),)),
            second,
        )
        assert active.context == first
        assert runtime.task_monitor_context("turn") == first
        assert not adapter.sent

        active.chat_dispatching = None
        await runtime._dispatch_queued_tasks(active, store)
        assert adapter.sent[-1][2].cookie == second.cookie
        assert active.context == second
        assert runtime.task_monitor_context("turn") == second
    finally:
        await runtime.close()
