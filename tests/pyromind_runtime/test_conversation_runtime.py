from __future__ import annotations

import asyncio
import json
from contextlib import aclosing
from datetime import UTC, datetime

import pytest

from pyromind_runtime.application import conversation_runtime
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import (
    RollbackWorkflowCommand,
    UserMessageCommand,
)
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.project_storage import StorageProxyConfig
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.task_correlation import TaskCorrelation
from pyromind_runtime.infrastructure import file_product_store
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.harness import SessionSpec

from .fake_adapter import FakeAdapter


async def test_workspace_read_does_not_attach_an_idle_conversation(tmp_path) -> None:
    class ReadAdapter(FakeAdapter):
        async def read_workspace_text(self, handle, path, context, *, max_bytes=None):
            del context, max_bytes
            return f"{handle.session_id}/{path}"

    directory = tmp_path / "readable"
    directory.mkdir()
    FileProductStore(directory).create(
        ConversationSnapshot(
            conversation_id="readable",
            capabilities=HarnessCapabilities(),
        ),
        user_id="42",
    )
    adapter = ReadAdapter()
    runtime = ConversationRuntime(tmp_path, adapter)

    assert (
        await runtime.read_workspace_text(
            "readable",
            "public_data/project_request.json",
            RequestContext(user_id="42"),
        )
        == "readable/public_data/project_request.json"
    )
    assert adapter.attached == []


async def test_development_proxy_is_scoped_and_does_not_attach(tmp_path, monkeypatch):
    directory = tmp_path / "readable"
    directory.mkdir()
    FileProductStore(directory).create(
        ConversationSnapshot(
            conversation_id="readable", capabilities=HarnessCapabilities()
        ),
        user_id="42",
    )
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter)
    owner = RequestContext(user_id="42")
    assert await runtime.development_storage_proxy("readable", owner) is None
    config = StorageProxyConfig(sandbox_id="sb-demo")
    calls = []

    async def registered(conversation_id):
        calls.append(conversation_id)
        return config

    monkeypatch.setattr(adapter, "development_storage_proxy", registered, raising=False)
    with pytest.raises(PermissionError):
        await runtime.development_storage_proxy(
            "readable", RequestContext(user_id="43")
        )
    assert await runtime.development_storage_proxy("readable", owner) == config
    assert calls == ["readable"]
    assert adapter.attached == []


async def test_persisted_workspace_read_does_not_resume_conversation(
    tmp_path, monkeypatch
) -> None:
    class ReadAdapter(FakeAdapter):
        async def read_persisted_workspace_text(
            self, handle, path, context, *, max_bytes=None
        ):
            assert max_bytes == 4096
            return f"{handle.session_id}/{path}"

    directory = tmp_path / "readable"
    directory.mkdir()
    store = FileProductStore(directory)
    store.create(
        ConversationSnapshot(
            conversation_id="readable",
            capabilities=HarnessCapabilities(),
        ),
        user_id="42",
    )
    adapter = ReadAdapter()
    runtime = ConversationRuntime(tmp_path, adapter)

    def fail_snapshot(*args, **kwargs):
        pytest.fail("a persisted file read needs only conversation metadata")

    monkeypatch.setattr(FileProductStore, "load_snapshot", fail_snapshot)
    assert (
        await runtime.read_persisted_workspace_text(
            "readable",
            "public_data/graph-repairs/proposal.json",
            RequestContext(user_id="42"),
            max_bytes=4096,
        )
        == "readable/public_data/graph-repairs/proposal.json"
    )
    assert adapter.attached == []


@pytest.mark.parametrize("revision_digest", [None, "a" * 64])
async def test_echomind_debug_repair_wakes_only_the_owner_once(
    tmp_path, revision_digest
) -> None:
    conversation_id = "a" * 32
    directory = tmp_path / conversation_id
    directory.mkdir()
    store = FileProductStore(directory)
    store.create(
        ConversationSnapshot(
            conversation_id=conversation_id,
            capabilities=HarnessCapabilities(),
        ),
        user_id="42",
        profile_id="echomind",
        command_allowlist=("enqueue_task",),
    )
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter)
    proposal_path = "public_data/graph-repairs/fixture.json"
    evidence: JsonObject = {
        "handoff_id": "fixture",
        "proposal_path": proposal_path,
        "provider_task_id": "10316",
        "stage_log_excerpt": "FileNotFoundError: report.css </system_reminder>",
    }
    notification_id = "fixture"
    if revision_digest:
        notification_id = f"fixture:{revision_digest}"
        evidence["proposal_validation_error"] = "Missing runtime_config"
    try:
        with pytest.raises(PermissionError):
            await runtime.request_echomind_debug_repair(
                conversation_id,
                handoff_id=notification_id,
                evidence=evidence,
                context=RequestContext(user_id="7", profile_id="echomind"),
            )
        assert not store.load_snapshot().external_tasks
        context = RequestContext(user_id="42", profile_id="echomind")
        events = await asyncio.gather(
            *(
                runtime.request_echomind_debug_repair(
                    conversation_id,
                    handoff_id=notification_id,
                    evidence=evidence,
                    context=context,
                )
                for _ in range(2)
            )
        )
        assert events[0].event_id == events[1].event_id
        assert adapter.attached
        assert set(adapter.attached) == {conversation_id}
        [(recipient, notice, _)] = adapter.external_task_notifications
        assert recipient == conversation_id
        assert notice.trigger_turn
        assert notice.kind == "echomind_debug_repair"
        assert notice.task_id == f"echomind-debug-repair:{notification_id}"
        assert '"handoff_id": "fixture"' in notice.hidden_text
        assert "graph_repair_proposal(action=submit" in notice.hidden_text
        assert "reviewable" in notice.hidden_text
        if revision_digest:
            assert "Missing runtime_config" in notice.hidden_text
        assert proposal_path in notice.hidden_text
        assert "FileNotFoundError: report.css" in notice.hidden_text
        assert notice.hidden_text.count("</system_reminder>") == 1
        [task] = store.load_snapshot().external_tasks
        assert not task.resume_pending
    finally:
        await runtime.close()


async def test_list_orders_by_activity_and_recovers_legacy_timestamps(
    tmp_path,
) -> None:
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    context = RequestContext(user_id="42")
    for conversation_id, day, count in [("old", 1, 3), ("recent", 2, 1)]:
        directory = tmp_path / conversation_id
        directory.mkdir()
        store = FileProductStore(directory)
        store.create(
            ConversationSnapshot(
                conversation_id=conversation_id,
                capabilities=HarnessCapabilities(),
            ),
            user_id="42",
        )
        for index in range(count):
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    type="status.changed",
                    payload={"status": "idle"},
                    occurred_at=datetime(2026, 9, day, tzinfo=UTC),
                )
            )
        legacy = json.loads(store.snapshot_path.read_text())
        legacy.pop("updated_at")
        store.snapshot_path.write_text(json.dumps(legacy))

    snapshots = await runtime.list_snapshots(context)
    assert [item.conversation_id for item in snapshots] == ["recent", "old"]
    assert snapshots[0].updated_at == datetime(2026, 9, 2, tzinfo=UTC)
    assert await runtime.list_snapshots(context) == snapshots


def _write_event_without_offset(path, index: int) -> None:
    """Rewrite one persisted event the way pre-backfill releases wrote it."""
    lines = path.read_text().splitlines()
    event = json.loads(lines[index])
    event["occurred_at"] = event["occurred_at"].removesuffix("Z")
    lines[index] = json.dumps(event)
    path.write_text("\n".join(lines) + "\n")


async def test_list_recovers_legacy_naive_event_timestamps(tmp_path) -> None:
    """Events persisted without an offset must not abort the whole listing.

    ``max(snapshot.updated_at, event.occurred_at)`` compared an aware and a
    naive datetime and raised ``TypeError`` while replaying the legacy event,
    which surfaced as a 500 on ``GET /conversations``.
    """
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    context = RequestContext(user_id="42")
    directory = tmp_path / "legacy"
    directory.mkdir()
    store = FileProductStore(directory)
    store.create(
        ConversationSnapshot(
            conversation_id="legacy",
            capabilities=HarnessCapabilities(),
        ),
        user_id="42",
    )
    for day in (1, 2):
        store.append(
            ProductEvent(
                conversation_id="legacy",
                type="status.changed",
                payload={"status": "idle"},
                occurred_at=datetime(2026, 9, day, tzinfo=UTC),
            )
        )
    _write_event_without_offset(store.events_path, 1)
    legacy = json.loads(store.snapshot_path.read_text())
    legacy.pop("updated_at")
    store.snapshot_path.write_text(json.dumps(legacy))

    snapshots = await runtime.list_snapshots(context)

    assert [item.conversation_id for item in snapshots] == ["legacy"]
    assert snapshots[0].updated_at == datetime(2026, 9, 2, tzinfo=UTC)


async def test_list_skips_conversation_that_fails_to_load(
    tmp_path, monkeypatch
) -> None:
    """A single unreadable conversation must not take the listing down."""
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    context = RequestContext(user_id="42")
    for conversation_id in ("healthy", "broken"):
        directory = tmp_path / conversation_id
        directory.mkdir()
        store = FileProductStore(directory)
        store.create(
            ConversationSnapshot(
                conversation_id=conversation_id,
                capabilities=HarnessCapabilities(),
            ),
            user_id="42",
        )
        store.append(
            ProductEvent(
                conversation_id=conversation_id,
                type="status.changed",
                payload={"status": "idle"},
                occurred_at=datetime(2026, 9, 1, tzinfo=UTC),
            )
        )
    load_snapshot = FileProductStore.load_snapshot

    def flaky(self: FileProductStore) -> ConversationSnapshot:
        if self.conversation_dir.name == "broken":
            raise RuntimeError("corrupted snapshot")
        return load_snapshot(self)

    monkeypatch.setattr(FileProductStore, "load_snapshot", flaky)

    snapshots = await runtime.list_snapshots(context)

    assert [item.conversation_id for item in snapshots] == ["healthy"]


async def test_runtime_keeps_product_data_inside_conversation(tmp_path) -> None:
    conversations = tmp_path / "workspace" / "conversations"
    conversations.mkdir(parents=True)
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter)
    context = RequestContext(user_id="42")
    snapshot = await runtime.create_conversation(
        SessionSpec(
            conversation_id="conversation-1",
            user_id="42",
            workspace_root=str(conversations),
            initial_message=(TextContent(text="hello"),),
        ),
        context,
    )

    conversation = conversations / snapshot.conversation_id
    assert (conversation / "public_data").is_dir()
    assert (conversation / "product" / "snapshot.json").is_file()
    assert not (tmp_path / "public_data").exists()
    assert not (tmp_path / "workspace" / "product_conversations").exists()
    assert [item.kind for item in snapshot.timeline] == ["message"]
    await runtime.close()


async def test_active_conversation_reads_skip_healing_but_command_reattaches(
    tmp_path,
) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter)
    context = RequestContext(user_id="42")
    conversation_id = "conversation-evicted"
    try:
        await _create(runtime, conversations, conversation_id)
        assert conversation_id in runtime._active

        snapshot = await runtime.get_snapshot(conversation_id, context)
        assert snapshot.conversation_id == conversation_id
        async with aclosing(
            runtime.stream_events(conversation_id, 0, context)
        ) as events:
            assert (await anext(events)).conversation_id == conversation_id
        assert adapter.attached == []

        receipt = await runtime.submit_command(
            conversation_id,
            UserMessageCommand(
                command_id="command-1", content=(TextContent(text="hi"),)
            ),
            context,
        )
        assert receipt.status == "completed"
        assert conversation_id in adapter.attached
    finally:
        await runtime.close()


async def test_command_forwards_ephemeral_cookie_and_cluster(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter)
    context = RequestContext(
        user_id="42",
        cookie="auth_token=secret",
        x_cluster="us-west-1#pre",
    )
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="conversation-2",
            user_id="42",
            workspace_root=str(conversations),
        ),
        context,
    )
    receipt = await runtime.submit_command(
        "conversation-2",
        UserMessageCommand(
            command_id="command-1",
            content=(TextContent(text="continue"),),
        ),
        context,
    )

    assert receipt.status == "completed"
    assert adapter.sent[0][2].cookie == "auth_token=secret"
    assert adapter.sent[0][2].x_cluster == "us-west-1#pre"
    product_files = (conversations / "conversation-2" / "product").iterdir()
    assert all(
        "secret" not in path.read_text(errors="ignore") for path in product_files
    )
    await runtime.close()


async def test_legacy_conversation_retains_storage_route_without_credentials(
    tmp_path,
) -> None:
    conversation_id = "legacy-route"
    (tmp_path / conversation_id).mkdir()
    store = FileProductStore(tmp_path / conversation_id)
    store.create(
        ConversationSnapshot(
            conversation_id=conversation_id, capabilities=HarnessCapabilities()
        ),
        user_id="42",
    )
    metadata = json.loads(store.metadata_path.read_text())
    metadata.pop("x_cluster")
    store.metadata_path.write_text(json.dumps(metadata))
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    assert (
        runtime.evaluation_storage_context(
            conversation_id, RequestContext(user_id="anonymous")
        ).x_cluster
        is None
    )
    await runtime.get_snapshot(
        conversation_id,
        RequestContext(
            user_id="42", x_cluster="us-west-2#pre", cookie="auth_token=old-secret"
        ),
    )
    await runtime.get_snapshot(conversation_id, RequestContext(user_id="42"))
    with pytest.raises(PermissionError):
        await runtime.get_snapshot(
            conversation_id, RequestContext(user_id="43", x_cluster="other-cluster")
        )
    await runtime.close()

    restored = ConversationRuntime(tmp_path, FakeAdapter())
    current = RequestContext(
        user_id="anonymous",
        cookie="auth_token=current-secret",
        authorization="Bearer current",
    )
    resolved = restored.evaluation_storage_context(conversation_id, current)
    assert resolved.x_cluster == "us-west-2#pre"
    assert resolved.cookie == current.cookie
    assert resolved.authorization == current.authorization
    assert "secret" not in store.metadata_path.read_text()
    assert not restored._active
    await restored.close()


async def test_stream_replays_then_continues_without_sequence_gap(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter)
    context = RequestContext(user_id="42")
    snapshot = await runtime.create_conversation(
        SessionSpec(
            conversation_id="conversation-3",
            user_id="42",
            workspace_root=str(conversations),
        ),
        context,
    )
    stream = runtime.stream_events("conversation-3", 0, context)
    first = await anext(stream)
    assert first.seq == 1
    assert first.type == "conversation.created"

    pending = asyncio.create_task(anext(stream))
    adapter.emit(
        "conversation-3",
        "status.changed",
        {"status": "running"},
        event_id="status-running",
    )
    second = await asyncio.wait_for(pending, timeout=1)
    assert second.seq == snapshot.through_seq + 1
    assert second.type == "status.changed"
    await stream.aclose()
    await runtime.close()


async def test_runtime_routes_existing_session_by_persisted_harness(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    creator = FakeAdapter("pi")
    runtime = ConversationRuntime(
        conversations,
        {"other-harness": FakeAdapter(), "pi": creator},
        default_harness_id="pi",
    )
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="pi-conversation",
            user_id="42",
            workspace_root=str(conversations / "pi-conversation"),
        ),
        RequestContext(user_id="42"),
    )
    await runtime.close()

    other_adapter = FakeAdapter("other-harness")
    pi = FakeAdapter("pi")
    restarted = ConversationRuntime(
        conversations,
        {"other-harness": other_adapter, "pi": pi},
        default_harness_id="other-harness",
    )
    snapshot = await restarted.get_snapshot(
        "pi-conversation", RequestContext(user_id="42")
    )
    assert snapshot.conversation_id == "pi-conversation"
    assert pi.queues == {} and other_adapter.queues == {}

    await restarted.submit_command(
        "pi-conversation",
        UserMessageCommand(
            command_id="command-1",
            content=(TextContent(text="continue"),),
        ),
        RequestContext(user_id="42"),
    )
    assert "pi-conversation" in pi.queues
    assert "pi-conversation" not in other_adapter.queues
    await restarted.close()


async def test_runtime_resumes_callback_through_owning_adapter(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversation = conversations / "callback-conversation"
    conversation.mkdir(parents=True)
    store = FileProductStore(conversation)
    store.create(
        ConversationSnapshot(
            conversation_id="callback-conversation",
            capabilities=HarnessCapabilities(cancel=True),
        ),
        user_id="42",
        harness_id="other-harness",
    )
    store.append(
        ProductEvent(
            conversation_id="callback-conversation",
            type="external_task.submitted",
            payload={
                "task_id": "task-1",
                "kind": "data_cleaning",
                "run_id": "run-1",
                "status": "running",
                "output_dir": "/outputs/run-1",
                "submitted_at": "2026-08-24T00:00:00+00:00",
                "updated_at": "2026-08-24T00:00:00+00:00",
                "resume_pending": False,
            },
        )
    )
    adapter = FakeAdapter("other-harness")
    runtime = ConversationRuntime(
        conversations, {"other-harness": adapter}, default_harness_id="other-harness"
    )

    await runtime.deliver_external_task_status(
        "callback-conversation", task_id="task-1", status="Succeeded"
    )
    assert store.load_snapshot().external_tasks[0].resume_pending is True
    assert adapter.external_task_notifications == []

    snapshot = await runtime.get_snapshot(
        "callback-conversation", RequestContext(user_id="42")
    )

    assert snapshot.external_tasks[0].resume_pending is True
    await asyncio.wait_for(runtime._read_recoveries["callback-conversation"], timeout=3)
    assert not store.load_snapshot().external_tasks[0].resume_pending
    assert adapter.external_task_notifications[0][1].status == "succeeded"
    await runtime.close()


@pytest.mark.parametrize("completed_before_running_result", [False, True])
async def test_studio_poll_reports_running_without_overwriting_terminal_status(
    tmp_path, completed_before_running_result
):
    class Query:
        async def query(self, task_id: str, context: RequestContext) -> JsonObject:
            if completed_before_running_result:
                await runtime.deliver_external_task_status(
                    "session", task_id=task_id, status="succeeded"
                )
            return {"status": "Running"}

    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter, external_task_query=Query())
    context = RequestContext(user_id="42", cookie="test-cookie")
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id="session",
                user_id="42",
                workspace_root=str(tmp_path / "session"),
            ),
            context,
        )
        store = runtime._store("session")
        now = datetime.now(UTC).isoformat()
        store.append(
            ProductEvent(
                conversation_id="session",
                type="external_task.submitted",
                payload={
                    "task_id": "training",
                    "kind": "workflow_run",
                    "status": "pending",
                    "submitted_at": now,
                    "updated_at": now,
                },
            )
        )

        await runtime._poll_external_tasks()
        await runtime._poll_external_tasks()

        expected = "succeeded" if completed_before_running_result else "running"
        assert store.load_snapshot().external_tasks[0].status == expected
        running_events = [
            event
            for event in store.replay()
            if event.type == "external_task.updated"
            and event.payload.get("status") == "running"
        ]
        assert len(running_events) == (0 if completed_before_running_result else 1)
        assert len(adapter.external_task_notifications) == (
            1 if completed_before_running_result else 0
        )
    finally:
        await runtime.close()


@pytest.mark.parametrize("callback_first", [False, True])
async def test_runtime_polls_restored_studio_task_and_deduplicates_callback(
    tmp_path, monkeypatch, callback_first
) -> None:
    monkeypatch.setattr(conversation_runtime, "_EXTERNAL_TASK_POLL_INTERVAL", 0)
    monkeypatch.setattr(file_product_store, "_TAIL_WINDOW", 2)
    conversation_id = "studio-conversation"
    directory = tmp_path / conversation_id
    directory.mkdir()
    store = FileProductStore(directory)
    store.create(
        ConversationSnapshot(
            conversation_id=conversation_id, capabilities=HarnessCapabilities()
        ),
        user_id="42",
    )
    correlation = TaskCorrelation(
        conversation_id=conversation_id,
        task_kind="workflow_run",
        type="subagent",
        subagent_id="original-child",
    )
    now = datetime.now(UTC).isoformat()
    store.append(
        ProductEvent(
            conversation_id=conversation_id,
            type="external_task.submitted",
            payload={
                "task_id": "task-1",
                "kind": "workflow_run",
                "status": "pending",
                "submitted_at": now,
                "updated_at": now,
                "correlation": correlation.model_dump(mode="json"),
            },
        )
    )
    context = RequestContext(
        user_id="42", cookie="test-cookie", x_cluster="test-cluster"
    )
    queried, release_query, returned, notified = (asyncio.Event() for _ in range(4))

    class Query:
        async def query(self, task_id: str, context: RequestContext) -> JsonObject:
            assert task_id == "task-1"
            assert context.cookie == "test-cookie"
            queried.set()
            await release_query.wait()
            returned.set()
            return {"status": "Failed", "error_summary": "Platform node failed"}

    class Adapter(FakeAdapter):
        async def notify_external_task(self, handle, notification, context):
            result = await super().notify_external_task(handle, notification, context)
            notified.set()
            return result

    adapter = Adapter()
    runtime = ConversationRuntime(tmp_path, adapter, external_task_query=Query())

    async def callback():
        return await runtime.deliver_external_task_status(
            conversation_id,
            task_id="task-1",
            status="Failed",
            error_summary="Platform node failed",
            correlation=correlation,
        )

    try:
        await runtime.start_execution_events()
        await runtime.get_snapshot(conversation_id, RequestContext(user_id="42"))
        with pytest.raises(PermissionError):
            await runtime.get_snapshot(
                conversation_id,
                RequestContext(user_id="42", cookie="test-cookie", profile_id="other"),
            )
        assert adapter.attached == []
        assert not queried.is_set()
        await runtime.get_snapshot(conversation_id, context)
        await asyncio.wait_for(queried.wait(), timeout=3)
        if callback_first:
            await callback()
        release_query.set()
        await asyncio.wait_for(returned.wait(), timeout=3)
        await asyncio.wait_for(notified.wait(), timeout=3)
        for _ in range(3):
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    type="status.changed",
                    payload={"status": "idle"},
                )
            )
        repeated = await callback()
        terminal = [
            event for event in store.replay() if event.type == "external_task.completed"
        ]
        assert terminal == [repeated]
        task = store.load_snapshot().external_tasks[0]
        assert task.status == "failed" and not task.resume_pending
        assert task.error_summary == "Platform node failed"
        assert len(adapter.external_task_notifications) == 1
        _, notice, _ = adapter.external_task_notifications[0]
        assert notice.correlation == correlation
        assert notice.task_id == "task-1"
        assert f"Production workflow task {notice.task_id} failed" in notice.hidden_text
        assert "workflow-execution" in notice.hidden_text
        assert adapter.sent == []
        assert "test-cookie" not in store.events_path.read_text()
    finally:
        await runtime.close()


async def test_runtime_logs_first_message_latency_metrics(tmp_path, caplog) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter)
    context = RequestContext(user_id="42")

    with caplog.at_level(
        "INFO",
        logger="pyromind_runtime.application.conversation_runtime",
    ):
        await runtime.create_conversation(
            SessionSpec(
                conversation_id="conversation-metrics",
                user_id="42",
                workspace_root=str(conversations),
            ),
            context,
        )
        await runtime.submit_command(
            "conversation-metrics",
            UserMessageCommand(
                command_id="first-command",
                content=(TextContent(text="hello"),),
            ),
            context,
        )
        adapter.emit(
            "conversation-metrics",
            "message.delta",
            {"message_id": "assistant-1", "text": "H"},
            event_id="assistant-1:delta:1",
            run_id="first-command",
        )
        for _ in range(10):
            if "first_delta_latency_ms=" in caplog.text:
                break
            await asyncio.sleep(0)

    assert "adapter.create_session_ms=" in caplog.text
    assert "runtime.ready_wait_ms=" in caplog.text
    assert "product.create.total_ms=" in caplog.text
    assert "first_command.accept_ms=" in caplog.text
    assert "first_delta_latency_ms=" in caplog.text
    assert "conversation_id=conversation-metrics" in caplog.text
    await runtime.close()


async def test_runtime_fork_replays_shared_product_history_to_checkpoint(
    tmp_path,
) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter("pi")
    runtime = ConversationRuntime(
        conversations, {"pi": adapter}, default_harness_id="pi"
    )
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="fork-source",
            user_id="42",
            workspace_root=str(conversations / "fork-source"),
        ),
        context,
    )
    source_store = FileProductStore(conversations / "fork-source")
    source_store.append(
        ProductEvent(
            event_id="workflow-v1",
            conversation_id="fork-source",
            type="workflow.updated",
            source_event_id="pi-entry-1",
            payload={
                "resource_id": "pyromind_workflow",
                "version": "v1",
                "dsl": "workflow = InputNode()",
                "canvas": {"nodes": []},
            },
        )
    )
    source_store.append(
        ProductEvent(
            event_id="usage-after-checkpoint",
            conversation_id="fork-source",
            type="usage.updated",
            payload={"input_tokens": 10, "output_tokens": 5},
        )
    )

    target = await runtime.fork_conversation(
        "fork-source", event_id="workflow-v1", title="Forked", context=context
    )

    assert target.conversation_id != "fork-source"
    assert target.current_workflow is not None
    assert target.current_workflow.version == "v1"
    assert target.usage.input_tokens == 0
    assert adapter.forks[0][0].target_conversation_id == target.conversation_id
    assert adapter.forks[0][1].adapter_checkpoint_ref == "pi-entry-1"
    target_events = FileProductStore(conversations / target.conversation_id).replay()
    assert "usage-after-checkpoint" not in {event.event_id for event in target_events}
    await runtime.close()


async def test_runtime_rollback_uses_shared_checkpoint_and_is_idempotent(
    tmp_path,
) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter)
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="rollback-source",
            user_id="42",
            workspace_root=str(conversations / "rollback-source"),
        ),
        context,
    )
    store = FileProductStore(conversations / "rollback-source")
    for event_id, version, dsl in (
        ("workflow-v1", "v1", "workflow = InputNode()"),
        ("workflow-v2", "v2", "workflow = OutputNode()"),
    ):
        store.append(
            ProductEvent(
                event_id=event_id,
                conversation_id="rollback-source",
                type="workflow.updated",
                source_event_id=f"native-{version}",
                payload={
                    "resource_id": "pyromind_workflow",
                    "version": version,
                    "dsl": dsl,
                    "canvas": {"nodes": []},
                },
            )
        )
    command = RollbackWorkflowCommand(
        command_id="rollback-command", event_id="workflow-v1"
    )

    first = await runtime.submit_command("rollback-source", command, context)
    second = await runtime.submit_command("rollback-source", command, context)

    assert first == second
    assert first.status == "completed"
    assert first.response["rolled_back_to_event_id"] == "workflow-v1"
    assert len(adapter.restores) == 1
    assert adapter.sent == []
    restored_workflow = store.load_snapshot().current_workflow
    assert restored_workflow is not None
    assert restored_workflow.version == "v1"
    await runtime.close()


async def test_runtime_records_busy_rollback_as_failed_command(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    runtime = ConversationRuntime(conversations, FakeAdapter())
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="busy-rollback",
            user_id="42",
            workspace_root=str(conversations / "busy-rollback"),
        ),
        context,
    )
    store = FileProductStore(conversations / "busy-rollback")
    store.append(
        ProductEvent(
            event_id="workflow-v1",
            conversation_id="busy-rollback",
            type="workflow.updated",
            payload={
                "resource_id": "pyromind_workflow",
                "version": "v1",
                "dsl": "workflow = InputNode()",
                "canvas": None,
            },
        )
    )
    store.append(
        ProductEvent(
            event_id="running",
            conversation_id="busy-rollback",
            type="status.changed",
            payload={"status": "running"},
        )
    )
    command = RollbackWorkflowCommand(command_id="busy-command", event_id="workflow-v1")

    with pytest.raises(ProductRuntimeError) as raised:
        await runtime.submit_command("busy-rollback", command, context)
    receipt = await runtime.submit_command("busy-rollback", command, context)

    assert raised.value.code == "conversation_busy"
    assert receipt.status == "failed"
    assert receipt.response["code"] == "conversation_busy"
    await runtime.close()


async def test_runtime_owns_workflow_debug_callback_policy(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter("pi")
    runtime = ConversationRuntime(
        conversations, {"pi": adapter}, default_harness_id="pi"
    )
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="debug-callback",
            user_id="42",
            workspace_root=str(conversations / "debug-callback"),
        ),
        context,
    )
    runtime.register_external_task(
        "debug-callback",
        {
            "task_id": "debug-failed",
            "kind": "workflow_debug",
            "run_id": "debug-failed",
            "status": "running",
            "output_dir": None,
            "attempt": 3,
            "max_attempts": 10,
            "keep_ui_lock": True,
            "submitted_at": "2026-08-27T00:00:00+00:00",
            "updated_at": "2026-08-27T00:00:00+00:00",
            "resume_pending": False,
        },
    )
    runtime.register_external_task(
        "debug-callback",
        {
            "task_id": "debug-succeeded",
            "kind": "workflow_debug",
            "run_id": "debug-succeeded",
            "status": "running",
            "output_dir": None,
            "attempt": 1,
            "max_attempts": 10,
            "keep_ui_lock": True,
            "submitted_at": "2026-08-27T00:00:00+00:00",
            "updated_at": "2026-08-27T00:00:00+00:00",
            "resume_pending": False,
        },
    )

    await runtime.deliver_external_task_status(
        "debug-callback", task_id="debug-failed", status="Failed"
    )
    await runtime.deliver_external_task_status(
        "debug-callback", task_id="debug-succeeded", status="Succeeded"
    )

    failed = adapter.external_task_notifications[0][1]
    succeeded = adapter.external_task_notifications[1][1]
    assert "inspect_workflow_task" in failed.hidden_text
    assert failed.trigger_turn is True
    assert failed.reset_attempt_budget is False
    assert succeeded.reset_attempt_budget is True
    assert "continue remaining work covered by the user's goal" in (
        succeeded.hidden_text
    )
    assert "wait for the next request" not in succeeded.hidden_text
    await runtime.close()


async def test_runtime_wakes_for_all_terminal_external_tasks(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter("pi")
    runtime = ConversationRuntime(
        conversations, {"pi": adapter}, default_harness_id="pi"
    )
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="terminal-callbacks",
            user_id="42",
            workspace_root=str(conversations / "terminal-callbacks"),
        ),
        context,
    )
    for task_id in ("task-terminated", "task-stopped"):
        runtime.register_external_task(
            "terminal-callbacks",
            {
                "task_id": task_id,
                "kind": "data_preparation",
                "run_id": task_id,
                "status": "running",
                "output_dir": None,
                "submitted_at": "2026-08-27T00:00:00+00:00",
                "updated_at": "2026-08-27T00:00:00+00:00",
                "resume_pending": False,
            },
        )

    await runtime.deliver_external_task_status(
        "terminal-callbacks", task_id="task-terminated", status="Terminated"
    )
    await runtime.deliver_external_task_status(
        "terminal-callbacks", task_id="task-stopped", status="Stopped"
    )

    notifications = {
        notification.task_id: notification
        for _, notification, _ in adapter.external_task_notifications
    }
    assert notifications["task-terminated"].trigger_turn is True
    assert notifications["task-stopped"].trigger_turn is True
    await runtime.close()


def _parked_history_task() -> dict:
    return {
        "task_id": "graph-1",
        "kind": "historical_experience",
        "status": "running",
        "submitted_at": "2026-09-30T00:00:00Z",
        "updated_at": "2026-09-30T00:00:00Z",
    }


def _parked_history_result() -> dict:
    return {
        "id": "graph-1",
        "status": "waiting",
        "result": {
            "waiting": {
                "node": "review",
                "question": "请到 Label Studio 复核",
                "artifact": "/runs/graph-1/review.out",
            }
        },
    }


async def test_parked_history_run_notifies_the_live_conversation(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter("pi")
    runtime = ConversationRuntime(
        conversations, {"pi": adapter}, default_harness_id="pi"
    )
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="parked-live",
            user_id="42",
            workspace_root=str(conversations / "parked-live"),
        ),
        context,
    )
    runtime.register_external_task("parked-live", _parked_history_task())
    await runtime.deliver_external_task_status(
        "parked-live",
        task_id="graph-1",
        status="Waiting",
        completion_result=_parked_history_result(),
    )
    notice = adapter.external_task_notifications[0][1]
    assert notice.trigger_turn is True
    assert "review.out" in notice.hidden_text
    assert "历史经验功能已停用" in notice.hidden_text
    assert "open_url" in notice.hidden_text
    assert "artifact 路径只是回执位置" in notice.hidden_text
    assert "不要自己执行或重放 graph" in notice.hidden_text
    await runtime.close()


async def test_a_failed_history_replay_offers_the_requeue_path(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter("pi")
    runtime = ConversationRuntime(
        conversations, {"pi": adapter}, default_harness_id="pi"
    )
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="failed-live",
            user_id="42",
            workspace_root=str(conversations / "failed-live"),
        ),
        context,
    )
    runtime.register_external_task("failed-live", _parked_history_task())
    await runtime.deliver_external_task_status(
        "failed-live",
        task_id="graph-1",
        status="Failed",
        completion_result={
            "id": "graph-1",
            "status": "failed",
            "result": {"error": "sandbox was recycled"},
        },
    )
    notice = adapter.external_task_notifications[0][1]
    assert notice.trigger_turn is True
    assert "历史经验功能已停用" in notice.hidden_text
    assert "不要重新沉淀" in notice.hidden_text
    assert "已发布的资产不能重排" in notice.hidden_text
    await runtime.close()


async def test_parked_history_run_survives_without_a_live_conversation(
    tmp_path,
) -> None:
    (tmp_path / "parked-idle").mkdir()
    store = FileProductStore(tmp_path / "parked-idle")
    store.create(
        ConversationSnapshot(
            conversation_id="parked-idle", capabilities=HarnessCapabilities()
        ),
        user_id="42",
        harness_id="pi",
    )
    adapter = FakeAdapter("pi")
    runtime = ConversationRuntime(tmp_path, {"pi": adapter}, default_harness_id="pi")
    runtime.register_external_task("parked-idle", _parked_history_task())
    await runtime.deliver_external_task_status(
        "parked-idle",
        task_id="graph-1",
        status="Waiting",
        completion_result=_parked_history_result(),
    )
    # The gate is not lost with the conversation: it stays pending until the next
    # session start delivers it.
    assert not adapter.external_task_notifications
    assert store.load_snapshot().external_tasks[0].resume_pending
    await runtime.get_snapshot("parked-idle", RequestContext(user_id="42"))
    await asyncio.wait_for(runtime._read_recoveries["parked-idle"], timeout=3)
    notice = adapter.external_task_notifications[0][1]
    assert notice.trigger_turn is True
    assert "review.out" in notice.hidden_text
    assert "历史经验功能已停用" in notice.hidden_text
    assert not store.load_snapshot().external_tasks[0].resume_pending
    await runtime.close()


async def test_idle_conversation_is_evicted_and_reactivated(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, idle_eviction_seconds=3600)
    context = RequestContext(user_id="42")
    snapshot = await runtime.create_conversation(
        SessionSpec(
            conversation_id="conversation-evict",
            user_id="42",
            workspace_root=str(conversations),
        ),
        context,
    )

    active = runtime._active[snapshot.conversation_id]
    active.last_access -= 7200
    await runtime._evict_idle()

    assert snapshot.conversation_id not in runtime._active
    assert adapter.closed == [snapshot.conversation_id]

    await runtime.submit_command(
        snapshot.conversation_id,
        UserMessageCommand(
            command_id="command-retry",
            content=(TextContent(text="again"),),
        ),
        context,
    )
    assert snapshot.conversation_id in runtime._active
    assert runtime._active[snapshot.conversation_id].last_access > 0
    await runtime.close()


async def test_eviction_skips_running_or_subscribed_conversations(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, idle_eviction_seconds=3600)
    context = RequestContext(user_id="42")
    snapshot = await runtime.create_conversation(
        SessionSpec(
            conversation_id="conversation-guard",
            user_id="42",
            workspace_root=str(conversations),
        ),
        context,
    )
    active = runtime._active[snapshot.conversation_id]
    active.last_access -= 7200

    async for _ in runtime.stream_events(snapshot.conversation_id, 0, context):
        break

    await runtime._evict_idle()
    assert snapshot.conversation_id in runtime._active
    await runtime.close()


async def _wait_for_status(store: FileProductStore, expected: str) -> None:
    for _ in range(200):
        if store.load_snapshot().status == expected:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"conversation status never became {expected}")


async def _create(runtime: ConversationRuntime, root, conversation_id: str):
    return await runtime.create_conversation(
        SessionSpec(
            conversation_id=conversation_id,
            user_id="42",
            workspace_root=str(root / conversation_id),
        ),
        RequestContext(user_id="42"),
    )


def test_default_idle_release_window_is_five_minutes(tmp_path) -> None:
    runtime = ConversationRuntime(tmp_path, FakeAdapter())

    assert runtime._idle_eviction_seconds == 300
    assert runtime._release_grace_seconds == 300


async def test_finished_run_releases_runner_after_grace_period(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, release_grace_seconds=1)
    context = RequestContext(user_id="42")
    await _create(runtime, conversations, "conversation-grace")

    adapter.emit(
        "conversation-grace",
        "run.finished",
        {"status": "idle"},
        run_id="run-1",
        event_id="run-1:finished",
    )

    await asyncio.sleep(1.3)
    assert "conversation-grace" not in runtime._active
    assert adapter.closed == ["conversation-grace"]

    await runtime.submit_command(
        "conversation-grace",
        UserMessageCommand(command_id="command-1", content=(TextContent(text="hi"),)),
        context,
    )
    assert adapter.attached == ["conversation-grace"]
    assert "conversation-grace" in runtime._active
    await runtime.close()


async def test_reactivation_waits_for_runner_release(tmp_path) -> None:
    closing = asyncio.Event()
    finish_close = asyncio.Event()

    class BlockingCloseAdapter(FakeAdapter):
        async def close(self, handle) -> None:
            if handle.session_id == "releasing" and not finish_close.is_set():
                closing.set()
                await finish_close.wait()
            await super().close(handle)

        async def attach_session(self, conversation_id, context, recovery=None):
            if conversation_id == "releasing":
                assert finish_close.is_set(), "previous runner still owns its socket"
            return await super().attach_session(conversation_id, context, recovery)

    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = BlockingCloseAdapter()
    runtime = ConversationRuntime(
        conversations, adapter, release_grace_seconds=0, resource_retention_seconds=60
    )
    context = RequestContext(user_id="42")
    await _create(runtime, conversations, "releasing")
    await _create(runtime, conversations, "other")
    release = asyncio.create_task(runtime._release("releasing", reason="idle"))
    command = None
    try:
        await asyncio.wait_for(closing.wait(), timeout=1)
        command = asyncio.create_task(
            runtime.submit_command(
                "releasing",
                UserMessageCommand(
                    command_id="resume", content=(TextContent(text="hi"),)
                ),
                context,
            )
        )
        await runtime.submit_command(
            "other",
            UserMessageCommand(command_id="other", content=(TextContent(text="hi"),)),
            context,
        )
        await asyncio.sleep(0)
        assert not command.done()
        assert "releasing" not in adapter.attached
        finish_close.set()
        await asyncio.wait_for(asyncio.gather(release, command), timeout=1)
        assert adapter.closed == ["releasing"]
        assert adapter.attached.count("releasing") == 1
        assert "releasing" not in runtime._retained
    finally:
        finish_close.set()
        await asyncio.gather(
            release, *([command] if command else []), return_exceptions=True
        )
        await runtime.close()


async def test_promptless_conversation_is_released_after_grace(tmp_path) -> None:
    """A conversation created without a prompt has no run to end the session.

    The frontend can open a conversation before the user types anything, and
    that runner would otherwise stay resident for the whole idle window.
    """
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, release_grace_seconds=1)
    await _create(runtime, conversations, "conversation-empty")

    await asyncio.sleep(1.3)

    assert "conversation-empty" not in runtime._active
    assert adapter.closed == ["conversation-empty"]
    await runtime.close()


async def test_session_with_pending_adapter_wake_is_retained(tmp_path) -> None:
    class WakeAdapter(FakeAdapter):
        pending = True

        async def has_pending_session_work(self, handle) -> bool:
            assert handle.session_id == "pending-wake"
            return self.pending

    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = WakeAdapter()
    runtime = ConversationRuntime(conversations, adapter)
    try:
        await _create(runtime, conversations, "pending-wake")
        assert not await runtime._release("pending-wake", reason="idle")
        assert adapter.closed == []
        adapter.pending = False
        assert await runtime._release("pending-wake", reason="idle")
        assert adapter.closed == ["pending-wake"]
    finally:
        await runtime.close()


async def test_released_conversation_purges_after_retention_window(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, resource_retention_seconds=1)
    await _create(runtime, conversations, "conversation-retain")
    await runtime._release("conversation-retain", reason="test")

    await asyncio.sleep(1.3)

    assert adapter.purged == ["conversation-retain"]
    assert "conversation-retain" not in runtime._retained
    await runtime.close()


async def test_grace_release_still_schedules_retention(tmp_path) -> None:
    """A timer-driven release must not cancel its own retention timer.

    ``_release`` runs inside the grace timer task and used to cancel that very
    task on entry, so the pending cancellation aborted the coroutine at its
    first suspend point and the retention delete was never scheduled.
    """
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(
        conversations,
        adapter,
        release_grace_seconds=1,
        resource_retention_seconds=2,
    )
    await _create(runtime, conversations, "conversation-grace-retain")
    adapter.emit(
        "conversation-grace-retain",
        "run.finished",
        {"status": "idle"},
        run_id="run-1",
        event_id="run-1:finished",
    )

    await asyncio.sleep(2.4)

    assert "conversation-grace-retain" not in runtime._active
    assert adapter.closed == ["conversation-grace-retain"]
    assert adapter.purged == ["conversation-grace-retain"]
    await runtime.close()


async def test_grace_release_retries_while_conversation_is_busy(tmp_path) -> None:
    """A busy conversation keeps its runner, then is released once it idles.

    The first expiry used to return without re-arming the timer, so a session
    that was running when the grace window closed stayed resident until some
    later turn re-scheduled the release.
    """
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, release_grace_seconds=1)
    await _create(runtime, conversations, "conversation-busy")
    adapter.emit(
        "conversation-busy",
        "status.changed",
        {"status": "running"},
        event_id="busy:running",
    )

    await asyncio.sleep(1.3)

    assert "conversation-busy" in runtime._active
    assert adapter.closed == []

    adapter.emit(
        "conversation-busy",
        "status.changed",
        {"status": "idle"},
        event_id="busy:idle",
    )

    await asyncio.sleep(1.3)

    assert "conversation-busy" not in runtime._active
    assert adapter.closed == ["conversation-busy"]
    await runtime.close()


async def test_reattach_before_retention_cancels_purge(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, resource_retention_seconds=1)
    context = RequestContext(user_id="42")
    await _create(runtime, conversations, "conversation-retain")
    await runtime._release("conversation-retain", reason="test")

    await runtime.submit_command(
        "conversation-retain",
        UserMessageCommand(command_id="command-1", content=(TextContent(text="hi"),)),
        context,
    )
    await asyncio.sleep(1.3)

    assert adapter.purged == []
    assert runtime._retained == {}
    await runtime.close()


async def test_reactivation_waits_for_inflight_resource_purge(tmp_path, monkeypatch):
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter, resource_retention_seconds=600)
    started = asyncio.Event()
    finish = asyncio.Event()
    purge = adapter.purge

    async def delayed_purge(handle, context):
        started.set()
        await finish.wait()
        await purge(handle, context)

    monkeypatch.setattr(adapter, "purge", delayed_purge)
    await _create(runtime, tmp_path, "reactivate")
    runtime._active["reactivate"].last_access -= 601
    await runtime._release("reactivate", reason="idle")
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        task = asyncio.create_task(
            runtime.submit_command(
                "reactivate",
                UserMessageCommand(
                    command_id="resume", content=(TextContent(text="hi"),)
                ),
                RequestContext(user_id="42"),
            )
        )
        await asyncio.sleep(0)
        assert not adapter.attached
        finish.set()
        await asyncio.wait_for(task, timeout=3)
        assert adapter.purged == ["reactivate"]
        assert adapter.attached == ["reactivate"]
    finally:
        finish.set()
        await runtime.close()


async def test_reads_do_not_reactivate_a_released_conversation(tmp_path) -> None:
    """Reads must not re-create a released session.

    Clients poll snapshots and re-open event streams while a conversation sits
    idle. Attaching on those reads re-created the harness session right after
    every release, so memory never dropped for a conversation anyone watched.
    """
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter)
    context = RequestContext(user_id="42")
    await _create(runtime, conversations, "conversation-released")
    await runtime._release("conversation-released", reason="test")

    await runtime.get_snapshot("conversation-released", context)
    async for _ in runtime.stream_events("conversation-released", 0, context):
        break

    assert adapter.attached == []
    assert "conversation-released" not in runtime._active

    await runtime.submit_command(
        "conversation-released",
        UserMessageCommand(command_id="command-1", content=(TextContent(text="hi"),)),
        context,
    )
    assert adapter.attached == ["conversation-released"]
    await runtime.close()


async def test_released_conversation_keeps_streaming_to_watchers(tmp_path) -> None:
    """A watcher must not pin the runner, and must not lose events either.

    Events are persisted before they are published and the subscriber set is
    owned by the runtime, so the pump created by the next attach feeds the same
    queues a released conversation's watchers are already reading.
    """
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, release_grace_seconds=1)
    context = RequestContext(user_id="42")
    await _create(runtime, conversations, "conversation-stream")
    received: list[ProductEvent] = []

    async def consume() -> None:
        async for event in runtime.stream_events("conversation-stream", 0, context):
            received.append(event)

    consumer = asyncio.create_task(consume())
    adapter.emit(
        "conversation-stream",
        "run.finished",
        {"status": "idle"},
        run_id="run-1",
        event_id="run-1:finished",
    )

    await asyncio.sleep(1.3)
    assert "conversation-stream" not in runtime._active

    await runtime.submit_command(
        "conversation-stream",
        UserMessageCommand(command_id="command-1", content=(TextContent(text="hi"),)),
        context,
    )
    adapter.emit(
        "conversation-stream",
        "message.delta",
        {"message_id": "assistant-1", "text": "H"},
        run_id="command-1",
        event_id="assistant-1:delta:1",
    )
    for _ in range(50):
        if any(event.type == "message.delta" for event in received):
            break
        await asyncio.sleep(0.02)

    assert any(event.type == "message.delta" for event in received)
    consumer.cancel()
    await runtime.close()


async def test_grace_release_skips_command_already_in_flight(
    tmp_path, monkeypatch
) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, release_grace_seconds=1)
    context = RequestContext(user_id="42")
    await _create(runtime, conversations, "conversation-busy")
    started = asyncio.Event()
    finish = asyncio.Event()

    async def blocked_send(handle, command, request_context):
        started.set()
        await finish.wait()
        return {"accepted": True}

    monkeypatch.setattr(adapter, "send", blocked_send)
    command = asyncio.create_task(
        runtime.submit_command(
            "conversation-busy",
            UserMessageCommand(
                command_id="command-busy", content=(TextContent(text="hi"),)
            ),
            context,
        )
    )
    await started.wait()
    adapter.emit(
        "conversation-busy",
        "run.finished",
        {"status": "idle"},
        run_id="run-2",
        event_id="run-2:finished",
    )

    await asyncio.sleep(1.3)
    assert "conversation-busy" in runtime._active
    assert adapter.closed == []

    finish.set()
    await command
    await runtime.close()


async def test_release_skips_conversation_with_running_external_task(
    tmp_path,
) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, release_grace_seconds=1)
    await _create(runtime, conversations, "conversation-waiting")
    runtime.register_external_task(
        "conversation-waiting",
        {
            "task_id": "task-1",
            "kind": "data_cleaning",
            "run_id": "run-3",
            "status": "running",
            "output_dir": "/outputs/run-3",
            "submitted_at": "2026-09-01T00:00:00+00:00",
            "updated_at": "2026-09-01T00:00:00+00:00",
            "resume_pending": False,
        },
    )
    adapter.emit(
        "conversation-waiting",
        "run.finished",
        {"status": "idle"},
        run_id="run-3",
        event_id="run-3:finished",
    )

    await asyncio.sleep(1.3)
    assert "conversation-waiting" in runtime._active
    assert adapter.closed == []
    await runtime.close()


async def test_capacity_limit_releases_least_recent_conversation(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, max_active_conversations=2)
    for conversation_id in ("conversation-a", "conversation-b"):
        await _create(runtime, conversations, conversation_id)
        await asyncio.sleep(0.01)

    await _create(runtime, conversations, "conversation-c")

    assert set(runtime._active) == {"conversation-b", "conversation-c"}
    assert adapter.closed == ["conversation-a"]
    await runtime.close()


async def test_capacity_limit_rejects_new_conversation_when_all_busy(
    tmp_path,
) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, max_active_conversations=1)
    await _create(runtime, conversations, "conversation-busy")
    store = FileProductStore(conversations / "conversation-busy")
    adapter.emit(
        "conversation-busy",
        "status.changed",
        {"status": "running"},
        event_id="status-running",
    )
    await _wait_for_status(store, "running")

    with pytest.raises(ProductRuntimeError) as error:
        await _create(runtime, conversations, "conversation-new")

    assert error.value.code == "capacity_exceeded"
    assert set(runtime._active) == {"conversation-busy"}
    await runtime.close()


async def test_subscriber_queue_sheds_deltas_but_keeps_state_events() -> None:
    runtime = ConversationRuntime("/tmp/unused", FakeAdapter())
    queue: asyncio.Queue[ProductEvent] = asyncio.Queue(3)  # type: ignore[assignment]
    runtime._subscribers["c1"] = {queue}

    def delta(index: int) -> ProductEvent:
        return ProductEvent(
            event_id=f"d{index}",
            conversation_id="c1",
            seq=index,
            type="message.delta",
            payload={},
        )

    for index in range(3):
        runtime._publish(delta(index))
    assert queue.full()

    runtime._publish(delta(99))
    assert queue.qsize() == 3

    state_event = ProductEvent(
        event_id="s1",
        conversation_id="c1",
        seq=100,
        type="status.changed",
        payload={},
    )
    runtime._publish(state_event)
    assert queue.qsize() == 3
    assert queue.get_nowait().seq == 1
    assert queue.get_nowait().seq == 2
    assert queue.get_nowait().seq == 100


@pytest.mark.parametrize(
    "status,trigger", [("succeeded", True), ("failed", True), ("stopped", False)]
)
async def test_history_result_recovers_once_without_reexecuting(
    tmp_path, status, trigger, monkeypatch
):
    (tmp_path / "history").mkdir()
    store = FileProductStore(tmp_path / "history")
    store.create(
        ConversationSnapshot(
            conversation_id="history", capabilities=HarnessCapabilities()
        ),
        user_id="42",
        harness_id="pi",
    )
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter)
    runtime.register_external_task(
        "history",
        {
            "task_id": "graph-1",
            "kind": "historical_experience",
            "status": "pending",
            "submitted_at": "2026-09-30T00:00:00Z",
            "updated_at": "2026-09-30T00:00:00Z",
            "completion_result": {"asset_id": "clean", "version": "1"},
        },
    )
    await runtime.deliver_external_task_status(
        "history",
        task_id="graph-1",
        status=status,
        auto_run=trigger,
        completion_result={
            "result": {"report": {"execution_path": "public_data/report.json"}}
        },
    )
    assert store.load_snapshot().external_tasks[0].resume_pending
    original_notify = adapter.notify_external_task
    fail_once = True

    async def flaky_notify(*args):
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise RuntimeError("notification unavailable")
        return await original_notify(*args)

    monkeypatch.setattr(adapter, "notify_external_task", flaky_notify)
    context = RequestContext(user_id="42")
    snapshot = await runtime.get_snapshot("history", context)
    assert snapshot.external_tasks[0].resume_pending
    await asyncio.wait_for(runtime._read_recoveries["history"], timeout=3)
    assert store.load_snapshot().external_tasks[0].resume_pending
    await runtime.get_snapshot("history", context)
    await asyncio.wait_for(runtime._read_recoveries["history"], timeout=3)
    await runtime.get_snapshot("history", context)
    assert len(adapter.external_task_notifications) == 1
    notice = adapter.external_task_notifications[0][1]
    assert notice.trigger_turn is trigger
    assert "public_data/report.json" in notice.hidden_text
    assert '"asset_id": "clean"' in notice.hidden_text
    assert not store.load_snapshot().external_tasks[0].resume_pending
    await runtime.close()


@pytest.mark.parametrize("harness", ["pi", "other-harness"])
async def test_runtime_preserves_profile_supplied_instructions(tmp_path, harness):
    adapter = FakeAdapter(harness)
    runtime = ConversationRuntime(tmp_path, adapter, default_harness_id=harness)
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="flywheel",
            user_id="u",
            workspace_root=str(tmp_path),
            product_instructions="Additional business context.",
        ),
        RequestContext(user_id="u"),
    )
    assert (
        adapter.created_specs[0].product_instructions == "Additional business context."
    )
    await runtime.close()
