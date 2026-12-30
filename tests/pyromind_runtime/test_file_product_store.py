import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError, create_model

from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import (
    CommandReceipt,
    InputResponseCommand,
    UserMessageCommand,
)
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.events import ProductEvent, ProductEventType
from pyromind_runtime.domain.preparation import PreparationPolicy
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.snapshot import ConversationSnapshot, ConversationSummary
from pyromind_runtime.infrastructure.file_product_store import (
    CommandConflictError,
    FileProductStore,
    ProductStoreCorruptionError,
)


def _store(tmp_path: Path) -> FileProductStore:
    conversation = tmp_path / "workspace" / "conversations" / "conversation-1"
    conversation.mkdir(parents=True)
    store = FileProductStore(conversation)
    store.create(
        ConversationSnapshot(
            conversation_id="conversation-1",
            capabilities=HarnessCapabilities(cancel=True),
        ),
        user_id="user-1",
    )
    return store


def test_store_lives_inside_conversation_and_rebuilds_snapshot(tmp_path: Path) -> None:
    store = _store(tmp_path)
    persisted, snapshot = store.append(
        ProductEvent(
            event_id="event-1",
            conversation_id="conversation-1",
            type="status.changed",
            payload={"status": "running"},
        )
    )

    assert persisted.seq == 1
    assert snapshot.status == "running"
    assert store.directory == (
        tmp_path / "workspace" / "conversations" / "conversation-1" / "product"
    )
    store.snapshot_path.write_text("broken", encoding="utf-8")
    assert store.load_snapshot().status == "running"


def test_older_store_can_switch_only_the_prompt_and_resume(tmp_path: Path) -> None:
    store = _store(tmp_path)
    legacy = json.loads(store.metadata_path.read_text())
    del legacy["development_prompt_active"], legacy["development_product_instructions"]
    store.metadata_path.write_text(json.dumps(legacy))
    assert not store.needs_development_policy()
    store.apply_configuration(
        SessionPolicy(
            product_instructions="Prepare.", development_product_instructions="Execute."
        )
    )
    assert store.needs_development_policy()
    assert store.activate_development_policy().product_instructions == "Execute."
    restored = FileProductStore(store.conversation_dir)
    assert restored.development_policy().product_instructions == "Execute."
    assert not restored.needs_development_policy()


def test_historical_message_time_is_recovered_from_the_start_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    start, _ = store.append(
        ProductEvent(
            conversation_id="conversation-1",
            type="message.started",
            payload={"message_id": "message-1", "role": "assistant"},
        )
    )
    _, current = store.append(
        ProductEvent(
            conversation_id="conversation-1",
            type="message.completed",
            payload={"message_id": "message-1", "role": "assistant"},
        )
    )
    assert current.timeline[0].kind == "message"
    assert current.timeline[0].started_at == start.occurred_at

    old_snapshot = json.loads(current.model_dump_json())
    old_snapshot["timeline"][0].pop("started_at")
    store.snapshot_path.write_text(json.dumps(old_snapshot), encoding="utf-8")

    restored = store.load_snapshot()
    assert restored == current
    monkeypatch.setattr(store, "_load_events", _reject_full_read)
    assert store.load_snapshot() == current


def test_summary_keeps_first_event_time_after_activity_and_on_legacy_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    created = datetime(2026, 9, 1, tzinfo=UTC)
    updated = datetime(2026, 9, 2, tzinfo=UTC)
    store.append(
        ProductEvent(
            conversation_id="conversation-1",
            type="conversation.created",
            occurred_at=created,
        )
    )
    _, snapshot = store.append(
        ProductEvent(
            conversation_id="conversation-1",
            type="status.changed",
            occurred_at=updated,
            payload={"status": "running"},
        )
    )
    assert snapshot.created_at == created
    assert snapshot.updated_at == updated

    previous_format = snapshot.model_dump(mode="json", exclude={"created_at"})
    store.snapshot_path.write_text(json.dumps(previous_format), encoding="utf-8")
    monkeypatch.setattr(store, "_load_events", _reject_full_read)
    summary = ConversationSummary.from_snapshot(store.load_snapshot())
    assert summary.created_at == created
    assert summary.updated_at == updated


def test_silent_task_progress_replays_without_moving_the_active_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    for event in (
        ProductEvent(
            conversation_id="conversation-1",
            type="task.queued",
            payload={"task_id": "requirement", "origin_turn_id": "chat-turn"},
        ),
        ProductEvent(
            conversation_id="conversation-1",
            type="task.dispatched",
            payload={"task_id": "requirement"},
        ),
        ProductEvent(
            conversation_id="conversation-1",
            type="status.changed",
            run_id="silent-run",
            task_id="requirement",
            payload={"status": "running"},
        ),
        ProductEvent(
            conversation_id="conversation-1",
            type="status.changed",
            run_id="new-run",
            payload={"status": "running"},
        ),
    ):
        store.append(event)
    _, current = store.append(
        ProductEvent(
            conversation_id="conversation-1",
            type="status.changed",
            run_id="silent-run",
            task_id="requirement",
            payload={"status": "idle"},
        )
    )
    assert current.status == "running"
    assert current.active_run_id == "new-run"
    assert current.timeline == ()
    assert current.task_runs is not None
    assert current.task_runs["silent-run"].status == "idle"
    assert current.task_runs["silent-run"].task_id == "requirement"

    old_snapshot = json.loads(current.model_dump_json())
    del old_snapshot["task_runs"]
    store.snapshot_path.write_text(json.dumps(old_snapshot), encoding="utf-8")
    assert store.load_snapshot() == current
    monkeypatch.setattr(store, "_load_events", _reject_full_read)
    assert store.load_snapshot() == current


def test_store_deduplicates_events(tmp_path: Path) -> None:
    store = _store(tmp_path)
    event = ProductEvent(
        event_id="stable-event",
        conversation_id="conversation-1",
        type="status.changed",
        payload={"status": "running"},
    )
    first, _ = store.append(event)
    second, snapshot = store.append(event)

    assert first == second
    assert snapshot.through_seq == 1
    assert len(store.replay()) == 1


def test_store_deduplicates_translations_from_same_source_event(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    first, _ = store.append(
        ProductEvent(
            event_id="streamed-completion",
            source_event_id="archived-message",
            conversation_id="conversation-1",
            type="message.completed",
            run_id="command-1",
            payload={
                "message_id": "command-1:assistant",
                "role": "assistant",
                "content": [{"type": "text", "text": "done"}],
            },
        )
    )
    replayed, snapshot = store.append(
        ProductEvent(
            event_id="archived-message:completed",
            source_event_id="archived-message",
            conversation_id="conversation-1",
            type="message.completed",
            payload={
                "message_id": "archived-message",
                "role": "assistant",
                "content": [{"type": "text", "text": "done"}],
            },
        )
    )

    assert replayed == first
    assert snapshot.through_seq == 1
    assert len(snapshot.timeline) == 1
    assert len(store.replay()) == 1


def test_store_keeps_business_projection_with_same_tool_source_event(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    operation, _ = store.append(
        ProductEvent(
            event_id="write-event",
            source_event_id="write-event",
            conversation_id="conversation-1",
            type="operation.completed",
            payload={
                "operation_id": "write-call",
                "name": "write",
                "output": [],
                "details": None,
            },
        )
    )
    workflow, snapshot = store.append(
        ProductEvent(
            event_id="write-event:workflow",
            source_event_id="write-event",
            conversation_id="conversation-1",
            type="workflow.updated",
            payload={
                "resource_id": "pyromind_workflow",
                "version": "v000001",
                "dsl": "workflow = InputNode()",
                "canvas": None,
            },
        )
    )

    assert operation.event_id == "write-event"
    assert workflow.event_id == "write-event:workflow"
    assert snapshot.current_workflow is not None
    assert snapshot.current_workflow.version == "v000001"
    assert [event.type for event in store.replay()] == [
        "operation.completed",
        "workflow.updated",
    ]

    repeated, replayed_snapshot = store.append(
        ProductEvent(
            event_id="another-workflow-event",
            source_event_id="write-event",
            conversation_id="conversation-1",
            type="workflow.updated",
            payload={
                "resource_id": "pyromind_workflow",
                "version": "v000001",
                "dsl": "workflow = InputNode()",
                "canvas": None,
            },
        )
    )
    assert repeated.event_id == workflow.event_id
    assert replayed_snapshot.through_seq == 2


def test_store_repairs_legacy_duplicate_source_events(tmp_path: Path) -> None:
    store = _store(tmp_path)
    original, snapshot = store.append(
        ProductEvent(
            event_id="streamed-completion",
            source_event_id="archived-message",
            conversation_id="conversation-1",
            type="message.completed",
            run_id="command-1",
            payload={
                "message_id": "command-1:assistant",
                "role": "assistant",
                "content": [{"type": "text", "text": "done"}],
            },
        )
    )
    duplicate = original.model_copy(
        update={
            "seq": 2,
            "event_id": "archived-message:completed",
            "run_id": None,
            "payload": {
                "message_id": "archived-message",
                "role": "assistant",
                "content": [{"type": "text", "text": "done"}],
            },
        }
    )
    with store.events_path.open("a", encoding="utf-8") as stream:
        stream.write(duplicate.model_dump_json())
        stream.write("\n")
    store.snapshot_path.write_text(
        snapshot.model_copy(
            update={
                "through_seq": 2,
                "timeline": (
                    *snapshot.timeline,
                    snapshot.timeline[0].model_copy(
                        update={"item_id": "archived-message", "run_id": None}
                    ),
                ),
            }
        ).model_dump_json(),
        encoding="utf-8",
    )

    repaired = store.load_snapshot()
    assert repaired.through_seq == 2
    assert len(repaired.timeline) == 1
    assert repaired.timeline[0].item_id == "command-1:assistant"


def test_store_does_not_persist_event_that_cannot_be_projected(tmp_path: Path) -> None:
    store = _store(tmp_path)

    with pytest.raises(ValidationError):
        store.append(
            ProductEvent(
                event_id="invalid-plan",
                conversation_id="conversation-1",
                type="plan.updated",
                payload={"steps": ["not-a-plan-step"]},
            )
        )

    assert store.replay() == ()
    assert store.load_snapshot().through_seq == 0


def test_command_idempotency_checks_payload(tmp_path: Path) -> None:
    store = _store(tmp_path)
    command = UserMessageCommand(
        command_id="command-1",
        content=(TextContent(text="hello"),),
    )
    receipt, claimed = store.claim_command(command)
    repeated, claimed_again = store.claim_command(command)

    assert receipt == repeated
    assert claimed
    assert not claimed_again

    with pytest.raises(CommandConflictError):
        store.claim_command(
            UserMessageCommand(
                command_id="command-1",
                content=(TextContent(text="different"),),
            )
        )

    completed = receipt.model_copy(update={"status": "completed"})
    assert store.complete_command(completed) == completed
    assert isinstance(completed, CommandReceipt)


def test_ordinary_command_ledger_can_be_read_with_legacy_schema(tmp_path: Path) -> None:
    legacy_record = create_model(
        "LegacyStoredCommand",
        __base__=ContractModel,
        command_id=(str, ...),
        fingerprint=(str, ...),
        receipt=(CommandReceipt, ...),
    )
    store = _store(tmp_path)
    command = UserMessageCommand(
        command_id="ordinary", content=(TextContent(text="hello"),)
    )
    receipt, _ = store.claim_command(command)
    completed = receipt.model_copy(
        update={"status": "completed", "response": {"optional": None}}
    )
    store.complete_command(completed)

    records = [
        legacy_record.model_validate_json(line)
        for line in store.commands_path.read_text().splitlines()
    ]
    assert [record.model_dump()["receipt"] for record in records] == [
        receipt.model_dump(),
        completed.model_dump(),
    ]
    assert FileProductStore(store.conversation_dir).claim_command(command) == (
        completed,
        False,
    )


def test_input_command_intent_survives_completion_and_reload(tmp_path: Path) -> None:
    store = _store(tmp_path)
    receipt, _ = store.claim_command(
        InputResponseCommand(
            command_id="answer", request_id="input-1", status="cancelled"
        )
    )
    assert FileProductStore(store.conversation_dir).load_input_command_receipts() == {
        "answer": (receipt, "input-1")
    }
    completed = receipt.model_copy(update={"status": "completed"})
    store.complete_command(completed)
    assert FileProductStore(store.conversation_dir).load_input_command_receipts() == {
        "answer": (completed, "input-1")
    }


def test_retired_analysis_flag_is_only_preserved_in_storage(tmp_path: Path) -> None:
    store = _store(tmp_path)
    metadata = json.loads(store.metadata_path.read_text())
    policy = PreparationPolicy.model_validate(
        {"workflow_nodes": [{"id": "measure", "name": "Measure"}]}
    )
    saved = {**policy.model_dump(mode="json"), "require_baseline_analysis": True}
    metadata["preparation_policy"] = saved
    store.metadata_path.write_text(json.dumps(metadata))
    assert (
        store.preparation_policy()
        == store.access_policy()["preparation_policy"]
        == policy
    )
    store.append(_status_event("resume", "running"))
    assert json.loads(store.metadata_path.read_text())["preparation_policy"] == saved

    saved["unknown_policy"] = True
    store.metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ProductStoreCorruptionError):
        store.preparation_policy()


def test_missing_harness_metadata_preserves_legacy_ownership(tmp_path: Path) -> None:
    store = _store(tmp_path)
    metadata = store.metadata_path.read_text()
    store.metadata_path.write_text(metadata.replace('"harness_id":"pi",', ""))
    assert store.harness_id() == "openhands"


def _status_event(event_id: str, status: str) -> ProductEvent:
    return ProductEvent(
        event_id=event_id,
        conversation_id="conversation-1",
        type="status.changed",
        payload={"status": status},
    )


def _reject_full_read(*args: object, **kwargs: object) -> None:
    raise AssertionError("append must not read the whole log")


def test_append_reads_only_the_trailing_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    for index in range(3):
        store.append(_status_event(f"event-{index}", "running"))

    monkeypatch.setattr(store, "_load_events", _reject_full_read)
    persisted, snapshot = store.append(_status_event("event-3", "running"))

    assert persisted.seq == 4
    assert snapshot.through_seq == 4


def test_append_deduplicates_within_the_trailing_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    first, _ = store.append(_status_event("stable-event", "running"))

    monkeypatch.setattr(store, "_load_events", _reject_full_read)
    repeated, snapshot = store.append(_status_event("stable-event", "running"))

    assert repeated == first
    assert snapshot.through_seq == 1


def test_stream_reuses_admission_ids_until_another_writer_appends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    store.append(_status_event("initial", "running"))
    first = _status_event("a", "paused").model_copy(update={"source_event_id": "one"})
    persisted, _ = store.append(first)
    limits = []
    read = store._load_events_tail

    def track(limit: int):
        limits.append(limit)
        return read(limit)

    monkeypatch.setattr(store, "_load_events_tail", track)
    store.append(_status_event("b", "running"))
    assert limits == [1]
    duplicate, snap = store.append(first.model_copy(update={"event_id": "other"}))
    assert duplicate == persisted
    assert snap.through_seq == 3
    store.append(_status_event("c", "paused"))
    external = FileProductStore(store.conversation_dir)
    prior, _ = external.append(_status_event("d", "running"))
    external.append(_status_event("e", "paused"))
    saved, snap = store.append(_status_event("d", "running"))
    assert saved == prior
    assert snap.through_seq == 6
    assert snap.status == "paused"


def test_append_window_recovers_truncation_after_fast_append(tmp_path: Path) -> None:
    store = _store(tmp_path)
    for i in range(5):
        store.append(_status_event(str(i), "running"))
    with store.events_path.open("ab") as stream:
        stream.write(b'{"partial"')
    persisted, _ = store.append(_status_event("next", "paused"))
    assert persisted.seq == 6
    assert store.replay()[-1] == persisted


def test_append_falls_back_when_the_log_outruns_the_watermark(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.append(_status_event("event-1", "running"))
    extra = _status_event("event-2", "paused").model_copy(update={"seq": 2})
    with store.events_path.open("a", encoding="utf-8") as stream:
        stream.write(extra.model_dump_json())
        stream.write("\n")

    persisted, snapshot = store.append(_status_event("event-3", "running"))

    assert persisted.seq == 3
    assert snapshot.status == "running"
    assert [event.event_id for event in store.replay()] == [
        "event-1",
        "event-2",
        "event-3",
    ]


def test_append_recovers_when_the_tail_record_is_truncated(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.append(_status_event("event-1", "running"))
    with store.events_path.open("a", encoding="utf-8") as stream:
        stream.write('{"event_id": "truncated')

    persisted, _ = store.append(_status_event("event-2", "running"))

    assert persisted.seq == 2
    assert [event.event_id for event in store.replay()] == ["event-1", "event-2"]


def test_load_snapshot_reads_only_the_tail_when_the_snapshot_is_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    for index in range(3):
        store.append(_status_event(f"event-{index}", "running"))

    monkeypatch.setattr(store, "_load_events", _reject_full_read)
    snapshot = store.load_snapshot()

    assert snapshot.through_seq == 3
    assert snapshot.status == "running"


def test_load_snapshot_replays_when_the_log_outruns_the_watermark(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    store.append(_status_event("event-1", "running"))
    extra = _status_event("event-2", "paused").model_copy(update={"seq": 2})
    with store.events_path.open("a", encoding="utf-8") as stream:
        stream.write(extra.model_dump_json())
        stream.write("\n")

    snapshot = store.load_snapshot()

    assert snapshot.through_seq == 2
    assert snapshot.status == "paused"


def test_replay_stops_at_the_tail_without_reading_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    for index in range(3):
        store.append(_status_event(f"event-{index}", "running"))

    monkeypatch.setattr(store, "_load_events", _reject_full_read)

    assert store.replay(3) == ()
    assert store.replay(99) == ()


def test_replay_returns_events_when_the_cursor_precedes_the_tail(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store = _store(tmp_path)
    for index in range(3):
        store.append(_status_event(f"event-{index}", "running"))

    def unexpected_full_read(*args, **kwargs):
        pytest.fail("a current suffix should not parse the full log")

    monkeypatch.setattr(store, "_load_events", unexpected_full_read)
    assert [event.seq for event in store.replay(1)] == [2, 3]


def test_read_execution_evidence_returns_exact_digest_content(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    directory = store.conversation_dir / ".observability"
    directory.mkdir()
    content = b'{"request":"complete"}'
    digest = hashlib.sha256(content).hexdigest()
    (directory / f"{digest}.json").write_bytes(content)

    assert store.read_execution_evidence(digest) == content
    with pytest.raises(FileNotFoundError):
        store.read_execution_evidence(digest[:-1])
    with pytest.raises(FileNotFoundError):
        store.read_execution_evidence("0" * 64)

    (directory / f"{digest}.json").write_bytes(b"tampered")
    with pytest.raises(FileNotFoundError):
        store.read_execution_evidence(digest)


def test_read_execution_evidence_rejects_symlinks(tmp_path: Path) -> None:
    store = _store(tmp_path)
    directory = store.conversation_dir / ".observability"
    directory.mkdir()
    target = tmp_path / "outside.json"
    content = b'{"request":"complete"}'
    target.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    (directory / f"{digest}.json").symlink_to(target)

    with pytest.raises(FileNotFoundError):
        store.read_execution_evidence(digest)


def test_retired_business_attempt_metadata_remains_readable_without_aliasing_commands(
    tmp_path,
):
    store = _store(tmp_path)
    command = UserMessageCommand(
        command_id="business-plan:historic", content=(TextContent(text="hello"),)
    )
    receipt, _ = store.claim_command(command)
    record = json.loads(store.commands_path.read_text())
    record["business_attempt"] = {"task_id": "first", "attempt": 1}
    store.commands_path.write_text(json.dumps(record) + "\n")
    recovered = FileProductStore(store.conversation_dir)
    assert recovered.command_receipts("business-plan:") == (receipt,)
    assert recovered.claim_command(command) == (receipt, False)
    new = command.model_copy(update={"command_id": "business-plan:new"})
    assert recovered.claim_command(new)[1]
    assert "business_attempt" not in json.loads(
        store.commands_path.read_text().splitlines()[-1]
    )


@pytest.mark.parametrize("terminal", ["completed", "failed"])
def test_operation_times_survive_progress_and_legacy_snapshot_reads(
    tmp_path: Path, terminal: str
) -> None:
    store = _store(tmp_path)

    def append(kind: ProductEventType):
        return store.append(
            ProductEvent(
                conversation_id="conversation-1",
                type=kind,
                payload={"operation_id": "tool-1", "name": "terminal"},
            )
        )

    start, _ = append("operation.started")
    _, progress = append("operation.progress")
    item = progress.timeline[0]
    assert item.kind == "operation"
    assert item.started_at == start.occurred_at
    assert item.completed_at is None
    end, _ = append(
        "operation.failed" if terminal == "failed" else "operation.completed"
    )
    current = store.load_snapshot()
    item = current.timeline[0]
    assert item.kind == "operation"
    assert item.completed_at == end.occurred_at
    assert not store.needs_operation_times(current)

    legacy = json.loads(store.snapshot_path.read_text())
    del legacy["timeline"][0]["started_at"], legacy["timeline"][0]["completed_at"]
    store.snapshot_path.write_text(json.dumps(legacy))
    saved = store.load_snapshot()
    assert store.needs_operation_times(saved)
    assert store.with_operation_times(saved) == current
    assert json.loads(store.snapshot_path.read_text()) == legacy

    wrong = saved.timeline[0].model_copy(update={"item_id": "another-tool"})
    mismatched = saved.model_copy(update={"timeline": (wrong,)})
    assert store.with_operation_times(mismatched) == mismatched


def test_legacy_run_clock_recovers_model_time_without_rewriting_history(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)

    def emit(kind: ProductEventType, **payload: str):
        return store.append(
            ProductEvent(
                conversation_id="conversation-1",
                run_id="run",
                type=kind,
                payload={**payload},
            )
        )[0]

    start = emit("status.changed", status="running")
    emit("operation.started", name="terminal", operation_id="op")
    emit("operation.completed", name="terminal", operation_id="op")
    end = emit("status.changed", status="idle")
    current = store.load_snapshot()
    assert current.run_timings["run"].started_at == start.occurred_at
    assert current.run_timings["run"].completed_at == end.occurred_at
    legacy = current.model_copy(update={"run_timings": {}})
    original = store.snapshot_path.read_bytes()
    assert store.with_run_timings(legacy) == current
    assert not legacy.run_timings
    assert store.snapshot_path.read_bytes() == original


def test_old_snapshot_recovers_context_measurements_without_mutating_history(tmp_path):
    store = _store(tmp_path)
    for seq, tokens in enumerate([87320, None, 24863], 1):
        store.append(
            ProductEvent(
                event_id=f"event-{seq}",
                conversation_id="conversation-1",
                type="context_compaction.updated"
                if tokens is None
                else "message.completed",
                payload={
                    "message_id": str(seq),
                    "role": "assistant",
                    "status": "completed",
                    "context_usage": {"context_window": 128000, "tokens": tokens},
                },
            )
        )
    current = store.load_snapshot()
    assert [s.tokens for s in current.context_history] == [87320, None, 24863]
    legacy = json.loads(store.snapshot_path.read_text())
    del legacy["context_history"]
    store.snapshot_path.write_text(json.dumps(legacy))
    assert store.load_snapshot() == current
    assert json.loads(store.snapshot_path.read_text()) == legacy
    _, extended = store.append(
        ProductEvent(
            event_id="new",
            conversation_id="conversation-1",
            type="message.completed",
            payload={
                "message_id": "4",
                "context_usage": {"context_window": 128000, "tokens": 33000},
            },
        )
    )
    assert [s.tokens for s in extended.context_history] == [87320, None, 24863, 33000]
