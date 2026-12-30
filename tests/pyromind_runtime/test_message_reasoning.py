from pathlib import Path

import pytest
from pydantic import JsonValue, ValidationError

from pyromind_runtime.application.event_projection import ProductEventProjector
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.events import HarnessEvent, HarnessEventType
from pyromind_runtime.domain.snapshot import ConversationSnapshot, TimelineMessage
from pyromind_runtime.infrastructure.file_product_store import FileProductStore


@pytest.fixture
def store(tmp_path: Path) -> FileProductStore:
    store = FileProductStore(tmp_path)
    store.create(
        ConversationSnapshot(conversation_id="c", capabilities=HarnessCapabilities()),
        user_id="u",
    )
    return store


def _append(
    store: FileProductStore, kind: HarnessEventType, **fields: JsonValue
) -> TimelineMessage:
    event = ProductEventProjector().project(
        "c",
        HarnessEvent(session_id="s", type=kind, payload={"message_id": "m", **fields}),
    )
    assert event is not None
    _, snapshot = store.append(event)
    (message,) = snapshot.timeline
    assert isinstance(message, TimelineMessage)
    return message


@pytest.mark.parametrize(
    ("completion", "expected"),
    [({}, "one two"), ({"reasoning": "final"}, "final"), ({"reasoning": ""}, None)],
)
def test_assistant_reasoning_stays_separate_through_replay(
    store: FileProductStore, completion: dict[str, JsonValue], expected: str | None
) -> None:
    first = _append(store, "message.delta", text="", reasoning_delta="one")
    assert first.reasoning == "one" and first.content == ()
    _append(store, "message.delta", text="answer")
    partial = _append(store, "message.delta", text="", reasoning_delta=" two")
    assert partial.reasoning == "one two"
    assert partial.content == (TextContent(text="answer"),)
    message = _append(store, "message.completed", role="assistant", **completion)
    assert message.reasoning == expected
    assert message.content == partial.content
    assert ("reasoning" in message.model_dump()) == (expected is not None)
    store.snapshot_path.unlink()
    assert store.load_snapshot().timeline == (message,)


@pytest.mark.parametrize("role", ["user", "system"])
def test_non_assistant_messages_keep_the_legacy_contract(
    store: FileProductStore, role: str
) -> None:
    original = _append(store, "message.started", role=role)
    assert "reasoning" not in original.model_dump()
    partial = _append(store, "message.delta", text="", reasoning_delta="one")
    assert partial == original
    final = _append(store, "message.completed", role=role, reasoning="final")
    assert "reasoning" not in final.model_dump()
    with pytest.raises(ValidationError, match="Only assistant messages"):
        TimelineMessage.model_validate({**final.model_dump(), "reasoning": "one"})
