"""Subagent lifecycle is a generic product operation, regardless of harness."""

import pytest

from harness_adapter.pi_adapter.event_translator import translate_runner_event
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.ports.harness import SessionSpec

from .fake_adapter import FakeAdapter


@pytest.mark.parametrize("label", ["pi", "other-harness", "future-harness"])
async def test_generic_subagent_operation_holds_session_and_checkpoint(tmp_path, label):
    runtime = ConversationRuntime(tmp_path, FakeAdapter(), idle_eviction_seconds=3600)
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(conversation_id=label, user_id="42", workspace_root=str(tmp_path)),
        context,
    )
    store = runtime._store(label)
    store.append(
        ProductEvent(
            conversation_id=label,
            type="operation.started",
            payload={"operation_id": "child", "name": "search", "category": "subagent"},
        )
    )
    active = runtime._active[label]
    assert not runtime._is_releasable(active)
    with pytest.raises(ProductRuntimeError, match="idle"):
        runtime._require_checkpoint_safe(store.load_snapshot())
    store.append(
        ProductEvent(
            conversation_id=label,
            type="operation.completed",
            payload={"operation_id": "child", "output": []},
        )
    )
    assert runtime._is_releasable(active)
    runtime._require_checkpoint_safe(store.load_snapshot())
    await runtime.close()


def test_child_lifecycle_never_changes_parent_status():
    frame = {
        "eventId": "child:start",
        "sessionId": "parent",
        "runId": "child",
        "kind": "subagent.started",
        "payload": {"label": "search"},
    }
    (started,) = translate_runner_event(frame)
    assert started.type == "operation.started"
    assert started.payload["category"] == "subagent"
    (completed,) = translate_runner_event(
        {**frame, "kind": "subagent.finished", "payload": {"status": "complete"}}
    )
    assert completed.type == "operation.completed"
    assert completed.payload["operation_id"] == started.payload["operation_id"]
    (interrupted,) = translate_runner_event(
        {**frame, "kind": "subagent.finished", "payload": {"status": "interrupted"}}
    )
    assert interrupted.type == "operation.failed"


async def test_initial_child_queue_state_is_retained_on_snapshot_reload(tmp_path):
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="parent", user_id="42", workspace_root=str(tmp_path)
        ),
        context,
    )
    store = runtime._store("parent")
    details = {"subagent": {"version": 1, "role": "search", "status": "queued"}}
    (started,) = translate_runner_event(
        {
            "eventId": "child:start",
            "sessionId": "parent",
            "runId": "child",
            "kind": "subagent.started",
            "payload": {"label": "search", "details": details},
        }
    )
    store.append(
        ProductEvent(
            conversation_id="parent", type="operation.started", payload=started.payload
        )
    )
    operation = store.load_snapshot().timeline[-1]
    assert operation.kind == "operation"
    assert operation.details == details
    await runtime.close()


async def test_delegated_tool_keeps_parent_in_replayed_timeline(tmp_path):
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    context = RequestContext(user_id="42")
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id="scope", user_id="42", workspace_root=str(tmp_path)
            ),
            context,
        )
        store = runtime._store("scope")
        for call, parent in (("outer", None), ("inner", "outer")):
            (event,) = translate_runner_event(
                {
                    "eventId": call,
                    "sessionId": "scope",
                    "runId": "run",
                    "kind": "tool.started",
                    "payload": {
                        "tool_name": "delegate" if not parent else "probe",
                        "tool_call_id": call,
                        "parent_operation_id": parent,
                    },
                }
            )
            assert event.type == "operation.started"
            store.append(
                ProductEvent(
                    conversation_id="scope", type=event.type, payload=event.payload
                )
            )
        outer, inner = store.load_snapshot().timeline[-2:]
        assert outer.kind == "operation"
        assert inner.kind == "operation"
        assert "parent_operation_id" not in outer.model_dump()
        assert inner.parent_operation_id == outer.item_id
    finally:
        await runtime.close()
