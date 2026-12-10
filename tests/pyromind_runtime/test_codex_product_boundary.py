from unittest.mock import AsyncMock

import pytest

from harness_adapter.codex_adapter.events import CodexEvents
from harness_adapter.codex_adapter.product_tools import ProductHooks, ProductTools
from harness_adapter.codex_adapter.workspace import initialize
from pyromind_common.sdk.workspace.local import LocalWorkspace
from pyromind_runtime.application.event_projection import ProductEventProjector
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.harness import SessionSpec


def test_native_usage_survives_the_product_store_projection(tmp_path):
    store = FileProductStore(tmp_path)
    store.create(
        ConversationSnapshot(
            conversation_id="conversation", capabilities=HarnessCapabilities()
        ),
        user_id="42",
    )
    event = CodexEvents("conversation", "thread").translate(
        "thread/tokenUsage/updated",
        {
            "threadId": "thread",
            "tokenUsage": {
                "total": {
                    "inputTokens": 1200,
                    "cachedInputTokens": 900,
                    "outputTokens": 100,
                }
            },
        },
    )[0]
    projected = ProductEventProjector().project("conversation", event)
    assert projected is not None
    store.append(projected)
    usage = store.load_snapshot().usage
    assert (usage.input_tokens, usage.cached_tokens, usage.output_tokens) == (
        1200,
        900,
        100,
    )


def test_public_reply_projection_handles_split_marker_and_reasoning():
    events = CodexEvents("conversation", "thread", public_marker="[[echomind:reply]]")
    params = {"threadId": "thread", "itemId": "reply"}
    item = {"id": "reply", "type": "agentMessage", "phase": "final_answer"}
    events.translate("item/started", {**params, "item": item})
    visible = []
    for delta in ("[[echomind:", "reply]]已完成", "<thi", "nk>private"):
        event = events.translate("item/agentMessage/delta", {**params, "delta": delta})[
            0
        ]
        visible.append(event.payload.get("project_reply_delta", ""))
    assert "".join(visible) == "已完成"
    completed = events.translate(
        "item/completed",
        {**params, "item": {**item, "text": "[[echomind:reply]]已完成<think>private"}},
    )[0]
    assert completed.payload["project_reply"] is None


def test_commentary_is_not_projected_as_a_public_reply():
    events = CodexEvents("conversation", "thread", public_marker="[[echomind:reply]]")
    params = {"threadId": "thread", "itemId": "commentary"}
    item = {"id": "commentary", "type": "agentMessage", "phase": "commentary"}
    events.translate("item/started", {**params, "item": item})
    delta = events.translate(
        "item/agentMessage/delta", {**params, "delta": "[[echomind:reply]]working"}
    )[0]
    assert "project_reply_delta" not in delta.payload
    completed = events.translate("item/completed", {**params, "item": item})[0]
    assert "project_reply" not in completed.payload


def test_native_business_result_keeps_shared_details():
    events = CodexEvents("conversation", "thread")
    params = {
        "threadId": "thread",
        "item": {
            "id": "validation",
            "type": "dynamicToolCall",
            "tool": "validate_workflow_dsl",
            "arguments": {"dsl_path": "public_data/workflow_canvas/workflow.py"},
            "success": True,
            "contentItems": [
                {"type": "inputText", "text": '{"details":{"valid":true}}'}
            ],
        },
    }
    started = events.translate("item/started", params)[0]
    completed = events.translate("item/completed", params)[0]
    assert started.payload["arguments"] == params["item"]["arguments"]
    assert completed.payload["details"] == {"valid": True}


async def test_preparation_writes_use_the_revision_captured_for_the_turn(tmp_path):
    hook = AsyncMock(return_value={"status": "reviewable"})
    revision = AsyncMock(return_value=3)
    tools = ProductTools(ProductHooks(preparation=hook, revision=revision))
    spec = SessionSpec(
        conversation_id="c",
        workspace_root=str(tmp_path),
        user_id="42",
        profile_id="echomind",
        tool_allowlist=("set_preparation_plan",),
    )
    context = await tools.turn_context(
        spec, RequestContext(user_id="42", profile_id="echomind")
    )
    revision.return_value = 4
    await tools.execute(spec, context, "set_preparation_plan", {"plan": {}})
    assert hook.await_args is not None
    assert hook.await_args.args[-1].preparation_revision == 3
    assert revision.await_count == 1


async def test_workspace_initialization_preserves_existing_and_rejects_symlinks(
    tmp_path,
):
    root = tmp_path / "conversation"
    root.mkdir()
    workspace = LocalWorkspace(working_dir=str(root))
    await initialize(workspace, "public_data/plan.json", "原始计划")
    await initialize(workspace, "public_data/plan.json", "替换内容")
    assert (root / "public_data/plan.json").read_text() == "原始计划"
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "public_data/escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        await initialize(workspace, "public_data/escape/plan.json", "invalid")
    assert not (outside / "plan.json").exists()
