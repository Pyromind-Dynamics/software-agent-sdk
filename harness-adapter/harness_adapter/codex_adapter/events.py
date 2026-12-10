from __future__ import annotations

import json
from dataclasses import dataclass, field
from uuid import uuid4

from harness_adapter.codex_adapter.presentation import PublicReply
from harness_adapter.codex_adapter.rpc import RpcObject
from pyromind_runtime.domain.events import HarnessEvent, HarnessEventType


_TOOL_ITEMS = frozenset(
    {
        "commandExecution",
        "fileChange",
        "mcpToolCall",
        "dynamicToolCall",
        "webSearch",
        "imageView",
        "collabAgentToolCall",
    }
)
_OUTPUT_CHARS = 64000


@dataclass(slots=True)
class CodexEvents:
    session_id: str
    thread_id: str
    run_id: str | None = None
    turn_id: str | None = None
    message_text: dict[str, str] = field(default_factory=dict)
    public_marker: str | None = None
    public_field: str = "project_reply"
    public_replies: dict[str, PublicReply] = field(default_factory=dict)
    message_phases: dict[str, str] = field(default_factory=dict)

    def event(
        self,
        kind: HarnessEventType,
        payload: RpcObject,
        source: str | None = None,
    ) -> HarnessEvent:
        identity = source or uuid4().hex
        return HarnessEvent(
            event_id=f"{self.session_id}:{self.thread_id}:{identity}",
            session_id=self.session_id,
            run_id=self.run_id,
            turn_id=self.turn_id,
            source_event_id=source,
            type=kind,
            payload=payload,
        )

    def translate(self, method: str, params: RpcObject) -> tuple[HarnessEvent, ...]:
        if params.get("threadId") != self.thread_id:
            return ()
        if method == "turn/started":
            self.turn_id = str(params["turn"]["id"])
            return (
                self.event(
                    "status.changed", {"status": "running"}, f"{self.turn_id}:started"
                ),
            )
        if method in {"item/started", "item/completed"}:
            return self._item(method, params["item"])
        if method == "item/agentMessage/delta":
            item_id = str(params["itemId"])
            delta = params.get("delta")
            if not isinstance(delta, str):
                return ()
            self.message_text[item_id] = (self.message_text.get(item_id, "") + delta)[
                -_OUTPUT_CHARS:
            ]
            payload: RpcObject = {"message_id": item_id, "text": delta}
            if (
                self.public_marker is not None
                and self.message_phases.get(item_id) != "commentary"
            ):
                reply = self.public_replies.setdefault(
                    item_id, PublicReply(self.public_marker)
                )
                visible = reply.delta(delta)
                if visible:
                    payload[self.public_field + "_delta"] = visible
            return (self.event("message.delta", payload),)
        if method == "item/commandExecution/outputDelta":
            return (
                self.event(
                    "operation.progress",
                    {
                        "operation_id": str(params["itemId"]),
                        "output": _text(str(params.get("delta", ""))[-_OUTPUT_CHARS:]),
                    },
                ),
            )
        if method == "thread/tokenUsage/updated":
            usage = params.get("tokenUsage", {}).get("total", {})
            return (
                self.event(
                    "usage.updated",
                    {
                        "input_tokens": usage.get("inputTokens", 0),
                        "output_tokens": usage.get("outputTokens", 0),
                        "cached_tokens": usage.get("cachedInputTokens", 0),
                    },
                ),
            )
        if method == "thread/compacted":
            return (self.event("context_compaction.updated", {"status": "completed"}),)
        return ()

    def _item(self, method: str, item: RpcObject) -> tuple[HarnessEvent, ...]:
        item_id = str(item["id"])
        completed = method == "item/completed"
        source = f"{self.turn_id}:{item_id}:{method}"
        kind = item.get("type")
        if kind == "agentMessage":
            self.message_phases[item_id] = str(
                item.get("phase", self.message_phases.get(item_id, ""))
            )
            text = item.get("text", self.message_text.get(item_id, ""))
            if not isinstance(text, str):
                text = ""
            payload = {
                "message_id": item_id,
                "role": "assistant",
                "content": _text(text),
            }
            if completed:
                self.message_text.pop(item_id, None)
                phase = self.message_phases.pop(item_id, "")
                if self.public_marker is not None and phase != "commentary":
                    reply = self.public_replies.pop(
                        item_id, PublicReply(self.public_marker)
                    )
                    payload[self.public_field] = reply.completed(text)
            return (
                self.event(
                    "message.completed" if completed else "message.started",
                    payload,
                    source,
                ),
            )
        if kind == "contextCompaction":
            return (
                self.event(
                    "context_compaction.updated",
                    {"status": "completed" if completed else "started"},
                    source,
                ),
            )
        if kind not in _TOOL_ITEMS:
            return ()
        payload: RpcObject = {
            "operation_id": item_id,
            "name": str(
                item.get("tool")
                or {
                    "commandExecution": "terminal",
                    "fileChange": "edit",
                    "webSearch": "web_search",
                    "imageView": "view_image",
                    "collabAgentToolCall": "subagent",
                }.get(str(kind), "tool")
            ),
            "category": "tool",
        }
        if not completed:
            if kind == "commandExecution":
                payload["arguments"] = {
                    "command": item.get("command"),
                    "cwd": item.get("cwd"),
                }
            elif kind == "dynamicToolCall":
                payload["arguments"] = item.get("arguments", {})
            return (self.event("operation.started", payload, source),)
        failed = (
            item.get("success") is False
            or item.get("status") in {"failed", "declined"}
            or (item.get("exitCode") not in (None, 0))
        )
        output = item.get("aggregatedOutput", "")
        if isinstance(output, str):
            payload["output"] = _text(output[-_OUTPUT_CHARS:])
        if kind == "dynamicToolCall":
            texts = [
                value["text"]
                for value in item.get("contentItems") or []
                if value.get("type") == "inputText"
                and isinstance(value.get("text"), str)
            ]
            payload["output"] = _text("\n".join(texts)[-_OUTPUT_CHARS:])
            if len(texts) == 1:
                try:
                    result = json.loads(texts[0])
                except ValueError:
                    result = None
                if isinstance(result, dict):
                    payload["details"] = result.get("details", {})
        return (
            self.event(
                "operation.failed" if failed else "operation.completed",
                payload,
                source,
            ),
        )


def _text(value: str) -> list[RpcObject]:
    return [{"type": "text", "text": value}] if value else []
