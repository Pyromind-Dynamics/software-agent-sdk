from __future__ import annotations

import base64
import binascii
import json
import logging
import re
from datetime import datetime
from typing import Any, cast

from pyromind_runtime.domain.echomind_chat import CHAT_TOOLS
from pyromind_runtime.domain.events import HarnessEvent, HarnessEventType
from pyromind_runtime.domain.experiment_execution import ExecutionBinding
from pyromind_runtime.domain.snapshot import OperationActivity


logger = logging.getLogger(__name__)

_OMITTED_CONTENT_TEXT = "[Unsupported content omitted: invalid Pi content block.]"
_IMAGE_MIME_TYPE = re.compile(r"^image/[^;,\s]+$", re.IGNORECASE)


def translate_runner_event(frame: dict[str, Any]) -> tuple[HarnessEvent, ...]:
    kind = frame.get("kind")
    payload = frame.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    common = {
        "event_id": str(frame.get("eventId")),
        "session_id": str(frame.get("sessionId")),
        "run_id": str(frame.get("runId")),
        "turn_id": frame.get("turnId"),
        "task_id": frame.get("taskId"),
        "occurred_at": _occurred_at(frame.get("occurredAt")),
    }
    if kind == "execution.policy.updated":
        if not isinstance(payload.get("automatic_turns_suspended"), bool):
            raise ValueError("automatic_turns_suspended must be a boolean")
        return (
            HarnessEvent(
                **common,
                type="execution.policy.updated",
                payload={
                    "automatic_turns_suspended": payload["automatic_turns_suspended"],
                    "reason": payload.get("reason"),
                },
            ),
        )
    if kind == "subagent.workflow_modified":
        return (HarnessEvent(**common, type="workflow.modified", payload={}),)
    if kind in {"subagent.started", "subagent.progress", "subagent.finished"}:
        operation = {
            "operation_id": f"subagent:{common['run_id']}",
            "name": payload.get("label") or "Subagent",
            "category": "subagent",
            **({"details": payload["details"]} if "details" in payload else {}),
        }
        if payload.get("activity") is not None:
            operation["activity"] = OperationActivity.model_validate(
                payload["activity"]
            ).model_dump(mode="json")
        details = payload.get("details")
        child = details.get("subagent") if isinstance(details, dict) else None
        binding = child.get("execution") if isinstance(child, dict) else None
        if binding is not None:
            operation["execution"] = ExecutionBinding.model_validate(
                binding
            ).model_dump(mode="json")
        if kind == "subagent.started":
            return (
                HarnessEvent(**common, type="operation.started", payload=operation),
            )
        if kind == "subagent.progress":
            if isinstance(payload.get("result"), str):
                operation["output"] = [{"type": "text", "text": payload["result"]}]
            return (
                HarnessEvent(**common, type="operation.progress", payload=operation),
            )
        failed = payload.get("status") not in {"complete", "completed"}
        return (
            HarnessEvent(
                **common,
                type="operation.failed" if failed else "operation.completed",
                payload={
                    **operation,
                    "output": [
                        {
                            "type": "text",
                            "text": str(
                                payload.get("result") or payload.get("status") or ""
                            ),
                        }
                    ],
                    **(
                        {"error_code": "subagent_" + str(payload.get("status"))}
                        if failed
                        else {}
                    ),
                },
            ),
        )
    if kind == "agent.started":
        return (
            HarnessEvent(
                **common, type="status.changed", payload={"status": "running"}
            ),
        )
    if kind == "run.finished":
        outcome = payload.get("outcome")
        if not isinstance(outcome, dict):
            outcome = {}
        status = outcome.get("status")
        if status == "completed":
            return (
                HarnessEvent(
                    **common, type="status.changed", payload={"status": "idle"}
                ),
            )
        if status in {"cancelled", "suspended"}:
            return (
                HarnessEvent(
                    **common, type="status.changed", payload={"status": "paused"}
                ),
            )
        message = outcome.get("message")
        error_code = outcome.get("error_code")
        if status != "failed":
            error_code = "unknown_pi_outcome"
            message = f"Unknown Pi run outcome: {status!r}"
        return (
            HarnessEvent(
                **common,
                type="notice.raised",
                payload={
                    "severity": "error",
                    "code": str(error_code or "pi_runner_failed"),
                    "message": message
                    if isinstance(message, str)
                    else "Pi runner failed",
                },
            ),
            HarnessEvent(
                **{**common, "event_id": f"{common['event_id']}:status"},
                type="status.changed",
                payload={"status": "error"},
            ),
        )
    if not isinstance(kind, str):
        return ()
    event_type = {
        "context_compaction.updated": "context_compaction.updated",
        "message.started": "message.started",
        "message.delta": "message.delta",
        "message.completed": "message.completed",
        "tool.started": "operation.started",
        "tool.progress": "operation.progress",
        "tool.completed": "operation.completed",
        "tool.failed": "operation.failed",
        "usage.updated": "usage.updated",
    }.get(kind)
    if event_type is None:
        return ()
    if kind in {"message.started", "message.completed"}:
        payload = {**payload, "content": _content(payload.get("content"), kind=kind)}
    elif kind == "tool.started":
        payload = {
            "operation_id": tool_operation_id(payload, common["turn_id"]),
            "name": payload.get("tool_name") or "tool",
            "category": "tool",
            **(
                {"parent_operation_id": parent}
                if isinstance(parent := payload.get("parent_operation_id"), str)
                and parent
                else {}
            ),
            "arguments": payload.get("arguments", {}),
            "thought": [],
        }
    elif isinstance(kind, str) and kind.startswith("tool."):
        payload = {
            "operation_id": tool_operation_id(payload, common["turn_id"]),
            "name": payload.get("tool_name") or "tool",
            "output": _content(payload.get("content"), kind=kind),
            # Runner envelope only. Tool-supplied details never suppress a span.
            **(
                {"observed_tool": label}
                if kind in {"tool.completed", "tool.failed"}
                and isinstance(label := payload.get("observed_tool"), str)
                and 0 < len(label) <= 128
                else {}
            ),
            "details": payload.get("details")
            if isinstance(payload.get("details"), dict)
            or payload.get("details") is None
            else None,
            **(
                {"error_code": payload.get("error_code") or "tool_execution_failed"}
                if kind == "tool.failed"
                else {}
            ),
        }
    translated = HarnessEvent(
        **common,
        type=cast(HarnessEventType, event_type),
        payload=payload,
    )
    if kind == "tool.completed" and payload.get("name") == "update_plan":
        details = payload.get("details")
        if isinstance(details, dict) and isinstance(details.get("plan"), list):
            return (
                translated,
                HarnessEvent(
                    **{**common, "event_id": f"{common['event_id']}:plan"},
                    type="plan.updated",
                    payload={
                        "steps": details["plan"],
                        "explanation": details.get("explanation"),
                    },
                ),
            )
    return (translated,)


def tool_operation_id(payload: dict[str, Any], turn_id: Any) -> Any:
    call_id = payload.get("tool_call_id")
    name = payload.get("tool_name")
    if (
        isinstance(call_id, str)
        and isinstance(turn_id, str)
        and isinstance(name, str)
        and name in CHAT_TOOLS
    ):
        return "turn:" + json.dumps([turn_id, call_id], separators=(",", ":"))
    return call_id


def _content(value: Any, *, kind: str) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        if value is not None:
            _log_omitted(kind, "content_not_array", None)
        return []
    output: list[dict[str, Any]] = []
    for block in value:
        if not isinstance(block, dict):
            output.append(_omitted_content(kind, "block_not_object", None))
            continue
        block_type = block.get("type")
        if block_type == "text" and isinstance(block.get("text"), str):
            output.append({"type": "text", "text": block["text"]})
            continue
        if block_type == "image_url":
            url = block.get("url")
            if isinstance(url, str) and url:
                output.append({"type": "image_url", "url": url})
            else:
                output.append(_omitted_content(kind, "invalid_image_url", block_type))
            continue
        if block_type == "image":
            image_urls = block.get("image_urls")
            if isinstance(image_urls, (list, tuple)):
                if image_urls and all(
                    isinstance(url, str) and bool(url) for url in image_urls
                ):
                    output.append({"type": "image", "image_urls": list(image_urls)})
                else:
                    output.append(
                        _omitted_content(kind, "invalid_image_urls", block_type)
                    )
                continue
            data = block.get("data")
            mime_type = block.get("mime_type")
            if not isinstance(mime_type, str):
                mime_type = block.get("mimeType")
            if (
                isinstance(data, str)
                and data
                and isinstance(mime_type, str)
                and _IMAGE_MIME_TYPE.fullmatch(mime_type)
                and _is_base64(data)
            ):
                output.append(
                    {
                        "type": "image",
                        "image_urls": [f"data:{mime_type};base64,{data}"],
                    }
                )
            else:
                output.append(
                    _omitted_content(kind, "invalid_inline_image", block_type)
                )
            continue
        output.append(_omitted_content(kind, "unsupported_block_type", block_type))
    return output


def _is_base64(value: str) -> bool:
    try:
        base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return False
    return True


def _omitted_content(kind: str, reason: str, block_type: Any) -> dict[str, str]:
    _log_omitted(kind, reason, block_type)
    return {"type": "text", "text": _OMITTED_CONTENT_TEXT}


def _log_omitted(kind: str, reason: str, block_type: Any) -> None:
    safe_type = block_type if isinstance(block_type, str) else type(block_type).__name__
    logger.warning(
        "pi.content_omitted event_kind=%s block_type=%s reason=%s",
        kind,
        safe_type,
        reason,
    )


def _occurred_at(value: Any) -> datetime:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.now().astimezone()
