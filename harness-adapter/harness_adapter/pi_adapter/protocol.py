from __future__ import annotations

import json
from typing import Any

from pyromind_runtime.domain.experiment_plans import PLAN_DOCUMENT_MAX_BYTES


PROTOCOL_VERSION = 2
MAX_FRAME_BYTES = 1024 * 1024
# JSON text embedded in an RPC string can double in size when escaped.
MAX_PLAN_FRAME_BYTES = 2 * PLAN_DOCUMENT_MAX_BYTES + MAX_FRAME_BYTES
PLAN_NOTIFICATION_KINDS = ("project_start", "project_continue", "preparation_review")
_PLAN_TOOLS = (
    "set_preparation_plan",
    "set_iteration_plan",
    "record_plan_task",
    "plan_validate",
)


class SandboxEndpointError(ValueError):
    code: str


class SandboxAuthorizationRequired(SandboxEndpointError):
    """Sandbox access requires a new authenticated request."""

    code = "sandbox_authorization_required"


class FixedActorUnavailable(SandboxEndpointError):
    code = "fixed_actor_unavailable"


class PiProtocolError(RuntimeError):
    pass


def _is_plan_frame(frame: dict[str, Any]) -> bool:
    match frame:
        case {"type": "request", "method": "workflow.plan_write.validate"}:
            return True
        case {
            "type": "request",
            "method": "notify",
            "params": {"details": {"kind": kind}},
        }:
            return kind in PLAN_NOTIFICATION_KINDS
        case {
            "type": "request",
            "method": "tool.execute",
            "params": {"tool_name": name},
        }:
            return name in _PLAN_TOOLS
        case {"type": "pi.event", "payload": {"tool_name": name}}:
            return name in _PLAN_TOOLS
    return False


def encode_frame(frame: dict[str, Any]) -> bytes:
    data = json.dumps(frame, ensure_ascii=False, separators=(",", ":")).encode()
    if len(data) > (MAX_PLAN_FRAME_BYTES if _is_plan_frame(frame) else MAX_FRAME_BYTES):
        raise PiProtocolError("JSONL frame exceeds size limit")
    return data + b"\n"


def decode_frame(line: bytes) -> dict[str, Any]:
    if len(line) > MAX_PLAN_FRAME_BYTES:
        raise PiProtocolError("JSONL frame exceeds size limit")
    try:
        value = json.loads(line)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        if len(line) > MAX_FRAME_BYTES:
            raise PiProtocolError("JSONL frame exceeds size limit") from exc
        raise PiProtocolError("invalid JSONL frame") from exc
    if not isinstance(value, dict):
        raise PiProtocolError("JSONL frame must be an object")
    if len(line) > MAX_FRAME_BYTES and not _is_plan_frame(value):
        raise PiProtocolError("JSONL frame exceeds size limit")
    if value.get("protocolVersion") != PROTOCOL_VERSION:
        raise PiProtocolError("unsupported protocol version")
    if value.get("type") not in {"request", "response", "pi.event"}:
        raise PiProtocolError("unknown JSONL frame type")
    return value
