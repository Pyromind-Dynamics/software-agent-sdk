"""Translate middleware notifications for already registered platform Eval runs."""

import base64
import json
import zlib
from typing import Protocol

from pyromind_agent_server.kafka_bus.message_event import MessageEvent
from pyromind_common.platform.inspection import format_workflow_errors
from pyromind_common.sdk.utils.redact import redact_text_secrets


class EvaluationEventSink(Protocol):
    def add_event(
        self,
        *,
        route: str,
        workflow_id: str,
        owner: str,
        message_id: str,
        node: str | None,
        payload: dict,
        task_id: str | None = None,
    ) -> bool: ...


_sink: EvaluationEventSink | None = None
MAX_DECODED_FIELD_BYTES = 1 << 20
MAX_WORKFLOW_ERROR_CHARS = 16000


def set_evaluation_event_sink(sink: EvaluationEventSink | None) -> None:
    global _sink
    _sink = sink


def unpack_field(field: object) -> object | None:
    if not isinstance(field, dict) or field.get("encoding") != "gzip+base64":
        return None
    limit = MAX_DECODED_FIELD_BYTES
    payload = field.get("payload")
    if not isinstance(payload, str) or len(payload) > limit:
        return None
    try:
        codec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        text = codec.decompress(base64.b64decode(payload, validate=True), limit)
        if not codec.eof or codec.unused_data:
            return None
        decoded = text.decode()
        try:
            return json.loads(decoded)
        except ValueError:
            return decoded
    except (ValueError, zlib.error):
        return None


def summarize_workflow_errors(data: dict) -> str | None:
    def error_text(error: object) -> str | None:
        decoded = unpack_field(error)
        text = format_workflow_errors(decoded if decoded is not None else error)
        return redact_text_secrets(text) if text else None

    nodes = data.get("nodes")
    workflow_error = error_text(data.get("error"))
    if not isinstance(nodes, list):
        return workflow_error[:MAX_WORKFLOW_ERROR_CHARS] if workflow_error else None

    entries = [f"Workflow: {workflow_error[:500]}"] if workflow_error else []
    remaining = MAX_WORKFLOW_ERROR_CHARS - sum(map(len, entries))
    for node in nodes:
        if remaining <= 0:
            break
        if isinstance(node, dict) and (error := error_text(node.get("error"))):
            line = f"Node {node.get('node_code', '?')}: {error}"
            entries.append(line[:remaining])
            remaining -= len(line) + 1
    return "\n".join(entries)[:MAX_WORKFLOW_ERROR_CHARS] or None


def record_evaluation_event(event: MessageEvent) -> bool:
    if _sink is None or not isinstance(event.data, dict) or not event.message_id:
        return False
    if event.event_type not in {
        "training_node_status_changed",
        "training_task_status_changed",
    }:
        return False
    data = event.data
    task_id = event.task_id or data.get("task_id")
    workflow = data.get("workflow_id") or task_id
    owner = event.user_id or data.get("user_id")
    if not workflow or not owner or not event.cluster:
        return False
    route = event.cluster
    if "#" not in route and event.env in {"pre", "pre2"}:
        route += "#" + event.env
    node = None
    if event.event_type == "training_node_status_changed":
        node = data.get("node_code")
        if not isinstance(node, str):
            return False
        nested = data.get("node")
        if isinstance(nested, dict):
            data = nested
        elif data.get("node_status"):
            data = {**data, "status": data["node_status"]}
    detail = {"status": data.get("status"), "finished_at": data.get("finished_at")}
    outputs = unpack_field(data.get("outputs"))
    if isinstance(outputs, list):
        detail["outputs"] = [
            {
                k: v
                for k, v in item.items()
                if k in {"name", "value", "truncated", "size_bytes"}
            }
            for item in outputs
            if isinstance(item, dict)
        ]
    if error := summarize_workflow_errors(data):
        detail["error"] = error
    return _sink.add_event(
        route=route,
        workflow_id=str(workflow),
        owner=str(owner),
        message_id=event.message_id,
        node=node,
        payload=detail,
        task_id=str(task_id) if task_id else None,
    )
