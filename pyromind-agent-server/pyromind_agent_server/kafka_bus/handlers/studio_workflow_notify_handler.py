import base64
import json
import zlib
from enum import StrEnum
from time import time_ns

from pyromind_sdk.client.models import StudioTaskStatus

from pyromind_agent_server.kafka_bus.evaluation_events import (
    MAX_DECODED_FIELD_BYTES,
    MAX_WORKFLOW_ERROR_CHARS,
    record_evaluation_event,
    summarize_workflow_errors,
    unpack_field,
)
from pyromind_agent_server.kafka_bus.kafka_handler import MessageHandler
from pyromind_agent_server.kafka_bus.kafka_topic import KafkaTopic
from pyromind_agent_server.kafka_bus.message_event import MessageEvent
from pyromind_agent_server.workflow_status import (
    dispatch_workflow_status as deliver_workflow_status,
)
from pyromind_common.platform.inspection import format_workflow_errors
from pyromind_common.sdk.logger import get_logger
from pyromind_common.sdk.utils import env_util
from pyromind_common.sdk.utils.env_util import get_pod_name
from pyromind_common.sdk.utils.redact import redact_text_secrets
from pyromind_runtime.domain.task_correlation import (
    TaskCorrelation,
    WorkflowCallbackReceipt,
    parse_task_correlation,
    task_correlation_reference_signature,
)


logger = get_logger(__name__)

# Outcomes that mean "this pod should ignore the message" under Kafka broadcast
# (unique group_id per pod). Do not raise — Kafka must not retry/DLQ these.
_BROADCAST_SKIP_OUTCOMES = frozenset(
    {
        "unknown_conversation",  # conversation not loaded on this pod
        "unknown_task",  # no conversation_id to route with
        "duplicate_terminal",
        "ignored_non_terminal",
        "resolved_blocked",
    }
)
_TERMINAL_STUDIO_STATUSES = frozenset(
    {
        StudioTaskStatus.FAILED,
        StudioTaskStatus.SUCCEEDED,
        StudioTaskStatus.ERROR,
        StudioTaskStatus.TERMINATED,
    }
)


class TrainingTaskEventType(StrEnum):
    """Training task event type enumeration"""

    TRAINING_TASK_STATUS_CHANGED = "training_task_status_changed"
    TRAINING_NODE_STATUS_CHANGED = "training_node_status_changed"


class StudioWorkflowNotifyHandler(MessageHandler):
    def topic(self) -> str:
        return KafkaTopic.WORKFLOW_MONITOR.resolve()

    def group_id(self) -> str:
        # Per-pod group → every pod receives every message (broadcast).
        # Only the pod that holds the conversation will deliver; others skip.
        # kafka广播，区分集群
        return get_pod_name() + "-" + env_util.get_env_value()

    async def handle(self, event: MessageEvent):
        """处理 Studio 工作流状态通知。

        多 Pod 广播时，每个 Pod 都会收到同一条 Kafka 消息。如果当前 Pod
        没有对应会话，``deliver_workflow_status`` 返回 ``unknown_conversation``，
        直接结束处理，不重试，也不进入死信队列。

        新版信封在顶层携带 task_id 和 out_id，状态和错误保存在 data。
        旧版嵌套位置仍可用于重放。

        只处理 Agent 的任务地址和签名引用。
        """
        received_at_ms = time_ns() // 1_000_000
        if record_evaluation_event(event):
            return
        if event.event_type != TrainingTaskEventType.TRAINING_TASK_STATUS_CHANGED:
            return

        message_data = event.data
        logger.info(
            "Kafka workflow notify received: message_id=%s event_type=%s",
            event.message_id,
            event.event_type,
        )

        if not isinstance(message_data, dict):
            return
        status = _get_task_status(message_data.get("status"))
        if status is None:
            return

        raw_task_id = message_data.get("task_id", event.task_id)
        if event.task_id is not None and str(event.task_id) != str(raw_task_id):
            return
        if raw_task_id is None or str(raw_task_id).strip() == "":
            logger.warning(
                "Skip workflow notify: missing task_id message_id=%s",
                event.message_id,
            )
            return
        task_id = str(raw_task_id)

        out_id = message_data.get("out_id", event.out_id)
        if event.out_id is not None and event.out_id != out_id:
            return
        correlation = parse_task_correlation(out_id)
        if correlation is None and task_correlation_reference_signature(out_id) is None:
            logger.info(
                "Skip workflow notify: missing or non-agent out_id "
                "task_id=%s message_id=%s",
                task_id,
                event.message_id,
            )
            return
        if (
            isinstance(correlation, TaskCorrelation)
            and status not in _TERMINAL_STUDIO_STATUSES
            and correlation.signature is None
            and not (
                correlation.type == "main"
                and correlation.task_kind.startswith("echomind_")
            )
        ):
            return

        error_log = summarize_workflow_errors(message_data) or _decode_error_msg(
            message_data.get("error_msg")
        )
        receipt = (
            WorkflowCallbackReceipt(
                message_id=event.message_id,
                topic=event.topic,
                received_at_ms=received_at_ms,
            )
            if event.message_id
            and status
            in {
                StudioTaskStatus.FAILED,
                StudioTaskStatus.ERROR,
                StudioTaskStatus.TERMINATED,
            }
            else None
        )

        routing = (
            {"out_id": out_id}
            if correlation is None
            else {
                "conversation_id": correlation.conversation_id,
                "from_workflow_debug": correlation.task_kind == "workflow_debug",
                "correlation": correlation,
            }
        )
        name = event.workflow_name or message_data.get("workflow_name")
        if isinstance(name, str) and name.strip():
            routing["workflow_name"] = name.strip()
        result = await deliver_workflow_status(
            task_id=task_id,
            status=(
                StudioTaskStatus.PENDING.value
                if status == StudioTaskStatus.NEW
                else status.value
            ),
            error_log=error_log,
            auto_run=True,
            trusted_platform=True,
            **routing,
            **({"callback_receipt": receipt} if receipt else {}),
        )

        # Broadcast: other pods normally hit unknown_conversation — that is OK.
        if result.outcome in _BROADCAST_SKIP_OUTCOMES:
            logger.info(
                "Skip workflow notify on this pod: outcome=%s task_id=%s "
                "conversation_id=%s",
                result.outcome,
                task_id,
                result.conversation_id,
            )
            return

        if result.outcome != "delivered_async":
            logger.warning(
                "Unexpected workflow notify outcome=%s task_id=%s conversation_id=%s",
                result.outcome,
                task_id,
                result.conversation_id,
            )


def _parse_out_id(out_id: object | None) -> tuple[str | None, bool]:
    correlation = parse_task_correlation(out_id)
    if correlation is None:
        return None, False
    return correlation.conversation_id, correlation.task_kind == "workflow_debug"


def _parse_conversation_id_from_out_id(out_id: object | None) -> str | None:
    """Return bare conversation id from task out_id, or None if missing."""
    conversation_id, _ = _parse_out_id(out_id)
    return conversation_id


def _get_task_status(task_status_value):
    if task_status_value is None:
        return None
    raw_status = str(task_status_value).strip().lower()
    for status in StudioTaskStatus:
        if raw_status in {status.value.lower(), status.name.lower()}:
            return status
    return None


def _decode_error_msg(raw: object | None) -> str | None:
    """Decode error_msg from Kafka (base64+zlib compressed JSON).

    The middleware compresses error logs via zlib+base64 before sending.
    Format: {"node_code": ["line1", "line2", ...], ...}
    Returns a human-readable string, or None if empty/undecodable.
    """
    if isinstance(raw, dict):
        text = format_workflow_errors(unpack_field(raw))
        return redact_text_secrets(text)[:MAX_WORKFLOW_ERROR_CHARS] if text else None
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if not raw or len(raw) > MAX_DECODED_FIELD_BYTES:
        return None

    try:
        codec = zlib.decompressobj()
        decoded = codec.decompress(base64.b64decode(raw), MAX_DECODED_FIELD_BYTES)
        if not codec.eof or codec.unused_data:
            return None
        data = json.loads(decoded)
    except (ValueError, zlib.error):
        return redact_text_secrets(raw)[:MAX_WORKFLOW_ERROR_CHARS]
    if not isinstance(data, dict) or not data:
        return None
    parts: list[str] = []
    for node_code, lines in data.items():
        parts.append(f"--- {node_code} ---")
        parts.extend(map(str, lines[-50:] if isinstance(lines, list) else [lines]))
    return redact_text_secrets("\n".join(parts))[:MAX_WORKFLOW_ERROR_CHARS]
