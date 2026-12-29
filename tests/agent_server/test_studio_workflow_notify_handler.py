import base64
import json
import zlib
from typing import Any

import pytest

from pyromind_agent_server.kafka_bus.handlers import (
    studio_workflow_notify_handler as handler_module,
)
from pyromind_agent_server.kafka_bus.handlers.studio_workflow_notify_handler import (
    StudioWorkflowNotifyHandler,
    TrainingTaskEventType,
)
from pyromind_agent_server.kafka_bus.message_event import MessageEvent
from pyromind_agent_server.workflow_status import WorkflowCallbackResult
from pyromind_runtime.domain.task_correlation import TaskCorrelation


@pytest.mark.asyncio
async def test_terminal_notification_uses_generic_workflow_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_deliver(**kwargs: Any) -> WorkflowCallbackResult:
        captured.update(kwargs)
        return WorkflowCallbackResult(
            outcome="delivered_async",
            task_id="clean-task-1",
            normalized_status="Succeeded",
            conversation_id="550e8400-e29b-41d4-a716-446655440000",
        )

    monkeypatch.setattr(
        handler_module,
        "deliver_workflow_status",
        fake_deliver,
    )

    await StudioWorkflowNotifyHandler().handle(
        MessageEvent(
            event_type=TrainingTaskEventType.TRAINING_TASK_STATUS_CHANGED,
            message_id="message-1",
            data={
                "task_id": "clean-task-1",
                "status": "Succeeded",
                "error_msg": None,
                "out_id": TaskCorrelation(
                    conversation_id="550e8400-e29b-41d4-a716-446655440000",
                    task_kind="workflow_run",
                ).to_out_id(),
            },
        )
    )

    assert captured == {
        "task_id": "clean-task-1",
        "status": "Succeeded",
        "error_log": None,
        "conversation_id": "550e8400e29b41d4a716446655440000",
        "auto_run": True,
        "from_workflow_debug": False,
        "correlation": TaskCorrelation(
            conversation_id="550e8400e29b41d4a716446655440000", task_kind="workflow_run"
        ),
        "trusted_platform": True,
    }


@pytest.mark.asyncio
async def test_debug_out_id_passes_from_workflow_debug(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_deliver(**kwargs: Any) -> WorkflowCallbackResult:
        captured.update(kwargs)
        return WorkflowCallbackResult(
            outcome="delivered_async",
            task_id="debug-task-1",
            normalized_status="Failed",
            conversation_id="550e8400-e29b-41d4-a716-446655440000",
        )

    monkeypatch.setattr(
        handler_module,
        "deliver_workflow_status",
        fake_deliver,
    )

    await StudioWorkflowNotifyHandler().handle(
        MessageEvent(
            event_type=TrainingTaskEventType.TRAINING_TASK_STATUS_CHANGED,
            message_id="message-debug-1",
            data={
                "task_id": "debug-task-1",
                "status": "Failed",
                "error_msg": "node boom",
                "out_id": TaskCorrelation(
                    conversation_id="550e8400-e29b-41d4-a716-446655440000",
                    task_kind="workflow_debug",
                ).to_out_id(),
            },
        )
    )

    receipt = captured.pop("callback_receipt")
    assert receipt.message_id == "message-debug-1"
    assert receipt.topic is None
    assert receipt.received_at_ms > 0
    assert captured == {
        "task_id": "debug-task-1",
        "status": "Failed",
        "error_log": "node boom",
        "conversation_id": "550e8400e29b41d4a716446655440000",
        "auto_run": True,
        "from_workflow_debug": True,
        "correlation": TaskCorrelation(
            conversation_id="550e8400e29b41d4a716446655440000",
            task_kind="workflow_debug",
        ),
        "trusted_platform": True,
    }


@pytest.mark.asyncio
async def test_missing_or_foreign_out_id_is_discarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    async def fake_deliver(**kwargs: Any) -> WorkflowCallbackResult:
        nonlocal called
        called = True
        raise AssertionError("invalid out_id must not be delivered")

    monkeypatch.setattr(
        handler_module,
        "deliver_workflow_status",
        fake_deliver,
    )

    handler = StudioWorkflowNotifyHandler()
    for out_id in (
        None,
        "",
        "other#cid",
        "bare-uuid",
        "agent1#cid",
        "agent1#debug#cid",
        "{}",
        "[]",
        "null",
    ):
        await handler.handle(
            MessageEvent(
                event_type=TrainingTaskEventType.TRAINING_TASK_STATUS_CHANGED,
                data={
                    "task_id": "task-1",
                    "status": "Succeeded",
                    "out_id": out_id,
                },
            )
        )

    assert called is False


@pytest.mark.asyncio
async def test_compressed_error_msg_is_decoded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compressed error_msg from middleware must be decoded without zlib error."""
    captured: dict[str, Any] = {}

    async def fake_deliver(**kwargs: Any) -> WorkflowCallbackResult:
        captured.update(kwargs)
        return WorkflowCallbackResult(
            outcome="delivered_async",
            task_id="compressed-task-1",
            normalized_status="Failed",
            conversation_id="550e8400-e29b-41d4-a716-446655440000",
        )

    monkeypatch.setattr(
        handler_module,
        "deliver_workflow_status",
        fake_deliver,
    )

    # Simulate middleware's auto_cut_down_logs_content output (base64+zlib+JSON)
    error_logs = {"9": ["Error: OOM", "Traceback: ..."]}
    compressed = base64.b64encode(
        zlib.compress(json.dumps(error_logs).encode("utf-8"))
    ).decode("ascii")

    await StudioWorkflowNotifyHandler().handle(
        MessageEvent(
            event_type=TrainingTaskEventType.TRAINING_TASK_STATUS_CHANGED,
            message_id="msg-compressed-1",
            data={
                "task_id": "compressed-task-1",
                "status": "Failed",
                "error_msg": compressed,
                "out_id": TaskCorrelation(
                    conversation_id="550e8400-e29b-41d4-a716-446655440000",
                    task_kind="workflow_run",
                ).to_out_id(),
            },
        )
    )

    assert captured["error_log"] is not None
    assert "--- 9 ---" in captured["error_log"]
    assert "Error: OOM" in captured["error_log"]
    assert "Traceback: ..." in captured["error_log"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_kind", "status", "signature", "expected"),
    [
        ("workflow_run", "Running", None, None),
        ("workflow_run", "Pending", None, None),
        ("workflow_run", "Running", "a" * 64, "Running"),
        ("workflow_run", "Pending", "a" * 64, "Pending"),
        ("workflow_run", "new", "a" * 64, "Pending"),
        ("echomind_dataset", "running", None, "Running"),
        ("echomind_dataset", "new", None, "Pending"),
    ],
)
async def test_non_terminal_notifications_dispatch_for_signed_sdk_or_published_graphs(
    monkeypatch: pytest.MonkeyPatch,
    task_kind: str,
    status: str,
    signature: str | None,
    expected: str | None,
) -> None:
    statuses: list[str] = []

    async def fake_deliver(**kwargs: Any) -> WorkflowCallbackResult:
        assert kwargs["trusted_platform"] is True
        assert kwargs["workflow_name"] == "SFT 训练"
        statuses.append(kwargs["status"])
        return WorkflowCallbackResult(
            outcome="delivered_async",
            task_id=kwargs["task_id"],
            normalized_status=kwargs["status"],
            conversation_id=kwargs["conversation_id"],
        )

    monkeypatch.setattr(
        handler_module,
        "deliver_workflow_status",
        fake_deliver,
    )

    await StudioWorkflowNotifyHandler().handle(
        MessageEvent(
            event_type=TrainingTaskEventType.TRAINING_TASK_STATUS_CHANGED,
            workflow_name="SFT 训练",
            data={
                "task_id": "task-1",
                "status": status,
                "out_id": TaskCorrelation(
                    conversation_id="conversation-1",
                    task_kind=task_kind,
                    signature=signature,
                ).to_out_id(),
            },
        )
    )

    assert statuses == ([] if expected is None else [expected])
