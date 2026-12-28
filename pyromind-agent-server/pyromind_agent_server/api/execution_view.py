from __future__ import annotations

from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    OperationActivity,
    TimelineMessage,
    TimelineOperation,
)


_WITHDRAWN_CHECKPOINT_NOTICE_PREFIX = "execution-notice:checkpoint-submission:"


def _visible_activity(activity: OperationActivity) -> OperationActivity:
    return activity.model_copy(
        update={
            "items": tuple(
                item.model_copy(update={"thought": ()})
                if isinstance(item, TimelineOperation)
                else item
                for item in activity.items
                if not isinstance(item, TimelineMessage) or item.role == "user"
            )
        }
    )


def _preparation_callback(task_id: str | None) -> bool:
    return bool(
        task_id
        and task_id.startswith(
            (
                "preparation-evidence:",
                "preparation-review:",
                "preparation-init:",
                "preparation-init-failed:",
                "preparation-eval-failed:",
            )
        )
    )


def _tool_summary(item: TimelineOperation) -> TimelineOperation:
    # These results are rendered outside the expandable tool card.
    if (
        item.category != "tool"
        or item.status != "completed"
        or item.name
        in {"ask_user", "subagent", "queue_echomind_requirement", "update_plan"}
    ):
        return item
    output = item.output
    if len(output) > 1 or any(
        not isinstance(block, TextContent) or len(block.text) > 256 for block in output
    ):
        output = ()
    details = item.details
    if isinstance(details, dict):
        # Report links, task receipts and cancellation badges use these fields.
        details = {
            key: details[key]
            for key in ("id", "kind", "logical_key", "version_no", "task_id", "status")
            if key in details
        }
    else:
        details = None
    if output == item.output and details == item.details:
        return item
    return item.model_copy(
        update={"output": output, "details": details, "output_deferred": True}
    )


def execution_snapshot(
    snapshot: ConversationSnapshot, *, compact_tools: bool = False
) -> ConversationSnapshot:
    timeline = []
    # Older Runtime completion messages predate public reply markers.
    workflow_notices = {
        f"external-task:{task.task_id}:notice": task
        for task in snapshot.external_tasks
        if task.kind == "workflow_run"
    }
    for item in snapshot.timeline:
        if isinstance(item, TimelineOperation):
            item = item.model_copy(
                update={
                    "thought": (),
                    "activity": _visible_activity(item.activity)
                    if item.activity
                    else None,
                }
            )
            if compact_tools:
                item = _tool_summary(item)
        elif isinstance(item, TimelineMessage) and item.role != "user":
            if item.role != "assistant" or item.item_id.startswith(
                _WITHDRAWN_CHECKPOINT_NOTICE_PREFIX
            ):
                continue
            preparation = not item.task_id or _preparation_callback(item.task_id)
            reply = item.project_reply or (
                item.preparation_reply if preparation else None
            )
            if (
                not reply
                and item.status == "completed"
                and item.item_id in workflow_notices
            ):
                task = workflow_notices[item.item_id]
                reply = task.workflow_completion_text()
                if reply and any(
                    run.platform_task_id == task.task_id
                    or task.task_id in run.platform_task_ids
                    for run in snapshot.experiment_executions or ()
                ):
                    item = item.model_copy(update={"project_reply": reply})
            if not reply:
                continue
            item = item.model_copy(
                update={
                    "content": (TextContent(text=reply),),
                    "preparation_reply": reply
                    if preparation and not item.project_reply
                    else None,
                }
            )
        # A completion review may repeat the same public answer in a resumed turn.
        if (
            isinstance(item, TimelineMessage)
            and item.role == "assistant"
            and item.run_id
            and item.run_id.startswith("recovery:")
            and timeline
            and isinstance(previous := timeline[-1], TimelineMessage)
            and previous.run_id == item.run_id
            and previous.role == "assistant"
            and previous.status == item.status == "completed"
            and previous.content == item.content
        ):
            continue
        timeline.append(item)
    return snapshot.model_copy(update={"timeline": tuple(timeline)})


def execution_event(event: ProductEvent) -> ProductEvent:
    payload = event.payload
    if event.type == "message.delta" or (
        event.type in {"message.started", "message.completed"}
        and payload.get("role") != "user"
    ):
        message_id = payload.get("message_id")
        if isinstance(message_id, str) and message_id.startswith(
            _WITHDRAWN_CHECKPOINT_NOTICE_PREFIX
        ):
            return event.model_copy(update={"payload": {}})
        if (
            event.type == "message.delta"
            and isinstance(project_delta := payload.get("project_reply_delta"), str)
            and project_delta
        ):
            return event.model_copy(
                update={
                    "payload": {
                        "message_id": payload["message_id"],
                        "role": "assistant",
                        "text": project_delta,
                        "project_reply_delta": project_delta,
                    }
                }
            )
        if (
            event.type == "message.completed"
            and payload.get("role") == "assistant"
            and "project_reply" in payload
        ):
            reply = payload["project_reply"]
            if reply is None or isinstance(reply, str):
                return event.model_copy(
                    update={
                        "payload": {
                            "message_id": payload["message_id"],
                            "role": "assistant",
                            "content": [{"type": "text", "text": reply}]
                            if reply
                            else [],
                            "project_reply": reply,
                        }
                    }
                )
        if not event.task_id or _preparation_callback(event.task_id):
            key = (
                "preparation_reply_delta"
                if event.type == "message.delta"
                else "preparation_reply"
            )
            reply = payload.get(key)
            if isinstance(reply, str) and event.type != "message.started":
                visible: JsonObject = {
                    "message_id": payload["message_id"],
                    "role": "assistant",
                    key: reply,
                }
                if event.type == "message.delta":
                    visible["text"] = reply
                else:
                    visible["content"] = [{"type": "text", "text": reply}]
                return event.model_copy(update={"payload": visible})
        # The view still advances through every event for SSE cursor continuity.
        return event.model_copy(update={"payload": {}})
    if event.type.startswith("operation.") and (
        "thought" in payload or "activity" in payload
    ):
        public = payload.copy()
        public.pop("thought", None)
        activity = public.get("activity")
        if activity is not None:
            public["activity"] = _visible_activity(
                OperationActivity.model_validate(activity)
            ).model_dump(mode="json")
        return event.model_copy(update={"payload": public})
    return event
