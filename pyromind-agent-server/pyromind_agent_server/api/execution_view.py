from __future__ import annotations

import re

from pyromind_runtime.application.preparation_baseline import validated_init_graphs
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    ExternalTaskState,
    OperationActivity,
    TimelineMessage,
    TimelineOperation,
)


def _withdrawn_notice(message_id: object) -> bool:
    # Keep historical Runtime messages in the event log, outside EchoMind chat.
    return isinstance(message_id, str) and (
        message_id.startswith(
            ("execution-notice:checkpoint-submission:", "execution-notice:studio:")
        )
        or (
            message_id.startswith("external-task:")
            and message_id.endswith((":continuation", ":notice"))
        )
    )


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
        task_id and task_id.startswith(("preparation-evidence:", "preparation-review:"))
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


def _workflow_display_name(
    task: ExternalTaskState, snapshot: ConversationSnapshot
) -> str | None:
    # Unscoped SDK evaluations have no archived Studio receipt. A callback
    # can carry the execution instance name rather than the workflow name.
    name = task.workflow_name
    if not name or not name.startswith(f"{task.task_id}-"):
        return name
    correlation = task.correlation
    if (
        not correlation
        or not correlation.signature
        or correlation.conversation_id != snapshot.conversation_id
        or not task.run_id
        or correlation.origin_run_id != task.run_id
    ):
        return name
    graphs = validated_init_graphs(snapshot, origin_run_id=task.run_id)
    for graph in graphs.values():
        original = graph.get("name")
        if not isinstance(original, str) or not original.strip():
            continue
        prefix = f"{task.task_id}-{original}"
        if name.startswith(prefix) and re.fullmatch(
            r"[a-z0-9]{5}", name[len(prefix) :]
        ):
            return original
    return name


def execution_snapshot(
    snapshot: ConversationSnapshot, *, compact_tools: bool = False
) -> ConversationSnapshot:
    timeline = []
    submitted_names: dict[str, str] = {}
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
            # Legacy tasks only have a name in the receipt, before compaction.
            if (
                item.name == "submit_workflow"
                and item.status == "completed"
                and isinstance(item.details, dict)
            ):
                task_id = item.details.get("task_id")
                summary = item.details.get("summary")
                name = summary.get("name") if isinstance(summary, dict) else None
                if isinstance(task_id, str) and isinstance(name, str) and name.strip():
                    submitted_names[task_id] = name.strip()
            if compact_tools:
                item = _tool_summary(item)
        elif isinstance(item, TimelineMessage) and item.role != "user":
            if item.role != "assistant" or _withdrawn_notice(item.item_id):
                continue
            callback = (
                _preparation_callback(item.task_id) and item.status == "completed"
            )
            reply = item.project_reply or (
                item.preparation_reply if not item.task_id or callback else None
            )
            if not reply:
                continue
            item = item.model_copy(
                update={
                    "content": (TextContent(text=reply),),
                    "preparation_reply": item.preparation_reply if callback else None,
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
    tasks = []
    for task in snapshot.external_tasks:
        name = _workflow_display_name(task, snapshot) or submitted_names.get(
            task.task_id
        )
        if name and name != task.workflow_name:
            task = task.model_copy(update={"workflow_name": name})
        tasks.append(task)
    return snapshot.model_copy(
        update={"timeline": tuple(timeline), "external_tasks": tuple(tasks)}
    )


def execution_event(event: ProductEvent) -> ProductEvent:
    payload = event.payload
    if event.type == "message.delta" or (
        event.type in {"message.started", "message.completed"}
        and payload.get("role") != "user"
    ):
        if _withdrawn_notice(payload.get("message_id")):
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
        callback = event.type == "message.completed" and _preparation_callback(
            event.task_id
        )
        if not event.task_id or callback:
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
                }
                if event.type == "message.delta":
                    visible["text"] = reply
                else:
                    visible["content"] = [{"type": "text", "text": reply}]
                    if callback:
                        visible["preparation_reply"] = reply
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
