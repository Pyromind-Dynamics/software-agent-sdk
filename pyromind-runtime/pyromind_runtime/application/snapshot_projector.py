from __future__ import annotations

import ast
from datetime import datetime
from typing import Literal, cast

from pydantic import JsonValue, TypeAdapter, ValidationError

from pyromind_runtime.domain.base import as_utc
from pyromind_runtime.domain.content import ContentBlock, JsonObject, TextContent
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_execution import (
    ExecutionBinding,
    ExperimentExecutionView,
)
from pyromind_runtime.domain.preparation import PreparationPolicy
from pyromind_runtime.domain.snapshot import (
    CONTEXT_HISTORY_LIMIT,
    ContextSample,
    ContextUsage,
    ConversationSnapshot,
    ConversationStatus,
    ExecutionNoticeLink,
    ExternalTaskState,
    OperationActivity,
    PendingPermission,
    PlanState,
    RunTiming,
    TaskRunProgress,
    TimelineCompaction,
    TimelineMessage,
    TimelineNotice,
    TimelineOperation,
    TimelineWorkflow,
    UsageState,
    WorkflowState,
)
from pyromind_runtime.domain.stage_analysis import StageAnalysisJob
from pyromind_runtime.domain.user_input import PendingUserInput


_CONTENT = TypeAdapter(tuple[ContentBlock, ...])
_STATUSES = frozenset(
    {
        "idle",
        "running",
        "paused",
        "waiting_for_confirmation",
        "waiting_for_input",
        "waiting_for_external_task",
        "finished",
        "error",
        "stuck",
        "deleting",
        "closed",
    }
)
# Background task completion events must not overwrite terminal states with idle or
# running.
_SETTLED_STATUSES = frozenset({"paused", "error", "stuck", "deleting", "closed"})
_MessageRole = Literal["user", "assistant", "system"]
_OperationCategory = Literal["tool", "subagent", "observation"]
_CompactionStatus = Literal["started", "completed", "skipped", "failed"]
_NoticeSeverity = Literal["info", "warning", "error"]
_InputOutcome = Literal["answered", "cancelled", "interrupted"]


def _agent_role(event: ProductEvent) -> Literal["main", "platform"] | None:
    role = event.payload.get("agent_role")
    if role == "main":
        return "main"
    if role == "platform":
        return "platform"
    return None


class SnapshotProjectionError(RuntimeError):
    pass


def project_stage_activity(
    snapshot: ConversationSnapshot,
    policy: PreparationPolicy,
) -> ConversationSnapshot:
    """Adapt role operations to the existing stage view without scheduling work."""
    project = snapshot.project
    if project is None:
        return snapshot
    nodes = {node.id: node for node in policy.workflow_nodes}
    operations = []
    executions = list(snapshot.experiment_executions or ())
    roots: dict[tuple[str, str, str], str] = {}
    sessions: dict[tuple[str, str, str], str] = {}
    latest: dict[str, tuple[TimelineOperation, str]] = {}
    reports: dict[str, str] = {}
    task_sessions: dict[str, set[str]] = {}
    for item in snapshot.timeline:
        if (
            not isinstance(item, TimelineOperation)
            or item.category != "subagent"
            or item.execution is not None
        ):
            operations.append(item)
            continue
        stages = [
            stage
            for stage in project.plan.stages
            if stage.enabled
            and not stage.placeholder
            and stage.kind in nodes
            and item.name in nodes[stage.kind].roles
        ]
        if len(stages) != 1:
            operations.append(item)
            continue
        stage = stages[0]
        details = item.details if isinstance(item.details, dict) else {}
        child = details.get("subagent")
        child = child if isinstance(child, dict) else {}
        previous = child.get("previous_run_id")
        session_key = child.get("session_key")
        session_key = session_key if isinstance(session_key, str) else None
        parent = roots.get((stage.id, item.name, str(previous)))
        root = (
            parent
            or (
                sessions.get((stage.id, item.name, session_key))
                if session_key
                else None
            )
            or item.item_id
        )
        roots[(stage.id, item.name, item.run_id or item.item_id)] = root
        if session_key:
            sessions[(stage.id, item.name, session_key)] = root
            task_sessions.setdefault(root, set()).add(session_key)
        binding = ExecutionBinding(
            project_id=project.project_id,
            stage_id=stage.id,
            task_run_id=root,
            plan_sequence=project.plan_sequence,
        )
        operations.append(
            item.model_copy(update={"execution": binding.model_dump(mode="json")})
        )
        latest[root] = (item, stage.id)
        report = child.get("report_uri")
        if item.status == "completed" and isinstance(report, str) and report:
            reports[root] = report
    for root, (item, stage_id) in latest.items():
        stage = next(stage for stage in project.plan.stages if stage.id == stage_id)
        report_uri = reports.get(root)
        state = {
            "running": "preparing",
            "completed": "reported" if report_uri else "agent_completed",
            "failed": "failed",
        }[item.status]
        waiting_reason = (
            "子 Agent 本轮已结束，等待交付报告。"
            if state == "agent_completed"
            else None
        )
        if report_uri and state != "reported":
            waiting_reason = f"已有交付报告：{report_uri}"
        external = [
            task
            for task in snapshot.external_tasks
            if task.correlation is not None
            and task.correlation.conversation_id == snapshot.conversation_id
            and task.correlation.type == "subagent"
            and task.correlation.subagent_id in task_sessions.get(root, set())
        ]
        platform_task_id = None
        if external:
            pending = [
                task
                for task in external
                if task.status in {"pending", "running", "waiting"}
            ]
            task = max(
                pending or external,
                key=lambda task: as_utc(datetime.fromisoformat(task.updated_at)),
            )
            platform_task_id = task.task_id
            if pending:
                state = "waiting_platform"
                waiting_reason = f"平台任务 {task.task_id} 尚未返回最终结果。"
            elif task.status in {"failed", "terminated", "stopped"}:
                state = "failed" if task.status == "failed" else "cancelled"
                waiting_reason = task.error_summary
            elif item.status == "running":
                state = "analyzing"
                waiting_reason = (
                    f"平台任务 {task.task_id} 已返回结果，子 Agent 正在分析。"
                )
            elif item.status == "completed":
                child_data = (
                    item.details.get("subagent", {})
                    if isinstance(item.details, dict)
                    else {}
                )
                child = child_data if isinstance(child_data, dict) else {}
                ended_at = child.get("ended_at")
                try:
                    report_after_result = bool(
                        report_uri
                        and isinstance(ended_at, str)
                        and as_utc(datetime.fromisoformat(ended_at))
                        > as_utc(datetime.fromisoformat(task.updated_at))
                        and child.get("report_uri") == report_uri
                    )
                except ValueError:
                    report_after_result = False
                if not report_after_result:
                    state = "waiting_analysis"
                    waiting_reason = (
                        f"平台任务 {task.task_id} 已返回结果，等待子 Agent 分析与交付。"
                    )
        executions.append(
            ExperimentExecutionView(
                run_id=root,
                project_id=project.project_id,
                task_id=root,
                stage_id=stage.id,
                stage_snapshot=stage.model_dump(mode="json"),
                plan_sequence=project.plan_sequence,
                task_name=stage.name,
                role_id=item.name,
                state=state,
                waiting_reason=waiting_reason,
                report_state="ready"
                if report_uri and state == "reported"
                else "not_started",
                report_uri=report_uri,
                platform_task_id=platform_task_id,
                intent="execute",
            )
        )
    return snapshot.model_copy(
        update={
            "timeline": tuple(operations),
            "experiment_executions": tuple(executions),
        }
    )


def _latest(current: datetime | None, candidate: datetime) -> datetime:
    """Return the later of two instants, tolerating timestamps without an offset.

    Domain models normalize timestamps on validation, but ``model_copy`` and
    direct ``reduce`` calls skip that step, so normalize again before comparing
    aware and legacy naive values.
    """
    if current is None:
        return candidate
    return max(as_utc(current), as_utc(candidate))


def run_timing(previous: RunTiming | None, event: ProductEvent) -> RunTiming | None:
    """Resume and duplicate starts retain the first start. Ignore unrelated updates."""
    status = event.payload.get("status")
    if status == "running":
        return RunTiming(
            started_at=previous.started_at if previous else event.occurred_at
        )
    if (
        previous
        and not previous.completed_at
        and status
        in {
            "idle",
            "finished",
            "paused",
            "error",
            "closed",
            "stuck",
            "waiting_for_external_task",
        }
    ):
        return previous.model_copy(update={"completed_at": event.occurred_at})
    return None


def context_sample(event: ProductEvent) -> ContextSample | None:
    """Keep occupancy separate from aggregate billing and nested calls."""
    compacted = event.type == "context_compaction.updated"
    if compacted:
        if event.payload.get("status") != "completed":
            return None
    elif event.type != "message.completed" or event.payload.get(
        "role", "assistant"
    ) not in ("assistant", "agent"):
        return None
    measurement = event.payload.get("context_usage")
    if not isinstance(measurement, dict):
        return None
    try:
        usage = ContextUsage.model_validate(measurement)
    except ValueError:
        return None
    return ContextSample(
        seq=event.seq,
        compacted=compacted,
        context_window=usage.context_window,
        tokens=None if compacted else usage.tokens,
    )


class SnapshotProjector:
    def reduce(
        self,
        snapshot: ConversationSnapshot,
        event: ProductEvent,
    ) -> ConversationSnapshot:
        if event.conversation_id != snapshot.conversation_id:
            raise SnapshotProjectionError("event belongs to another conversation")
        if event.seq != snapshot.through_seq + 1:
            raise SnapshotProjectionError(
                f"expected seq {snapshot.through_seq + 1}, found {event.seq}"
            )

        if sample := context_sample(event):
            snapshot = snapshot.model_copy(
                update={
                    "context_usage": ContextUsage(
                        tokens=sample.tokens, context_window=sample.context_window
                    ),
                    "context_history": (*snapshot.context_history, sample)[
                        -CONTEXT_HISTORY_LIMIT:
                    ],
                }
            )
        handler = getattr(self, f"_on_{event.type.replace('.', '_')}", None)
        updated = handler(snapshot, event) if handler is not None else snapshot
        return updated.model_copy(
            update={
                "through_seq": event.seq,
                "created_at": event.occurred_at
                if event.seq == 1
                else snapshot.created_at,
                "updated_at": _latest(snapshot.updated_at, event.occurred_at),
            }
        )

    def _on_task_queued(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        queue = snapshot.experiment_queue or ()
        if any(item.get("task_id") == event.payload["task_id"] for item in queue):
            return snapshot
        task_id = self._string(event.payload, "task_id")
        origin = self._optional_string(event.payload, "origin_turn_id")
        origins = snapshot.task_origins
        if origin and task_id not in origins:
            origins = {**origins, task_id: origin}
        return snapshot.model_copy(
            update={
                "experiment_queue": (*queue, event.payload),
                "task_origins": origins,
                "task_runs": snapshot.task_runs
                if snapshot.task_runs is not None
                else ({} if origins else None),
            }
        )

    def _on_task_dispatched(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        queue = tuple(
            item
            for item in snapshot.experiment_queue or ()
            if item.get("task_id") != event.payload["task_id"]
        )
        return snapshot.model_copy(update={"experiment_queue": queue})

    def _on_project_changed(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        deleted = event.payload.get("deleted_sequences")
        if not isinstance(deleted, list):
            return snapshot
        task_ids = event.payload.get("removed_tasks")
        if not isinstance(task_ids, list):
            task_ids = []
        return snapshot.model_copy(
            update={
                "experiment_executions": tuple(
                    r
                    for r in snapshot.experiment_executions or ()
                    if r.plan_sequence not in deleted
                ),
                "stage_analyses": tuple(
                    j for j in snapshot.stage_analyses if j.plan_sequence not in deleted
                ),
                "external_tasks": tuple(
                    t for t in snapshot.external_tasks if t.task_id not in task_ids
                ),
            }
        )

    def _on_project_stage_analysis_changed(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        job = StageAnalysisJob.model_validate(event.payload["job"])
        updated = tuple(
            job if prior.job_id == job.job_id else prior
            for prior in snapshot.stage_analyses
        )
        if not any(prior.job_id == job.job_id for prior in snapshot.stage_analyses):
            updated += (job,)
        return snapshot.model_copy(update={"stage_analyses": updated})

    def _on_experiment_execution_changed(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        # Older events also use this type as a refresh hint.
        value = event.payload.get("execution")
        if not isinstance(value, dict):
            return snapshot
        execution = ExperimentExecutionView.model_validate(value)
        runs = {run.run_id: run for run in snapshot.experiment_executions or ()}
        previous = runs.get(execution.run_id)
        if event.payload.get("binding_only") is True and previous is not None:
            execution = previous.with_platform_binding(
                execution.platform_task_id, execution.platform_task_ids
            )
        runs[execution.run_id] = execution
        return snapshot.model_copy(
            update={"experiment_executions": tuple(runs.values())}
        )

    def _on_conversation_created(
        self, snapshot: ConversationSnapshot, _event: ProductEvent
    ) -> ConversationSnapshot:
        return snapshot

    def _on_status_changed(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        status = self._string(event.payload, "status")
        if status not in _STATUSES:
            return self._notice(
                snapshot,
                event,
                code="unsupported_status",
                message=f"Unsupported conversation status: {status}",
            )
        if event.run_id:
            timing = run_timing(snapshot.run_timings.get(event.run_id), event)
            if timing is not None:
                snapshot = snapshot.model_copy(
                    update={
                        "run_timings": {**snapshot.run_timings, event.run_id: timing}
                    }
                )
        if (
            event.run_id
            and event.task_id
            and (
                snapshot.task_origins
                or event.task_id.startswith(
                    (
                        "project-start:",
                        "project-continue:",
                        "report-handoff:",
                        "iteration-review:",
                    )
                )
            )
        ):
            snapshot = snapshot.model_copy(
                update={
                    "task_runs": {
                        **(snapshot.task_runs or {}),
                        event.run_id: TaskRunProgress(
                            task_id=event.task_id,
                            status=cast(ConversationStatus, status),
                            seq=event.seq,
                        ),
                    }
                }
            )
        if (
            status != "running"
            and event.run_id is not None
            and snapshot.active_run_id is not None
            and event.run_id != snapshot.active_run_id
        ):
            return snapshot
        if status in {"idle", "finished"} and snapshot.status in _SETTLED_STATUSES:
            return snapshot
        if snapshot.foreground_inputs:
            waiting_run = snapshot.active_run_id or snapshot.foreground_inputs[0].run_id
            if event.run_id is not None and event.run_id != waiting_run:
                return snapshot
            if status in {"running", "idle", "finished"}:
                status = "waiting_for_input"
        if snapshot.pending_permissions and status in {"idle", "finished"}:
            status = "waiting_for_confirmation"
        if (
            status in {"idle", "finished"}
            and event.run_id is not None
            and any(
                task.run_id == event.run_id
                and task.status in {"pending", "running"}
                and task.kind not in {"historical_experience", "graph_await"}
                and task.graph_run_id is None
                and (task.correlation is None or task.correlation.type == "main")
                for task in snapshot.external_tasks
            )
        ):
            status = "waiting_for_external_task"
        return snapshot.model_copy(
            update={
                "status": status,
                "active_run_id": (
                    event.run_id or snapshot.active_run_id
                    if status in {"running", "waiting_for_input"}
                    else None
                ),
            }
        )

    def _on_message_started(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        message_id = self._string(event.payload, "message_id")
        existing = self._find(snapshot, "message", message_id)
        if existing is not None:
            return snapshot
        role = self._string(event.payload, "role")
        if role == "agent":
            role = "assistant"
        if role not in {"user", "assistant", "system"}:
            role = "system"
        message = TimelineMessage(
            agent_role=_agent_role(event) if role == "assistant" else None,
            item_id=message_id,
            started_seq=event.seq,
            started_at=event.occurred_at,
            role=cast(_MessageRole, role),
            content=self._content(event.payload),
            run_id=event.run_id,
            turn_id=event.turn_id,
            task_id=event.task_id,
        )
        command_id = event.payload.get("command_id")
        if isinstance(command_id, str):
            message = message.model_copy(update={"command_id": command_id})
        return self._append(snapshot, message)

    def _on_message_delta(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        message_id = self._string(event.payload, "message_id")
        item = self._find(snapshot, "message", message_id)
        if not isinstance(item, TimelineMessage):
            item = TimelineMessage(
                item_id=message_id,
                started_seq=event.seq,
                started_at=event.occurred_at,
                role="assistant",
                run_id=event.run_id,
                turn_id=event.turn_id,
                task_id=event.task_id,
            )
            snapshot = self._append(snapshot, item)
        text = self._string(event.payload, "text", allow_empty=True)
        content = item.content
        if text and content and isinstance(content[-1], TextContent):
            merged = content[-1].model_copy(update={"text": content[-1].text + text})
            content = (*content[:-1], merged)
        elif text:
            content = (*content, TextContent(text=text))
        update: dict[str, object] = {"content": content}
        reasoning_delta = self._optional_string(event.payload, "reasoning_delta")
        if item.role == "assistant" and reasoning_delta:
            update["reasoning"] = (item.reasoning or "") + reasoning_delta
        if isinstance(delta := event.payload.get("preparation_reply_delta"), str):
            update["preparation_reply"] = (item.preparation_reply or "") + delta
        if isinstance(project_delta := event.payload.get("project_reply_delta"), str):
            update["project_reply"] = (item.project_reply or "") + project_delta
        if (notice := event.payload.get("execution_notice")) is not None:
            update["execution_notice"] = ExecutionNoticeLink.model_validate(notice)
        return self._replace(snapshot, item.model_copy(update=update))

    def _on_message_completed(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        message_id = self._string(event.payload, "message_id")
        item = self._find(snapshot, "message", message_id)
        if not isinstance(item, TimelineMessage):
            role = self._string(event.payload, "role", default="assistant")
            if role == "agent":
                role = "assistant"
            if role not in {"user", "assistant", "system"}:
                role = "system"
            item = TimelineMessage(
                item_id=message_id,
                started_seq=event.seq,
                started_at=event.occurred_at,
                role=cast(_MessageRole, role),
                run_id=event.run_id,
                turn_id=event.turn_id,
                task_id=event.task_id,
            )
            snapshot = self._append(snapshot, item)
        update: dict[str, object] = {
            "completed_seq": event.seq,
            "status": "completed",
        }
        command_id = event.payload.get("command_id")
        if isinstance(command_id, str):
            update["command_id"] = command_id
        reasoning = self._optional_string(event.payload, "reasoning")
        if item.role == "assistant" and reasoning is not None:
            update["reasoning"] = reasoning or None
        if isinstance(reply := event.payload.get("preparation_reply"), str):
            update["preparation_reply"] = reply
        if "project_reply" in event.payload:
            project_reply = event.payload["project_reply"]
            if isinstance(project_reply, str) or project_reply is None:
                update["project_reply"] = project_reply
        if "content" in event.payload:
            update["content"] = self._content(event.payload)
        if (notice := event.payload.get("execution_notice")) is not None:
            update["execution_notice"] = ExecutionNoticeLink.model_validate(notice)
        return self._replace(snapshot, item.model_copy(update=update))

    def _on_operation_started(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        operation_id = self._string(event.payload, "operation_id")
        if self._find(snapshot, "operation", operation_id) is not None:
            return snapshot
        category = self._string(event.payload, "category", default="tool")
        if category not in {"tool", "subagent", "observation"}:
            category = "tool"
        operation = TimelineOperation(
            agent_role=_agent_role(event),
            parent_operation_id=self._optional_string(
                event.payload, "parent_operation_id"
            ),
            activity=OperationActivity.model_validate(event.payload["activity"])
            if event.payload.get("activity") is not None
            else None,
            item_id=operation_id,
            started_seq=event.seq,
            started_at=event.occurred_at,
            name=self._string(event.payload, "name", default="operation"),
            category=cast(_OperationCategory, category),
            thought=self._content(event.payload, key="thought"),
            arguments=event.payload.get("arguments", {}),
            details=event.payload.get("details") if category == "subagent" else None,
            execution=ExecutionBinding.model_validate(
                event.payload["execution"]
            ).model_dump(mode="json")
            if event.payload.get("execution") is not None
            else None,
            run_id=event.run_id,
            turn_id=event.turn_id,
            task_id=event.task_id,
        )
        return self._append(snapshot, operation)

    def _on_operation_progress(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        return self._complete_operation(snapshot, event, terminal=False)

    def _on_operation_completed(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        return self._complete_operation(snapshot, event, terminal=True)

    def _on_operation_failed(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        return self._complete_operation(snapshot, event, terminal=True, failed=True)

    def _complete_operation(
        self,
        snapshot: ConversationSnapshot,
        event: ProductEvent,
        *,
        terminal: bool,
        failed: bool = False,
    ) -> ConversationSnapshot:
        operation_id = self._string(event.payload, "operation_id")
        item = self._find(snapshot, "operation", operation_id)
        if not isinstance(item, TimelineOperation):
            item = TimelineOperation(
                item_id=operation_id,
                started_seq=event.seq,
                name=self._string(event.payload, "name", default="operation"),
                category="observation",
                run_id=event.run_id,
                turn_id=event.turn_id,
                task_id=event.task_id,
            )
            snapshot = self._append(snapshot, item)
        update: dict[str, object] = {}
        if "output" in event.payload or "content" in event.payload:
            update["output"] = self._content(
                event.payload,
                key="output" if "output" in event.payload else "content",
            )
        if "activity" in event.payload:
            update["activity"] = OperationActivity.model_validate(
                event.payload["activity"]
            )
        if "details" in event.payload:
            update["details"] = event.payload["details"]
        if "execution" in event.payload:
            update["execution"] = ExecutionBinding.model_validate(
                event.payload["execution"]
            ).model_dump(mode="json")
        if isinstance(item.details, dict):
            user_input = item.details.get("user_input")
            if isinstance(user_input, dict) and (
                "questions" in user_input
                or (
                    item.name == "ask_user"
                    and user_input.get("status") in {"cancelled", "interrupted"}
                )
            ):
                details = update.get("details", item.details)
                update["details"] = {
                    **(details if isinstance(details, dict) else {}),
                    "user_input": user_input,
                }
        if "error_code" in event.payload:
            error_code = event.payload["error_code"]
            update["error_code"] = error_code if isinstance(error_code, str) else None
        if terminal:
            update["completed_seq"] = event.seq
            update["completed_at"] = event.occurred_at
            update["status"] = "failed" if failed else "completed"
        return self._replace(snapshot, item.model_copy(update=update))

    def _on_permission_requested(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        permission = PendingPermission.model_validate(event.payload)
        pending = tuple(
            item
            for item in snapshot.pending_permissions
            if item.permission_id != permission.permission_id
        )
        # Input and permission requests are independent; show input waiting when
        # present.
        status = (
            "waiting_for_input"
            if snapshot.foreground_inputs
            else "waiting_for_confirmation"
        )
        return snapshot.model_copy(
            update={
                "status": status,
                "pending_permissions": (*pending, permission),
            }
        )

    def _on_permission_resolved(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        permission_id = self._string(event.payload, "permission_id")
        pending = tuple(
            item
            for item in snapshot.pending_permissions
            if item.permission_id != permission_id
        )
        if (
            snapshot.status == "paused"
            and event.payload.get("reason") == "execution_interrupted"
        ):
            status = "paused"
        elif snapshot.foreground_inputs:
            status = "waiting_for_input"
        elif pending:
            status = "waiting_for_confirmation"
        else:
            status = (
                "running"
                if snapshot.active_run_id is not None
                and not permission_id.startswith("workflow-run:")
                else "idle"
            )
        return snapshot.model_copy(
            update={"pending_permissions": pending, "status": status}
        )

    def _on_input_requested(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        pending = PendingUserInput.model_validate(
            {**event.payload, "run_id": event.run_id}
        )
        if any(
            item.request_id == pending.request_id for item in snapshot.pending_inputs
        ):
            return snapshot
        if pending.task_run_id is not None:
            return snapshot.model_copy(
                update={"pending_inputs": (*snapshot.pending_inputs, pending)}
            )
        if (
            snapshot.active_run_id is not None
            and pending.run_id != snapshot.active_run_id
        ):
            return snapshot
        # Keep the owning active_run_id while waiting; the run is active and awaiting
        # user input.
        return snapshot.model_copy(
            update={
                "pending_inputs": (*snapshot.pending_inputs, pending),
                "status": "waiting_for_input",
                "active_run_id": pending.run_id,
            }
        )

    def _on_input_resolved(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        request_id = self._string(event.payload, "request_id")
        outcome = self._string(event.payload, "outcome")
        if outcome not in {"answered", "cancelled", "interrupted"}:
            return self._notice(
                snapshot,
                event,
                code="invalid_input_outcome",
                message=f"Invalid input resolution outcome: {outcome}",
            )
        remaining = tuple(
            item for item in snapshot.pending_inputs if item.request_id != request_id
        )
        resolved = next(
            (item for item in snapshot.pending_inputs if item.request_id == request_id),
            None,
        )
        if resolved is None or (
            event.run_id is not None and event.run_id != resolved.run_id
        ):
            return snapshot
        operation = (
            self._find(snapshot, "operation", resolved.operation_id)
            if resolved.operation_id is not None
            else None
        )
        if isinstance(operation, TimelineOperation):
            details = operation.details if isinstance(operation.details, dict) else {}
            snapshot = self._replace(
                snapshot,
                operation.model_copy(
                    update={
                        "details": {
                            **details,
                            "user_input": {
                                "request_id": request_id,
                                "status": outcome,
                                "questions": [
                                    question.model_dump(mode="json")
                                    for question in resolved.questions
                                ],
                                "answers": event.payload.get("answers", []),
                            },
                        }
                    }
                ),
            )
        if resolved.task_run_id is not None:
            return snapshot.model_copy(update={"pending_inputs": remaining})
        run_id = event.run_id or resolved.run_id
        if any(item.task_run_id is None for item in remaining):
            status: str = "waiting_for_input"
            update: dict[str, object] = {"pending_inputs": remaining, "status": status}
        elif snapshot.pending_permissions:
            update = {"pending_inputs": remaining, "status": "waiting_for_confirmation"}
        elif outcome == "answered":
            update = {
                "pending_inputs": remaining,
                "status": "running",
                "active_run_id": run_id,
            }
        elif outcome == "cancelled":
            # Persist cancellation and suspension together; the run-end event confirms
            # paused after abort.
            update = {
                "pending_inputs": remaining,
                "status": "paused",
                "active_run_id": None,
            }
        else:
            update = {
                "pending_inputs": remaining,
                "status": "paused",
                "active_run_id": None,
            }
        if outcome != "answered":
            # Persist the gate with the resolution so a crash before the
            # execution.policy.updated event cannot reopen automatic turns.
            update["automatic_turns_suspended"] = True
        return snapshot.model_copy(update=update)

    def _on_execution_policy_updated(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        suspended = event.payload.get("automatic_turns_suspended")
        if not isinstance(suspended, bool):
            return self._notice(
                snapshot,
                event,
                code="invalid_execution_policy",
                message="automatic_turns_suspended must be a boolean",
            )
        return snapshot.model_copy(update={"automatic_turns_suspended": suspended})

    def _on_plan_updated(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        payload = dict(event.payload)
        if "steps" not in payload and "plan" in payload:
            payload["steps"] = payload.pop("plan")
        payload["steps"] = self._normalize_plan_steps(payload.get("steps"))
        return snapshot.model_copy(update={"plan": PlanState.model_validate(payload)})

    @staticmethod
    def _normalize_plan_steps(value: JsonValue) -> JsonValue:
        """Read plan steps written by archived sessions."""
        if not isinstance(value, list):
            return value
        normalized: list[JsonValue] = []
        for item in value:
            if not isinstance(item, str) or not item.startswith("step="):
                normalized.append(item)
                continue
            try:
                step_literal, status_literal = item[5:].rsplit(" status=", 1)
                step = ast.literal_eval(step_literal)
                status = ast.literal_eval(status_literal)
            except (SyntaxError, ValueError):
                normalized.append(item)
                continue
            if isinstance(step, str) and status in {
                "pending",
                "in_progress",
                "completed",
            }:
                normalized.append({"step": step, "status": status})
            else:
                normalized.append(item)
        return normalized

    def _on_context_compaction_updated(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        status = self._string(event.payload, "status")
        if status not in {"started", "completed", "skipped", "failed"}:
            return self._notice(
                snapshot,
                event,
                code="invalid_compaction_status",
                message=f"Invalid compaction status: {status}",
            )
        item = TimelineCompaction(
            item_id=self._string(
                event.payload, "compaction_id", default=event.event_id
            ),
            started_seq=event.seq,
            turn_id=event.turn_id,
            task_id=event.task_id,
            status=cast(_CompactionStatus, status),
            summary=self._optional_string(event.payload, "summary"),
        )
        return self._append(snapshot, item).model_copy(
            update={"compaction_status": status}
        )

    def _on_workflow_updated(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        workflow = WorkflowState.model_validate(event.payload)
        item = TimelineWorkflow(
            item_id=event.event_id,
            started_seq=event.seq,
            turn_id=event.turn_id,
            task_id=event.task_id,
            workflow=workflow,
        )
        return self._append(snapshot, item).model_copy(
            update={"current_workflow": workflow}
        )

    def _on_usage_updated(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        return snapshot.model_copy(
            update={"usage": UsageState.model_validate(event.payload)}
        )

    def _on_notice_raised(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        return self._notice(
            snapshot,
            event,
            code=self._string(event.payload, "code", default="notice"),
            message=self._string(event.payload, "message", allow_empty=True),
            severity=self._string(event.payload, "severity", default="error"),
        )

    def _on_external_task_submitted(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        task = ExternalTaskState.model_validate(event.payload)
        existing = next(
            (item for item in snapshot.external_tasks if item.task_id == task.task_id),
            None,
        )
        if existing is not None and self._terminal_external_task(existing.status):
            return snapshot
        tasks = tuple(
            existing
            for existing in snapshot.external_tasks
            if existing.task_id != task.task_id
        )
        status = snapshot.status
        if not self._background_status_locked(snapshot) and (
            task.kind != "historical_experience"
        ):
            status = "waiting_for_external_task"
        return snapshot.model_copy(
            update={"external_tasks": (*tasks, task), "status": status}
        )

    def _on_external_task_updated(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        return self._update_external_task(snapshot, event)

    def _on_external_task_bound(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        task_id = self._string(event.payload, "task_id")
        graph_run_id = self._string(event.payload, "graph_run_id")
        tasks = list(snapshot.external_tasks)
        for index, existing in enumerate(tasks):
            if existing.task_id != task_id:
                continue
            update = {
                "kind": "graph_await",
                "run_id": graph_run_id,
                "graph_run_id": graph_run_id,
            }
            output_dir = event.payload.get("output_dir")
            if isinstance(output_dir, str) and output_dir:
                update["output_dir"] = output_dir
            tasks[index] = existing.model_copy(update=update)
            return snapshot.model_copy(update={"external_tasks": tuple(tasks)})
        return snapshot

    def _on_external_task_completed(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        updated = self._update_external_task(snapshot, event)
        if event.payload.get("kind") == "historical_experience":
            return updated
        if self._background_status_locked(updated):
            return updated
        running = any(
            task.status in {"pending", "running"} for task in updated.external_tasks
        )
        return updated.model_copy(
            update={"status": "waiting_for_external_task" if running else "idle"}
        )

    @staticmethod
    def _background_status_locked(snapshot: ConversationSnapshot) -> bool:
        """Only the foreground turn can yield to its external tasks."""
        return (
            snapshot.active_run_id is not None
            or snapshot.status in _SETTLED_STATUSES
            or snapshot.status in {"waiting_for_input", "waiting_for_confirmation"}
            or bool(snapshot.foreground_inputs)
            or bool(snapshot.pending_permissions)
        )

    def _update_external_task(
        self, snapshot: ConversationSnapshot, event: ProductEvent
    ) -> ConversationSnapshot:
        task_id = self._string(event.payload, "task_id")
        tasks = list(snapshot.external_tasks)
        for index, existing in enumerate(tasks):
            if existing.task_id == task_id:
                incoming_status = event.payload.get("status")
                if (
                    self._terminal_external_task(existing.status)
                    and incoming_status != existing.status
                ):
                    return snapshot
                tasks[index] = ExternalTaskState.model_validate(
                    {**existing.model_dump(mode="json"), **event.payload}
                )
                return snapshot.model_copy(update={"external_tasks": tuple(tasks)})
        return snapshot

    @staticmethod
    def _terminal_external_task(status: str) -> bool:
        return status in {"succeeded", "failed", "terminated", "stopped"}

    def _notice(
        self,
        snapshot: ConversationSnapshot,
        event: ProductEvent,
        *,
        code: str,
        message: str,
        severity: str = "warning",
    ) -> ConversationSnapshot:
        if severity not in {"info", "warning", "error"}:
            severity = "warning"
        return self._append(
            snapshot,
            TimelineNotice(
                item_id=event.event_id,
                started_seq=event.seq,
                turn_id=event.turn_id,
                task_id=event.task_id,
                severity=cast(_NoticeSeverity, severity),
                code=code,
                message=message,
            ),
        )

    @staticmethod
    def _append(snapshot: ConversationSnapshot, item: object) -> ConversationSnapshot:
        return snapshot.model_copy(update={"timeline": (*snapshot.timeline, item)})

    @staticmethod
    def _replace(
        snapshot: ConversationSnapshot, replacement: object
    ) -> ConversationSnapshot:
        item_id = getattr(replacement, "item_id")
        kind = getattr(replacement, "kind")
        return snapshot.model_copy(
            update={
                "timeline": tuple(
                    replacement
                    if item.kind == kind and item.item_id == item_id
                    else item
                    for item in snapshot.timeline
                )
            }
        )

    @staticmethod
    def _find(snapshot: ConversationSnapshot, kind: str, item_id: str) -> object | None:
        for item in snapshot.timeline:
            if item.kind == kind and item.item_id == item_id:
                return item
        return None

    @staticmethod
    def _content(
        payload: JsonObject, *, key: str = "content"
    ) -> tuple[ContentBlock, ...]:
        try:
            return _CONTENT.validate_python(payload.get(key, ()))
        except ValidationError as exc:
            raise SnapshotProjectionError(f"{key} is invalid") from exc

    @staticmethod
    def _string(
        payload: JsonObject,
        key: str,
        *,
        default: str | None = None,
        allow_empty: bool = False,
    ) -> str:
        value = payload.get(key, default)
        if not isinstance(value, str) or (not allow_empty and not value):
            raise SnapshotProjectionError(f"{key} must be a string")
        return value

    @staticmethod
    def _optional_string(payload: JsonObject, key: str) -> str | None:
        value = payload.get(key)
        return value if isinstance(value, str) else None
