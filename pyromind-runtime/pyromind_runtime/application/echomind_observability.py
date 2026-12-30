"""Resolve bounded observation labels from product state, never from user text."""

import asyncio
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from uuid import uuid4

from pyromind_runtime.application.stage_analysis import ROLES
from pyromind_runtime.domain.commands import UserMessageCommand
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboards import DashboardContext
from pyromind_runtime.domain.echomind_chat import CHAT_PROFILE
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.preparation import PreparationState, ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot, TimelineOperation
from pyromind_runtime.ports.harness import ExternalTaskNotification
from pyromind_runtime.ports.observability import (
    ExecutionObservation,
    ExecutionObserver,
    NamedExecutionObserver,
    ObservationGroup,
)


logger = logging.getLogger(__name__)


# Summary is exported as a report subtree by the stage-report runner.
CHECKPOINT_ACTIVITY_NAMES = {
    "checkpoint_preflight": "Scoring Script Preflight",
    "checkpoint_preflight_status": "Preflight Status",
    "checkpoint_merge": "Model Preparation",
    "checkpoint_pilot": "First Checkpoint Verification Wait",
    "checkpoint_capacity": "Evaluation Slot Wait",
    "checkpoint_submission": "Platform Submission",
    "checkpoint_execution": "Platform Execution",
    "checkpoint_verified": "Scoring Verified",
    "checkpoint_publish": "Report Publication",
    "checkpoint_init_replay": "Init Prediction Replay",
    "checkpoint_evaluation": "Scoring Script Preparation and Submission",
    "checkpoint_report_validation": "Report Browser Validation",
}

_ACTIVE_STATES = {
    "preparing",
    "running",
    "waiting_platform",
    "waiting_analysis",
    "needs_input",
}

_STAGE_NAMES = {
    "preparation": "Preparation",
    "init": "Init",
    "plan": "Plan",
    "project": "Project",
    "reward": "Reward",
    "dataset": "Dataset",
    "train": "Train",
    "eval": "Eval",
}


def _stage_kind(run: ExperimentExecutionView) -> str | None:
    kind = (run.stage_snapshot or {}).get("kind")
    return kind if isinstance(kind, str) and kind in _STAGE_NAMES else None


def report_stage_kind(snapshot: ConversationSnapshot, report_id: str) -> str | None:
    for run in snapshot.experiment_executions or ():
        if report_id in run.registered_report_ids:
            return _stage_kind(run)
    for job in snapshot.stage_analyses:
        if job.report_version_id == report_id:
            return next(
                (kind for kind, role in ROLES.items() if role == job.role), None
            )
    return None


def user_turn_label(
    snapshot: ConversationSnapshot, command: UserMessageCommand, context: RequestContext
) -> tuple[str, str]:
    if context.profile_id == CHAT_PROFILE:
        return "Chat · User Message", "chat"
    if command.train_recheck_run_id:
        return "Train · Submission Review", "train"

    runs = [
        run for run in snapshot.experiment_executions or () if run.role_id == "main"
    ]
    if not runs:
        return (
            "Preparation · Follow-up Request"
            if snapshot.timeline
            else "Preparation · Initial Request",
            "preparation",
        )

    # Old rounds and superseded attempts can still have an open state.
    sequence = max(run.plan_sequence or 0 for run in runs)
    latest: dict[str, ExperimentExecutionView] = {}
    for run in runs:
        if (run.plan_sequence or 0) != sequence:
            continue
        previous = latest.get(run.task_id)
        if previous is None or (run.plan_attempt or 1) >= (previous.plan_attempt or 1):
            latest[run.task_id] = run
    if context.plan_task_id:
        selected = latest.get(context.plan_task_id)
        kind = _stage_kind(selected) if selected else None
    else:
        kinds = {
            _stage_kind(run) for run in latest.values() if run.state in _ACTIVE_STATES
        }
        kind = next(iter(kinds)) if len(kinds) == 1 else None
    label = _STAGE_NAMES[kind] if kind else "Project"
    action = "Live Guidance" if command.immediate else "User Message"
    return f"{label} · {action}", kind or "project"


def dispatch_observation(command: UserMessageCommand) -> ExecutionObservation:
    return ExecutionObservation(
        {
            "activity": "user_turn",
            "immediate": command.immediate,
            "message_characters": sum(
                len(p.text) for p in command.content if isinstance(p, TextContent)
            ),
            "content_blocks": len(command.content),
            "workflow_attached": command.workflow_xyflow is not None,
        }
    )


def _task_id(value: object) -> str | None:
    if (
        isinstance(value, (str, int))
        and str(value).isascii()
        and str(value).isdigit()
        and len(str(value)) <= 20
    ):
        return str(value)
    return None


def _timestamp(value: object) -> datetime | None:
    if isinstance(value, str):
        try:
            timestamp = datetime.fromisoformat(value)
            if timestamp.tzinfo is not None:
                return timestamp
        except ValueError:
            pass
    return None


def _execution_group(run: ExperimentExecutionView) -> ObservationGroup | None:
    stage_id = run.stage_id or (run.stage_snapshot or {}).get("id")
    kind = _stage_kind(run)
    if (
        kind
        and isinstance(stage_id, str)
        and stage_id
        and run.plan_sequence is not None
    ):
        return ObservationGroup(kind, run.project_id, stage_id, run.plan_sequence)
    return None


def _platform_group(stage: str, task_id: object) -> ObservationGroup | None:
    task = _task_id(task_id)
    return ObservationGroup(stage, f"platform:{task}") if task else None


def _platform_stage(
    payload: JsonObject, snapshot: ConversationSnapshot
) -> tuple[str, ObservationGroup | None]:
    correlation = payload.get("correlation")
    if not isinstance(correlation, dict):
        correlation = {}
    ref = correlation.get("execution")
    if not isinstance(ref, dict):
        ref = {}
    for run in reversed(snapshot.experiment_executions or ()):
        if (
            run.platform_task_id and run.platform_task_id == payload.get("task_id")
        ) or (
            ref.get("task_id") == run.task_id
            and ref.get("project_id") == run.project_id
            and ref.get("plan_sequence") == run.plan_sequence
            and ref.get("attempt") == run.plan_attempt
        ):
            return _stage_kind(run) or "project", _execution_group(run)
    if payload.get("kind") == "data_preparation":
        stage = "dataset"
    elif not snapshot.project and not ref:
        stage = "init"
    else:
        stage = "eval" if correlation.get("task_kind") == "evaluation" else "project"
    return stage, _platform_group(stage, payload.get("task_id"))


def notification_group(
    snapshot: ConversationSnapshot,
    notification: ExternalTaskNotification,
    *,
    report_id: str | None = None,
    baseline_task: str | None = None,
) -> ObservationGroup | None:
    """Resolve only scheduler-bound work. Never guess between concurrent tasks."""
    if not notification.trigger_turn or (
        notification.correlation and notification.correlation.type != "main"
    ):
        return None
    if baseline_task:
        return _platform_group("init", baseline_task)
    runs = [r for r in snapshot.experiment_executions or () if r.role_id == "main"]
    if report_id:
        for run in reversed(runs):
            if report_id in run.registered_report_ids:
                return _execution_group(run)
        for analysis in snapshot.stage_analyses:
            if analysis.report_version_id == report_id:
                kind = report_stage_kind(snapshot, report_id)
                if kind:
                    return ObservationGroup(
                        kind,
                        analysis.project_id,
                        analysis.stage_id,
                        analysis.plan_sequence,
                    )
        return None
    if notification.kind == "project_start":
        sequence = max((r.plan_sequence or 0 for r in runs), default=0)
        candidates = {
            _execution_group(r)
            for r in runs
            if r.plan_sequence == sequence
            and r.state in (_ACTIVE_STATES | {"queued"})
            and _stage_kind(r) == notification.stage_kind
        }
        if len(candidates) == 1:
            return candidates.pop()
    if notification.kind in ("workflow_run", "data_preparation", "project_continue"):
        return _platform_stage(
            {
                "task_id": notification.task_id,
                "kind": notification.kind,
                "correlation": notification.correlation.model_dump(mode="json")
                if notification.correlation
                else None,
            },
            snapshot,
        )[1]
    return None


@contextmanager
def dashboard_activity(
    observer: ExecutionObserver | None,
    scope: DashboardContext,
    action: str,
    inputs: JsonObject,
    *,
    parent: str | None = None,
) -> Iterator[tuple[str | None, JsonObject]]:
    """Attach independent presentation work to its stage, without report data."""
    stage = scope.stage_type
    if stage not in {"dataset", "train", "eval"} or not isinstance(
        observer, NamedExecutionObserver
    ):
        yield None, {}
        return
    detail = ExecutionObservation(inputs=inputs, parent_run_id=parent)
    if not parent:
        detail.group = ObservationGroup(
            stage, scope.project_id, scope.project_node_id, scope.plan_sequence
        )
    key = uuid4().hex
    try:
        observer.start_named(
            scope.conversation_id,
            key,
            name=f"{_STAGE_NAMES[stage]} · {action}",
            stage_kind=stage,
            activity_role="dashboard_authoring",
            activity=detail,
        )
    except Exception:
        logger.warning("Dashboard observation start failed")
        key = ""
    status = "error"
    try:
        yield key or None, detail.outputs
        status = "completed"
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    finally:
        if key:
            try:
                observer.finish(scope.conversation_id, key, status)
            except Exception:
                logger.warning("Dashboard observation finish failed")


def _emit(
    observer: NamedExecutionObserver,
    conversation: str,
    stage: str,
    action: str,
    detail: ExecutionObservation,
    status: str = "completed",
    *,
    tool_name: str | None = None,
) -> None:
    run_id = uuid4().hex
    label = f"{_STAGE_NAMES[stage]} · {action}"
    if tool_name:
        detail.inputs["action"] = label
    observer.start_named(
        conversation,
        run_id,
        name=tool_name or label,
        stage_kind=stage,
        activity_role="workflow_tool" if tool_name else "workflow_transition",
        activity=detail,
    )
    observer.finish(conversation, run_id, status)


_SUBMISSION_DURATION = re.compile(
    r"^Workflow submission: (training_data_validation|inference_storage_validation|"
    r"platform_create) (completed in|failed after) ([0-9]{1,6}\.[0-9])s$",
    re.MULTILINE,
)


def _submission_timings(operation: TimelineOperation) -> JsonObject:
    # These are elapsed times reported by the SDK, not platform timestamps.
    timings: JsonObject = {}
    for block in operation.output:
        if not isinstance(block, TextContent):
            continue
        for phase, outcome, elapsed in _SUBMISSION_DURATION.findall(
            block.text[:32_768]
        ):
            timings[f"{phase}_ms"] = round(float(elapsed) * 1000)
            if outcome == "failed after":
                timings["failed_phase"] = phase
    return timings


def _operation_stage(snapshot: ConversationSnapshot, op: TimelineOperation) -> str:
    runs = [
        run for run in snapshot.experiment_executions or () if run.role_id == "main"
    ]
    for run in reversed(runs):
        if op.task_id in (run.task_id, run.run_id) or op.run_id == run.run_id:
            return _stage_kind(run) or "project"
    latest = {
        _stage_kind(run)
        for run in runs
        if run.state in _ACTIVE_STATES and run.plan_sequence == runs[-1].plan_sequence
    }
    if len(latest) == 1:
        return next(iter(latest)) or "project"
    return "project" if runs or snapshot.project else "preparation"


@dataclass(slots=True)
class WorkflowBindings:
    """Identifiers only, for tools that run before their stage has an execution."""

    tasks: dict[str, ObservationGroup] = field(default_factory=dict)
    baseline_callback: tuple[str, ObservationGroup] | None = None
    project_start: tuple[str, ObservationGroup] | None = None

    def bind_plan(self, project: ProjectView | None) -> None:
        if self.project_start:
            _, entry = self.project_start
            if (
                not project
                or project.project_id != entry.scope
                or project.plan_sequence != entry.plan_sequence
            ):
                self.project_start = None
        if not project:
            self.tasks.clear()
            return
        groups = {
            stage.id: ObservationGroup(
                stage.kind, project.project_id, stage.id, project.plan_sequence
            )
            for stage in project.plan.stages
            if stage.kind
            and stage.kind in _STAGE_NAMES
            and stage.enabled
            and not stage.placeholder
        }
        self.tasks = {
            task.id: groups[task.stage_id]
            for task in project.plan.tasks
            if task.stage_id in groups
        }

    def resolve(
        self, op: TimelineOperation, stage: str, snapshot: ConversationSnapshot
    ) -> ObservationGroup | None:
        if (
            self.baseline_callback
            and op.task_id == self.baseline_callback[0]
            and op.name == "set_preparation_plan"
        ):
            return self.baseline_callback[1]
        args = op.arguments if isinstance(op.arguments, dict) else {}
        if op.name == "record_plan_task":
            task_id = args.get("task_id")
            task = self.tasks.get(task_id) if isinstance(task_id, str) else None
            if task and task.plan_sequence == args.get("plan_sequence"):
                return task
        if stage == "eval" and op.name in {"get_available_gpu", "run_checkpoint_eval"}:
            node = args.get("node_id")
            groups = {
                group
                for task_id, group in self.tasks.items()
                if group.stage_kind == stage
                and (not node or node in (task_id, group.stage_id))
                and any(
                    run.project_id == group.scope
                    and run.plan_sequence == group.plan_sequence
                    and run.role_id == "main"
                    and run.state in _ACTIVE_STATES
                    for run in snapshot.experiment_executions or ()
                )
            }
            if len(groups) == 1:
                return groups.pop()
        return None


def _operation_group(
    snapshot: ConversationSnapshot,
    op: TimelineOperation,
    stage: str,
    callback: ObservationGroup | None,
) -> ObservationGroup | None:
    args = op.arguments if isinstance(op.arguments, dict) else {}
    details = op.details if isinstance(op.details, dict) else {}
    if op.name == "run_checkpoint_eval" and details.get("managed") is True:
        run_id, node = details.get("training_run"), details.get("stage_id")
        if isinstance(run_id, str) and isinstance(node, str):
            return ObservationGroup.checkpoint(run_id, node)
    matches = [
        run
        for run in snapshot.experiment_executions or ()
        if run.role_id == "main" and _stage_kind(run) == stage
    ]
    for run in reversed(matches):
        if op.name == "record_plan_task":
            if (
                run.task_id == args.get("task_id")
                and run.plan_sequence == args.get("plan_sequence")
                and (run.plan_attempt or 1) == args.get("attempt", 1)
            ):
                return _execution_group(run)
        elif (
            op.run_id == run.run_id
            or (
                op.task_id
                and op.task_id in (run.run_id, run.task_id, run.platform_task_id)
            )
            or (run.platform_task_id and args.get("task_id") == run.platform_task_id)
        ):
            return _execution_group(run)
    if callback and callback.stage_kind == stage and op.name != "record_plan_task":
        return callback
    # A single active stage can supply the context for tools without a task ID.
    # Never put work from a new plan into an old, still-open stage.
    if op.name != "record_plan_task" and matches:
        sequence = max(
            (r.plan_sequence or 0 for r in snapshot.experiment_executions or ()),
            default=0,
        )
        groups = {
            _execution_group(r)
            for r in matches
            if r.plan_sequence == sequence and r.state in _ACTIVE_STATES
        }
        if len(groups) == 1:
            return groups.pop()
    return None


def _operation_observation(
    snapshot: ConversationSnapshot,
    op: TimelineOperation,
    bindings: WorkflowBindings | None = None,
) -> tuple[str, str, ExecutionObservation] | None:
    args = op.arguments if isinstance(op.arguments, dict) else {}
    details = op.details if isinstance(op.details, dict) else {}
    # During project_start the queue may still be the only evidence of
    # the entry stage. Use the exact callback binding, never another turn.
    entry = bindings.project_start if bindings else None
    callback = entry[1] if entry and entry[0] == op.task_id else None
    stage = callback.stage_kind if callback else _operation_stage(snapshot, op)
    inputs: JsonObject = {}
    outputs: JsonObject = {"outcome": op.status}
    if op.name == "ask_user":
        questions = args.get("questions")
        if not isinstance(questions, list):
            questions = []
        model = any(
            isinstance(q, dict)
            and isinstance(identifier := q.get("id"), str)
            and re.search(r"(?:^|_)base_model(?:$|_)", identifier)
            for q in questions
        )
        action = "Select Base Model" if model else "Request User Decision"
        inputs["question_count"] = len(questions)
        inputs["option_count"] = sum(
            len(options)
            for q in questions
            if isinstance(q, dict) and isinstance(options := q.get("options"), list)
        )
        response = details.get("user_input")
        outputs["answered"] = (
            isinstance(response, dict) and response.get("status") == "answered"
        )
    elif op.name in {"set_preparation_plan", "set_iteration_plan"}:
        stage = "plan"
        action = (
            "Save Training Plan"
            if op.name == "set_preparation_plan"
            else "Save Iteration Plan"
        )
        plan = args.get("plan")
        if isinstance(plan, dict):
            for key in ("stages", "tasks"):
                if isinstance(items := plan.get(key), list):
                    inputs[key.removesuffix("s") + "_count"] = len(items)
        for key in ("revision", "approval_required"):
            if type(details.get(key)) in (int, bool):
                outputs[key] = details[key]
    elif op.name == "training_analysis" and args.get("operation") == "artifacts":
        stage, action = "train", "Inspect Training Artifacts"
        inputs["platform_task_id"] = _task_id(args.get("task_id"))
        result = details.get("result")
        if isinstance(result, dict) and isinstance(
            nodes := result.get("training_nodes"), list
        ):
            outputs["training_nodes"] = len(nodes)
            outputs["complete_checkpoints"] = sum(
                1
                for node in nodes
                if isinstance(node, dict)
                and isinstance(points := node.get("checkpoints"), list)
                for point in points
                if isinstance(point, dict) and point.get("complete") is True
            )
        lineage = details.get("lineage")
        if isinstance(lineage, dict) and type(lineage.get("checkpoints")) is int:
            outputs["registered_checkpoints"] = lineage["checkpoints"]
    elif op.name == "record_plan_task":
        status = args.get("business_status")
        if status not in ("completed", "failed", "blocked", "pending", "in_progress"):
            return None
        action = {
            "completed": "Record Task Completion",
            "failed": "Record Task Failure",
            "blocked": "Record Task Blocker",
            "pending": "Record Pending Task",
            "in_progress": "Record Task Execution",
        }[str(status)]
        stage = "plan"
        for run in reversed(snapshot.experiment_executions or ()):
            if (
                run.role_id == "main"
                and run.task_id == args.get("task_id")
                and run.plan_sequence == args.get("plan_sequence")
                and (run.plan_attempt or 1) == args.get("attempt", 1)
            ):
                stage = _stage_kind(run) or stage
                break
        inputs["requested_status"] = status
        outputs["write_verified"] = op.status == "completed"
        if isinstance(paths := args.get("evidence_paths"), list):
            inputs["evidence_count"] = len(paths)
    elif op.name == "validate_workflow_dsl":
        action = "Validate Workflow"
        if "/init/" in str(args.get("dsl_path") or ""):
            stage = "init"
        for key in ("errors", "warnings"):
            if isinstance(items := details.get(key), list):
                outputs[key.removesuffix("s") + "_count"] = len(items)
        if isinstance(valid := details.get("valid"), bool):
            outputs["valid"] = valid
    elif op.name == "get_available_gpu":
        action = "Check GPU Availability"
        if args.get("purpose") in ("evaluation", "eval"):
            stage = "eval"
        inputs["wait_for_available"] = args.get("wait_for_available") is True
        if type(details.get("gpu_probes")) is int:
            outputs["probe_count"] = details["gpu_probes"]
    elif op.name == "run_checkpoint_eval" and args.get("operation") == "watch":
        stage, action = "eval", "Register Checkpoint Watch"
        if type(args.get("gpu_count")) is int:
            inputs["gpu_count"] = args["gpu_count"]
        outputs["managed"] = details.get("managed") is True
    elif op.name in {
        "review_reward_cases",
        "review_iteration_reward",
        "review_iteration_reward_cases",
    }:
        stage = "reward"
        action = (
            "Review Scored Examples"
            if op.name == "review_reward_cases"
            else "Review Iteration Examples"
        )
    elif op.name == "terminal":
        command = args.get("command")
        if not isinstance(command, str):
            return None
        source = command[:8192] + "\n" + command[-8192:]
        if re.search(
            r"\bsubmit_(?:(?:validated_)?workflow|prediction_init)\s*\(", source
        ):
            if re.search(
                r"\b(?:submit_init|stage_init)\.py\b|/init/|\bprepare-init\.json\b|"
                r"\b(?:stage|submit)_prediction_init\b|\bPYROMIND_PREPARATION_CONVERSATION_ID\b",
                source,
            ):
                stage = "init"
            action = "Submit Platform Workflow"
            outputs.update(_submission_timings(op))
        elif re.search(
            r"\b(?:preview_training_manifests|preview_jsonl_schemas)\s*\(|\bplatform\.dataset_scan\b.*--preview\b",
            source,
            re.S,
        ):
            stage, action = "dataset", "Preview Dataset Manifests"
        elif re.search(
            r"\b(?:audit_image_splits|verify_training_splits)\s*\(|\bplatform\.dataset_scan\b.*--validation\b",
            source,
            re.S,
        ):
            stage, action = "dataset", "Audit Data Splits"
        elif re.search(r"\bstage_prediction_init\s*\(", source):
            stage, action = "init", "Build Evaluation Workflow"
        elif re.search(r"\bstage_iteration_score\s*\(", source):
            stage, action = "reward", "Build Evaluation Workflow"
        else:
            return None
        if type(details.get("exitCode")) is int:
            outputs["exit_code"] = details["exitCode"]
    else:
        return None
    inputs["tool"] = op.name
    if isinstance(timings := details.get("timings_ms"), dict):
        for key in ("queue", "execute", "sdk_environment", "command", "host_total"):
            if type(value := timings.get(key)) is int and value >= 0:
                outputs[f"{key}_ms"] = value
    group = _operation_group(snapshot, op, stage, callback)
    if not group and bindings:
        group = bindings.resolve(op, stage, snapshot)
        if group and op.name == "record_plan_task":
            stage = group.stage_kind
    info = ExecutionObservation(
        inputs,
        outputs,
        group=group,
        parent_run_id=op.run_id,
    )
    if op.started_at and op.completed_at and op.completed_at >= op.started_at:
        info.started_at_ns = int(op.started_at.timestamp() * 1_000_000_000)
        info.ended_at_ns = int(op.completed_at.timestamp() * 1_000_000_000)
        outputs["elapsed_ms"] = round(
            (op.completed_at - op.started_at).total_seconds() * 1000
        )
    return stage, action, info


def observe_workflow(
    observer: ExecutionObserver | None,
    conversation: str,
    *,
    event: ProductEvent | None = None,
    snapshot: ConversationSnapshot | None = None,
    preparation: PreparationState | None = None,
    project: ProjectView | None = None,
    bindings: WorkflowBindings | None = None,
) -> None:
    """Publish committed transitions without storage or platform calls."""
    if not isinstance(observer, NamedExecutionObserver):
        return
    try:
        if project:
            enabled = [
                s for s in project.plan.stages if s.enabled and not s.placeholder
            ]
            entry = preparation.entry_task if preparation else None
            group = next(
                (
                    ObservationGroup(
                        stage.kind, project.project_id, stage.id, project.plan_sequence
                    )
                    for stage in enabled
                    if entry
                    and stage.id == entry.stage_id
                    and stage.kind
                    and stage.kind in _STAGE_NAMES
                ),
                None,
            )
            _emit(
                observer,
                conversation,
                "plan",
                "Activate Approved Plan",
                ExecutionObservation(
                    {
                        "plan_sequence": project.plan_sequence,
                        "stage_count": len(enabled),
                    },
                    {
                        "enabled_stages": [
                            s.kind for s in enabled if s.kind in _STAGE_NAMES
                        ],
                        "task_count": len(project.plan.tasks),
                        "approval": "confirmed",
                    },
                    group=group,
                ),
            )
        elif preparation and preparation.baseline:
            baseline = preparation.baseline
            _emit(
                observer,
                conversation,
                "init",
                "Verify Baseline Results",
                ExecutionObservation(
                    {
                        "platform_task_id": _task_id(baseline.task_id),
                        "revision": preparation.revision,
                    },
                    {
                        "result": baseline.status,
                        "sample_count": baseline.total_samples,
                        "failed_samples": baseline.failed_samples,
                        "has_prediction_digest": bool(baseline.predictions_sha256),
                    },
                    group=_platform_group("init", baseline.task_id),
                    closes_group=True,
                ),
                "error" if baseline.status == "failed" else "completed",
            )
        elif (
            event
            and snapshot
            and event.type in {"operation.completed", "operation.failed"}
        ):
            # Pair by the committed event sequence, even if the same tool ID
            # was used by an earlier turn. Never infer success from a command.
            op = next(
                (
                    item
                    for item in reversed(snapshot.timeline)
                    if isinstance(item, TimelineOperation)
                    and item.completed_seq == event.seq
                    and item.item_id == event.payload.get("operation_id")
                    and item.category == "tool"
                ),
                None,
            )
            if op and (observation := _operation_observation(snapshot, op, bindings)):
                stage, action, info = observation
                # Only the trusted completion envelope can claim a recording.
                # Older runners sent an action label, whose stage may differ
                # while the entry task is still queued in the product snapshot.
                marker = event.payload.get("observed_tool")
                if marker == op.name or (marker == "bash" and op.name == "terminal"):
                    return
                if isinstance(marker, str):
                    prefix, _, recorded = marker.partition(" · ")
                    if prefix in _STAGE_NAMES.values() and recorded == action:
                        return
                failed = op.status == "failed" or info.outputs.get("valid") is False
                _emit(
                    observer,
                    conversation,
                    stage,
                    action,
                    info,
                    "error" if failed else "completed",
                    tool_name=None if marker else op.name,
                )
        elif (
            event
            and snapshot
            and event.type in {"external_task.submitted", "external_task.completed"}
        ):
            task = event.payload
            stage, group = _platform_stage(task, snapshot)
            result = task.get("status")
            if result not in {
                "succeeded",
                "failed",
                "cancelled",
                "terminated",
                "stopped",
                "pending",
                "running",
                "waiting",
            }:
                return
            info = ExecutionObservation(
                {"platform_task_id": _task_id(task.get("task_id")), "stage": stage},
                {"platform_status": result},
                group=group,
            )
            terminal = event.type == "external_task.completed"
            info.closes_group = bool(
                terminal
                and group
                and group.scope.startswith("platform:")
                and (stage != "init" or result != "succeeded")
            )
            if terminal:
                start = _timestamp(task.get("submitted_at"))
                end = _timestamp(task.get("updated_at"))
                if start and end and start <= end:
                    info.started_at_ns = int(start.timestamp() * 1_000_000_000)
                    info.ended_at_ns = int(end.timestamp() * 1_000_000_000)
                    info.outputs.update(
                        elapsed_ms=round((end - start).total_seconds() * 1000),
                        timing_scope="task registration to observed completion",
                    )
                info.outputs["callback_received"] = bool(task.get("callback_receipt"))
            _emit(
                observer,
                conversation,
                stage,
                "Platform Execution" if terminal else "Register Platform Task",
                info,
                "error" if terminal and result != "succeeded" else "completed",
            )
        elif event and event.type == "experiment_execution.changed":
            execution = ExperimentExecutionView.model_validate(
                event.payload["execution"]
            )
            stage = _stage_kind(execution)
            if not stage or execution.role_id != "main":
                return
            state = execution.state
            action = {
                "queued": "Queue Task",
                "preparing": "Prepare Execution",
                "needs_input": "Request Intervention",
                "blocked": "Task Blocked",
                "failed": "Task Failed",
                "cancelled": "Cancel Task",
            }.get(state)
            if state == "succeeded" and execution.report_state == "ready":
                action = "Register Task Results"
            if not action:
                return
            selection = execution.registered_checkpoint_model
            _emit(
                observer,
                conversation,
                stage,
                action,
                ExecutionObservation(
                    {
                        "plan_sequence": execution.plan_sequence,
                        "attempt": execution.plan_attempt,
                        "platform_task_id": _task_id(execution.platform_task_id),
                    },
                    {
                        "state": state,
                        "artifact_count": len(execution.artifacts or []),
                        "blocker_count": len(execution.blockers or []),
                        "report_ready": execution.report_state == "ready",
                        **(
                            {"selected_step": selection[0], "has_selected_model": True}
                            if selection
                            else {}
                        ),
                    },
                    group=_execution_group(execution),
                    started_at_ns=int(event.occurred_at.timestamp() * 1_000_000_000),
                    ended_at_ns=int(event.occurred_at.timestamp() * 1_000_000_000),
                    closes_group=state in ("succeeded", "failed", "cancelled"),
                ),
                "error"
                if state in ("failed", "blocked")
                else "cancelled"
                if state == "cancelled"
                else "completed",
            )
    except Exception:
        logger.exception("Could not observe workflow transition")
