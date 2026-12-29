"""Project the main session's business decisions alongside registered platform facts."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import get_args

from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.application.model_evaluation_plan import (
    check_inference_receipt,
    frozen_checkpoint_training,
    inference_paths,
    training_dataset_inputs,
    verified_input_path,
    with_checkpoint_selection,
)
from pyromind_runtime.application.stage_analysis import artifact_belongs_to_execution
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_execution import (
    ExperimentExecutionView,
    TrainBlock,
    TrainBlockStatus,
)
from pyromind_runtime.domain.experiment_plans import (
    PLAN_DOCUMENT_MAX_BYTES,
    PLAN_DOCUMENT_MAX_MIB,
    ExperimentContext,
    ExperimentTask,
)
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.pipeline import PipelineRun
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    ExternalTaskState,
    TimelineOperation,
)
from pyromind_runtime.domain.storage_paths import (
    StoragePathError,
    from_storage_api_path,
    normalize_workspace_path,
    to_storage_api_path,
)
from pyromind_runtime.domain.versions import ArtifactVersion


logger = logging.getLogger(__name__)

PLAN_PATH = "public_data/workflowPLAN.json"
CHECKPOINT_SELECTION_PENDING = "checkpoint_selection_pending"
INVALID_PLAN_STATUS = (
    "工作流任务的 business_status 无效。请使用 pending、in_progress、"
    "blocked、completed 或 failed。"
)
UNSUBMITTED_TURN_PAUSED = "unsubmitted_turn_paused"
DATASET_STUDIO_REOPENED = "dataset_studio_reopened"
SFT_INIT_REJECTED = "sft_init_rejected"
UNSUBMITTED_TURN_PAUSED_REASON = (
    "本轮执行已停止，当前步骤尚未提交平台任务。可继续当前步骤，沿用本次执行。"
)
_BUSINESS_STATES = {
    "pending": "queued",
    "in_progress": "preparing",
    "blocked": "needs_input",
    "completed": "succeeded",
    "failed": "failed",
}


def dataset_revision_evidence(
    events: tuple[ProductEvent, ...], run: ExperimentExecutionView, *, local_only: bool
) -> None:
    """An answered preflight can precede issuance of any Studio address."""
    started = waiting = answered = False
    questions: set[str] = set()
    requests: dict[str, str | None] = {}
    terminals: set[str] = set()
    for event in events:
        payload = event.payload
        if event.type == "experiment_execution.changed":
            row = payload.get("execution")
            if not isinstance(row, dict) or row.get("run_id") != run.run_id:
                continue
            if row.get("state") in {"queued", "preparing"}:
                started = True
                answered = False
                questions.clear()
                requests.clear()
            waiting = row.get("state") == "needs_input"
            if (
                row.get("platform_task_id")
                or row.get("platform_task_ids")
                or row.get("execution_outputs")
                or row.get("state") not in {"queued", "preparing", "needs_input"}
            ):
                raise ValueError(
                    "Dataset has prior submission evidence; reconcile first"
                )
        if not started:
            continue
        operation_id = payload.get("operation_id")
        request_id = payload.get("request_id")
        if waiting and isinstance(operation_id, str):
            if event.type == "operation.started" and payload.get("name") == "ask_user":
                questions.add(operation_id)
            if (
                event.type == "input.requested"
                and not payload.get("task_run_id")
                and operation_id in questions
                and isinstance(request_id, str)
            ):
                requests[request_id] = event.run_id
        if (
            event.type == "input.resolved"
            and isinstance(request_id, str)
            and request_id in requests
            and requests.pop(request_id) == event.run_id
        ):
            answered = payload.get("outcome") == "answered" and bool(
                payload.get("answers")
            )
        if not local_only:
            continue
        # With no signed lookup address, require positive evidence of a
        # local preflight. Unknown tools and unfinished terminals fail closed.
        if event.type == "operation.started":
            if payload.get("name") == "terminal" and isinstance(operation_id, str):
                terminals.add(operation_id)
            elif payload.get("name") not in (
                "read",
                "write",
                "edit",
                "find",
                "grep",
                "ls",
                "sdk_query",
                "sdk_describe",
                "inspect_inputs",
                "get_available_gpu",
                "ask_user",
                "set_iteration_plan",
                "validate_workflow_dsl",
            ):
                raise ValueError("Cannot verify a local-only Dataset preflight")
        elif (
            event.type in {"operation.completed", "operation.failed"}
            and isinstance(operation_id, str)
            and operation_id in terminals
        ):
            details = payload.get("details")
            if not isinstance(details, dict) or details.get("execution_mode") not in (
                "local",
                "sdk_local",
            ):
                raise ValueError("Missing Studio address for Dataset submission check")
            terminals.remove(operation_id)
    if not waiting or not answered or terminals:
        raise ValueError("Dataset revision requires an answered, settled preflight")


def plan_continuation_id(project: ProjectView, task_id: str, attempt: int) -> str:
    # Keep first-attempt IDs stable for persisted queues and histories.
    prefix = "project-continue:" if attempt == 1 else f"project-continue:{attempt}:"
    return f"{prefix}{project.project_id}:{task_id}"


def resumable_plan_execution(
    project: ProjectView,
    snapshot: ConversationSnapshot,
    *,
    task_ids: set[str] | None = None,
) -> ExperimentExecutionView | None:
    if (
        snapshot.status not in {"idle", "finished", "paused", "error"}
        or snapshot.active_run_id
        or snapshot.pending_inputs
        or snapshot.pending_permissions
        or snapshot.experiment_queue
        or any(
            task.status in {"pending", "running", "waiting"}
            for task in snapshot.external_tasks
        )
    ):
        return None
    stages = {
        stage.id
        for stage in project.plan.stages
        if stage.enabled and not stage.placeholder
    }
    tasks = {
        task.id
        for task in project.plan.tasks
        if task.stage_id in stages
        and task.kind != "analysis"
        and (task_ids is None or task.id in task_ids)
    }
    current: dict[str, ExperimentExecutionView] = {}
    for run in snapshot.experiment_executions or ():
        if (
            run.project_id != project.project_id
            or run.plan_sequence != project.plan_sequence
            or run.role_id != "main"
            or run.task_id not in tasks
        ):
            continue
        previous = current.get(run.task_id)
        if previous is None or (run.plan_attempt or 1) > (previous.plan_attempt or 1):
            current[run.task_id] = run
    last_turn = {}
    for turn in (snapshot.task_runs or {}).values():
        prior = last_turn.get(turn.task_id)
        if prior is None or prior.seq < turn.seq:
            last_turn[turn.task_id] = turn
    candidates = [
        run
        for run in current.values()
        if (
            run.state == "preparing"
            or (
                run.state == "queued"
                and not run.blockers
                and (
                    turn := last_turn.get(
                        plan_continuation_id(
                            project, run.task_id, run.plan_attempt or 1
                        )
                    )
                )
                is not None
                and turn.status == "paused"
            )
            or (
                run.state == "needs_input"
                and (not run.blockers or run.blockers == (UNSUBMITTED_TURN_PAUSED,))
            )
        )
        and not run.platform_task_id
        and not run.platform_task_ids
        and not run.preparation_run_id
        and not run.report_input_paths
        and not run.registered_report_ids
    ]
    return candidates[0] if len(candidates) == 1 else None


def pause_unsubmitted_plan_execution(
    run: ExperimentExecutionView, snapshot: ConversationSnapshot
) -> ExperimentExecutionView:
    if (
        run.role_id != "main"
        or run.state != "preparing"
        or run.platform_task_id
        or run.platform_task_ids
        or run.preparation_run_id
        or run.report_input_paths
        or run.registered_report_ids
        or snapshot.pending_inputs
        or snapshot.pending_permissions
        or snapshot.experiment_queue
        or any(
            task.status in {"pending", "running", "waiting"}
            for task in snapshot.external_tasks
        )
    ):
        return run
    return run.model_copy(
        update={
            "state": "needs_input",
            "waiting_reason": run.waiting_reason or UNSUBMITTED_TURN_PAUSED_REASON,
            "blockers": (*run.blockers, UNSUBMITTED_TURN_PAUSED),
        }
    )


def _business_status(row: dict) -> object:
    status = row.get("business_status")
    # Historical agents recorded the SDK's temporary dependency gate in the ledger.
    return "pending" if status == "pending_execution_context" else status


_RUNTIME_TASK_FIELDS = (
    "business_status",
    "blocked_by",
    "plan_attempt",
    "attempt",
    "platform_task_id",
    "actual_platform_task_id",
    "report_version_id",
    "next_action",
    "verified_outputs",
    "evidence_paths",
)


def _plan_run_id(
    prefix: str, row: dict, runs: list[ExperimentExecutionView]
) -> str | None:
    attempts = [row[key] for key in ("plan_attempt", "attempt") if key in row]
    if any(type(n) is not int or n < 1 or n != attempts[0] for n in attempts):
        return None
    explicit = f"{prefix}:{attempts[0]}" if attempts else None

    # A plan can cite an existing receipt, but only a submission can bind one.
    receipts = [
        row[key]
        for key in ("platform_task_id", "actual_platform_task_id")
        if row.get(key) is not None
        and not (
            row[key] == "pending_submission"
            and _business_status(row) in ("pending", "in_progress")
        )
    ]
    if receipts:
        if any(not isinstance(ref, str) or ref != receipts[0] for ref in receipts):
            return None
        matches = [
            run.run_id
            for run in runs
            if receipts[0] in (run.platform_task_id, *run.platform_task_ids)
        ]
        if explicit is not None:
            return explicit if explicit in matches else None
        return matches[0] if len(matches) == 1 else None
    if explicit is not None:
        return explicit
    first = f"{prefix}:1"
    return first if all(run.run_id == first for run in runs) else None


_TRAIN_BLOCK_GUIDANCE = (
    "For an unsubmitted Train, blocked requires next_action as an object with "
    "status, reason (specific corrective action) and evidence. Use check_failed "
    "for an observed violation, platform_error for a concrete platform or Watch "
    "error, submission_uncertain for an unresolved receipt, user_decision for "
    "a real user choice, or required_check with evidence quoting the exact "
    "approved requirement. An unavailable optional diagnostic is not a failed "
    "check. Keep in_progress, verify the actual requirement using available "
    "evidence and continue this attempt. Never bypass a required check or "
    "resubmit an uncertain job."
)
_TRAIN_BLOCK_STATUSES = get_args(TrainBlockStatus)


def has_training_requirement(
    plan: ExperimentContext, task: ExperimentTask, evidence: str
) -> bool:
    approved = (
        plan.goal,
        *plan.constraints,
        task.description,
        *(condition.description for condition in task.completion_conditions),
    )
    return any(evidence.strip() in text for text in approved)


def validate_train_blocks(
    project: ProjectView, rows: list, snapshot: ConversationSnapshot
) -> None:
    """Validate new pre-submit decisions without rewriting historical ledgers."""
    stages = {s.id for s in project.plan.stages if s.kind == "train" and s.enabled}
    trains = {
        t.id: t
        for t in project.plan.tasks
        if t.stage_id in stages and t.kind == "train_run"
    }
    for row in rows:
        if not isinstance(row, dict) or row.get("business_status") != "blocked":
            continue
        task_id = row.get("id")
        task = trains.get(task_id) if isinstance(task_id, str) else None
        if not task or task.id in project.superseded_task_ids:
            continue
        attempt = row.get("attempt", row.get("plan_attempt", 1))
        previous = next(
            (
                run
                for run in snapshot.experiment_executions or ()
                if run.project_id == project.project_id
                and run.plan_sequence == project.plan_sequence
                and run.role_id == "main"
                and run.task_id == task.id
                and (run.plan_attempt or 1) == attempt
            ),
            None,
        )
        action = row.get("next_action")
        if previous and (
            previous.platform_task_id
            or previous.platform_task_ids
            or (
                previous.state == "needs_input"
                and isinstance(action, str)
                and action == previous.waiting_reason
            )
        ):
            continue
        if (
            not isinstance(action, dict)
            or action.get("status") not in _TRAIN_BLOCK_STATUSES
        ):
            raise ValueError(_TRAIN_BLOCK_GUIDANCE)
        for field in ("reason", "evidence"):
            if not isinstance(action.get(field), str) or not action[field].strip():
                raise ValueError(_TRAIN_BLOCK_GUIDANCE)
        if action["status"] == "required_check":
            if not has_training_requirement(project.plan, task, action["evidence"]):
                raise ValueError(
                    "For an unsubmitted Train with required_check, set "
                    "evidence to the approved text alone without added quotes "
                    "or explanations. Put the explanation in reason. If no "
                    "approved requirement applies, keep in_progress."
                )


def plan_executions(
    project: ProjectView,
    rows: list,
    versions: Iterable[ArtifactVersion] = (),
    *,
    registered: Iterable[ExperimentExecutionView] = (),
    require_canonical_delivery: bool = False,
) -> Iterator[ExperimentExecutionView]:
    tasks = {task.id: task for task in project.plan.tasks}
    stages = {stage.id: stage for stage in project.plan.stages}
    reports = {
        v.id: v
        for v in versions
        if v.kind in {"report", "evaluation"} and v.state == "ready"
    }
    history: dict[str, list[ExperimentExecutionView]] = {}
    for run in registered:
        if run.project_id == project.project_id and run.role_id == "main":
            history.setdefault(run.task_id, []).append(run)
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            continue
        task = tasks.get(row["id"])
        if not task or row.get("stage_id") != task.stage_id:
            continue
        run_id = _plan_run_id(
            f"{project.project_id}:{task.id}", row, history.get(task.id, [])
        )
        status = _business_status(row)
        if run_id is None or status is None or status == "ready_blocked":
            continue
        state = _BUSINESS_STATES.get(status) if isinstance(status, str) else None
        if state is None and any(
            run.run_id == run_id and run.state not in {"queued", "needs_input"}
            for run in history.get(task.id, ())
        ):
            continue
        report_id = row.get("report_version_id")
        report = reports.get(report_id) if isinstance(report_id, str) else None
        stage = stages[task.stage_id]
        if not stage.enabled or stage.placeholder:
            continue
        action = row.get("next_action")
        if (
            status == "blocked"
            and isinstance(action, dict)
            and action.get("status") == "blocked_before_submission"
            and not (row.get("platform_task_id") or row.get("actual_platform_task_id"))
        ):
            submitted = next(
                (
                    run
                    for run in history.get(task.id, ())
                    if run.run_id == run_id
                    and run.plan_sequence == project.plan_sequence
                    and run.state == "waiting_platform"
                    and run.platform_task_id
                ),
                None,
            )
            if submitted is not None:
                yield submitted
                continue
        train_block = None
        if (
            status == "blocked"
            and stage.kind == "train"
            and isinstance(action, dict)
            and action.get("status") in _TRAIN_BLOCK_STATUSES
        ):
            # Keep the UI reason readable without losing the validated evidence
            # required by the same-round revision check. Older rows may lack it.
            if all(
                isinstance(action.get(k), str) and action[k].strip()
                for k in ("reason", "evidence")
            ):
                train_block = TrainBlock(
                    status=action["status"],
                    reason=action["reason"],
                    evidence=action["evidence"],
                )
            action = action.get("reason")
        run = ExperimentExecutionView(
            run_id=run_id,
            project_id=project.project_id,
            plan_sequence=project.plan_sequence,
            plan_attempt=int(run_id.rsplit(":", 1)[1]),
            stage_id=task.stage_id,
            stage_snapshot=stage.model_dump(mode="json"),
            task_id=task.id,
            task_name=task.name,
            role_id="main",
            intent="execute",
            state=state or "needs_input",
            report_state="not_started",
            report_required=task.report_output is not None,
            train_block=train_block,
            waiting_reason=(
                INVALID_PLAN_STATUS
                if state is None
                else action
                if status == "blocked" and isinstance(action, str)
                else None
            ),
        )
        if report and (task.report_output is None or not require_canonical_delivery):
            run = with_plan_report(run, report)
        validate_persisted_payload(run.model_dump(mode="json"))
        yield run


def preparation_baseline_execution(
    project: ProjectView,
) -> ExperimentExecutionView | None:
    """Project a verified preparation receipt onto its approved Init bench task."""
    baseline = project.baseline
    if (
        project.sft_init_task_id
        or baseline is None
        or baseline.status != "completed"
        or not baseline.task_id
        or not baseline.predictions_sha256
        or (project.cluster and baseline.cluster != project.cluster)
    ):
        return None
    identities = {baseline.task_id, baseline.run_id}
    init_stages = {
        stage.id: stage
        for stage in project.plan.stages
        if stage.kind == "init" and stage.enabled and not stage.placeholder
    }
    stages = {
        stage_id: stage
        for stage_id, stage in init_stages.items()
        if identities.intersection(project.plan.stage_executions.get(stage_id, ()))
    }
    if baseline.purpose == "training_plan" and not any(
        project.plan.stage_executions.get(stage_id) for stage_id in init_stages
    ):
        stages = init_stages
    tasks = [
        t for t in project.plan.tasks if t.kind == "bench" and t.stage_id in stages
    ]
    if len(tasks) != 1:
        return None
    task = tasks[0]
    stage = stages[task.stage_id]
    try:
        output_root = from_storage_api_path(baseline.output_dir)
    except StoragePathError:
        return None
    predictions = [
        output.name
        for output in task.outputs
        if output.kind == "trajectory"
        or (output.kind == "evaluation" and output.name == "baseline_predictions")
    ]
    report_path = f"{output_root}/report.json"
    report = task.report_output
    return ExperimentExecutionView(
        run_id=f"{project.project_id}:{task.id}:1",
        project_id=project.project_id,
        plan_sequence=project.plan_sequence,
        stage_snapshot=stage.model_dump(mode="json"),
        plan_attempt=1,
        stage_id=stage.id,
        task_id=task.id,
        task_name=task.name,
        role_id="main",
        intent="execute",
        state="succeeded",
        report_state="not_started",
        report_required=report is not None,
        preparation_run_id=baseline.run_id,
        platform_task_id=baseline.task_id,
        execution_outputs={predictions[0]: f"{output_root}/predictions.jsonl"}
        if len(predictions) == 1
        else {},
        delivery_outputs={report.name: report_path} if report else {},
        report_uri=to_storage_api_path(report_path),
    )


def has_plan_report(run: ExperimentExecutionView, output_name: str) -> bool:
    return CHECKPOINT_SELECTION_PENDING not in run.blockers and bool(
        run.registered_report_ids
        or (run.preparation_run_id and run.delivery_outputs.get(output_name))
    )


def with_plan_report(
    run: ExperimentExecutionView, report: ArtifactVersion
) -> ExperimentExecutionView:
    return run.model_copy(
        update={
            "report_state": "ready",
            "delivery_error": None,
            "delivery_error_field": None,
            "report_uri": report.manifest.storage_ref,
            "artifacts": (
                {
                    "artifact_id": report.id,
                    "name": report.logical_key,
                    "uri": report.manifest.storage_ref,
                    "sha256": report.manifest.digest,
                },
            ),
        }
    )


def delivery_rows(
    project: ProjectView,
    rows: list,
    runs: tuple[ExperimentExecutionView, ...],
    *,
    verified_retries: Mapping[str, DatasetRetrySource] | None = None,
    dataset_output_dirs: Mapping[str, str] | None = None,
) -> list:
    """Apply accepted delivery inputs for the current attempts to workspace rows."""
    tasks = {task.id: task for task in project.plan.tasks}
    registered = {run.run_id for run in runs}
    current = {}
    superseded_pending = {}
    for run in (*runs, *plan_executions(project, rows, registered=runs)):
        if (
            run.project_id != project.project_id
            or run.plan_sequence != project.plan_sequence
            or run.role_id != "main"
        ):
            continue
        previous = current.get(run.task_id)
        if previous is None or (run.plan_attempt or 1) > (previous.plan_attempt or 1):
            if (
                run.state == "queued"
                and run.run_id not in registered
                and previous
                and verified_retries
                and previous.run_id in verified_retries
            ):
                superseded_pending[run.task_id] = run.run_id
            else:
                current[run.task_id] = run
    indexes: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            indexes.setdefault(row["id"], []).append(index)
    result = list(rows)
    for task_id, run in current.items():
        positions = indexes.get(task_id, [])
        if len(positions) > 1:
            continue
        row = rows[positions[0]] if positions else {}
        original = row
        history = [
            item
            for item in runs
            if item.task_id == task_id
            and item.project_id == project.project_id
            and item.plan_sequence == project.plan_sequence
            and item.role_id == "main"
        ]
        retry = verified_retries.get(run.run_id) if verified_retries else None
        if row:
            row_run_id = _plan_run_id(f"{project.project_id}:{task_id}", row, history)
            if row_run_id != run.run_id:
                if (
                    not retry
                    or row_run_id is None
                    or row_run_id != superseded_pending.get(task_id)
                ):
                    continue
                row = {
                    "id": task_id,
                    "stage_id": run.stage_id,
                    "attempt": run.plan_attempt or 1,
                    "business_status": "completed"
                    if run.state == "succeeded"
                    else "in_progress",
                    "platform_task_id": retry.selected,
                }
        task = tasks.get(task_id)
        if run.training_artifacts_verified:
            # The ledger still describes Studio's exit. Only this verified attempt
            # can supply the completed model to the report and downstream tasks.
            row = {**row, "business_status": "completed"}
        if (
            row.get("business_status") == "pending"
            and (run.stage_snapshot or {}).get("kind") == "dataset"
            and not _platform_task_ids(run)
        ):
            # Only a real export can be reopened for its first Studio submission.
            if (
                not task
                or not task.requires_dataset_studio
                or project.needs_dataset_studio(task)
            ):
                continue
        if (
            run.report_input_paths
            and run.report_state != "ready"
            and row.get("business_status") not in {"blocked", "failed"}
        ):
            existing_paths = row.get("evidence_paths")
            extra = (
                [path for path in existing_paths if isinstance(path, str)]
                if isinstance(existing_paths, list)
                else []
            )
            row = {
                **row,
                "id": task_id,
                "stage_id": run.stage_id,
                "attempt": run.plan_attempt or 1,
                "business_status": "completed",
                "evidence_paths": list(
                    dict.fromkeys([*run.report_input_paths, *extra])
                ),
            }
        if (
            run.state == "succeeded"
            and run.execution_outputs
            and row.get("business_status") not in {"blocked", "failed"}
        ):
            verified = row.get("verified_outputs")
            row = {
                **row,
                "id": task_id,
                "stage_id": run.stage_id,
                "attempt": run.plan_attempt or 1,
                "business_status": "completed",
                "verified_outputs": {
                    **(verified if isinstance(verified, dict) else {}),
                    **run.execution_outputs,
                },
            }
        if (
            run.delivery_outputs
            and (run.delivery_command_id or run.report_state == "ready")
            and run.state not in {"failed", "cancelled", "needs_input"}
            and row.get("business_status") not in {"blocked", "failed"}
        ):
            row = {
                **row,
                "id": task_id,
                "stage_id": run.stage_id,
                "attempt": run.plan_attempt or 1,
                "business_status": "completed",
                "verified_outputs": run.delivery_outputs,
            }
        studio_dir = (dataset_output_dirs or {}).get(run.run_id)
        if studio_dir and isinstance(
            verified := original.get("verified_outputs"), dict
        ):
            # Keep a corrected, Studio-scoped path over a previously registered copy.
            corrected = {
                name: path
                for name, path in verified.items()
                if dataset_output_within(path, studio_dir)
            }
            if corrected:
                row = {
                    **row,
                    "verified_outputs": {
                        **(row.get("verified_outputs") or {}),
                        **corrected,
                    },
                }
        if retry and task:
            model_paths = {
                "merged_model": retry.merged_model_path,
                "lora_adapter": retry.adapter_model_path,
            }
            outputs = {
                output.name: path
                for output in task.outputs
                if output.kind == "model"
                and (path := model_paths.get(output.name)) is not None
            }
        else:
            outputs = {}
        if retry and outputs:
            verified = row.get("verified_outputs")
            status = row.get("business_status")
            platform_id = row.get("platform_task_id") or row.get(
                "actual_platform_task_id"
            )
            if not status or (status == "failed" and platform_id != retry.selected):
                status = "in_progress"
            row = {
                **row,
                "id": task_id,
                "stage_id": run.stage_id,
                "attempt": run.plan_attempt or 1,
                "business_status": status,
                "verified_outputs": {
                    **(verified if isinstance(verified, dict) else {}),
                    **outputs,
                },
            }
        if row is original:
            continue
        if positions:
            result[positions[0]] = row
        else:
            result.append(row)
    return result


def _platform_task_ids(run: ExperimentExecutionView) -> set[str]:
    ids = set(run.platform_task_ids)
    if run.platform_task_id:
        ids.add(run.platform_task_id)
    return ids


def pending_preflight_report(
    project: ProjectView,
    task: ExperimentTask,
    run: ExperimentExecutionView,
    row: dict,
    registered: tuple[ExperimentExecutionView, ...],
) -> bool:
    """Recover a local config handoff left pending after Train was submitted."""
    if (
        run.state != "queued"
        or row.get("business_status") != "pending"
        or not task.requires_dataset_studio
        or project.needs_dataset_studio(task)
        or _platform_task_ids(run)
        or run.blockers
        or not isinstance(row.get("evidence_paths"), list)
        or not row["evidence_paths"]
    ):
        return False
    configs = {out.name for out in task.outputs if out.kind == "config"}
    if not configs <= run.execution_outputs.keys():
        return False
    consumers = {
        t.id
        for t in project.plan.tasks
        if t.kind == "train_run"
        and any(i.task_id == task.id and i.output_name in configs for i in t.inputs)
    }
    return any(
        item.project_id == project.project_id
        and item.plan_sequence == project.plan_sequence
        and item.role_id == "main"
        and item.task_id in consumers
        and _platform_task_ids(item)
        for item in registered
    )


@dataclass(frozen=True)
class DatasetRetrySource:
    task_ids: tuple[str, ...]
    selected: str
    failed_output_dirs: tuple[str, ...]
    merged_model_path: str | None = None
    adapter_model_path: str | None = None

    def scope(self, run: ExperimentExecutionView) -> ExperimentExecutionView:
        selected = run.model_copy(
            update={
                "platform_task_id": self.selected,
                "platform_task_ids": (self.selected,),
            }
        )
        if run.state == "waiting_platform" or (
            run.platform_task_id != self.selected
            and run.state in {"failed", "cancelled"}
        ):
            return selected.model_copy(
                update={"state": "waiting_analysis", "waiting_reason": None}
            )
        return selected


def _checkpoint_retries(
    identities: tuple[str, ...],
    receipts: Mapping[str, tuple[str, str]],
    statuses: Mapping[str, str],
) -> dict[str, str]:
    """Only a later success on the same model and split supersedes a failure."""
    successes: dict[tuple[str, str], str] = {}
    replaced: dict[str, str] = {}
    for identity in reversed(identities):
        paths = receipts.get(identity)
        if not paths:
            continue
        try:
            key = to_storage_api_path(paths[0]), to_storage_api_path(paths[1])
        except StoragePathError:
            continue
        status = statuses.get(identity)
        if status == "succeeded":
            successes.setdefault(key, identity)
        elif key in successes and status in {
            "failed",
            "cancelled",
            "terminated",
            "stopped",
        }:
            replaced[identity] = successes[key]
    return replaced


def plan_delivery_source(
    run: ExperimentExecutionView,
    sdk_receipts: dict[str, tuple[str, str]] | None,
    *,
    task: ExperimentTask | None = None,
    statuses: Mapping[str, str] | None = None,
    dataset_retry: DatasetRetrySource | None = None,
    checkpoint_candidates: bool = False,
) -> ExperimentExecutionView:
    """Scope a report to receipts relevant to the current result."""
    identities = run.platform_task_ids
    if len(identities) < 2:
        return run
    if checkpoint_candidates:
        replaced = _checkpoint_retries(identities, sdk_receipts or {}, statuses or {})
        if not replaced:
            return run
        primary = run.platform_task_id
        source = run.model_copy(
            update={
                "platform_task_id": replaced.get(primary, primary) if primary else None,
                "platform_task_ids": tuple(i for i in identities if i not in replaced),
            }
        )
        if run.state in {"failed", "cancelled"} and platform_results_ready(
            source, statuses or {}
        ):
            return source.model_copy(
                update={"state": "waiting_analysis", "waiting_reason": None}
            )
        return source
    if dataset_retry is not None and dataset_retry.task_ids == identities:
        return dataset_retry.scope(run)
    latest = identities[-1]
    if (
        task is not None
        and task.kind == "bench"
        and (run.stage_snapshot or {}).get("kind") == "init"
        and statuses is not None
        and latest in statuses
        and all(
            statuses.get(task_id) in {"failed", "cancelled"}
            for task_id in identities[:-1]
        )
    ):
        return run.model_copy(
            update={"platform_task_id": latest, "platform_task_ids": (latest,)}
        )
    selected = run.platform_task_id
    if (
        selected
        and selected in identities
        and sdk_receipts
        and selected in sdk_receipts
        and not any(
            identity in sdk_receipts
            for identity in identities[identities.index(selected) + 1 :]
        )
    ):
        return run.model_copy(update={"platform_task_ids": (selected,)})
    return run


def platform_results_ready(
    run: ExperimentExecutionView, statuses: Mapping[str, str]
) -> bool:
    if run.training_artifacts_verified and statuses.get(run.platform_task_id or "") in {
        "failed",
        "stopped",
        "terminated",
    }:
        return True
    return all(
        statuses.get(task_id) == "succeeded" for task_id in _platform_task_ids(run)
    )


def platform_output_directories(
    run: ExperimentExecutionView, tasks: tuple[ExternalTaskState, ...]
) -> tuple[str, ...]:
    ids = _platform_task_ids(run)
    return tuple(
        task.output_dir
        for task in tasks
        if task.task_id in ids and task.status == "succeeded" and task.output_dir
    )


def dataset_delivery_waits(
    events: tuple[ProductEvent, ...], run: ExperimentExecutionView, enqueue_ms: int
) -> list[tuple[str, int, int]]:
    """Read observed milestones only when the retry and callback are unambiguous."""
    if (run.plan_attempt or 1) < 2 or len(identities := _platform_task_ids(run)) != 1:
        return []
    task_id = next(iter(identities))
    submitted = next(
        (
            event
            for event in reversed(events)
            if event.type == "external_task.submitted"
            and event.payload.get("task_id") == task_id
        ),
        None,
    )
    completed = next(
        (
            event
            for event in reversed(events)
            if event.type == "external_task.completed"
            and event.payload.get("task_id") == task_id
            and event.payload.get("status") == "succeeded"
        ),
        None,
    )
    if submitted is None or completed is None:
        return []
    submit_ms = int(submitted.occurred_at.timestamp() * 1000)
    callback_ms = int(completed.occurred_at.timestamp() * 1000)
    if not submit_ms <= callback_ms <= enqueue_ms:
        return []
    waits = [
        ("delivery.wait_for_callback", submit_ms, callback_ms),
        ("delivery.wait_for_requeue", callback_ms, enqueue_ms),
    ]
    blocked = next(
        (
            event
            for event in reversed(events)
            if event.seq < submitted.seq
            and event.type == "experiment_execution.changed"
            and isinstance(previous := event.payload.get("execution"), dict)
            and previous.get("role_id") == run.role_id
            and previous.get("project_id") == run.project_id
            and previous.get("plan_sequence") == run.plan_sequence
            and previous.get("task_id") == run.task_id
            and previous.get("plan_attempt", 1) == (run.plan_attempt or 1) - 1
            and previous.get("state") == "needs_input"
        ),
        None,
    )
    if blocked is None:
        return waits
    window = [event for event in events if blocked.seq < event.seq < submitted.seq]
    requests = [event for event in window if event.type == "input.requested"]
    if len(requests) != 1:
        return waits
    request = requests[0]
    request_id = request.payload.get("request_id")
    if not isinstance(request_id, str):
        return waits
    resolved = [
        event
        for event in window
        if event.type == "input.resolved"
        and event.payload.get("request_id") == request_id
    ]
    if len(resolved) == 1:
        blocked_ms = int(blocked.occurred_at.timestamp() * 1000)
        asked_ms = int(request.occurred_at.timestamp() * 1000)
        answered_ms = int(resolved[0].occurred_at.timestamp() * 1000)
        if blocked_ms <= asked_ms <= answered_ms <= submit_ms:
            waits.extend(
                [
                    ("delivery.wait_for_input_prompt", blocked_ms, asked_ms),
                    ("delivery.wait_for_user", asked_ms, answered_ms),
                    ("delivery.wait_for_resubmission", answered_ms, submit_ms),
                ]
            )
    return waits


def dataset_output_within(value: object, directory: str) -> bool:
    if not isinstance(value, str):
        return False
    path = PurePosixPath(value)
    return ".." not in path.parts and path.is_relative_to(directory)


def completed_plan_write(event: ProductEvent, snapshot: ConversationSnapshot) -> bool:
    if event.type != "operation.completed" or event.payload.get("name") not in {
        "record_plan_task",
        "write",
        "edit",
    }:
        return False
    operation_id = event.payload.get("operation_id")
    for item in reversed(snapshot.timeline):
        if isinstance(item, TimelineOperation) and item.item_id == operation_id:
            return _is_plan_write(item)
    return False


def _is_plan_write(item: TimelineOperation) -> bool:
    if item.name == "record_plan_task":
        return item.status == "completed"
    path = item.arguments.get("path") if isinstance(item.arguments, dict) else None
    return (
        item.name in {"write", "edit"}
        and item.status == "completed"
        and isinstance(path, str)
        and PurePosixPath(path) == PurePosixPath(PLAN_PATH)
    )


def recover_plan_delivery_rows(
    snapshot: ConversationSnapshot, project: ProjectView
) -> list:
    """Recover paths only for already recorded successful attempts."""
    completed = {
        run.run_id: run
        for run in snapshot.experiment_executions or ()
        if run.project_id == project.project_id
        and run.plan_sequence == project.plan_sequence
        and run.role_id == "main"
        and run.state == "succeeded"
    }
    if not completed:
        return []
    text: str | None = None
    for item in snapshot.timeline:
        if not isinstance(item, TimelineOperation) or not _is_plan_write(item):
            continue
        arguments = item.arguments
        if not isinstance(arguments, dict):
            continue
        if item.name == "write":
            content = arguments.get("content")
            text = content if isinstance(content, str) else None
            continue
        edits = arguments.get("edits")
        if text is None or not isinstance(edits, list) or not edits:
            text = None
            continue
        for edit in edits:
            old = edit.get("oldText") if isinstance(edit, dict) else None
            new = edit.get("newText") if isinstance(edit, dict) else None
            if not isinstance(old, str) or not old or not isinstance(new, str):
                text = None
                break
            if text.count(old) != 1:
                text = None
                break
            text = text.replace(old, new, 1)
    if text is None:
        return []
    try:
        document = json.loads(text)
        if not isinstance(document, dict):
            return []
        plan = document.get("plan", document.get("project_plan", document))
        if not isinstance(plan, dict) or plan.get("goal") != project.plan.goal:
            return []
        declarations = {
            entry["id"]: entry
            for entry in plan.get("tasks", [])
            if isinstance(entry, dict) and isinstance(entry.get("id"), str)
        }
        rows = read_plan_tasks(text, project)
    except (TypeError, ValueError):
        return []
    tasks = {task.id: task for task in project.plan.tasks}
    recovered = []
    for row in rows:
        if not isinstance(row, dict) or row.get("business_status") != "completed":
            continue
        task_id = row.get("id")
        task = tasks.get(task_id) if isinstance(task_id, str) else None
        if task is None:
            continue
        declaration = declarations.get(task.id, {})
        outputs = declaration.get("outputs")
        if "tasks" in plan:
            if (
                declaration.get("stage_id") != task.stage_id
                or not isinstance(outputs, list)
                or [out.get("name") for out in outputs if isinstance(out, dict)]
                != [out.name for out in task.outputs]
            ):
                continue
        elif (
            not row.get("platform_task_id")
            or not isinstance(verified := row.get("verified_outputs"), dict)
            or set(verified) != {out.name for out in task.outputs}
        ):
            continue
        run_id = _plan_run_id(
            f"{project.project_id}:{task.id}",
            row,
            [run for run in completed.values() if run.task_id == task.id],
        )
        if run_id in completed:
            recovered.append(row)
    return recovered


def shared_plan_tasks(text: bytes, project: ProjectView) -> list:
    """Accept a shared ledger only when its owner and full approved plan match."""
    document = json.loads(text)
    if not isinstance(document, dict):
        return []
    runtime = document.get("runtime")
    if runtime is None:
        runtime = {}
    if not isinstance(runtime, dict):
        return []
    identified = False
    for metadata in (document, runtime):
        for key in ("project_id", "conversation_id", "plan_sequence"):
            value = metadata.get(key)
            if value is None:
                continue
            if value != getattr(project, key) or (
                key == "plan_sequence" and type(value) is not int
            ):
                return []
            identified |= key in {"project_id", "conversation_id"}
    if not identified:
        return []
    definition = type(project.plan).model_validate(document["plan"])
    if (
        definition != project.plan
        and with_checkpoint_selection(definition) != project.plan
    ):
        return []
    if (
        "tasks" in document
        and "task_records" not in document
        and runtime_task_records(runtime) is not None
    ):
        # This ledger has both an approved definition and a runtime record.
        # A stale top-level tasks copy must not shadow either of them.
        return _plan_task_rows({"plan": document["plan"], "runtime": runtime}, project)
    return _plan_task_rows(document, project)


def plan_evidence_instruction(project: ProjectView) -> str:
    dataset_instruction = (
        "For a task marked requires_dataset_studio, run the same pipeline on a "
        "small sample with run_pipeline_locally before validating the formal DSL. "
        "Use the data_preparation out_id to associate its Studio task. Submit "
        "the prepared workflow when its actual inputs are ready. "
        "Local conversion alone is preliminary evidence. A downstream blocked_by "
        "does not block this Dataset submission. Wait for the submitted Studio "
        "task to succeed before recording the Dataset as completed. "
        if any(project.needs_dataset_studio(task) for task in project.plan.tasks)
        else ""
    )
    if project.sft_init_task_id:
        dataset_instruction += (
            f"SFT Init {project.sft_init_task_id} requires a new full "
            "stage_prediction_init on the fixed validation set. For Thinking use "
            "generation.chat_template_kwargs.enable_thinking=true and "
            "require_reasoning=true. Check receipts before submitting. Validate "
            "the built-in DSL and use this attempt's project_task_out_id_args "
            "from sdk_query(context) for evaluation in platform mode. Wait for "
            "verified predictions before Train. The previous baseline is historical "
            "until this Init is verified. See inference-evaluation. "
        )
    local_checks = [
        task.id
        for task in project.plan.tasks
        if task.requires_dataset_studio and not project.needs_dataset_studio(task)
    ]
    if local_checks:
        dataset_instruction += (
            f"Train preflight tasks {local_checks} require local config evidence "
            "and registered reports only, overriding their legacy Studio flag. "
            "For dataset_preflight, use the non-report names in the execution's "
            "outputs. Mark completed after verifying the required config to trigger "
            "report delivery. Pending does not request a report for these tasks. "
            "If a required check cannot be verified, mark blocked and ask for "
            "the missing evidence or approval to change the requirement. "
            "A listed GPU type does not establish allocated capacity. Reuse verified "
            "exports; submit Studio only for actual dataset production. "
        )
    if any(t.kind == "train_run" for t in project.plan.tasks):
        dataset_instruction += (
            "Train: use project_task_out_id(**execution['project_task_out_id_args']) "
            "from sdk_query(context) for the current attempt in platform mode. "
            "The keywords are project_id, task_id, attempt, task_kind='workflow_run'. "
            "train_run is a plan kind. plan_task_id belongs to studio_task_status. "
            "For a managed Train, reuse checkpoint_watch.directory if registered. "
            "Otherwise use checkpoint_watch.suggested_directory for Watch and "
            "Train output_path unless a different output was specified. Never "
            "copy paths from previous training runs. "
            "Managed LoRA needs ModelConfigBuilderNode.model_path set directly "
            "to the approved, verified /workspace/ model directory. Registry IDs "
            "and download node outputs cannot be merged. For the approved Init "
            "base, use baseline_model_path from sdk_query(context) when present. "
            "Verify identity and weights with inspect_training_model(model_path) "
            "from pyromind_common.platform.training_data in sdk_local. Avoid "
            "handwritten file checks. Never require chat_template.jinja. "
            "Submission checks the offline processor on actual vision inputs. "
            "Keep the approved plan header unchanged. "
        )
    if any(t.training_data for t in project.plan.tasks):
        dataset_instruction += (
            "Use only resolved_training_splits for Train reader paths. "
            "The SDK compares sdk_rechecks entries against approved bytes during "
            "submission. Do not repeat full scans or hard-code digests. If needed "
            "read dataset_sha256 and evaluation_config.task_prompt directly from "
            "baseline_manifest_path. A fallback prompt is not a template for "
            "mapped messages. Check their roles and order separately. "
            "When val is absent, omit val_data_path. training_validation is the "
            "Watch input and may contain no answers. On a fresh canvas write "
            "the DSL first; read an old workflow.py only if known to exist. "
        )
    if project.reward_bundle is not None:
        dataset_instruction += (
            "Use get_project_reward after activation to verify this plan's binding. "
            "Pre-confirmation results describe the previous plan. "
        )
    return (
        f"Use record_plan_task for {PLAN_PATH} with "
        f"plan_sequence={project.plan_sequence}, task_id, attempt and business_status. "
        "It merges one task and derives platform IDs from registered submissions. "
        "Only for a legacy session without this tool, edit runtime.tasks by task ID "
        "in the conversation ledger, preserving the plan header and other records. "
        "In that legacy case prefer a compact task_update with project_id, "
        "plan_sequence, task_id, attempt and changes for an existing task. "
        "Use verified_outputs for local or Dataset files by declared output name. "
        "For Studio, use files inside this successful attempt's output directory. "
        "List raw evidence in evidence_paths. Use absolute /workspace/ file paths. "
        "Leave platform models, evaluations and reports to Runtime. "
        f"{dataset_instruction}"
        "For every stage, use one of the following business_status values. "
        f"{', '.join(_BUSINESS_STATES)}. "
        "Use pending before execution or when waiting for prerequisites. "
        "Use in_progress once work starts or a platform task is submitted "
        "(record platform_task_id). Use blocked when progress requires intervention "
        "(record why in next_action). Use completed after verifying execution outputs "
        "and failed after a confirmed failure. "
        f"{_TRAIN_BLOCK_GUIDANCE} "
        "For analysis tasks with a declared report, keep pending when adding "
        "evidence_paths. "
        "The Runtime confirms analysis completion after report registration. "
        "Record completed execution and its verified outputs, and record a new "
        "attempt before submitting a corrected workflow in the same turn. "
        "Scheduler fields such as blocked_by describe "
        "recorded dependencies; use the actual workflow inputs to decide readiness. "
        "Do not wait for a scheduling status change to submit a prepared workflow. "
        "Keep the terminal platform submission and plan updates in separate calls. "
        "If a task ID is missing, reconcile the submission before retrying. "
        "If the terminal refused a mixed command before execution, separate the two "
        "operations and continue the authorized task in this turn. "
        "The corresponding report Subagent generates and analyzes every stage report. "
        "Report registration does not block tasks whose execution inputs are ready. "
        "Wait for the registered receipt before claiming report delivery. "
    )


def merge_plan_task_update(
    text: str,
    update: dict,
    project: ProjectView,
    current_attempt: int,
    bound_receipts: tuple[str, ...] = (),
) -> str:
    """Apply a single-task change to the initialized, versioned runtime ledger."""
    if set(update) != {"project_id", "plan_sequence", "task_id", "attempt", "changes"}:
        raise ValueError("Use project_id, plan_sequence, task_id, attempt and changes")
    task_id, attempt = update["task_id"], update["attempt"]
    if (
        update["project_id"] != project.project_id
        or type(update["plan_sequence"]) is not int
        or update["plan_sequence"] != project.plan_sequence
        or task_id not in {task.id for task in project.plan.tasks}
        or task_id in project.superseded_task_ids
    ):
        raise ValueError(
            "Project or task changed. Refresh sdk_query context before updating"
        )
    # The runner passes an empty string only for a confirmed missing file.
    document = (
        json.loads(text)
        if text
        else {
            "runtime": {
                "project_id": project.project_id,
                "conversation_id": project.conversation_id,
                "plan_sequence": project.plan_sequence,
                "tasks": {},
            }
        }
    )
    runtime = document.get("runtime") if isinstance(document, dict) else None
    if (
        not isinstance(runtime, dict)
        or runtime.get("project_id") != project.project_id
        or runtime.get("conversation_id") != project.conversation_id
        or runtime.get("plan_sequence") != project.plan_sequence
        or not isinstance(runtime.get("tasks"), dict)
        or "task_records" in document
    ):
        raise ValueError(
            "Expected the current initialized runtime.tasks ledger. Read the plan first"
        )
    records = runtime["tasks"]
    previous = records.get(task_id, {})
    if not isinstance(previous, dict):
        raise ValueError("Invalid runtime task record")
    recorded = previous.get("attempt", previous.get("plan_attempt", 1))
    if (
        type(attempt) is not int
        or attempt != current_attempt
        or type(recorded) is not int
        or recorded > attempt
    ):
        raise ValueError(
            f"Attempt conflict for {task_id}: "
            f"Runtime {current_attempt}, ledger {recorded}. "
            "Refresh context and do not resubmit"
        )
    changes = update["changes"]
    allowed = set[str](_RUNTIME_TASK_FIELDS) - {"attempt", "plan_attempt"}
    allowed.add("decision")
    if not isinstance(changes, dict) or not changes or not changes.keys() <= allowed:
        raise ValueError("Allowed task changes: " + ", ".join(sorted(allowed)))
    row = dict(previous) if recorded == attempt else {}
    if "business_status" not in row and "business_status" not in changes:
        raise ValueError("Include business_status for a new task attempt")
    for field in ("platform_task_id", "actual_platform_task_id", "report_version_id"):
        if field in changes and (
            not isinstance(changes[field], str)
            or not changes[field].strip()
            or (
                row.get(field)
                and row[field] != changes[field]
                and not (
                    field != "report_version_id" and row[field] == "pending_submission"
                )
            )
        ):
            raise ValueError(
                f"Invalid or conflicting {field}. Check the existing receipt"
            )
    receipt_fields = ("platform_task_id", "actual_platform_task_id")
    if any(field in changes for field in receipt_fields):
        receipts = {
            value
            for field in receipt_fields
            if (value := changes.get(field, row.get(field)))
            and value != "pending_submission"
        }
        if len(receipts) > 1 or (
            bound_receipts and not receipts.intersection(bound_receipts)
        ):
            raise ValueError("Conflicting platform receipt. Refresh sdk_query context")
        if receipts:
            for field in receipt_fields:
                if row.get(field) == "pending_submission":
                    row.pop(field)
    if "verified_outputs" in changes:
        paths = changes["verified_outputs"]
        if not isinstance(paths, dict) or not isinstance(
            row.get("verified_outputs", {}), dict
        ):
            raise ValueError("verified_outputs must map output names to paths")
        changes = {
            **changes,
            "verified_outputs": {**row.get("verified_outputs", {}), **paths},
        }
    row.update(changes, attempt=attempt)
    records[task_id] = row
    merged = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
    if len(merged.encode()) > 1024 * 1024:
        raise ValueError("Plan exceeds 1 MiB. Move evidence into separate files")
    return merged


def read_plan_tasks(text: str, project: ProjectView | None = None) -> list:
    return _plan_task_rows(json.loads(text), project)


def runtime_task_records(runtime: object) -> dict | None:
    if not isinstance(runtime, dict):
        return None
    rows = runtime.get("tasks")
    if isinstance(rows, dict):
        return rows
    if not isinstance(rows, list):
        return None
    records = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each runtime task must be an object with an approved ID")
        ids = {
            value
            for field in ("task_id", "id", "plan_task_id")
            if isinstance(value := row.get(field), str) and value
        }
        if len(ids) != 1:
            raise ValueError("Each runtime task must have one unambiguous task ID")
        task_id = ids.pop()
        if task_id in records:
            raise ValueError(f"Duplicate runtime task {task_id}")
        records[task_id] = row
    return records


class _ObjectPairs(list[tuple[str, object]]):
    """Keep JSON objects distinct from arrays until duplicate keys are checked."""


def _unpack_plan_value(value: object, path: str) -> object:
    if isinstance(value, _ObjectPairs):
        result = {}
        for key, child in value:
            field = f"{path}.{key}" if key.isidentifier() else f"{path}[{key!r}]"
            if key in result:
                raise ValueError(f"workflowPLAN.json duplicate key at {field}")
            result[key] = _unpack_plan_value(child, field)
        return result
    if isinstance(value, list):
        return [
            _unpack_plan_value(child, f"{path}[{i}]") for i, child in enumerate(value)
        ]
    return value


def load_plan_for_write(text: str) -> dict:
    try:
        raw = json.loads(text, object_pairs_hook=_ObjectPairs)
    except ValueError:
        raise ValueError("workflowPLAN.json must contain complete JSON") from None
    document = _unpack_plan_value(raw, "$")
    if not isinstance(document, dict):
        raise ValueError("workflowPLAN.json must contain a JSON object")
    return document


def validate_plan_size(text: str) -> None:
    if len(text.encode()) > PLAN_DOCUMENT_MAX_BYTES:
        raise ValueError(
            f"workflowPLAN.json exceeds {PLAN_DOCUMENT_MAX_MIB} MiB. "
            "Move details into evidence."
        )


def validate_plan_write(text: str, project: ProjectView | None = None) -> None:
    """Validate new ledger writes without narrowing the historical reader."""
    validate_plan_size(text)
    document = load_plan_for_write(text)
    if project is not None:
        expected_header = {
            "project_id": project.project_id,
            "conversation_id": project.conversation_id,
            "plan_sequence": project.plan_sequence,
            "goal": project.plan.goal,
        }
        for key in ("", "plan", "project_plan", "runtime"):
            header = document.get(key) if key else document
            if not isinstance(header, dict):
                continue
            for name, expected_value in expected_header.items():
                if name in header and (
                    header[name] != expected_value
                    or type(header[name]) is not type(expected_value)
                ):
                    field = f"{key}.{name}" if key else name
                    raise ValueError(
                        f"workflowPLAN.json {field} differs from the approved Project. "
                        "Preserve the current plan header and edit runtime.tasks only"
                    )
    if "runtime_tasks" in document:
        raise ValueError(
            "workflowPLAN.json ignores runtime_tasks. Merge its updates into "
            "runtime.tasks and remove runtime_tasks before saving"
        )
    collections = {
        key: document[key]
        for key in ("tasks", "task_states", "task_records")
        if key in document
    }
    for key in ("plan", "project_plan", "runtime"):
        if key not in document:
            continue
        group = document[key]
        if not isinstance(group, dict):
            raise ValueError(f"workflowPLAN.json {key} must be an object")
        if "tasks" in group:
            collections[f"{key}.tasks"] = (
                runtime_task_records(group) if key == "runtime" else group["tasks"]
            )
    has_tasks = False
    states: list[tuple[str, str, dict]] = []
    for collection, rows in collections.items():
        expected_type = (
            (list, dict)
            if collection in {"tasks", "plan.tasks", "project_plan.tasks"}
            else dict
        )
        if not isinstance(rows, expected_type):
            expected = (
                "an array or object" if expected_type is not dict else "an object"
            )
            raise ValueError(f"workflowPLAN.json {collection} must be {expected}")
        has_tasks |= bool(rows)
        if isinstance(rows, dict):
            records = rows.items()
        else:
            records = enumerate(rows)
        for task_key, row in records:
            if not isinstance(row, dict):
                raise ValueError(
                    f"workflowPLAN.json {collection} records must be objects"
                )
            task_id = (
                task_key
                if isinstance(rows, dict)
                else row.get("id", row.get("plan_task_id"))
            )
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError(
                    f"workflowPLAN.json {collection} tasks require a non-empty task ID"
                )
            states.append((collection, task_id, row))
            field = f"task {task_id} verified_outputs"
            if "verified_outputs" in row:
                outputs = row["verified_outputs"]
                if not isinstance(outputs, dict):
                    raise ValueError(
                        f"{field} must be an object of output path strings"
                    )
                for name, path in outputs.items():
                    output_field = f"{field}.{name}"
                    if not isinstance(path, str) or not path.startswith("/workspace/"):
                        raise ValueError(
                            f"{output_field} must be a /workspace/ absolute path string"
                        )
                    normalize_workspace_path(path, field=output_field)
            if "business_status" in row:
                status = row["business_status"]
                if not isinstance(status, str) or status not in _BUSINESS_STATES:
                    raise ValueError(
                        f"{INVALID_PLAN_STATUS} "
                        "等待依赖时保持 pending，由 Runtime 重新调度。"
                    )
    if not has_tasks:
        raise ValueError(
            "workflowPLAN.json requires a non-empty task collection. Preserve the "
            "whole plan and update runtime.tasks[<approved task ID>] "
            "(for example runtime.tasks[evaluate]); do not replace it with one task"
        )

    if project is not None:
        # Use the same projection as the scheduler before replacing a good file.
        projected = {row["id"]: row for row in _plan_task_rows(document, project)}
        approved = {task.id for task in project.plan.tasks}
        if approved and not projected:
            raise ValueError(
                "workflowPLAN.json contains no task from the approved Project. "
                "Use the current task IDs in runtime.tasks"
            )
        for collection, task_id, record in states:
            # Older iterations can remain in a ledger. Only compare active tasks.
            if task_id not in approved:
                continue
            current = projected.get(task_id, {})
            attempt = current.get("attempt", current.get("plan_attempt", 1))
            previous = record.get("attempt", record.get("plan_attempt", attempt))
            if type(attempt) is int and type(previous) is int and previous < attempt:
                continue
            for name in _RUNTIME_TASK_FIELDS:
                if name not in record:
                    continue
                value = (
                    attempt
                    if name in {"attempt", "plan_attempt"}
                    else current.get(name)
                )
                if record[name] != value:
                    raise ValueError(
                        f"workflowPLAN.json {collection}[{task_id}].{name} conflicts "
                        "with the scheduled task. Keep one state in runtime.tasks"
                    )


def _validate_plan_task_identity(row: dict, task: ExperimentTask) -> None:
    expected = {
        "id": task.id,
        "task_id": task.id,
        "plan_task_id": task.id,
        "stage_id": task.stage_id,
    }
    for field, value in expected.items():
        if field in row and row[field] != value:
            raise ValueError(
                f"workflow plan task {task.id!r} {field} must match the approved "
                f"Project value {value!r}; correct workflowPLAN.json"
            )


def _plan_task_rows(plan: object, project: ProjectView | None) -> list:
    if not isinstance(plan, dict):
        raise ValueError("workflow plan requires a tasks array")
    definition = (
        plan if "tasks" in plan else plan.get("plan", plan.get("project_plan", {}))
    )
    if "task_records" in plan:
        records = plan["task_records"]
        if not isinstance(records, dict):
            raise ValueError("workflow plan task_records must be an object")
        if project is not None:
            for task in project.plan.tasks:
                if isinstance(record := records.get(task.id), dict):
                    _validate_plan_task_identity(record, task)
            return [
                {
                    **task.model_dump(mode="json"),
                    "attempt": record.get("plan_attempt", 1),
                    "business_status": record.get("business_status"),
                    "blocked_by": record.get("blocked_by"),
                    "verified_outputs": record.get("verified_outputs", {}),
                    "evidence_paths": record.get("evidence_paths", []),
                    "report_version_id": record.get("report_version_id"),
                    "next_action": record.get("next_action"),
                }
                for task in project.plan.tasks
                if isinstance(record := records.get(task.id), dict)
            ]
    records = runtime_task_records(plan.get("runtime"))
    if definition is None and project and plan.get("project_id") == project.project_id:
        definition = {}
    if not isinstance(definition, dict):
        raise ValueError("workflow plan requires a tasks array")
    defined_tasks = definition.get("tasks")
    task_map = records if "tasks" not in definition else defined_tasks
    if isinstance(defined_tasks, list):
        tasks = list(defined_tasks)
        if project is not None and isinstance(records, dict):
            defined_ids = {task.get("id") for task in tasks if isinstance(task, dict)}
            tasks.extend(
                task.model_dump(mode="json")
                for task in project.plan.tasks
                if task.id not in defined_ids and task.id in records
            )
    elif project is not None and isinstance(task_map, dict):
        if plan.get("project_id", project.project_id) != project.project_id:
            raise ValueError("workflow plan does not match the approved project ID")
        if definition.get("goal", project.plan.goal) != project.plan.goal:
            raise ValueError("workflow plan does not match the approved project goal")
        for task in project.plan.tasks:
            if isinstance(record := task_map.get(task.id), dict):
                _validate_plan_task_identity(record, task)
        tasks = [
            {
                **{key: record[key] for key in _RUNTIME_TASK_FIELDS if key in record},
                **task.model_dump(include={"id", "stage_id", "outputs"}, mode="json"),
            }
            for task in project.plan.tasks
            if isinstance(record := task_map.get(task.id), dict)
        ]
        records = {}
    else:
        raise ValueError("workflow plan requires a tasks array")
    if not isinstance(records, dict):
        records = plan.get("task_states", plan.get("task_records", {}))
    approved_tasks = {task.id: task for task in project.plan.tasks} if project else {}
    merged = []
    for task in tasks:
        if not isinstance(task, dict):
            merged.append(task)
            continue
        if "plan_task_id" in task:
            if "id" in task and task["id"] != task["plan_task_id"]:
                if project is not None:
                    raise ValueError(
                        "workflow plan task id and plan_task_id must match; "
                        "correct workflowPLAN.json"
                    )
                continue
            task = {**task, "id": task["plan_task_id"]}
        task_id = task.get("id")
        record = (
            records.get(task_id)
            if isinstance(records, dict) and isinstance(task_id, str)
            else None
        )
        approved = approved_tasks.get(task_id) if isinstance(task_id, str) else None
        if project is not None:
            if approved is None:
                raise ValueError(
                    f"workflow plan task {task_id!r} is not in the approved "
                    "Project; correct workflowPLAN.json"
                )
            _validate_plan_task_identity(task, approved)
            if isinstance(record, dict):
                _validate_plan_task_identity(record, approved)
        if isinstance(record, dict) and record.get("plan_task_id", task_id) == task_id:
            task = {
                **{key: record[key] for key in _RUNTIME_TASK_FIELDS if key in record},
                **task,
            }
        if approved is not None:
            task = {**task, **approved.model_dump(mode="json")}
        outputs = task.get("verified_outputs")
        if isinstance(outputs, list):
            declared = task.get("outputs")
            names = (
                {
                    v["name"]
                    for v in declared
                    if isinstance(v, dict) and isinstance(v.get("name"), str)
                }
                if isinstance(declared, list)
                else set()
            )
            paths: dict[str, list[str]] = {}
            for value in outputs:
                if isinstance(value, str) and value.strip():
                    file = PurePosixPath(value)
                    name = file.stem
                    if name not in names and file.name == "report.json":
                        name = f"{task_id}_report"
                    if name in names:
                        paths.setdefault(name, []).append(value)
            task = {
                **task,
                "verified_outputs": {
                    key: values[0] for key, values in paths.items() if len(values) == 1
                },
            }
        merged.append(task)
    return merged


def resolve_plan_output_paths(
    project: ProjectView,
    rows: list,
    registered: tuple[ExperimentExecutionView, ...],
    artifacts: tuple[ArtifactVersion, ...],
    producers: dict[str, str | None],
) -> list:
    """Resolve legacy version IDs only when they belong to the selected attempt."""
    versions = {
        version.id: version
        for version in artifacts
        if version.state in {"ready", "reference_only"}
    }
    by_run = {
        run.run_id: run
        for run in registered
        if run.project_id == project.project_id
        and run.plan_sequence == project.plan_sequence
        and run.role_id == "main"
    }
    resolved = {}
    for projected in plan_executions(project, rows, registered=registered):
        registered_run = by_run.get(projected.run_id)
        run = registered_run or projected
        resolved[run.task_id] = run
    result = []
    for row in rows:
        outputs = row.get("verified_outputs") if isinstance(row, dict) else None
        task_id = row.get("id") if isinstance(row, dict) else None
        run = resolved.get(task_id) if isinstance(task_id, str) else None
        if run is None or not isinstance(outputs, dict):
            result.append(row)
            continue
        paths = dict(outputs)
        for key, value in outputs.items():
            artifact = versions.get(value) if isinstance(value, str) else None
            if artifact is None or not artifact_belongs_to_execution(
                artifact, run, producers
            ):
                continue
            path = artifact.manifest.source.storage_ref or artifact.manifest.storage_ref
            if path and path.startswith("/"):
                try:
                    paths[key] = from_storage_api_path(path)
                except StoragePathError:
                    continue
        result.append({**row, "verified_outputs": paths})
    return result


def completed_callback_task(
    snapshot: ConversationSnapshot,
    platform_id: str,
    project_id: str | None = None,
    *,
    allow_pending_analysis: bool = False,
) -> str | None:
    """Match a successful platform receipt to its unique approved project step."""
    external = next(
        (task for task in snapshot.external_tasks if task.task_id == platform_id), None
    )
    if (
        not external
        or external.status != "succeeded"
        or external.resume_auto_run is False
        or (external.correlation and external.correlation.type != "main")
    ):
        return None
    # external.run_id can be a platform pipeline ID. The submission receipt on
    # the approved project step identifies its owner across both ID schemes.
    matches = [
        run.task_id
        for run in snapshot.experiment_executions or ()
        if platform_id in (run.platform_task_id, *run.platform_task_ids)
        and (project_id is None or run.project_id == project_id)
        and run.role_id == "main"
        and (
            run.state in {"succeeded", "reported"}
            or (
                allow_pending_analysis
                and run.state
                in {
                    "preparing",
                    "waiting_analysis",
                    "waiting_platform",
                    "waiting_receipt",
                    "queued",
                }
            )
        )
        and run.report_state != "failed"
    ]
    return matches[0] if len(matches) == 1 else None


def dataset_studio_succeeded(
    run: ExperimentExecutionView, snapshot: ConversationSnapshot
) -> bool:
    return any(
        job.task_id == run.platform_task_id
        and job.kind == "data_preparation"
        and job.status == "succeeded"
        for job in snapshot.external_tasks
    )


def rejected_dataset_output(
    run: ExperimentExecutionView, platform_task_id: str
) -> bool:
    return (
        run.state == "failed"
        and (run.stage_snapshot is None or run.stage_snapshot.get("kind") == "dataset")
        and _platform_task_ids(run) == {platform_task_id}
        and not run.execution_outputs
        and not run.delivery_outputs
        and run.report_state != "ready"
    )


def accepts_pending_retry(
    previous: ExperimentExecutionView,
    candidate: ExperimentExecutionView,
    statuses: dict[str, str],
    *,
    rejected_dataset_task_id: str | None = None,
    replace_completed_dataset: bool = False,
    replace_incomplete_checkpoint_training: bool = False,
) -> bool:
    if candidate.plan_attempt != (previous.plan_attempt or 1) + 1:
        return False
    jobs = _platform_task_ids(previous)
    if not jobs:
        return previous.state in {"preparing", "failed", "cancelled"} or (
            previous.state == "needs_input"
            and UNSUBMITTED_TURN_PAUSED in previous.blockers
        )
    failed = {"failed", "stopped", "terminated", "cancelled"}
    outcomes = {statuses.get(job) for job in jobs}
    if (
        SFT_INIT_REJECTED in previous.blockers
        and not previous.preparation_run_id
        and outcomes == {"succeeded"}
    ):
        return True
    if (
        rejected_dataset_task_id
        and outcomes == {"succeeded"}
        and rejected_dataset_output(previous, rejected_dataset_task_id)
    ):
        return True
    if (
        replace_completed_dataset
        and (previous.stage_snapshot or {}).get("kind") == "dataset"
        and previous.state == "succeeded"
        and outcomes == {"succeeded"}
    ):
        return True
    if (
        replace_incomplete_checkpoint_training
        and (previous.stage_snapshot or {}).get("kind") == "train"
        and previous.state == "failed"
        and not previous.registered_report_ids
        and outcomes == {"succeeded"}
    ):
        # The Studio job ran, but the required model artifacts were not delivered.
        return True
    return outcomes <= failed | {"succeeded"} and (
        bool(outcomes & failed)
        or (
            bool(outcomes)
            and previous.state == "succeeded"
            and (previous.stage_snapshot or {}).get("kind") in {"train", "eval"}
        )
    )


def dataset_oversampling_policy(
    plan: ExperimentContext, dataset_id: str
) -> bool | None:
    stages = {stage.id: stage.kind for stage in plan.stages}
    policies = {
        task.training_data.allow_train_oversampling
        for task in plan.tasks
        if stages.get(task.stage_id) == "train"
        and task.training_data is not None
        and (source := training_dataset_inputs(plan, task).get("train")) is not None
        and source.task_id == dataset_id
    }
    if len(policies) > 1:
        raise ValueError(
            "Dataset consumers require the same reviewed oversampling policy; "
            "use separate Dataset tasks"
        )
    return next(iter(policies)) if policies else None


def resolved_training_data(
    project: ProjectView,
    task: ExperimentTask,
    registered: tuple[ExperimentExecutionView, ...],
    *,
    sources: JsonObject | None = None,
) -> TrainingDataSpec | None:
    """Use registered Dataset output paths while preserving reviewed reader policy."""
    spec = task.training_data
    if spec is None:
        return None
    splits = dict(spec.splits)
    for split, item in training_dataset_inputs(project.plan, task).items():
        runs = [
            run
            for run in registered
            if run.task_id == item.task_id
            and run.project_id == project.project_id
            and run.plan_sequence == project.plan_sequence
            and run.role_id == "main"
        ]
        latest = max(runs, key=lambda run: run.plan_attempt or 1, default=None)
        if latest is None or latest.state != "succeeded":
            continue
        if sum((r.plan_attempt or 1) == (latest.plan_attempt or 1) for r in runs) != 1:
            raise ValueError(
                "Ambiguous Dataset attempt. Review the registered outputs."
            )
        name = item.output_name or ""
        path = latest.execution_outputs.get(name)
        if latest.report_state == "ready" and (
            delivered := latest.delivery_outputs.get(name)
        ):
            if path and to_storage_api_path(path) != to_storage_api_path(delivered):
                raise ValueError(
                    "Conflicting registered Dataset paths. Review the split binding."
                )
            path = delivered
        if path:
            splits[split] = path
            if sources is not None:
                sources[split] = {
                    "task_id": latest.task_id,
                    "attempt": latest.plan_attempt or 1,
                    "output_name": name,
                    "platform_task_id": latest.platform_task_id,
                }
    return spec.model_copy(update={"splits": splits})


def report_input_paths(
    project: ProjectView,
    task: ExperimentTask,
    inputs: Mapping[str, str],
    registered: tuple[ExperimentExecutionView, ...],
) -> tuple[str, ...]:
    latest: dict[str, ExperimentExecutionView] = {}
    sources = {item.task_id for item in task.inputs if item.task_id}
    for run in registered:
        if (
            run.task_id not in sources
            or run.project_id != project.project_id
            or run.plan_sequence != project.plan_sequence
            or run.role_id != "main"
        ):
            continue
        previous = latest.get(run.task_id)
        if previous is None or (run.plan_attempt or 1) > (previous.plan_attempt or 1):
            latest[run.task_id] = run
    return tuple(
        dict.fromkeys(
            [
                *inputs.values(),
                *(
                    path
                    for run in latest.values()
                    if run.state == "succeeded" and run.report_state == "ready"
                    for path in run.report_input_paths
                ),
            ]
        )
    )


def independent_plan_steps(
    project: ProjectView,
    snapshot: ConversationSnapshot,
    rows: list,
    *,
    completed_native_evaluations: set[str] | None = None,
) -> Iterator[tuple[ExperimentTask, dict[str, str], ExperimentExecutionView | None]]:
    """Run ordered execution work and ready analysis work on separate tracks."""
    current: dict[str, ExperimentExecutionView] = {}
    for run in snapshot.experiment_executions or ():
        if (
            run.project_id != project.project_id
            or run.plan_sequence != project.plan_sequence
            or run.role_id != "main"
        ):
            continue
        previous = current.get(run.task_id)
        if previous is None or (run.plan_attempt or 1) > (previous.plan_attempt or 1):
            current[run.task_id] = run
    if baseline := preparation_baseline_execution(project):
        current.setdefault(baseline.task_id, baseline)
    resources = {item.id: item.reference for item in project.plan.resources}
    enabled = {s.id for s in project.plan.stages if s.enabled and not s.placeholder}
    tasks = {task.id: task for task in project.plan.tasks if task.stage_id in enabled}
    external = {t.task_id: t for t in snapshot.external_tasks}

    def execution_completed(run: ExperimentExecutionView) -> bool:
        if run.task_id == project.sft_init_task_id:
            return False
        receipt = external.get(run.platform_task_id or "")
        return run.state == "succeeded" and bool(
            run.preparation_run_id
            or not run.platform_task_id
            or run.run_id in (completed_native_evaluations or ())
            or (
                receipt
                and receipt.resume_auto_run
                and (receipt.status == "succeeded" or run.training_artifacts_verified)
            )
        )

    # Resource-only analyses can precede the execution they inspect in the
    # plan. Their stage gate uses verified execution state, not traversal order.
    completed_stages = {
        task.stage_id
        for task in tasks.values()
        if not (task.kind == "analysis" and task.report_output is not None)
        and (run := current.get(task.id)) is not None
        and execution_completed(run)
    }
    ledger = {
        row["id"]: row
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    main_open = True
    completed_main = set()
    for task in tasks.values():
        child = task.kind == "analysis" and task.report_output is not None
        row = ledger.get(task.id, {})
        status = _business_status(row)
        if child and status == "evidence_ready":
            # Older analysis records represented the evidence handoff as a status.
            status = "pending"
        if status is not None and (
            not isinstance(status, str)
            or (
                status not in _BUSINESS_STATES
                and status not in ("submitted", "ready_blocked")
            )
        ):
            logger.warning(
                "Unknown workflowPLAN business_status: "
                "project=%s task=%s status=%.120r",
                project.project_id,
                task.id,
                status if isinstance(status, str) else type(status).__name__,
            )
        run = current.get(task.id)
        if not child and run and execution_completed(run):
            completed_main.add(task.stage_id)
            continue
        if child:
            if task.stage_id not in completed_stages and not any(
                i.task_id for i in task.inputs
            ):
                continue
        else:
            eligible = main_open and (
                bool(completed_main) or bool(run and (run.plan_attempt or 1) > 1)
            )
            main_open = False
            if not eligible:
                continue
        analysis = None
        if child:
            # A ledger completion can hand off files but cannot certify a report.
            candidate = next(
                plan_executions(
                    project,
                    [
                        {
                            "id": task.id,
                            "stage_id": task.stage_id,
                            **row,
                            "business_status": "pending",
                        }
                    ],
                    registered=snapshot.experiment_executions or (),
                ),
                None,
            )
            if candidate is None or (
                run and (candidate.plan_attempt or 1) < (run.plan_attempt or 1)
            ):
                continue
            if run is None or run.run_id != candidate.run_id:
                run = candidate
            analysis = run
        if run and (
            run.platform_task_id
            or run.report_input_paths
            or run.registered_report_ids
            or (
                run.state != "queued"
                and not (
                    child
                    and run.state in {"succeeded", "waiting_analysis"}
                    and run.report_state == "not_started"
                )
            )
        ):
            continue
        if row.get("platform_task_id") or row.get("actual_platform_task_id"):
            continue
        if status == "ready_blocked":
            # Older ledgers left this marker after the listed gates cleared.
            blockers = row.get("blocked_by")
            if (
                not isinstance(blockers, list)
                or not blockers
                or not all(
                    isinstance(key, str)
                    and key in current
                    and current[key].state == "succeeded"
                    and (
                        key in tasks
                        and (
                            (report := tasks[key].report_output) is None
                            or has_plan_report(current[key], report.name)
                        )
                    )
                    for key in blockers
                )
            ):
                continue
        elif status not in (None, "pending") and not (child and status == "completed"):
            continue
        inputs = {}
        for item in task.inputs:
            path = resources.get(item.resource_id or "")
            if item.task_id:
                producer = current.get(item.task_id)
                declaration = tasks.get(item.task_id)
                if not producer or producer.state != "succeeded" or not declaration:
                    break
                report = declaration.report_output
                if (
                    report
                    and (
                        report.name == item.output_name
                        or frozen_checkpoint_training(project, declaration) is not None
                    )
                    and not has_plan_report(producer, report.name)
                ):
                    break
                outputs = {**producer.execution_outputs, **producer.delivery_outputs}
                if project.needs_dataset_studio(declaration) and (
                    report is None or report.name != item.output_name
                ):
                    outputs = producer.execution_outputs
                path = verified_input_path(item, outputs)
            if not path:
                break
            try:
                inputs[item.name] = (
                    path if item.resource_id else normalize_workspace_path(path)
                )
            except StoragePathError:
                break
        else:
            if inputs or not child:
                yield task, inputs, analysis


def next_approved_task(
    project: ProjectView,
    rows: list,
    completed_task_id: str,
    *,
    completed_platform_id: str | None = None,
    ready_deliveries: set[str] | None = None,
) -> tuple[ExperimentTask, dict[str, str]] | None:
    records = {
        row["id"]: row
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    completed = records.get(completed_task_id, {})
    primary_reports = {
        task.id for task in project.plan.tasks if task.report_output is not None
    }
    if (
        completed.get("business_status") != "completed"
        or (
            ready_deliveries is not None
            and completed_task_id in primary_reports
            and completed_task_id not in ready_deliveries
        )
        or not isinstance(completed.get("verified_outputs"), dict)
        or not completed["verified_outputs"]
        or any(
            ref and ref != completed_platform_id
            for ref in (
                completed.get("platform_task_id"),
                completed.get("actual_platform_task_id"),
            )
        )
    ):
        return None
    enabled = {
        stage.id
        for stage in project.plan.stages
        if stage.enabled and not stage.placeholder
    }
    resources = {item.id: item.reference for item in project.plan.resources}
    for task in project.plan.tasks:
        if task.stage_id not in enabled:
            continue
        row = records.get(task.id, {})
        status = _business_status(row) if "business_status" in row else "pending"
        if status == "completed":
            if (
                ready_deliveries is not None
                and task.id in primary_reports
                and task.id not in ready_deliveries
            ):
                return None
            continue
        if (
            status != "pending"
            or row.get("platform_task_id")
            or row.get("actual_platform_task_id")
        ):
            return None
        inputs = {}
        for item in task.inputs:
            path = resources.get(item.resource_id or "")
            if item.task_id:
                upstream = records.get(item.task_id, {})
                outputs = upstream.get("verified_outputs")
                if upstream.get("business_status") != "completed" or not isinstance(
                    outputs, dict
                ):
                    return None
                if (
                    ready_deliveries is not None
                    and item.task_id in primary_reports
                    and item.task_id not in ready_deliveries
                ):
                    return None
                path = verified_input_path(item, outputs)
            if not isinstance(path, str) or not path.strip():
                return None
            try:
                inputs[item.name] = (
                    path if item.resource_id else normalize_workspace_path(path)
                )
            except StoragePathError:
                return None
        return (task, inputs) if inputs else None
    return None


def restore_saved_data_status(snapshot: ConversationSnapshot) -> ConversationSnapshot:
    project = snapshot.project
    runs = snapshot.experiment_executions or ()
    if project is None:
        return snapshot
    data_stages = {stage.id for stage in project.plan.stages if stage.kind == "dataset"}
    queued = {
        run.run_id
        for run in runs
        if run.state == "queued"
        and run.stage_id in data_stages
        and not run.platform_task_id
        and run.plan_sequence == project.plan_sequence
    }
    if not queued:
        return snapshot
    last_write = max(
        (
            item
            for item in snapshot.timeline
            if isinstance(item, TimelineOperation) and _is_plan_write(item)
        ),
        key=lambda item: item.completed_seq or item.started_seq,
        default=None,
    )
    if (
        last_write is None
        or last_write.name != "write"
        or not isinstance(last_write.arguments, dict)
    ):
        return snapshot
    text = last_write.arguments.get("content")
    if not isinstance(text, str):
        return snapshot
    try:
        rows = [
            row
            for row in read_plan_tasks(text, project)
            if isinstance(row, dict)
            and row.get("stage_id") in data_stages
            and row.get("business_status") == "completed"
            and isinstance(outputs := row.get("verified_outputs"), dict)
            and outputs
            and not (row.get("platform_task_id") or row.get("actual_platform_task_id"))
        ]
        completed = {
            run.run_id: run
            for run in plan_executions(project, rows, registered=runs)
            if run.run_id in queued
        }
    except ValueError:
        return snapshot
    if not completed:
        return snapshot
    return snapshot.model_copy(
        update={
            "experiment_executions": tuple(
                completed.get(run.run_id, run) for run in runs
            )
        }
    )


def model_evaluation_retry(
    run: ExperimentExecutionView,
    tasks: Mapping[str, ExternalTaskState],
    pipelines: Mapping[str, PipelineRun],
    sdk_receipts: dict[str, tuple[str, str]] | None,
    *,
    checkpoint_candidates: bool = False,
) -> ExternalTaskState | None:
    identities = run.platform_task_ids
    selected = run.platform_task_id
    if (
        run.state
        not in {
            "needs_input",
            "failed",
            "cancelled",
            "waiting_platform",
            "waiting_receipt",
        }
        or not selected
        or selected not in identities
        or run.registered_report_ids
    ):
        return None
    if checkpoint_candidates:
        replacements = _checkpoint_retries(
            identities,
            sdk_receipts or {},
            {key: task.status for key, task in tasks.items()},
        )
        replacement = replacements.get(selected)
        return tasks.get(replacement) if replacement else None
    for identity in reversed(identities[identities.index(selected) + 1 :]):
        task = tasks.get(identity)
        if task is None:
            continue
        if (sdk_receipts and identity in sdk_receipts) or inference_paths(
            pipelines.get(identity)
        ):
            return task
        correlation = task.correlation
        reference = correlation.execution if correlation else None
        if (
            correlation
            and correlation.signature
            and correlation.type == "main"
            and correlation.task_kind == "evaluation"
            and reference
            and reference.project_id == run.project_id
            and reference.plan_sequence == run.plan_sequence
            and reference.task_id == run.task_id
            and reference.attempt == run.plan_attempt
        ):
            return task
    return None


def with_platform_states(
    snapshot: ConversationSnapshot,
    model_evals: set[str] | None = None,
    pipelines: Iterable[PipelineRun] = (),
    *,
    sdk_receipts: Mapping[str, tuple[str, str] | None] | None = None,
    dataset_retries: Mapping[str, DatasetRetrySource] | None = None,
    verified_native_evaluations: set[str] | None = None,
) -> ConversationSnapshot:
    receipts = {
        pipeline.task_id: pipeline for pipeline in pipelines if pipeline.task_id
    }
    sdk_paths = {
        task_id: paths
        for task_id, paths in (sdk_receipts or {}).items()
        if paths is not None
    }
    tasks = {item.task_id: item for item in snapshot.external_tasks}
    statuses = {identity: task.status for identity, task in tasks.items()}
    plan_tasks = (
        {task.id: task for task in snapshot.project.plan.tasks}
        if snapshot.project
        else {}
    )
    runs = []
    for run in snapshot.experiment_executions or ():
        if run.preparation_run_id or (
            run.run_id in (verified_native_evaluations or ())
            and run.state == "succeeded"
            and run.report_state == "ready"
        ):
            runs.append(run)
            continue
        model_eval = (
            run.role_id == "main"
            and CHECKPOINT_SELECTION_PENDING not in run.blockers
            and model_evals
            and run.task_id in model_evals
            and run.run_id not in (verified_native_evaluations or ())
        )
        task = plan_tasks.get(run.task_id) if run.role_id == "main" else None
        candidates = bool(
            model_eval
            and snapshot.project
            and task
            and frozen_checkpoint_training(snapshot.project, task)
        )
        source = plan_delivery_source(
            run,
            sdk_paths if model_eval else None,
            task=task,
            statuses=statuses,
            dataset_retry=dataset_retries.get(run.run_id) if dataset_retries else None,
            checkpoint_candidates=candidates,
        )
        identities = source.platform_task_ids or (
            (source.platform_task_id,) if source.platform_task_id else ()
        )
        if source.platform_task_id != run.platform_task_id or source.state != run.state:
            run = source.model_copy(update={"platform_task_ids": run.platform_task_ids})
        retry = (
            model_evaluation_retry(run, tasks, receipts, sdk_paths)
            if model_eval and not candidates
            else None
        )
        if retry is not None:
            identities = (retry.task_id,)
            run = run.model_copy(
                update={
                    "platform_task_id": retry.task_id,
                    "state": "waiting_analysis",
                    "waiting_reason": None,
                }
            )
        platform = [tasks[identity] for identity in identities if identity in tasks]
        if platform and run.role_id == "main":
            if any(
                task.status in {"running", "pending", "waiting"} for task in platform
            ):
                run = run.model_copy(update={"state": "waiting_platform"})
            elif not run.training_artifacts_verified and any(
                task.status != "succeeded" for task in platform
            ):
                failed = next(task for task in platform if task.status != "succeeded")
                run = run.model_copy(
                    update={
                        "state": "failed" if failed.status == "failed" else "cancelled",
                        "waiting_reason": failed.error_summary,
                    }
                )
            elif len(platform) == len(identities) and run.state in {
                "preparing",
                "queued",
                "waiting_platform",
            }:
                run = run.model_copy(update={"state": "waiting_analysis"})
        if (
            candidates
            and len(platform) != len(identities)
            and run.state not in {"failed", "cancelled", "needs_input"}
        ):
            run = run.model_copy(update={"state": "waiting_platform"})
        if model_eval and (retry is None or retry.status == "succeeded"):
            primary = run.platform_task_id
            if candidates and run.state != "waiting_platform":
                missing = next(
                    (
                        identity
                        for identity in identities
                        if identity not in sdk_paths
                        and not inference_paths(receipts.get(identity))
                    ),
                    None,
                )
                if missing:
                    run = run.model_copy(update={"platform_task_id": missing})
            run = check_inference_receipt(
                run,
                receipts,
                sdk_receipts=sdk_receipts,
                require_receipt=bool(
                    run.platform_task_id
                    and statuses.get(run.platform_task_id) == "succeeded"
                ),
            )
            if run.platform_task_id != primary:
                run = run.model_copy(update={"platform_task_id": primary})
        runs.append(run)
    return (
        snapshot.model_copy(update={"experiment_executions": tuple(runs)})
        if runs
        else snapshot
    )
