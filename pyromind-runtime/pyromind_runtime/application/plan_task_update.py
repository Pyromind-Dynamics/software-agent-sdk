"""Apply a task-scoped Main Agent decision to the current Project ledger."""

from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import Literal

from pydantic import Field

from pyromind_runtime.application.plan_execution import (
    accepts_pending_retry,
    dataset_output_within,
    dataset_studio_succeeded,
    decode_plan_action,
    load_plan_for_write,
    merge_runtime_task,
    platform_output_directories,
    platform_results_ready,
    read_plan_tasks,
    validate_plan_size,
    validate_plan_write,
    validate_train_blocks,
)
from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.experiment_execution import (
    ExperimentExecutionView,
    TrainBlock,
)
from pyromind_runtime.domain.experiment_plans import (
    PLAN_DOCUMENT_MAX_BYTES,
    ExperimentTask,
)
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.storage_paths import (
    PUBLIC_WORKSPACE_DIRNAME,
    normalize_workspace_path,
    resolve_conversation_storage_path,
)


class PlanTaskUpdate(ContractModel):
    """Update one approved task. Runtime obtains platform IDs from submissions.

    Supply only local or successful Dataset output paths by declared name.
    Omit verified_outputs entirely for Train and Eval, even for final_model.
    Include supporting files in evidence_paths. Runtime registers models,
    evaluations and reports. iteration.can_revise concerns replacing the plan.
    For in-scope changes before submission, keep this attempt and record
    material changes in decision. Resume with in_progress after repair.
    Respect user pauses and reconcile uncertain receipts before proceeding.
    Start a new attempt only for an authorized retry of settled work.
    """

    task_id: str = Field(min_length=1, max_length=128)
    plan_sequence: int = Field(ge=1, strict=True)
    attempt: int = Field(
        default=1,
        ge=1,
        strict=True,
        description="Approved plan attempt from sdk_query context. "
        "An Eval retry increments the Eval attempt only. Keep the plan attempt.",
    )
    business_status: Literal["pending", "in_progress", "blocked", "completed", "failed"]
    decision: str | None = None
    next_action: TrainBlock | str | None = Field(
        default=None,
        description="Only blocked Train tasks before submission use an object "
        "with status, reason and evidence. For Eval and all other stages "
        "use plain text, including when blocked.",
    )
    evidence_paths: tuple[str, ...] = Field(
        default=(),
        description=(
            "Supporting files only. Use /workspace/... or public_data/... "
            "relative to this conversation, as returned by workflow tools."
        ),
    )
    verified_outputs: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Omit for Train and Eval, including final_model and reports. "
            "For Dataset use declared output names and verified paths only."
        ),
    )


def _ledger(text: str | None, project: ProjectView) -> dict:
    header = {
        "project_id": project.project_id,
        "conversation_id": project.conversation_id,
        "plan_sequence": project.plan_sequence,
    }
    if text is None:
        return {
            "plan": project.plan.model_dump(mode="json"),
            "runtime": {**header, "tasks": {}},
        }
    document = load_plan_for_write(text)
    runtime = document.get("runtime")
    if (
        not isinstance(runtime, dict)
        or not isinstance(runtime.get("tasks"), dict)
        or {"task_records", "task_states", "tasks", "project_plan"} & document.keys()
    ):
        raise ValueError("Legacy ledger format. Preserve its layout with edit.")
    # initialize_workspace_text does not replace an existing earlier iteration.
    previous = runtime.get("plan_sequence")
    if (
        type(previous) is int
        and previous < project.plan_sequence
        and runtime.get("project_id") == project.project_id
        and runtime.get("conversation_id") == project.conversation_id
    ):
        if any(task.id in runtime["tasks"] for task in project.plan.tasks):
            raise ValueError("An earlier iteration already uses a current task ID")
        document["plan"] = project.plan.model_dump(mode="json")
        runtime.update(header)
    return document


def _serialize_ledger(document: dict) -> str:
    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    if len(text.encode()) > PLAN_DOCUMENT_MAX_BYTES:
        return json.dumps(document, ensure_ascii=False, separators=(",", ":")) + "\n"
    return text


def evaluation_plan_rows(text: str, project: ProjectView) -> list:
    """An Eval-only revision may submit before the first record_plan_task."""
    document = json.loads(text)
    header = document.get("runtime") if isinstance(document, dict) else None
    if isinstance(header, dict) and "plan_sequence" in header:
        sequence = header["plan_sequence"]
        if (
            type(sequence) is not int
            or not 0 < sequence <= project.plan_sequence
            or header.get("project_id", project.project_id) != project.project_id
            or header.get("conversation_id", project.conversation_id)
            != project.conversation_id
        ):
            raise ValueError(
                "Workflow ledger belongs to a different Project or revision"
            )
        if sequence < project.plan_sequence:
            # Apply exactly the task writer's ownership and collision checks
            # in memory. Only a later confirmed task update may write the file.
            projected = _ledger(text, project)
            if projected["runtime"].get("plan_sequence") != project.plan_sequence:
                raise ValueError("Cannot identify the previous workflow ledger")
            text = _serialize_ledger(projected)
            validate_plan_write(text, project)
    return read_plan_tasks(text, project)


def initial_plan_text(project: ProjectView) -> str:
    text = _serialize_ledger(_ledger(None, project))
    validate_plan_size(text)
    return text


def _rejected_dataset_task_id(
    project: ProjectView,
    snapshot: ConversationSnapshot,
    latest: ExperimentExecutionView,
    record: dict,
) -> str | None:
    job_id = latest.platform_task_id
    if (
        not job_id
        or record.get("business_status") != "failed"
        or record.get("attempt", record.get("plan_attempt", 1))
        != (latest.plan_attempt or 1)
        or record.get("platform_task_id") != job_id
        or record.get("verified_outputs")
        or latest.task_id in project.pending_task_ids
        or latest.task_id in project.superseded_task_ids
        or not dataset_studio_succeeded(latest, snapshot)
    ):
        return None
    consumers = {
        consumer.id
        for consumer in project.plan.tasks
        if any(item.task_id == latest.task_id for item in consumer.inputs)
    }
    if any(
        run.project_id == project.project_id
        and run.plan_sequence == project.plan_sequence
        and run.task_id in consumers
        and (
            run.platform_task_id
            or run.platform_task_ids
            or run.execution_outputs
            or run.delivery_outputs
            or run.state == "succeeded"
        )
        for run in snapshot.experiment_executions or ()
    ):
        raise ValueError("Cannot replace Dataset inputs already used downstream")
    return job_id


def _task_attempt(
    project: ProjectView,
    snapshot: ConversationSnapshot,
    update: PlanTaskUpdate,
    record: dict,
    *,
    studio_dataset: bool,
) -> ExperimentExecutionView | None:
    latest = max(
        (
            run
            for run in snapshot.experiment_executions or ()
            if run.project_id == project.project_id
            and run.plan_sequence == project.plan_sequence
            and run.role_id == "main"
            and run.task_id == update.task_id
        ),
        key=lambda run: run.plan_attempt or 1,
        default=None,
    )
    current = record.get("attempt", record.get("plan_attempt", 1))
    if type(current) is not int or current > update.attempt:
        raise ValueError("Stale task attempt. Read the current task record.")
    if latest is None:
        if update.attempt != 1:
            raise ValueError("No registered attempt to retry")
        return None
    if update.attempt == (latest.plan_attempt or 1):
        return latest
    statuses = {job.task_id: job.status for job in snapshot.external_tasks}
    rejected = (
        _rejected_dataset_task_id(project, snapshot, latest, record)
        if studio_dataset
        else None
    )
    if update.business_status not in {"pending", "in_progress"} or not (
        accepts_pending_retry(
            latest,
            latest.model_copy(update={"plan_attempt": update.attempt}),
            statuses,
            rejected_dataset_task_id=rejected,
        )
    ):
        raise ValueError(
            f"Cannot start attempt {update.attempt}. Latest attempt "
            f"{latest.plan_attempt or 1} is {latest.state}. Check "
            'sdk_query(operation="context") and reconcile its receipts before '
            "retrying. Do not resubmit."
        )
    return None


def _check_pending_progress(
    snapshot: ConversationSnapshot,
    run: ExperimentExecutionView | None,
    record: dict,
    update: PlanTaskUpdate,
) -> None:
    if not snapshot.active_run_id or not any(
        job.run_id == snapshot.active_run_id
        and job.kind in {"workflow_run", "workflow_debug"}
        and job.status in {"pending", "running"}
        and job.graph_run_id is None
        and job.correlation
        and job.correlation.type == "main"
        and job.correlation.execution is None
        for job in snapshot.external_tasks
    ):
        return
    # An independent submission belongs to the turn. It cannot start a plan
    # attempt or supply the platform binding for one.
    if (
        not run
        or run.state != "preparing"
        or run.platform_task_id
        or run.platform_task_ids
        or record.get("platform_task_id")
        or record.get("attempt") != update.attempt
        or record.get("business_status") != "in_progress"
        or update.business_status != "in_progress"
        or update.verified_outputs
        or update.next_action is not None
        or any(
            other.project_id == run.project_id
            and other.plan_sequence == run.plan_sequence
            and other.role_id == "main"
            and other.state == "preparing"
            and other.task_id != run.task_id
            for other in snapshot.experiment_executions or ()
        )
    ):
        raise ValueError("Only record progress on the open attempt before waiting")


def _check_evidence(
    task: ExperimentTask,
    stage: str | None,
    run: ExperimentExecutionView | None,
    snapshot: ConversationSnapshot,
    update: PlanTaskUpdate,
) -> None:
    bound = run is not None and bool(run.platform_task_id or run.platform_task_ids)
    if update.business_status == "completed":
        if stage == "eval" or task.kind == "analysis":
            if run is None or run.state != "succeeded":
                raise ValueError("Runtime confirms evaluation and analysis completion")
        elif bound or task.requires_dataset_studio or stage == "train":
            statuses = {job.task_id: job.status for job in snapshot.external_tasks}
            if not bound or run is None or not platform_results_ready(run, statuses):
                raise ValueError("Wait for this attempt's successful platform receipt")
    if not update.verified_outputs:
        return
    allowed = {out.name for out in task.outputs if out.kind not in {"report", "model"}}
    if stage in {"train", "eval"} or not update.verified_outputs.keys() <= allowed:
        raise ValueError(
            "Use declared data outputs only. Runtime owns models and reports. "
            "Omit verified_outputs for Train and Eval. Put supporting files "
            "in evidence_paths."
        )
    if bound or task.requires_dataset_studio:
        directories = (
            platform_output_directories(run, snapshot.external_tasks) if run else ()
        )
        if len(directories) != 1 or any(
            not dataset_output_within(path, directories[0])
            for path in update.verified_outputs.values()
        ):
            raise ValueError("Use files inside this successful Studio output directory")


def _evidence_path(conversation_id: str, value: str) -> str:
    # The workflow canvas and its validation receipt use conversation-relative
    # paths. Resolve only these public files, never arbitrary relative inputs.
    path = PurePosixPath(value.strip())
    if len(path.parts) > 1 and path.parts[0] == PUBLIC_WORKSPACE_DIRNAME:
        return resolve_conversation_storage_path(
            conversation_id, value, field="evidence_paths"
        )
    return normalize_workspace_path(value, field="evidence_paths")


def update_plan_task(
    text: str | None,
    project: ProjectView,
    snapshot: ConversationSnapshot,
    update: PlanTaskUpdate,
) -> tuple[str, JsonObject]:
    if (
        project.plan_sequence != update.plan_sequence
        or snapshot.conversation_id != project.conversation_id
    ):
        raise ValueError("Project changed. Check the current plan_sequence.")
    task = next((t for t in project.plan.tasks if t.id == update.task_id), None)
    if task is None:
        raise ValueError("Use an approved task ID from the current Project")
    stage = next(s for s in project.plan.stages if s.id == task.stage_id)
    if not stage.enabled or stage.placeholder:
        raise ValueError("This stage is not active")
    document = _ledger(text, project)
    rows = document["runtime"]["tasks"]
    record = rows.get(task.id, {})
    if not isinstance(record, dict):
        raise ValueError("Expected a task record")
    run = _task_attempt(
        project,
        snapshot,
        update,
        record,
        studio_dataset=stage.kind == "dataset" and project.needs_dataset_studio(task),
    )
    _check_pending_progress(snapshot, run, record, update)
    if task.id == project.sft_init_task_id and (
        update.business_status == "completed" or update.verified_outputs
    ):
        raise ValueError("Runtime verifies SFT Init predictions before completion")
    _check_evidence(task, stage.kind, run, snapshot, update)
    if record.get("attempt", record.get("plan_attempt", 1)) != update.attempt:
        record = {}
    elif record.get("business_status") in {"completed", "failed"} and (
        record["business_status"] != update.business_status
    ):
        raise ValueError("A settled task cannot be reopened in the same attempt")
    patch = update.model_dump(mode="json", exclude_none=True)
    if isinstance(update.next_action, TrainBlock) and stage.kind != "train":
        raise ValueError(
            "Structured next_action requires a Train task. "
            "For this stage provide next_action as plain text."
        )
    if stage.kind == "train" and update.business_status == "blocked":
        action = decode_plan_action(update.next_action)
        if isinstance(action, dict):
            patch["next_action"] = TrainBlock.model_validate(action).model_dump(
                mode="json"
            )
        validate_train_blocks(project, [{"id": task.id, **patch}], snapshot)
    validate_persisted_payload(patch)
    paths = [
        _evidence_path(project.conversation_id, path) for path in update.evidence_paths
    ]
    previous = record.get("evidence_paths", [])
    if not isinstance(previous, list) or not all(isinstance(p, str) for p in previous):
        raise ValueError("Expected a list of evidence paths")
    patch["evidence_paths"] = list(dict.fromkeys([*previous, *paths]))
    previous_outputs = record.get("verified_outputs", {})
    if not isinstance(previous_outputs, dict):
        raise ValueError("Expected named output paths")
    patch["verified_outputs"] = {**previous_outputs, **update.verified_outputs}
    if run and run.platform_task_id:
        patch["platform_task_id"] = run.platform_task_id
    rows[task.id] = merge_runtime_task(record, patch)
    result = _serialize_ledger(document)
    validate_plan_write(result, project)
    # This hint is transient. A training handoff must not park independent
    # tasks or a different attempt, even if the agent says it is in progress.
    if (
        stage.kind == "train"
        and update.business_status == "in_progress"
        and run
        and run.platform_task_id
        and all(
            other.id == task.id or any(i.task_id == task.id for i in other.inputs)
            for other in project.plan.tasks
        )
        and any(
            job.task_id == run.platform_task_id
            and job.kind == "workflow_run"
            and job.graph_run_id is None
            and job.status in {"pending", "running"}
            and (job.correlation is None or job.correlation.type == "main")
            for job in snapshot.external_tasks
        )
    ):
        return result, {**patch, "await_training_callback": True}
    return result, patch
