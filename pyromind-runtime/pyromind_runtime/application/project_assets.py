"""Compact references to the approved Project and its registered results."""

from __future__ import annotations

import math
from pathlib import PurePosixPath
from uuid import UUID

from pyromind_common.platform.evaluation_jobs import sample_ids_digest
from pyromind_common.sdk.utils.redact import redact_text_secrets
from pyromind_runtime.application.native_evaluation_delivery import (
    verified_checkpoint_selection,
)
from pyromind_runtime.application.plan_execution import (
    platform_results_ready,
    resolved_training_data,
)
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.lineage_evidence import validate_archive_document
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.storage_paths import (
    AGENT_STORAGE_ROOT,
    from_storage_api_path,
    to_storage_api_path,
)
from pyromind_runtime.ports.checkpoint_evaluations import CheckpointEvaluationStore


def _reference(value: str, project: ProjectView) -> str:
    if not value.startswith("/"):
        return redact_text_secrets(value)
    path = PurePosixPath(to_storage_api_path(value))
    scopes = (
        (f"{AGENT_STORAGE_ROOT}/projects", project.project_id),
        (AGENT_STORAGE_ROOT, project.conversation_id),
        ("/echomind", project.project_id),
    )
    for root, expected in scopes:
        if not path.is_relative_to(root):
            continue
        parts = path.relative_to(root).parts
        actual = parts[0] if parts else ""
        if actual != expected:
            try:
                if UUID(actual) == UUID(expected):
                    break
            except ValueError:
                pass
            raise PermissionError("Asset belongs to another conversation or Project")
        break
    return from_storage_api_path(value)


def _successful_workflows(
    project: ProjectView, snapshot: ConversationSnapshot
) -> list[ExperimentExecutionView]:
    statuses = {
        task.task_id: task.status
        for task in snapshot.external_tasks
        if task.x_cluster in {None, project.cluster}
        and (
            not task.correlation
            or not task.correlation.execution
            or task.correlation.execution.project_id == project.project_id
        )
    }
    runs = [
        run
        for run in snapshot.experiment_executions or ()
        if run.project_id == project.project_id
        and run.plan_sequence is not None
        and run.plan_sequence <= project.plan_sequence
        and run.role_id == "main"
        and run.state == "succeeded"
        and run.platform_task_id
        and platform_results_ready(run, statuses)
        and (run.stage_snapshot or {}).get("kind") in {"dataset", "train"}
    ]
    previous = max(
        (
            r.plan_sequence
            for r in runs
            if r.plan_sequence and r.plan_sequence < project.plan_sequence
        ),
        default=None,
    )
    return [r for r in runs if r.plan_sequence in {previous, project.plan_sequence}]


def _metrics(values: dict) -> dict:
    return {
        key: value
        for key, value in values.items()
        if key in {"mean_overall_score", "pass_rate", "accuracy", "num_samples"}
        and type(value) in {int, float}
        and math.isfinite(value)
    }


def _selections(
    project: ProjectView,
    owner: str,
    ledger: CheckpointEvaluationStore,
    training: set[str],
) -> dict[str, dict]:
    baseline = project.baseline
    if not project.cluster or not baseline or not training or not baseline.sample_ids:
        return {}
    sample_hash = sample_ids_digest([{"id": item} for item in baseline.sample_ids])
    attempts = ledger.attempts(
        owner, project.conversation_id, project.project_id, project.cluster
    )
    results = {}
    for watch in ledger.watches(
        owner, project.cluster, conversation=project.conversation_id
    ):
        if (
            watch["project"] != project.project_id
            or watch["training_run"] not in training
            or not watch["config"].get("managed")
        ):
            continue
        steps = ledger.remember_watch_steps(watch, set())
        summary = ledger.summary(watch)
        if not summary or not steps:
            continue
        winner = verified_checkpoint_selection(watch, attempts, steps, summary)
        if not winner:
            continue
        receipt = winner["receipt"]
        if (
            receipt.get("verified_sample_ids_sha256") != sample_hash
            or receipt.get("dataset_sha256") != baseline.request.dataset_sha256
            or (
                project.reward_bundle
                and receipt.get("reward_manifest_sha256")
                != project.reward_bundle.manifest_digest
            )
        ):
            continue
        results[watch["training_run"]] = {
            "step": winner["step"],
            "eval_run_id": receipt["run_id"],
            "metrics": _metrics(receipt.get("aggregate_metrics") or {}),
        }
        reference = summary.get("baseline") or {}
        if (
            reference.get("studio_task_id") == baseline.task_id
            and reference.get("sample_ids_sha256") == sample_hash
            and reference.get("model_path") == baseline.request.model_path
            and reference.get("predictions_sha256") == baseline.predictions_sha256
        ):
            results[watch["training_run"]]["baseline_metrics"] = _metrics(
                {m["label"]: m["value"] for m in reference.get("metrics", [])}
            )
    return results


def project_assets(
    project: ProjectView,
    snapshot: ConversationSnapshot,
    owner: str,
    ledger: CheckpointEvaluationStore | None,
) -> JsonObject:
    if snapshot.conversation_id != project.conversation_id:
        raise PermissionError("Project belongs to another conversation")
    runs = _successful_workflows(project, snapshot)
    resources: JsonObject = {
        item.id: _reference(item.reference, project)
        for item in project.plan.resources
        if item.reference
    }
    tasks = {}
    for task in project.plan.tasks:
        inputs = {
            item.name: item.resource_id or f"{item.task_id}.{item.output_name}"
            for item in task.inputs
        }
        tasks[task.id] = {"stage": task.stage_id, "kind": task.kind, "inputs": inputs}
        if data := resolved_training_data(project, task, tuple(runs)):
            tasks[task.id]["splits"] = {
                key: _reference(value, project) for key, value in data.splits.items()
            }
    index: JsonObject = {
        "project_id": project.project_id,
        "plan_sequence": project.plan_sequence,
        "resources": resources,
        "tasks": tasks,
    }
    try:
        validate_archive_document(project.plan.goal)
    except ValueError:
        pass
    else:
        index["goal"] = redact_text_secrets(project.plan.goal)[:512]
    reward = project.reward_bundle
    if reward and reward.cluster == project.cluster:
        _reference(reward.snapshot.storage_ref, project)
        index["reward"] = {
            "approval_id": reward.approval_id,
            "manifest_sha256": reward.manifest_digest,
            "studio_entry": reward.studio_entry,
        }
    baseline = project.baseline
    selected = {}
    if (
        baseline
        and baseline.status == "completed"
        and baseline.cluster == project.cluster
        and baseline.task_id
        and baseline.sample_ids
        and baseline.predictions_sha256
        and not baseline.failed_samples
    ):
        index["baseline"] = {
            "studio_task_id": baseline.task_id,
            "model": _reference(baseline.request.model_path, project),
            "validation": _reference(baseline.request.dataset_path, project),
            "dataset_sha256": baseline.request.dataset_sha256,
            "sample_count": len(baseline.sample_ids),
        }
        if ledger:
            selected = _selections(
                project,
                owner,
                ledger,
                {
                    r.run_id
                    for r in runs
                    if (r.stage_snapshot or {}).get("kind") == "train"
                },
            )
    index["successful_workflows"] = [
        {
            "plan_sequence": run.plan_sequence,
            "task_id": run.task_id,
            "attempt": run.plan_attempt,
            "stage": (run.stage_snapshot or {}).get("kind"),
            "studio_task_id": run.platform_task_id,
            "outputs": {
                name: _reference(value, project)
                for name, value in run.execution_outputs.items()
            },
            **({"selection": selected[run.run_id]} if run.run_id in selected else {}),
        }
        for run in runs
    ]
    validate_archive_document(index)
    return index
