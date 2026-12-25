"""Read-only flywheel summaries from locally verified platform receipts."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from pyromind_agent_server.echomind_acquisition import AcquisitionBatch
from pyromind_agent_server.echomind_dashboard_metrics import (
    DashboardMetric,
    dashboard_metrics_for_release,
    is_dashboard_metric_key,
)
from pyromind_agent_server.echomind_graph_runs import (
    ACTIVE_GRAPH_RUN_STATUSES,
    GraphRun,
    GraphRunOutcome,
    GraphRunStatus,
    GraphRunStore,
)
from pyromind_agent_server.echomind_projects import ProjectRecord, ProjectStore
from pyromind_agent_server.echomind_publication import PublicationStore, PublishedGraph
from pyromind_agent_server.echomind_release_versions import (
    ReleaseVersion,
    ReleaseVersions,
)
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlotStore
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore, StageRun
from pyromind_agent_server.echomind_storage import (
    canonical_sha256,
    canonical_uuid,
    project_directory,
    read_model,
)
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.domain.echomind_deployments import DeploymentStatus
from pyromind_runtime.domain.training_strategy import TrainingStrategy
from pyromind_runtime.infrastructure.file_deployment_store import FileDeploymentStore
from pyromind_runtime.infrastructure.file_product_store import (
    FileProductStore,
    ProductStoreError,
)


class DashboardScore(BaseModel):
    model_config = ConfigDict(frozen=True)

    eval_run_id: int
    task_id: str | None
    workflow_id: str | None
    step: int | None
    sample_count: int
    metrics: dict[str, float]
    ranking_order: tuple[str, ...]
    selected: bool
    comparison_key: str
    model_key: str


class EvaluationProgress(BaseModel):
    step: int
    status: Literal["waiting", "running", "completed", "failed"]
    task_id: str | None
    workflow_id: str | None
    eval_run_id: int | None


class DashboardCollection(BaseModel):
    total_samples: int
    unique_samples: int | None
    failed_samples: int
    batch_count: int


class DashboardDeployment(BaseModel):
    model_key: str
    previous_model_key: str
    status: DeploymentStatus
    rollback: bool
    created_at: datetime
    updated_at: datetime


class DashboardRound(BaseModel):
    run_id: str
    round_no: int
    release_id: str
    release_version: int | None
    status: GraphRunStatus
    outcome: GraphRunOutcome | None
    training_strategy: TrainingStrategy
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    sample_count: int | None
    steps: int | None
    checkpoints: int | None
    collection_count: int | None
    evaluations: tuple[DashboardScore, ...]
    evaluation_progress: tuple[EvaluationProgress, ...]
    dashboard_metrics: tuple[DashboardMetric, ...]
    metrics_frozen: bool


class FlywheelDashboard(BaseModel):
    project_id: str
    rounds: list[DashboardRound]
    collection: DashboardCollection
    serving_model_key: str | None
    serving: DashboardScore | None
    development: tuple[DashboardScore, ...]
    deployments: list[DashboardDeployment]
    dashboard_metrics: tuple[DashboardMetric, ...]
    metrics_frozen: bool
    partial: bool


def _platform_id(value: object) -> str | None:
    if type(value) not in (int, str):
        return None
    text = str(value)
    return text if re.fullmatch(r"[0-9]{1,32}", text) and text.strip("0") else None


def _score(receipt: dict, *, selected: bool) -> DashboardScore | None:
    identity = receipt.get("verified_execution")
    aggregate = receipt.get("aggregate_metrics")
    samples = receipt.get("expected_sample_count")
    run_id = receipt.get("run_id")
    if (
        receipt.get("phase") != "report_ready"
        or receipt.get("scoring_verified") is not True
        or receipt.get("result_validation_failed")
        or receipt.get("canceled")
        or type(run_id) is not int
        or run_id <= 0
        or type(samples) is not int
        or samples <= 0
        or not isinstance(identity, dict)
        or not isinstance(aggregate, dict)
        or aggregate.get("num_samples") != samples
        or identity.get("run_id") != run_id
        or aggregate.get("identity") != identity
        or not isinstance(identity.get("model_path"), str)
        or not identity.get("model_path")
        or aggregate.get("model_path") != identity["model_path"]
        or aggregate.get("checkpoint_path") != identity.get("checkpoint")
        or receipt.get("verified_sample_ids_sha256")
        != receipt.get("expected_sample_ids_sha256")
        or any(
            aggregate.get(key) != receipt.get(key)
            for key in ("dataset_sha256", "reward_manifest_sha256")
        )
    ):
        return None
    for key in ("script_sha256", "dataset_sha256", "verified_sample_ids_sha256"):
        if not re.fullmatch(r"[a-f0-9]{64}", str(receipt.get(key))):
            return None
    step = identity.get("step")
    if step is not None and (type(step) is not int or step < 0):
        return None
    metrics = {
        key: value
        for key, value in aggregate.items()
        if type(value) in (int, float)
        and math.isfinite(value)
        and is_dashboard_metric_key(key)
    }
    order = aggregate.get("ranking_order", [])
    if (
        not metrics
        or not isinstance(order, list)
        or any(
            not isinstance(key, str)
            or key.removeprefix("-") not in {*metrics, "earlier_step", "step"}
            for key in order
        )
    ):
        return None
    # Report layout and hosted HTML are presentation artifacts, not scoring inputs.
    comparison = {
        "protocol": "pyromind.platform.evaluation/v1",
        "samples": samples,
        "ranking_order": order,
        "prediction_source": aggregate.get("prediction_source"),
        **{
            key: receipt.get(key)
            for key in (
                "script_sha256",
                "dataset_sha256",
                "reward_manifest_sha256",
                "verified_sample_ids_sha256",
                "generation_config_sha256",
                "evaluation_protocol",
                "rubric_sha256",
            )
        },
    }
    return DashboardScore(
        eval_run_id=run_id,
        task_id=_platform_id(receipt.get("task_id")),
        workflow_id=_platform_id(receipt.get("workflow_id")),
        step=step,
        sample_count=samples,
        metrics=metrics,
        ranking_order=tuple(order),
        selected=selected,
        comparison_key=canonical_sha256(comparison),
        model_key=canonical_sha256(identity["model_path"]),
    )


def _stamp(path: Path, limit: int) -> tuple[int, int, int]:
    info = path.stat()
    if path.is_symlink() or info.st_size > limit:
        raise ValueError("Unavailable dashboard input")
    return info.st_ino, info.st_mtime_ns, info.st_size


def development_scores(
    store: ProjectStore, project: ProjectRecord
) -> tuple[DashboardScore, ...]:
    if not project.owner_user_id or not project.conversation_id:
        return ()
    conversation = store.conversations_dir / project.conversation_id
    if (
        conversation.parent != store.conversations_dir
        or conversation.name == ".."
        or conversation.is_symlink()
    ):
        raise ValueError("Invalid conversation binding")
    source = FileProductStore(conversation)
    if not source.snapshot_path.is_file():
        return ()
    if source.directory.is_symlink() or source.metadata_path.is_symlink():
        raise ValueError("Invalid product store")
    source.authorize(project.owner_user_id, ECHOMIND_PRODUCT_PROFILE.profile_id)
    return _snapshot_scores(
        source.snapshot_path,
        _stamp(source.snapshot_path, 64 << 20),
        project.conversation_id,
        project.project_id,
    )


@lru_cache(maxsize=8)
def _snapshot_scores(
    path: Path, _stamp_key: tuple[int, int, int], conversation_id: str, project_id: str
) -> tuple[DashboardScore, ...]:
    # load_snapshot can replay events and repair the store. A dashboard may only
    # inspect the last atomic snapshot and cache its compact numeric projection.
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or data.get("conversation_id") != conversation_id:
        raise ValueError("Snapshot does not belong to the bound conversation")
    executions = [
        item
        for item in data.get("experiment_executions", [])
        if isinstance(item, dict) and item.get("project_id") == project_id
    ]
    training = {item["run_id"] for item in executions}
    selected = set()
    for item in executions:
        if item.get("state") != "succeeded" or item.get("report_state") != "ready":
            continue
        choice = (item.get("metrics") or {}).get("checkpoint_comparison")
        if isinstance(choice, dict) and choice.get("selected_model"):
            selected.add(
                (
                    choice["selected_model"],
                    choice.get("selected_checkpoint"),
                    choice.get("selected_step"),
                )
            )
    scores = {}
    for item in data.get("timeline", []):
        if (
            not isinstance(item, dict)
            or item.get("kind") != "operation"
            or item.get("status") != "completed"
            or item.get("name") != "run_checkpoint_eval"
        ):
            continue
        receipt = item.get("details")
        if not isinstance(receipt, dict):
            continue
        identity = receipt.get("verified_execution")
        if (
            not isinstance(identity, dict)
            or identity.get("training_run") not in training
        ):
            continue
        model = (
            identity.get("model_path"),
            identity.get("checkpoint"),
            identity.get("step"),
        )
        score = _score(receipt, selected=model in selected)
        if score:
            scores[score.eval_run_id] = score
    return tuple(scores.values())


@lru_cache(maxsize=256)
def _artifact_scores(
    root: Path,
    project_id: str,
    artifact_id: str,
    digest: str,
    _stamp_key: tuple[int, int, int],
    run_id: str,
    stage_id: str,
    node_id: str,
    training_runs: tuple[str, ...],
    allow_selection: bool,
) -> tuple[tuple[str, DashboardScore], ...]:
    doc = ProjectRunStore(root).load_artifact(
        project_id=project_id, artifact_id=artifact_id
    )
    content = doc.content
    if (
        doc.artifact.run_id != stage_id
        or doc.artifact.node_id != node_id
        or doc.artifact.kind != "evaluation.report"
        or doc.artifact.content_sha256 != digest
        or canonical_sha256(content) != "sha256:" + digest
        or content.get("provider") != "pyromind.platform.evaluation"
    ):
        raise ValueError("Unverified evaluation artifact")
    reports = content.get("checkpoint_reports")
    if reports is None:
        reports = [content]
    if not isinstance(reports, list):
        raise ValueError("Invalid checkpoint report list")
    scores = []
    for row in reports:
        if not isinstance(row, dict):
            continue
        if row is not content and row.get("status") != "completed":
            continue
        receipt = row.get("platform_receipt")
        if not isinstance(receipt, dict):
            continue
        identity = receipt.get("verified_execution")
        if (
            not isinstance(identity, dict)
            or identity.get("stage") != node_id
            or identity.get("model_path") != row.get("model_uri")
            or identity.get("checkpoint") != row.get("checkpoint_uri")
            or identity.get("step") != row.get("step")
        ):
            continue
        training = identity.get("training_run")
        if row is content:
            if training != f"graph:{run_id}":
                continue
        elif training not in training_runs or training != content.get("training_run"):
            continue
        selected = (
            allow_selection
            and content.get("phase") == "report_ready"
            and row.get("step") is not None
            and row["step"] == content.get("selected_step")
            and row.get("model_uri") == content.get("selected_model")
            and row.get("checkpoint_uri") == content.get("selected_checkpoint")
        )
        score = _score(receipt, selected=selected)
        if score:
            checkpoint_key = canonical_sha256([training, identity.get("checkpoint")])
            scores.append((checkpoint_key, score))
    return tuple(scores)


class _CollectionReceipt(BaseModel):
    """The count remains useful on historical batches without complete sample IDs."""

    project_id: str
    tracer_resource_id: str | None = None
    status: str
    completed_samples: int
    failed_samples: int
    batch_ids: tuple[str, ...]
    batches: dict[str, AcquisitionBatch] = {}
    completed_sample_ids: tuple[str, ...] = ()


def _collection(
    store: ProjectStore, project_id: str, runs: list[GraphRun]
) -> tuple[DashboardCollection, dict[tuple[str | None, str], int]]:
    production = {
        (run.source_tracer_resource_id, run.source_batch_id)
        for run in runs
        if run.source_batch_id
    }
    total = failed = 0
    unique: set[str] = set()
    counts: dict[tuple[str | None, str], int] = {}
    complete = True
    folder = project_directory(store.root, project_id) / "collection_simulations"
    for path in folder.glob("*.json"):
        try:
            item = read_model(path, _CollectionReceipt)
        except (ValueError, OSError):
            complete = False
            continue
        if item.project_id != project_id:
            continue
        included = []
        for batch_id in item.batch_ids:
            key = (item.tracer_resource_id, batch_id)
            if key not in production or key in counts:
                continue
            included.append(key)
            if batch := item.batches.get(batch_id):
                counts[key] = len(batch.sample_ids)
            elif len(item.batch_ids) == 1 and item.status == "succeeded":
                counts[key] = item.completed_samples
        if not included:
            continue
        if len(included) == len(item.batch_ids):
            total += item.completed_samples
            failed += item.failed_samples
            unique.update(item.completed_sample_ids)
            complete &= len(set(item.completed_sample_ids)) == item.completed_samples
        else:
            for _, batch_id in included:
                if batch := item.batches.get(batch_id):
                    total += len(batch.sample_ids)
                    unique.update(batch.sample_ids)
    return DashboardCollection(
        total_samples=total,
        unique_samples=len(unique)
        if complete and production == counts.keys()
        else None,
        failed_samples=failed,
        batch_count=len(production),
    ), counts


def _evaluations(
    root: Path, run: GraphRun, stages: list[StageRun]
) -> tuple[tuple[DashboardScore, ...], bool]:
    training_runs = tuple(
        f"graph:{run.run_id}:{task.task_run_id}"
        for stage in stages
        if stage.node_type == "train"
        for task in stage.task_runs
    )
    scores: dict[tuple[str, int | None, str], DashboardScore] = {}
    partial = False
    for stage in stages:
        if stage.node_type != "evaluator":
            continue
        for artifact in stage.artifacts:
            if artifact.kind != "evaluation.report":
                continue
            try:
                artifact_id = canonical_uuid(artifact.artifact_id, kind="artifact")
                path = (
                    project_directory(root, run.project_id)
                    / "artifacts"
                    / f"{artifact_id}.json"
                )
                verified = _artifact_scores(
                    root,
                    run.project_id,
                    artifact_id,
                    artifact.content_sha256,
                    _stamp(path, 32 << 20),
                    run.run_id,
                    stage.run_id,
                    stage.node_id,
                    training_runs,
                    run.status == stage.status == "succeeded",
                )
            except (OSError, ValueError, TypeError, KeyError):
                partial = True
                continue
            for checkpoint_key, score in verified:
                key = checkpoint_key, score.step, score.comparison_key
                previous = scores.get(key)
                if previous is None or (score.selected, score.eval_run_id) > (
                    previous.selected,
                    previous.eval_run_id,
                ):
                    scores[key] = score
    return tuple(sorted(scores.values(), key=lambda s: s.step or 0)), partial


def _evaluation_progress(
    root: Path, project: ProjectRecord, run: GraphRun, stages: list[StageRun]
) -> tuple[EvaluationProgress, ...]:
    if run.status not in ACTIVE_GRAPH_RUN_STATUSES or not project.owner_user_id:
        return ()
    evaluator = next(
        (
            s
            for s in stages
            if s.node_type == "evaluator"
            and s.status in {"running", "waiting_external", "paused"}
            and s.task_runs
        ),
        None,
    )
    if not evaluator:
        return ()
    task = evaluator.task_runs[-1]
    operation = re.fullmatch(
        r"native-evaluation:([a-f0-9]{64})", task.provider_run_id or ""
    )
    if task.provider != "pyromind.platform.evaluation" or not operation:
        return ()
    folder = project_directory(root, project.project_id).resolve()
    path = folder / "native-evaluations" / operation[1] / "operation.json"
    if not path.is_file() or path.resolve() != path:
        return ()
    state = json.loads(path.read_bytes())
    if not isinstance(state, dict):
        return ()
    training = state.get("training_run")
    attempts = state.get("attempts")
    if (
        not isinstance(attempts, dict)
        or not attempts
        or not any(
            training == f"graph:{run.run_id}:{t.task_run_id}"
            for stage in stages
            if stage.node_type == "train"
            for t in stage.task_runs
        )
    ):
        return ()
    key = canonical_sha256([training, evaluator.node_id]).removeprefix("sha256:")
    ledger = folder / "checkpoint-evaluations" / key / ".checkpoint-evaluations.sqlite3"
    if not ledger.is_file() or ledger.resolve() != ledger:
        return ()
    stamp = ledger.stat().st_mtime_ns
    if any(
        ledger.with_name(ledger.name + suffix).exists()
        for suffix in ("-journal", "-wal")
    ):
        return ()
    # The writable checkpoint store initializes its schema on construction.
    # Read only the active operation's attempts, never scoring or sample data.
    uri = ledger.as_uri() + "?mode=ro&immutable=1"
    progress = []
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute(
            """SELECT id,step,status,receipt->'$.task_id',receipt->'$.workflow_id',
                      receipt->'$.run_id'
                 FROM eval_attempt
                WHERE owner=? AND conversation=? AND project=? AND route=?
                  AND training_run=? AND node=? AND kind='checkpoint'
                ORDER BY step""",
            (
                project.owner_user_id,
                project.conversation_id,
                project.project_id,
                project.cluster,
                training,
                evaluator.node_id,
            ),
        )
        for attempt, step, status, task_id, workflow_id, eval_id in rows:
            if type(step) is not int or step < 0 or attempts.get(str(step)) != attempt:
                continue
            platform_run = _platform_id(json.loads(eval_id or "null"))
            progress.append(
                EvaluationProgress(
                    step=step,
                    status=status,
                    task_id=_platform_id(json.loads(task_id or "null")),
                    workflow_id=_platform_id(json.loads(workflow_id or "null")),
                    eval_run_id=int(platform_run) if platform_run else None,
                )
            )
    return tuple(progress) if ledger.stat().st_mtime_ns == stamp else ()


def _definitions(
    graph: PublishedGraph | None, version: ReleaseVersion | None, keys: set[str]
) -> tuple[DashboardMetric, ...]:
    if graph is None:
        return ()
    definitions = dashboard_metrics_for_release(
        graph, version, observed_keys=sorted(keys)
    )
    return tuple(m for m in definitions if is_dashboard_metric_key(m.key))


def flywheel_dashboard(
    store: ProjectStore, project: ProjectRecord
) -> FlywheelDashboard:
    root, pid = store.root, project.project_id
    partial = False
    try:
        development = development_scores(store, project)
    except (OSError, ProductStoreError, ValueError, KeyError, TypeError):
        partial = True
        development = ()
    slot = RuntimeSlotStore(root).load_optional(pid)
    model = (
        slot.serving_inference.model_uri if slot and slot.serving_inference else None
    )
    serving_key = canonical_sha256(model) if model else None
    history = ReleaseVersions(root, pid).history()
    active = project.active_release_id
    runs = [
        run
        for run in GraphRunStore(root).list(pid)
        if run.project_id == pid
        and run.execution_mode == "published"
        and (not run.lineage_cluster or run.lineage_cluster == project.cluster)
    ]
    collection, counts = _collection(store, pid, runs)
    partial |= collection.unique_samples is None
    by_run: dict[str, list[StageRun]] = defaultdict(list)
    for stage in ProjectRunStore(root).list(pid):
        if (
            stage.project_id == pid
            and stage.graph_run_id
            and stage.mode == "published_run"
        ):
            by_run[stage.graph_run_id].append(stage)

    graphs = {}
    for release_id in {r.release_id for r in runs} | ({active} if active else set()):
        try:
            graphs[release_id] = PublicationStore(root).load(
                project_id=pid, release_id=release_id
            )
        except (ValueError, OSError):
            partial = True

    rounds = []
    observed: dict[str, set[str]] = defaultdict(set)
    for run in sorted(runs, key=lambda r: r.round_no):
        graph = graphs.get(run.release_id)
        if graph and graph.content_sha256 != run.release_digest:
            partial = True
            graph = None
        version = next(
            (
                v
                for v in reversed(history.versions)
                if run.release_id in v.release_ids and v.published_at <= run.created_at
            ),
            None,
        )
        evaluations, missing = _evaluations(root, run, by_run[run.run_id])
        partial |= missing
        try:
            progress = (
                _evaluation_progress(root, project, run, by_run[run.run_id])
                if graph
                else ()
            )
        except (OSError, ValueError, sqlite3.Error):
            progress = ()
            partial = True
        keys = {key for score in evaluations for key in score.metrics}
        observed[run.release_id].update(keys)
        plan = next(iter(run.training_plans.values()), None)
        rounds.append(
            DashboardRound(
                run_id=run.run_id,
                round_no=run.round_no,
                release_id=run.release_id,
                release_version=version.version if version else None,
                status=run.status,
                outcome=run.outcome,
                training_strategy=run.training_strategy,
                started_at=run.started_at,
                finished_at=run.finished_at,
                created_at=run.created_at,
                sample_count=plan.sample_count if plan else None,
                steps=plan.steps if plan else None,
                checkpoints=plan.checkpoints if plan else None,
                collection_count=counts.get(
                    (run.source_tracer_resource_id, run.source_batch_id or "")
                ),
                evaluations=evaluations,
                evaluation_progress=progress,
                dashboard_metrics=_definitions(graph, version, keys),
                metrics_frozen=version is not None
                and version.dashboard_metrics is not None,
            )
        )
    active_version = next(
        (v for v in reversed(history.versions) if active in v.release_ids), None
    )
    candidates = [*development, *(s for r in rounds for s in r.evaluations)]
    serving = next(
        (s for s in reversed(candidates) if s.model_key == serving_key), None
    )
    return FlywheelDashboard(
        project_id=pid,
        rounds=rounds,
        collection=collection,
        serving_model_key=serving_key,
        serving=serving,
        development=development,
        deployments=[
            DashboardDeployment(
                model_key=canonical_sha256(
                    d.target.model_uri if d.target else d.model_uri
                ),
                previous_model_key=canonical_sha256(d.previous.model_uri),
                status=d.status,
                rollback=d.request.rollback_deployment_id is not None,
                created_at=d.created_at,
                updated_at=d.updated_at,
            )
            for d in FileDeploymentStore(root).list(pid)
        ],
        dashboard_metrics=_definitions(
            graphs.get(active or ""), active_version, observed[active or ""]
        ),
        metrics_frozen=active_version is not None
        and active_version.dashboard_metrics is not None,
        partial=partial,
    )
