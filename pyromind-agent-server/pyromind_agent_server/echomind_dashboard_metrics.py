"""Metric definitions for a published evaluation, independent of graph identity."""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from pyromind_runtime.domain.native_evaluation import FrozenNativeEvaluation
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.stage_analysis import MetricUnit
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)


if TYPE_CHECKING:
    from pyromind_agent_server.echomind_projects import ProjectRecord
    from pyromind_agent_server.echomind_publication import PublishedGraph
    from pyromind_agent_server.echomind_release_versions import ReleaseVersion


Direction = Literal["maximize", "minimize"]


class DashboardMetric(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: str
    label: str
    unit: MetricUnit
    direction: Direction | None
    primary: bool


_KNOWN: dict[str, tuple[str, str, Direction]] = {
    "mean_overall_score": ("平均得分", "ratio", "maximize"),
    "pass_rate": ("通过率", "ratio", "maximize"),
    "mean_strict_dimension_f1": ("严格 F1", "ratio", "maximize"),
    "accuracy": ("准确率", "ratio", "maximize"),
    "precision": ("精确率", "ratio", "maximize"),
    "recall": ("召回率", "ratio", "maximize"),
    "f1": ("F1", "ratio", "maximize"),
    "macro_f1": ("Macro-F1", "ratio", "maximize"),
    "loss": ("损失", "number", "minimize"),
    "mean_latency_seconds": ("平均时延", "seconds", "minimize"),
}
_METADATA = {
    "step",
    "earlier_step",
    "checkpoint_step",
    "num_samples",
    "total",
    "run_id",
    "task_id",
    "model_id",
    "job_id",
    "attempt",
    "schema_version",
}


def is_dashboard_metric_key(key: str) -> bool:
    if key in _METADATA or not re.fullmatch(r"[\w][\w.@-]{0,95}", key):
        return False
    try:
        validate_persisted_payload({key: 0})
    except ValueError:
        return False
    return True


def _native_snapshot(graph: PublishedGraph) -> dict:
    evaluator = next((node for node in graph.nodes if node.type == "evaluator"), None)
    runtime = evaluator.config.get("evaluator_runtime") if evaluator else None
    native = runtime.get("native_evaluation") if isinstance(runtime, dict) else None
    return native if isinstance(native, dict) else {}


def _known_keys(
    graph: PublishedGraph, project: ProjectRecord, conversations_dir: Path
) -> tuple[str, ...]:
    snapshot = _native_snapshot(graph)
    if (
        not snapshot
        or not (conversations_dir / ".checkpoint-evaluations.sqlite3").is_file()
    ):
        return ()
    try:
        frozen = FrozenNativeEvaluation.model_validate(snapshot)
        if (
            frozen.owner_user_id != project.owner_user_id
            or frozen.conversation_id != project.conversation_id
            or UUID(frozen.project_id) != UUID(project.project_id)
            or frozen.cluster != project.cluster
        ):
            return ()
        summary = CheckpointEvaluations(conversations_dir).summary(
            {
                "owner": frozen.owner_user_id,
                "conversation": frozen.conversation_id,
                "project": frozen.project_id,
                "route": frozen.cluster,
                "training_run": frozen.config.training_run,
                "config": {"node_id": frozen.config.node_id},
            }
        )
    except (OSError, ValueError, sqlite3.Error):
        return ()
    if (
        not isinstance(summary, dict)
        or summary.get("error")
        or summary.get("failed_steps")
        or summary.get("selected_step") != frozen.config.step
        or summary.get("selected_model") != frozen.model_uri
        or not isinstance(summary.get("reports"), list)
    ):
        return ()
    for report in summary["reports"]:
        if (
            not isinstance(report, dict)
            or report.get("status") != "completed"
            or report.get("step") != frozen.config.step
            or report.get("script_sha256") != frozen.script_sha256
            or report.get("dataset_sha256") != frozen.dataset_sha256
            or not isinstance(identity := report.get("verified_execution"), dict)
            or identity.get("run_id") != frozen.run_id
            or identity.get("training_run") != frozen.config.training_run
            or identity.get("model_path") != frozen.model_uri
            or identity.get("checkpoint") != frozen.config.checkpoint
            or identity.get("step") != frozen.config.step
            or not isinstance(values := report.get("metrics"), dict)
        ):
            continue
        values = values.get("metrics", values)
        if isinstance(values, dict):
            return tuple(
                key
                for key, value in values.items()
                if type(value) is int or (type(value) is float and math.isfinite(value))
            )
    return ()


def freeze_dashboard_metrics(
    graph: PublishedGraph, project: ProjectRecord, conversations_dir: Path
) -> tuple[DashboardMetric, ...]:
    return dashboard_metrics_for_release(
        graph, observed_keys=_known_keys(graph, project, conversations_dir)
    )


def dashboard_metrics_for_release(
    graph: PublishedGraph,
    version: ReleaseVersion | None = None,
    *,
    observed_keys: Iterable[str] = (),
) -> tuple[DashboardMetric, ...]:
    if version is not None and graph.release_id in version.release_ids:
        if version.dashboard_metrics is not None:
            return version.dashboard_metrics
    order = _native_snapshot(graph).get("ranking_order")
    ranked: dict[str, Direction] = {}
    if isinstance(order, (list, tuple)):
        for item in order:
            if isinstance(item, str) and is_dashboard_metric_key(
                key := item.removeprefix("-")
            ):
                ranked.setdefault(
                    key, "minimize" if item.startswith("-") else "maximize"
                )

    observed = dict.fromkeys(
        key for key in observed_keys if is_dashboard_metric_key(key)
    )
    # The compiler also emits accuracy/maximize for projects with no policy.
    policy = graph.promotion_policy
    if is_dashboard_metric_key(policy.metric) and (
        policy.metric != "accuracy"
        or policy.direction != "maximize"
        or policy.metric in observed
    ):
        ranked.setdefault(policy.metric, policy.direction)
    primary = next(iter(ranked), None)
    metrics = []
    for key in dict.fromkeys((*ranked, *observed)):
        known = _KNOWN.get(key)
        metrics.append(
            DashboardMetric(
                key=key,
                label=known[0] if known else key,
                unit=known[1] if known else "number",
                direction=ranked.get(key) or (known[2] if known else None),
                primary=key == primary,
            )
        )
    return tuple(metrics)
