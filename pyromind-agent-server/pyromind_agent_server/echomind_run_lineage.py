"""Read Project-scoped execution history and retain evidence for newly enrolled runs."""

from __future__ import annotations

import logging
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from uuid import UUID

from pyromind_agent_server.echomind_graph_runs import (
    ArtifactRef,
    GraphRun,
    GraphRunStore,
)
from pyromind_agent_server.echomind_lineage_policy import lineage_enabled
from pyromind_agent_server.echomind_lineage_storage import ArchiveOutbox
from pyromind_agent_server.echomind_lineage_submission import (
    attempt_prefix,
    safe_storage_uri,
)
from pyromind_agent_server.echomind_model_reports import GraphModelReportStore
from pyromind_agent_server.echomind_projects import ProjectNode, ProjectStore
from pyromind_agent_server.echomind_publication import (
    PublicationStore,
    PublishedGraph,
    ordered_graph_nodes,
)
from pyromind_agent_server.echomind_sample_batch import read_run_sample_batch
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore, StageRun
from pyromind_agent_server.echomind_storage import (
    ProjectLease,
    ProjectLeaseTimeout,
    canonical_sha256,
    project_directory,
    read_model,
)
from pyromind_runtime.application.project_observations import TRAINING_METRICS
from pyromind_runtime.application.stage_analysis import report_metrics
from pyromind_runtime.domain.batch_schedule import BatchReceipt
from pyromind_runtime.domain.echomind_model_reports import ModelEvaluationRecord
from pyromind_runtime.domain.lineage_evidence import validate_archive_document
from pyromind_runtime.domain.observations import ObservationDatasetFile, PanelConfig
from pyromind_runtime.infrastructure.file_batch_schedule_store import (
    FileBatchScheduleStore,
)
from pyromind_runtime.ports.lineage_storage import ArchiveConflict


logger = logging.getLogger(__name__)
_DATASET_OUTPUTS = {
    "dataset.messages.train",
    "dataset.messages.validation",
}
_FILE_OUTPUTS = _DATASET_OUTPUTS | {"evaluation.report"}

_EVALUATION_METRICS = (
    ("evaluated_samples", "total", "number"),
    ("api_or_evaluation_errors", "api_or_evaluation_errors", "number"),
    ("mean_latency_seconds", "mean_latency_seconds", "seconds"),
    ("mean_overall_score", "mean_overall_score", "ratio"),
    ("pass_rate", "pass_rate", "ratio"),
    (
        "label_accuracy",
        "rubric_metrics.label_accuracy.classification.accuracy",
        "ratio",
    ),
    (
        "result_accuracy",
        "rubric_metrics.result_accuracy.classification.accuracy",
        "ratio",
    ),
    ("macro_f1", "rubric_metrics.label_accuracy.classification.macro_f1", "ratio"),
    ("macro_f1", "rubric_metrics.result_accuracy.classification.macro_f1", "ratio"),
    *(
        (f"box_{key}", f"rubric_metrics.{rubric}.localization.{key}", "ratio")
        for key in ("f1", "precision", "recall")
        for rubric in ("box_f1", "boxes_f1")
    ),
)


def _evaluation_metrics(values: dict[str, float]) -> list[dict[str, Any]]:
    metrics = {}
    for label, key, unit in _EVALUATION_METRICS:
        if key in values:
            metrics.setdefault(
                label, {"label": label, "value": values[key], "unit": unit}
            )
    for key, value in values.items():
        if key.startswith("aggregate_metrics.rubric."):
            label = key.removeprefix("aggregate_metrics.rubric.")
            label = "box_f1" if label == "boxes_f1" else label
            metrics.setdefault(
                label, {"label": label, "value": value, "unit": "number"}
            )
        elif ".classification.per_class." in key:
            label, _, metric = key.split(".classification.per_class.", 1)[1].rpartition(
                "."
            )
            if metric in {"precision", "recall"}:
                label = f"{label}_{metric}"
                metrics.setdefault(
                    label, {"label": label, "value": value, "unit": "ratio"}
                )
    return [
        metric.model_dump()
        for metric in report_metrics({"metrics": list(metrics.values())})
    ]


def _observation_reports(
    nodes: list[dict[str, Any]], report: ModelEvaluationRecord | None
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    reports = {}
    for node in nodes:
        attempts = node["attempts"]
        if not attempts or attempts[-1]["status"] != "succeeded":
            continue
        if node["node_type"] == "dataset":
            files = {}
            for output in attempts[-1]["outputs"]:
                uri = safe_storage_uri(output["uri"])
                if uri and output["artifact_type"] in _DATASET_OUTPUTS:
                    files[uri] = ObservationDatasetFile(
                        name=PurePosixPath(uri).name, path=uri
                    ).model_dump()
            reports[node["node_id"]] = {"files": list(files.values()), "metrics": []}
        elif (
            node["node_type"] == "evaluator"
            and report
            and report.report_status == "ready"
            and any(
                output["artifact_id"] == report.report_artifact_id
                for output in attempts[-1]["outputs"]
            )
        ):
            reports[node["node_id"]] = {
                "files": [],
                "metrics": _evaluation_metrics(report.metrics),
            }
    return reports


def _training_base_evidence(run: GraphRun) -> dict[str, Any] | None:
    base = run.training_base
    if base is None or safe_storage_uri(base.model_uri) is None:
        return None
    evidence = base.model_dump(
        mode="json",
        include={"model_uri", "inference_resource_id", "deployment_id", "candidate_id"},
        exclude_none=True,
    )
    try:
        validate_archive_document(evidence)
    except ValueError:
        return None
    return evidence


def _summary(run: GraphRun, status: str) -> dict[str, Any]:
    result = run.model_dump(
        mode="json",
        include={
            "run_id",
            "round_no",
            "lineage_cluster",
            "execution_mode",
            "training_strategy",
            "training_plans",
            "status",
            "outcome",
            "release_id",
            "release_digest",
            "created_at",
            "started_at",
            "finished_at",
            "source_batch_id",
        },
    )
    if training_base := _training_base_evidence(run):
        result["training_base"] = training_base
    result["archive_status"] = status
    return result


def _prefix_status(run: GraphRun, box: ArchiveOutbox) -> str:
    if run.lineage_recording is None:
        return "historical"
    if not run.lineage_recording:
        return "disabled"
    status = box.status(f"runs/{run.run_id}")
    return "pending" if status == "historical" else status


def list_lineage_runs(
    projects_root: Path,
    project_id: str,
    *,
    cursor: str | None = None,
    limit: int = 25,
    mode: Literal["debug", "published"] = "published",
) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise ValueError("Invalid lineage page size")
    runs = [
        r
        for r in GraphRunStore(projects_root).list(project_id)
        if r.execution_mode == mode
    ]
    if cursor:
        pos = next((n for n, r in enumerate(runs) if r.run_id == cursor), None)
        if pos is None:
            raise ValueError("Unknown page cursor")
        runs = runs[pos + 1 :]
    project = ProjectStore(projects_root).load(project_id, owner_user_id=None)
    production_id = None
    if project.project.lifecycle == "frozen" and project.project.active_release_id:
        try:
            active = PublicationStore(projects_root).load_active(project_id)
        except FileNotFoundError:
            pass
        else:
            if (
                active.publication_mode == "production"
                and active.release_id == project.project.active_release_id
            ):
                production_id = active.release_id
    page = runs[:limit]
    box = ArchiveOutbox(projects_root, project_id)
    return {
        "items": [_summary(r, _prefix_status(r, box)) for r in page],
        "next_cursor": page[-1].run_id if len(runs) > limit else None,
        "production_release_id": production_id,
    }


def _asset(run: GraphRun, stage: StageRun, ref: ArtifactRef) -> dict[str, Any]:
    uri = safe_storage_uri(ref.metadata.get("source_uri"))
    asset_id = ref.metadata.get("artifact_id")
    registered_uri = ref.uri if ref.uri == f"artifacts/{asset_id}.json" else None
    result = {
        "role": str(ref.metadata.get("port") or ref.artifact_type),
        "artifact_type": ref.artifact_type,
        "uri": uri or registered_uri or "",
        "artifact_id": asset_id,
        "registration_sha256": ref.content_sha256,
        "preservation": "reference_only",
    }
    if not uri:
        return result
    parts = PurePosixPath(uri).parts
    # A repaired stage can refer to an earlier attempt's outputs.
    if (
        len(parts) < 8
        or parts[1:3] != ("workspace", ".pyromind-agent")
        or parts[4:7] != ("echomind-runs", run.run_id, stage.run_id)
    ):
        return result
    try:
        identity = str(UUID(str(asset_id)))
    except ValueError:
        return result
    base = f"{attempt_prefix(run, stage)}/files/{identity}"
    if ref.artifact_type in _FILE_OUTPUTS:
        result["archive_path"] = f"{base}/{parts[-1]}"
        result["proof_path"] = f"{result['archive_path']}.proof.json"
    elif ref.artifact_type == "model.checkpoint":
        result["model_files"] = [
            {"name": name, "uri": f"{uri}/{name}", "archive_path": f"{base}/{name}"}
            for name in ref.metadata.get("observed_model_files", [])
            if isinstance(name, str)
            and name.isascii()
            and name.endswith(".json")
            and PurePosixPath(name).name == name
        ]
    return result


def _attempt(run: GraphRun, stage: StageRun) -> dict[str, Any]:
    scope = attempt_prefix(run, stage)
    return {
        "stage_run_id": stage.run_id,
        "attempt": stage.attempt,
        "status": stage.status,
        "implementation_digest": stage.implementation_digest,
        "input_bindings": stage.lineage_inputs or [],
        "started_at": stage.started_at.isoformat() if stage.started_at else None,
        "finished_at": stage.finished_at.isoformat() if stage.finished_at else None,
        "reused_from_stage_run_id": stage.reused_from_stage_run_id,
        "task_ids": [t.provider_run_id for t in stage.task_runs if t.provider_run_id],
        "tasks": [
            {
                "task_run_id": t.task_run_id,
                "provider": t.provider,
                "task_id": t.provider_run_id,
                "status": t.status,
                "request_digest": t.request_digest,
                "prepared_path": f"{scope}/tasks/{t.task_run_id}/prepared.json",
            }
            for t in stage.task_runs
        ],
        "inputs": [
            p
            for p in stage.input_refs
            if safe_storage_uri(p) or p.startswith("artifacts/")
        ],
        "outputs": [_asset(run, stage, ref) for ref in stage.output_refs],
    }


def bound_input_evidence(
    run: GraphRun,
    node: ProjectNode,
    stage: StageRun,
    stages: list[StageRun],
    resolved: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    bindings = []
    for port, spec in node.inputs.items():
        binding = spec.binding
        item: dict[str, Any] = {
            "port": port,
            "kind": binding.kind,
            "artifact_type": spec.artifact_type,
            "source": "bound_at_execution"
            if resolved is not None
            else "historical_binding",
        }
        if binding.kind == "node_output":
            item.update(producer_node_id=binding.node_id, producer_port=binding.port)
            actual = resolved.get(port) if resolved is not None else None
            candidates = [
                (parent, output)
                for parent in stages
                if parent.node_id == binding.node_id and parent.status == "succeeded"
                for output in parent.output_refs
                if output.metadata.get("port") == binding.port
                and (
                    output.model_dump(mode="json") == actual
                    if resolved is not None
                    else output.metadata.get("source_uri") in stage.input_refs
                    or output.uri in stage.input_refs
                )
            ]
            if len(candidates) == 1:
                parent, output = candidates[0]
                item.update(
                    producer_stage_run_id=parent.run_id,
                    artifact_id=output.metadata.get("artifact_id"),
                    uri=safe_storage_uri(output.metadata.get("source_uri")),
                )
        else:
            value = (
                binding.value
                if binding.kind == "literal"
                else run.inputs.get(binding.name or "")
            )
            if resolved is not None:
                value = resolved.get(port)
            uri = safe_storage_uri(
                value.get("uri") if isinstance(value, dict) else value
            )
            if uri and (resolved is not None or uri in stage.input_refs):
                item["uri"] = uri
            if binding.name:
                item["run_input"] = binding.name
        bindings.append(item)
    return bindings


def _nodes(
    run: GraphRun, published: PublishedGraph, stages: list[StageRun]
) -> list[dict[str, Any]]:
    return [
        {
            "node_id": n.id,
            "node_type": n.type,
            "title": n.title,
            "bindings": {
                port: definition.binding.model_dump(
                    mode="json", exclude={"value"}, exclude_none=True
                )
                for port, definition in n.inputs.items()
            },
            "attempts": [
                {
                    **_attempt(run, s),
                    "input_bindings": s.lineage_inputs
                    if s.lineage_inputs is not None
                    else bound_input_evidence(run, n, s, stages),
                }
                for s in stages
                if s.node_id == n.id
            ],
        }
        for n in ordered_graph_nodes(published)
    ]


def _release(root: Path, run: GraphRun) -> PublishedGraph:
    release = PublicationStore(root).load(
        project_id=run.project_id, release_id=run.release_id
    )
    if release.content_sha256 != run.release_digest:
        raise ValueError("Lineage release digest mismatch")
    return release


def _tracer_batch_receipt(root: Path, run: GraphRun) -> BatchReceipt | None:
    if not (run.source_batch_id and run.source_tracer_resource_id):
        return None

    def belongs(receipt: BatchReceipt) -> bool:
        return (
            receipt.run_id == run.run_id
            and receipt.release_id == run.release_id
            and receipt.tracer_resource_id == run.source_tracer_resource_id
            and receipt.batch_id == run.source_batch_id
        )

    path = (
        project_directory(root, run.project_id)
        / "acquisition_archives"
        / f"{UUID(run.run_id)}.json"
    )
    try:
        receipt = read_model(path, BatchReceipt)
    except (OSError, ValueError):
        pass
    else:
        if belongs(receipt):
            return receipt
    try:
        schedule = FileBatchScheduleStore(root).load(run.project_id)
    except (OSError, ValueError):
        return None
    matches = (
        [receipt for receipt in schedule.receipts if belongs(receipt)]
        if schedule
        else []
    )
    return matches[0] if len(matches) == 1 else None


def get_lineage_run(
    projects_root: Path, project_id: str, run_id: str
) -> dict[str, Any]:
    run = GraphRunStore(projects_root).load(project_id=project_id, run_id=run_id)
    stages = ProjectRunStore(projects_root).list_for_graph_run(
        project_id=project_id, graph_run_id=run_id
    )
    issues: list[str] = []
    report = None
    released = None
    try:
        released = _release(projects_root, run)
    except (FileNotFoundError, ValueError):
        issues.append("该轮发布图缺失或摘要不匹配，仅展示已登记的执行尝试。")
        groups: dict[str, dict[str, Any]] = {}
        for stage in stages:
            node = groups.setdefault(
                stage.node_id,
                {
                    "node_id": stage.node_id,
                    "title": stage.node_id,
                    "node_type": stage.node_type,
                    "bindings": {},
                    "attempts": [],
                },
            )
            node["attempts"].append(_attempt(run, stage))
        nodes = list(groups.values())
    else:
        nodes = _nodes(run, released, stages)
        try:
            report = GraphModelReportStore(projects_root).candidate_for_run(run, stages)
        except (FileNotFoundError, ValueError):
            issues.append("评测报告登记不完整或与该轮不匹配。")
    box = ArchiveOutbox(projects_root, project_id)
    status = _prefix_status(run, box)
    if status == "historical":
        issues.append("历史轮只保留当时登记的证据。")
    outputs_seen = 0
    outputs_retrievable = 0
    prepared_missing = 0
    for node in nodes:
        for attempt in node["attempts"]:
            for task in attempt["tasks"]:
                path = task["prepared_path"]
                entry = box.entry(path) if run.lineage_recording else None
                task["prepared_status"] = entry["status"] if entry else "unavailable"
                if task["task_id"] and not entry:
                    prepared_missing += 1
            for output in attempt["outputs"]:
                outputs_seen += 1
                path = output.pop("archive_path", None)
                entry = box.entry(path) if path and run.lineage_recording else None
                if entry and entry["status"] == "verified":
                    outputs_retrievable += 1
                    output.update(
                        preservation="copied",
                        sha256=entry["sha256"],
                        archive_uri=entry["storage_uri"],
                    )
                else:
                    output["missing_reason"] = "文件内容或完整目录仍待核验"
    if prepared_missing:
        issues.append(f"{prepared_missing} 个平台任务缺少当时的客户端提交快照。")
    if outputs_seen and outputs_seen > outputs_retrievable:
        issues.append(
            f"{outputs_seen - outputs_retrievable} 项输出仅有引用，文件内容尚未固定。"
        )
    restore = "execution_history"
    if outputs_retrievable:
        restore = "partial_outputs"
        if outputs_retrievable == outputs_seen and run.status == "succeeded":
            restore = "outputs_retrievable"
    prefix = f"runs/{run_id}"
    manifest = box.entry(f"{prefix}/manifest.json") if run.lineage_recording else None
    sample_batch = read_run_sample_batch(projects_root, run)
    tracer_batch = _tracer_batch_receipt(projects_root, run)
    return {
        "run": {
            **_summary(run, status),
            "source_tracer_resource_id": run.source_tracer_resource_id,
        },
        "sample_batch": sample_batch.model_dump(mode="json") if sample_batch else None,
        "tracer_batch": tracer_batch.model_dump(
            mode="json", include={"batch_index", "status", "released_at"}
        )
        if tracer_batch
        else None,
        "nodes": nodes,
        "training_config_version": released.content_sha256 if released else None,
        "training_panels": [
            PanelConfig(project_node_id=node.id, metrics=TRAINING_METRICS).model_dump(
                mode="json"
            )
            for node in released.nodes
            if node.type == "train"
        ]
        if released
        else [],
        "observation_reports": _observation_reports(nodes, report),
        "report_candidate_id": report.candidate_id if report else None,
        "report_provider": report.provider if report else None,
        "report_status": report.report_status if report else None,
        "report_metrics": report.metrics
        if report and report.report_status == "ready"
        else {},
        "archive_uri": manifest["storage_uri"]
        if manifest and manifest["status"] == "verified"
        else None,
        "issues": issues,
        "restore_status": restore,
        "restore_capabilities": {
            "outputs_registered": outputs_seen,
            "outputs_retrievable": outputs_retrievable,
            "replay_verified": False,
        },
        "model_uri": safe_storage_uri(report.model_uri) if report else None,
        "training_base_uri": safe_storage_uri(report.training_base_uri)
        if report
        else None,
        "evaluation_dataset_uri": safe_storage_uri(report.evaluation_dataset_uri)
        if report
        else None,
    }


def _queue_report(
    box: ArchiveOutbox,
    run: GraphRun,
    stages: list[StageRun],
    report: ModelEvaluationRecord,
) -> None:
    prefix = f"runs/{run.run_id}/reports"
    snapshot = report.model_dump(mode="json", exclude={"issues"})
    validate_archive_document(snapshot)
    box.record(f"{prefix}/{canonical_sha256(snapshot)[7:]}.json", snapshot)
    html = safe_storage_uri(report.report_html_uri)
    source = safe_storage_uri(report.report_uri)
    if (
        html
        and source
        and PurePosixPath(html).parent == PurePosixPath(source).parent
        and any(
            _asset(run, s, a).get("archive_path")
            and a.metadata.get("source_uri") == source
            for s in stages
            for a in s.output_refs
            if a.artifact_type == "evaluation.report"
        )
    ):
        box.capture_file(f"{prefix}/report.html", html)


def mark_lineage_pending(projects_root: Path, run: GraphRun) -> None:
    if not run.lineage_recording or not lineage_enabled(run.project_id):
        return
    try:
        pending = project_directory(projects_root, run.project_id) / "lineage_pending"
        pending.mkdir(mode=0o700, exist_ok=True)
        (pending / str(UUID(run.run_id))).touch(mode=0o600)
    except (OSError, ValueError):
        logger.warning("Could not schedule lineage reconciliation for %s", run.run_id)


def observe_archived_batch(
    root: Path,
    project_id: str,
    run_id: str,
    batch_id: str,
    directory: str,
) -> None:
    try:
        run = GraphRunStore(root).load(project_id=project_id, run_id=run_id)
        if (
            not run.lineage_recording
            or run.source_batch_id != batch_id
            or not lineage_enabled(project_id)
        ):
            return
        box = ArchiveOutbox(root, project_id)
        target = f"runs/{run_id}/batch"
        box.capture_file(f"{target}/manifest.json", f"{directory}/manifest.json")
        box.capture_file(f"{target}/batch.json", f"{directory}/batch/batch.json")
        reconcile_saved_report(root, run)
    except Exception:
        logger.warning("Batch lineage evidence pending for %s", run_id)


def reconcile_saved_report(root: Path, run: GraphRun) -> None:
    if not run.lineage_recording or not lineage_enabled(run.project_id):
        return
    mark_lineage_pending(root, run)
    try:
        with ProjectLease(root, run.project_id, timeout_seconds=0).acquire():
            archive_graph_run(
                root,
                GraphRunStore(root).load(project_id=run.project_id, run_id=run.run_id),
            )
    except ProjectLeaseTimeout:
        pass


def recover_pending_lineage(root: Path, project_id: str) -> None:
    pending = project_directory(root, project_id) / "lineage_pending"
    if not lineage_enabled(project_id) or not pending.is_dir():
        return
    records = list(pending.iterdir())
    if not records:
        return
    try:
        with ProjectLease(root, project_id, timeout_seconds=0).acquire():
            store = GraphRunStore(root)
            for record in records:
                if record.exists():
                    try:
                        run = store.load(project_id=project_id, run_id=record.name)
                    except (ValueError, OSError):
                        continue
                    archive_graph_run(root, run)
    except ProjectLeaseTimeout:
        pass


def _queue_optional_file(
    box: ArchiveOutbox, path: str, uri: str, gaps: list[str]
) -> None:
    try:
        box.capture_file(path, uri)
    except ArchiveConflict:
        raise
    except ValueError:
        gaps.append(f"source_not_archivable:{path}")


def archive_graph_run(projects_root: Path, run: GraphRun) -> None:
    if not run.lineage_recording or not lineage_enabled(run.project_id):
        return
    try:
        box = ArchiveOutbox(projects_root, run.project_id)
        prefix = f"runs/{run.run_id}"
        summary = _summary(run, "recorded")
        manifest = {
            "schema_version": 1,
            "project_id": run.project_id,
            "run_id": run.run_id,
            "release_id": run.release_id,
            "release_digest": run.release_digest,
            "revisions": "revisions",
        }
        if "training_base" in summary:
            manifest["training_base"] = summary["training_base"]
        if run.lineage_cluster:
            bound = ProjectStore(projects_root).load(run.project_id, owner_user_id=None)
            if bound.project.cluster != run.lineage_cluster:
                return
            manifest["cluster"] = run.lineage_cluster
        box.record(f"{prefix}/manifest.json", manifest)
        release = _release(projects_root, run)
        stages = ProjectRunStore(projects_root).list_for_graph_run(
            project_id=run.project_id, graph_run_id=run.run_id
        )
        nodes = _nodes(run, release, stages)
        gaps: list[str] = []
        for stage in stages:
            scope = attempt_prefix(run, stage)
            for t in stage.task_runs:
                if t.provider_run_id:
                    box.record(
                        f"{scope}/tasks/{t.task_run_id}/observations/accepted.json",
                        {
                            "task_run_id": t.task_run_id,
                            "provider": t.provider,
                            "platform_task_id": t.provider_run_id,
                            "request_digest": t.request_digest,
                        },
                    )
            if stage.status not in {"succeeded", "failed", "canceled"}:
                continue
            result = _attempt(run, stage)
            box.record(f"{scope}/result.json", result)
            for output in result["outputs"]:
                if path := output.get("archive_path"):
                    _queue_optional_file(box, path, output["uri"], gaps)
                for member in output.get("model_files", []):
                    _queue_optional_file(
                        box, member["archive_path"], member["uri"], gaps
                    )
        report = GraphModelReportStore(projects_root).candidate_for_run(run, stages)
        if report:
            try:
                _queue_report(box, run, stages, report)
            except ArchiveConflict:
                raise
            except ValueError:
                gaps.append("report_evidence_unavailable")
        inputs = {}
        for key, value in run.inputs.items():
            try:
                validate_archive_document({key: value})
            except ValueError:
                gaps.append("run_input_withheld")
                continue
            inputs[key] = value
        batch_manifest = f"{prefix}/batch/manifest.json"
        doc = {
            "evidence_gaps": gaps,
            "source_batch_archive": batch_manifest
            if box.entry(batch_manifest)
            else None,
            **manifest,
            "run": summary,
            "nodes": nodes,
            "inputs": inputs,
            "report_candidate_id": report.candidate_id if report else None,
            "report_snapshot_sha256": canonical_sha256(
                report.model_dump(mode="json", exclude={"issues"})
            )
            if report
            else None,
        }
        box.revision(prefix, doc)
        pending = project_directory(projects_root, run.project_id) / "lineage_pending"
        (pending / run.run_id).unlink(missing_ok=True)
    except Exception:
        logger.warning("Graph lineage observation pending for run %s", run.run_id)
