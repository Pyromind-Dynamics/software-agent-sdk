"""Read original report documents through their registered execution bindings."""

import hashlib
import json
from pathlib import Path
from typing import cast

from pyromind_agent_server.echomind_graph_runs import ArtifactRef, GraphRun
from pyromind_agent_server.echomind_lineage_storage import ArchiveOutbox
from pyromind_agent_server.echomind_lineage_submission import safe_storage_uri
from pyromind_agent_server.echomind_run_lineage import _asset
from pyromind_agent_server.echomind_stage_runs import (
    ProjectArtifactDocument,
    ProjectRunStore,
    StageRun,
)
from pyromind_agent_server.echomind_storage import canonical_json_bytes, canonical_uuid
from pyromind_agent_server.evaluation_storage import build_evaluation_storage
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_model_reports import ModelEvaluationRecord
from pyromind_runtime.ports.storage import (
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


_MAX_DOCUMENT_BYTES = 48 * 1024
_MAX_DOCUMENTS = 4


def _registered_document(
    store: ProjectRunStore, stage: StageRun, ref: ArtifactRef
) -> ProjectArtifactDocument:
    identity = ref.metadata.get("artifact_id")
    if not isinstance(identity, str):
        raise ValueError("Report has no registered artifact identity")
    document = store.load_artifact(project_id=stage.project_id, artifact_id=identity)
    artifact = document.artifact
    content = canonical_json_bytes(document.content)
    expected = next((a for a in stage.artifacts if a.artifact_id == identity), None)
    if (
        artifact.project_id != stage.project_id
        or artifact.node_id != stage.node_id
        or artifact.run_id != (stage.reused_from_stage_run_id or stage.run_id)
        or artifact.kind != ref.artifact_type
        or ref.uri != artifact.uri
        or len(content) != artifact.size_bytes
        or hashlib.sha256(content).hexdigest() != artifact.content_sha256
        or (expected is not None and expected != artifact)
        or (
            ref.content_sha256 is not None
            and ref.content_sha256.removeprefix("sha256:") != artifact.content_sha256
        )
    ):
        raise ValueError("Report artifact does not match its registered attempt")
    return document


def _candidate_source(
    document: ProjectArtifactDocument, run: GraphRun, candidate: ModelEvaluationRecord
) -> str:
    if (
        canonical_uuid(candidate.project_id, kind="project")
        != canonical_uuid(run.project_id, kind="project")
        or candidate.run_id != run.run_id
        or candidate.release_id != run.release_id
        or candidate.release_digest != run.release_digest
        or candidate.report_artifact_id != document.artifact.artifact_id
    ):
        raise ValueError("Report candidate is not bound to this execution")
    body = document.content
    if candidate.checkpoint_step is not None:
        reports = body.get("checkpoint_reports")
        if not isinstance(reports, list):
            raise ValueError("Checkpoint report binding is missing")
        matches = [
            row
            for row in reports
            if isinstance(row, dict)
            and row.get("step") == candidate.checkpoint_step
            and row.get("attempt", 1) == candidate.checkpoint_attempt
            and row.get("checkpoint_uri") == candidate.model_uri
            and row.get("report_uri") == candidate.report_uri
            and row.get("metrics_uri") == candidate.metrics_uri
        ]
        if len(matches) != 1:
            raise ValueError("Checkpoint report binding is not unique")
        source = matches[0].get("metrics_uri")
    else:
        if body.get("uri") != candidate.report_uri:
            raise ValueError("Report source differs from its candidate binding")
        source = body.get("metrics_uri") if candidate.provider else body.get("uri")
        if candidate.provider and source != candidate.metrics_uri:
            raise ValueError("Report metrics differ from their candidate binding")
    uri = safe_storage_uri(source)
    if uri is None:
        raise ValueError("No original JSON report source is registered")
    return uri


def _read_source(
    root: Path,
    run: GraphRun,
    stage: StageRun,
    ref: ArtifactRef,
    source: str,
    context: RequestContext,
) -> tuple[bytes, str]:
    if not (context.cookie or context.authorization):
        raise PermissionError("Original report requires current Storage credentials")
    uri, expected_digest, expected_size = source, None, None
    if run.lineage_recording and source == ref.metadata.get("source_uri"):
        asset = _asset(run, stage, ref)
        path = asset.get("archive_path")
        if isinstance(path, str):
            entry = ArchiveOutbox(root, run.project_id).entry(path)
            if entry and entry["status"] == "verified":
                uri, expected_digest, expected_size = (
                    entry["storage_uri"],
                    entry["sha256"],
                    entry["size_bytes"],
                )
    storage = build_evaluation_storage(
        context, timeout=5, max_read_bytes=_MAX_DOCUMENT_BYTES, read_attempts=1
    )
    body = storage.read(uri)
    if len(body) > _MAX_DOCUMENT_BYTES or (
        expected_digest is not None
        and (
            len(body) != expected_size
            or hashlib.sha256(body).hexdigest() != expected_digest
        )
    ):
        raise ValueError("Report source size or digest differs from its archive")
    return body, "verified" if expected_digest is not None else "reference_only"


def _checkpoint_row(
    row: JsonObject, node_id: str, training_run: str
) -> JsonObject | None:
    step, status = row.get("step"), row.get("status")
    if type(step) is not int or step < 0 or not isinstance(status, str):
        return None
    if status in {"failed", "canceled", "waiting", "running"}:
        return {"step": step, "status": status}
    receipt = row.get("platform_receipt")
    if status != "completed" or not isinstance(receipt, dict):
        return None
    run_id = receipt.get("run_id")
    metrics = receipt.get("aggregate_metrics")
    metrics_uri = safe_storage_uri(row.get("metrics_uri"))
    expected: JsonObject = {
        "training_run": training_run,
        "stage": node_id,
        "step": step,
        "checkpoint": row.get("checkpoint_uri"),
        "model_path": row.get("model_uri"),
        "run_id": run_id,
    }
    if (
        receipt.get("phase") != "report_ready"
        or receipt.get("scoring_verified") is not True
        or receipt.get("result_validation_failed")
        or receipt.get("canceled")
        or type(run_id) is not int
        or run_id <= 0
        or not expected["checkpoint"]
        or not expected["model_path"]
        or receipt.get("verified_execution") != expected
        or not isinstance(metrics, dict)
        or metrics.get("identity") != expected
        or not metrics_uri
        or receipt.get("metrics_path") != metrics_uri.removeprefix("/workspace")
    ):
        return None
    return {
        "step": step,
        "status": status,
        "run_id": run_id,
        "checkpoint": row["checkpoint_uri"],
        "model_path": row["model_uri"],
        "metrics": metrics,
    }


def _checkpoint_projection(
    document: ProjectArtifactDocument,
    run: GraphRun,
    stage: StageRun,
    training_runs: frozenset[str],
    candidate: ModelEvaluationRecord,
    source_role: str,
    original: JsonObject | None,
) -> JsonObject | None:
    content = document.content
    rows = content.get("checkpoint_reports")
    training = content.get("training_run")
    if (
        candidate.provider != "pyromind.platform.evaluation"
        or content.get("provider") != candidate.provider
        or not isinstance(rows, list)
        or not isinstance(training, str)
        or training not in training_runs
        or candidate.checkpoint_status != "completed"
        or candidate.checkpoint_step is None
        or source_role == "selection_report"
    ):
        return None
    reports: dict[int, JsonObject] = {}
    for row in rows:
        if not isinstance(row, dict):
            return None
        report = _checkpoint_row(row, stage.node_id, training)
        if report is None or row["step"] in reports:
            return None
        reports[row["step"]] = report
    current = reports.get(candidate.checkpoint_step)
    metrics = current.get("metrics") if current else None
    if not isinstance(metrics, dict) or (
        original is not None
        and "identity" in original
        and original["identity"] != metrics["identity"]
    ):
        return None
    data: JsonObject = {"training_run": training, "reports": [*reports.values()]}
    step = content.get("selected_step")
    selected = reports.get(step) if type(step) is int else None
    if (
        run.status == stage.status == "succeeded"
        and content.get("phase") == "report_ready"
        and selected is not None
        and selected["status"] == "completed"
        and selected["checkpoint"] == content.get("selected_checkpoint")
        and selected["model_path"] == content.get("selected_model")
    ):
        for field in ("selected_step", "selected_checkpoint", "selected_model"):
            data[field] = content[field]
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
    if len(encoded) > _MAX_DOCUMENT_BYTES:
        return None
    return {
        "role": "primary_report",
        "source_role": "selection_report",
        "logical_key": f"{stage.node_id}/selection_report",
        "preservation": "derived",
        "derived_from": source_role,
        "source_sha256": "sha256:" + document.artifact.content_sha256,
        "report_version_id": document.artifact.artifact_id,
        "candidate_id": candidate.candidate_id,
        "candidate_step": candidate.checkpoint_step,
        "data": data,
    }


def graph_report_documents(
    root: Path,
    run: GraphRun,
    stage: StageRun,
    context: RequestContext,
    *,
    candidate: ModelEvaluationRecord | None = None,
    training_runs: frozenset[str] = frozenset(),
    projections: list[JsonObject] | None = None,
) -> tuple[list[JsonObject], list[JsonObject]]:
    if (
        stage.project_id != run.project_id
        or stage.graph_run_id != run.run_id
        or (run.lineage_cluster and run.lineage_cluster != context.x_cluster)
    ):
        raise ValueError("Report execution scope does not match the selected round")
    refs = [
        ref
        for ref in stage.output_refs
        if (ref.artifact_type == "report" or ref.artifact_type.endswith(".report"))
        and (
            candidate is None
            or ref.metadata.get("artifact_id") == candidate.report_artifact_id
        )
    ]
    if not refs:
        return [], [{"role": "primary_report", "code": "report_source_unregistered"}]
    documents: list[JsonObject] = []
    unavailable: list[JsonObject] = []
    store = ProjectRunStore(root)
    for ref in refs[:_MAX_DOCUMENTS]:
        identity = ref.metadata.get("artifact_id")
        port = ref.metadata.get("port")
        source_role = port if isinstance(port, str) and port else ref.artifact_type
        metadata: JsonObject = {
            "report_version_id": identity,
            "role": "primary_report",
            "source_role": source_role,
            "logical_key": f"{stage.node_id}/{source_role}",
        }
        bound_document = None
        try:
            document = _registered_document(store, stage, ref)
            source = (
                _candidate_source(document, run, candidate)
                if candidate
                else safe_storage_uri(document.content.get("uri"))
            )
            if source:
                bound_source = ref.metadata.get("source_uri")
                if (
                    candidate is None
                    and bound_source is not None
                    and bound_source != source
                ):
                    raise ValueError("Report source differs from its output binding")
                bound_document = document
                raw, preservation = _read_source(root, run, stage, ref, source, context)
                body = json.loads(raw)
            elif "uri" not in document.content and candidate is None:
                raw = canonical_json_bytes(document.content)
                body, preservation = document.content, "verified"
            else:
                raise ValueError("Report source is not registered")
            if not isinstance(body, dict) or len(raw) > _MAX_DOCUMENT_BYTES:
                raise ValueError("Original report is not a bounded JSON object")
            json.dumps(body, allow_nan=False)
        except PermissionError:
            unavailable.append({**metadata, "code": "credentials_required"})
            continue
        except EvaluationStorageMissingError:
            unavailable.append({**metadata, "code": "report_source_missing"})
            # Only an absent object can fall back to the verified stage receipt.
            # Auth, transport and integrity errors must not use this path.
            body = None
        except EvaluationStorageUnavailableError:
            unavailable.append(
                {
                    **metadata,
                    "code": "report_storage_unavailable",
                }
            )
            continue
        except (OSError, ValueError):
            unavailable.append(
                {
                    **metadata,
                    "code": "unreadable_invalid_or_oversized_document",
                }
            )
            continue
        else:
            documents.append(
                {
                    **metadata,
                    "data": cast(JsonObject, body),
                    "sha256": "sha256:" + hashlib.sha256(raw).hexdigest(),
                    "reference_only": preservation == "reference_only",
                    "preservation": preservation,
                }
            )
        if bound_document and candidate and projections is not None and not projections:
            try:
                projection = _checkpoint_projection(
                    bound_document,
                    run,
                    stage,
                    training_runs,
                    candidate,
                    source_role,
                    body,
                )
            except ValueError:
                continue
            if projection:
                projections.append(projection)
    unavailable.extend(
        {
            "report_version_id": ref.metadata.get("artifact_id"),
            "code": "document_count_limit",
        }
        for ref in refs[_MAX_DOCUMENTS:]
    )
    return documents, unavailable
