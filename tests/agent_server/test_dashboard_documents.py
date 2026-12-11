import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest

from pyromind_agent_server import (
    echomind_dashboard_context as dashboard_context,
    echomind_dashboard_documents as documents,
)
from pyromind_agent_server.echomind_dashboard_context import graph_dashboard_report
from pyromind_agent_server.echomind_graph_runs import ArtifactRef, GraphRunStore
from pyromind_agent_server.echomind_stage_executors import StageArtifactPayload
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore, StageRun
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboards import DashboardContext
from pyromind_runtime.domain.echomind_model_reports import ModelEvaluationRecord
from pyromind_runtime.ports.storage import EvaluationStorageMissingError


@pytest.fixture
def report_round(tmp_path):
    project_id = uuid4().hex
    run = GraphRunStore(tmp_path).create(
        project_id=project_id,
        release_id=str(uuid4()),
        release_digest="sha256:" + "a" * 64,
        trigger="manual",
        request_id="test",
        inputs={},
    )
    now = datetime.now(UTC)
    stage = StageRun(
        run_id=str(uuid4()),
        graph_run_id=run.run_id,
        project_id=project_id,
        node_id="fit",
        node_type="train",
        mode="published_run",
        executor="train_runtime",
        status="succeeded",
        message="Done",
        created_at=now,
        started_at=now,
        finished_at=now,
    )
    store = ProjectRunStore(tmp_path)

    def bind(body, *, kind="custom.report", source=None):
        artifact, _ = store.write_artifact(
            stage, StageArtifactPayload(kind=kind, content=body)
        )
        ref = ArtifactRef(
            artifact_type=kind,
            uri=artifact.uri,
            content_sha256="sha256:" + artifact.content_sha256,
            metadata={
                "artifact_id": artifact.artifact_id,
                "port": "business_report",
                **({"source_uri": source} if source else {}),
            },
        )
        bound = stage.model_copy(update={"artifacts": [artifact], "output_refs": [ref]})
        store.save(bound)
        return bound

    source = (
        f"/workspace/.pyromind-agent/conversation/echomind-runs/"
        f"{run.run_id}/{stage.run_id}/quality.json"
    )
    context = RequestContext(user_id="owner", x_cluster="test", cookie="session=test")
    return tmp_path, run, stage, bind, source, context


def test_report_query_returns_original_fields_and_keeps_legacy_metadata(
    report_round, monkeypatch
):
    root, run, _, bind, source, context = report_round
    body = {"pcb_quality": {"passed": 4, "defects": {"scratch": 1}}, "plot": [1, 3]}
    stage = bind({"uri": source, "task_id": "123"}, source=source)
    storage = Mock()
    storage.read.return_value = json.dumps(body).encode()
    factory = Mock(return_value=storage)
    monkeypatch.setattr(documents, "build_evaluation_storage", factory)
    scope = DashboardContext(
        project_id=run.project_id,
        conversation_id="conversation",
        project_node_id=stage.node_id,
        graph_run_id=run.run_id,
        stage_run_id=stage.run_id,
        phase="flywheel",
        stage_type="train",
        config_version=run.release_digest,
        release_id=run.release_id,
        execution_status="succeeded",
    )
    result = graph_dashboard_report(root, scope, context)
    assert result.data["metrics"] == []
    assert result.data["summaries"] == ["Done"]
    assert result.data["documents"] == [
        {
            "report_version_id": stage.artifacts[0].artifact_id,
            "role": "primary_report",
            "source_role": "business_report",
            "logical_key": "fit/business_report",
            "data": body,
            "sha256": "sha256:" + hashlib.sha256(storage.read.return_value).hexdigest(),
            "reference_only": True,
            "preservation": "reference_only",
        }
    ]
    storage.read.assert_called_once_with(source)
    factory.assert_called_once_with(
        context, timeout=5, max_read_bytes=48 * 1024, read_attempts=1
    )


def test_native_checkpoint_reads_its_exact_json_source(report_round, monkeypatch):
    root, run, _, bind, source, context = report_round
    report_uri = source.removesuffix(".json") + ".html"
    stage = bind(
        {
            "checkpoint_reports": [
                {
                    "step": step,
                    "attempt": 1,
                    "checkpoint_uri": f"/workspace/model/checkpoint-{step}",
                    "report_uri": report_uri + str(step),
                    "metrics_uri": source + str(step),
                }
                for step in (5, 10)
            ]
        },
        kind="evaluation.report",
    )
    candidate = ModelEvaluationRecord(
        candidate_id=str(uuid4()),
        project_id=str(UUID(run.project_id)),
        run_id=run.run_id,
        release_id=run.release_id,
        release_digest=run.release_digest,
        round_no=run.round_no,
        execution_mode="published",
        model_uri="/workspace/model/checkpoint-5",
        checkpoint_step=5,
        checkpoint_attempt=1,
        report_uri=report_uri + "5",
        metrics_uri=source + "5",
        provider="pyromind.platform.evaluation",
        report_artifact_id=stage.artifacts[0].artifact_id,
        created_at=datetime.now(UTC),
    )
    evaluator = stage.model_copy(update={"node_type": "evaluator"})
    report_store = Mock()
    report_store.candidates_for_run.return_value = [candidate]
    monkeypatch.setattr(
        dashboard_context, "GraphModelReportStore", lambda _: report_store
    )
    assert (
        dashboard_context._stage_candidate(
            root, run, [evaluator], evaluator, candidate.candidate_id
        )
        == candidate
    )
    storage = Mock()
    storage.read.return_value = b'{"project_specific":{"score":0.81}}'
    monkeypatch.setattr(documents, "build_evaluation_storage", lambda *a, **k: storage)
    body, unavailable = documents.graph_report_documents(
        root, run, stage, context, candidate=candidate
    )
    assert not unavailable and body[0]["data"] == {"project_specific": {"score": 0.81}}
    storage.read.assert_called_once_with(source + "5")
    storage.read.reset_mock()
    _, unavailable = documents.graph_report_documents(
        root,
        run,
        stage,
        context,
        candidate=candidate.model_copy(update={"metrics_uri": source + "10"}),
    )
    assert unavailable and not storage.read.called
    for field in ("project_id", "release_id", "report_artifact_id"):
        foreign = candidate.model_copy(update={field: str(uuid4())})
        report_store.candidates_for_run.return_value = [foreign]
        with pytest.raises(FileNotFoundError, match="not bound to this attempt"):
            dashboard_context._stage_candidate(
                root, run, [evaluator], evaluator, foreign.candidate_id
            )
        _, unavailable = documents.graph_report_documents(
            root, run, stage, context, candidate=foreign
        )
        assert unavailable and not storage.read.called


def test_report_receipt_tampering_is_rejected_before_storage_read(
    report_round, monkeypatch
):
    root, run, _, bind, source, context = report_round
    stage = bind({"uri": source}, source=source)
    artifact_path = root / str(UUID(run.project_id)) / stage.artifacts[0].uri
    body = json.loads(artifact_path.read_text())
    body["content"]["uri"] = "/workspace/another-round/report.json"
    artifact_path.write_text(json.dumps(body))
    factory = Mock()
    monkeypatch.setattr(documents, "build_evaluation_storage", factory)
    loaded, unavailable = documents.graph_report_documents(root, run, stage, context)
    assert not loaded and unavailable
    factory.assert_not_called()


@pytest.mark.parametrize("kind", ["model.checkpoint", "dataset.messages.train"])
def test_model_and_dataset_receipts_are_not_original_reports(report_round, kind):
    root, run, _, bind, source, context = report_round
    stage = bind({"uri": source}, kind=kind)
    loaded, unavailable = documents.graph_report_documents(root, run, stage, context)
    assert not loaded and unavailable[0]["code"] == "report_source_unregistered"


@pytest.mark.parametrize(
    "payload",
    [b"[]", b"<html>Report</html>", b'{"score":NaN}', b"x" * (48 * 1024 + 1)],
)
def test_invalid_or_large_original_report_is_explicitly_unavailable(
    report_round, monkeypatch, payload
):
    root, run, _, bind, source, context = report_round
    stage = bind({"uri": source}, source=source)
    storage = Mock()
    storage.read.return_value = payload
    monkeypatch.setattr(documents, "build_evaluation_storage", lambda *a, **k: storage)
    loaded, unavailable = documents.graph_report_documents(root, run, stage, context)
    assert (
        not loaded
        and unavailable[0]["code"] == "unreadable_invalid_or_oversized_document"
    )


def test_original_inline_report_needs_no_remote_credentials(report_round):
    root, run, _, bind, _, context = report_round
    body = {"review": {"accepted": True}, "per_class": {"ok": 3}}
    stage = bind(body)
    loaded, unavailable = documents.graph_report_documents(
        root, run, stage, replace(context, cookie=None)
    )
    assert not unavailable and loaded[0]["data"] == body
    assert loaded[0]["preservation"] == "verified"


def test_storage_authentication_or_missing_source_does_not_hide_report_metadata(
    report_round, monkeypatch
):
    root, run, _, bind, source, context = report_round
    stage = bind({"uri": source}, source=source)
    factory = Mock()
    monkeypatch.setattr(documents, "build_evaluation_storage", factory)
    _, unavailable = documents.graph_report_documents(
        root, run, stage, replace(context, cookie=None)
    )
    assert unavailable[0]["code"] == "credentials_required"
    factory.assert_not_called()
    factory.return_value.read.side_effect = EvaluationStorageMissingError("Absent")
    _, unavailable = documents.graph_report_documents(root, run, stage, context)
    assert unavailable[0]["code"] == "report_source_missing"
