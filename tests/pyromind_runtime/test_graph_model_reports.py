from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest

from pyromind_agent_server.echomind_graph_runs import (
    ArtifactRef,
    GraphRunStore,
    GraphRunTrainingBase,
)
from pyromind_agent_server.echomind_model_reports import (
    GraphModelReportStore,
    _input_uri,
)
from pyromind_agent_server.echomind_projects import (
    SERVING_MODEL_INPUT,
    ProjectEdge,
    ProjectNode,
    ProjectNodeInput,
    ProjectNodeInputBinding,
    ProjectNodeOutput,
)
from pyromind_agent_server.echomind_publication import (
    PromotionPolicy,
    PublicationStore,
    PublishedGraph,
    RuntimeRequirements,
)
from pyromind_agent_server.echomind_run_lineage import (
    archive_graph_run,
    get_lineage_run,
)
from pyromind_agent_server.echomind_stage_executors import StageArtifactPayload
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore, StageRun
from pyromind_agent_server.echomind_storage import project_directory, write_model
from pyromind_agent_server.project_flywheel import ProjectFlywheelServices
from pyromind_runtime.application.model_reports import (
    ModelReportError,
    ProjectModelReports,
)
from pyromind_runtime.domain.batch_schedule import BatchReceipt, BatchScheduleState
from pyromind_runtime.infrastructure.file_batch_schedule_store import (
    FileBatchScheduleStore,
)


def _archived_candidate(tmp_path, *, native=False):
    root = tmp_path / "projects"
    project_id, release_id, run_id, stage_id = (str(uuid4()) for _ in range(4))
    node = ProjectNode(
        id="eval",
        type="evaluator",
        title="Eval",
        executor="evaluator_runtime",
        inputs={
            name: ProjectNodeInput(
                artifact_type="model.checkpoint",
                schema_ref="test://input",
                binding=ProjectNodeInputBinding(kind="run_input", name=name),
            )
            for name in ("candidate_model", "validation_dataset", "base_model")
        },
        outputs={
            "eval_report": ProjectNodeOutput(
                artifact_type="evaluation.report", schema_ref="test://report"
            )
        },
        config={
            "evaluator_runtime": {
                "workflow": {"nodes": [{"data": {"nodeType": "ModelMergeLoraNode"}}]},
                "workflow_bindings": {
                    "nodes[0].data.config.lora_path": "candidate_model"
                },
                "workflow_templates": {
                    "nodes[0].data.config.output_path": (
                        "/workspace/runs/{graph_run_id}/{stage_run_id}/merged"
                    )
                },
                "command_template": (
                    "python score.py --evaluation-config "
                    "/workspace/versions/v1/rules.json"
                ),
            }
        },
    )
    if native:
        node = node.model_copy(
            update={
                "config": {
                    "evaluator_runtime": {"provider": "pyromind.platform.evaluation"}
                }
            }
        )
    published = PublishedGraph.build(
        release_id=release_id,
        project_id=project_id,
        source_graph_id=str(uuid4()),
        source_graph_digest="sha256:" + "a" * 64,
        runtime_requirements=RuntimeRequirements(),
        promotion_policy=PromotionPolicy(metric="pass_rate"),
        nodes=[node],
        edges=[],
        published_by="owner",
    )
    PublicationStore(root).save(published)
    graph_runs = GraphRunStore(root)
    run = graph_runs.create(
        project_id=project_id,
        release_id=release_id,
        release_digest=published.content_sha256,
        request_id="first-round",
        run_id=run_id,
        trigger="manual",
        inputs={
            "candidate_model": "/workspace/model/adapter",
            "validation_dataset": "/workspace/dataset/val.jsonl",
            "base_model": "/workspace/model/base",
            "tracer_batch": {"batch_id": "batch-0"},
        },
    )
    now = datetime.now(UTC)
    graph_runs.save(
        run.model_copy(
            update={
                "status": "succeeded",
                "outcome": "baseline_retained",
                "started_at": now,
                "finished_at": now,
            }
        )
    )
    stages = ProjectRunStore(root)
    stage = StageRun(
        run_id=stage_id,
        graph_run_id=run_id,
        project_id=project_id,
        node_id="eval",
        node_type="evaluator",
        mode="published_run",
        executor="evaluator_runtime",
        status="succeeded",
        message="Evaluated",
        created_at=now,
        started_at=now,
        finished_at=now,
    )
    artifact, _ = stages.write_artifact(
        stage,
        StageArtifactPayload(
            kind="evaluation.report",
            content={
                "uri": "/workspace/eval/report.html",
                "metrics_uri": "/workspace/eval/metrics.json",
                "model_uri": "/workspace/model/merged",
                "checkpoint_uri": "/workspace/model/adapter",
            }
            if native
            else {"uri": "/workspace/eval/report.json"},
        ),
    )
    stages.save(
        stage.model_copy(
            update={
                "artifacts": [artifact],
                "output_refs": [
                    ArtifactRef(
                        artifact_type="evaluation.report",
                        uri=artifact.uri,
                        metadata={"artifact_id": artifact.artifact_id},
                    )
                ],
            }
        )
    )
    return root, project_id, run_id, stage_id


@pytest.fixture
def archived_candidate(tmp_path):
    return _archived_candidate(tmp_path)


def test_native_catalog_preserves_adapter_and_full_deployment_model(tmp_path):
    root, project_id, _, _ = _archived_candidate(tmp_path, native=True)
    store = GraphModelReportStore(root)
    (record,) = store.list_candidates(project_id)
    assert record.model_uri == "/workspace/model/adapter"
    assert record.deployment_model_uri == "/workspace/model/merged"
    assert record.provider == "pyromind.platform.evaluation"
    assert record.report_uri == record.report_html_uri == "/workspace/eval/report.html"
    assert record.metrics_uri == "/workspace/eval/metrics.json"
    refreshed = record.model_copy(
        update={"report_status": "ready", "evaluation_status": "completed"}
    )
    store.save_report(refreshed)
    assert GraphModelReportStore(root).list_candidates(project_id) == [refreshed]
    assert get_lineage_run(root, project_id, record.run_id)["report_provider"] == (
        "pyromind.platform.evaluation"
    )


def test_catalog_projects_existing_run_and_does_not_promote(archived_candidate):
    root, project_id, run_id, stage_id = archived_candidate
    store = GraphModelReportStore(root)
    (record,) = store.list_candidates(project_id)
    assert record.candidate_id == run_id
    assert record.source_batch_id == "batch-0"
    assert record.model_uri == "/workspace/model/adapter"
    assert record.deployment_model_uri == f"/workspace/runs/{run_id}/{stage_id}/merged"
    assert record.evaluation_config_uri == "/workspace/versions/v1/rules.json"
    assert record.report_status == "pending"
    assert record.metrics == {}
    assert store.list_candidates(str(uuid4())) == []
    assert GraphRunStore(root).load(project_id=project_id, run_id=run_id).outcome == (
        "baseline_retained"
    )
    refreshed = record.model_copy(
        update={"report_status": "ready", "metrics": {"x": 1}}
    )
    store.save_report(refreshed)
    assert store.list_candidates(project_id) == [refreshed]


def test_lineage_projects_ready_eval_report_in_the_observation_shape(
    archived_candidate,
):
    root, project_id, run_id, _ = archived_candidate
    store = GraphModelReportStore(root)
    (record,) = store.list_candidates(project_id)
    assert get_lineage_run(root, project_id, run_id)["observation_reports"] == {}
    store.save_report(
        record.model_copy(
            update={
                "report_status": "ready",
                "metrics": {
                    "total": 16.0,
                    "rubric_metrics.result_accuracy.classification.accuracy": 0.75,
                    "rubric_metrics.boxes_f1.localization.f1": 0.8,
                    "aggregate_metrics.rubric.boxes_f1": 0.7,
                    (
                        "rubric_metrics.result_accuracy.classification."
                        "per_class.OK.recall"
                    ): 0.5,
                },
            }
        )
    )

    result = get_lineage_run(root, project_id, run_id)

    assert "training_base" not in result["run"]
    assert result["report_candidate_id"] == run_id
    assert result["training_config_version"] == record.release_digest
    assert result["observation_reports"]["eval"] == {
        "files": [],
        "metrics": [
            {"label": "evaluated_samples", "value": 16.0, "unit": "number"},
            {"label": "result_accuracy", "value": 0.75, "unit": "ratio"},
            {"label": "box_f1", "value": 0.8, "unit": "ratio"},
            {"label": "OK_recall", "value": 0.5, "unit": "ratio"},
        ],
    }


@pytest.mark.parametrize("storage", ["acquisition", "schedule", "other_round"])
def test_lineage_projects_only_the_rounds_tracer_receipt(archived_candidate, storage):
    root, project_id, old_run_id, _ = archived_candidate
    runs = GraphRunStore(root)
    old = runs.load(project_id=project_id, run_id=old_run_id)
    run = runs.create(
        project_id=project_id,
        release_id=old.release_id,
        release_digest=old.release_digest,
        request_id="tracer-round",
        trigger="tracer_batch",
        source_tracer_resource_id="tracer-1",
        source_batch_id="batch-2",
        inputs={},
    )
    receipt = BatchReceipt(
        batch_id="batch-2",
        batch_index=2,
        tracer_resource_id="tracer-1",
        release_id=run.release_id,
        run_id=old_run_id if storage == "other_round" else run.run_id,
        status="released",
        created_at=run.created_at,
        released_at=run.created_at,
    )
    if storage == "acquisition":
        write_model(
            project_directory(root, project_id)
            / "acquisition_archives"
            / f"{run.run_id}.json",
            receipt,
        )
    else:
        FileBatchScheduleStore(root).save(
            BatchScheduleState(
                project_id=project_id, owner_user_id="owner", receipts=(receipt,)
            )
        )

    result = get_lineage_run(root, project_id, run.run_id)

    assert result["run"]["source_tracer_resource_id"] == "tracer-1"
    assert result["run"]["source_batch_id"] == "batch-2"
    if storage == "other_round":
        assert result["tracer_batch"] is None
    else:
        assert result["tracer_batch"] == receipt.model_dump(
            mode="json", include={"batch_index", "status", "released_at"}
        )


@pytest.mark.parametrize("selection", ["latest_lora_checkpoint", "merged_model"])
def test_catalog_resolves_the_evaluated_train_output(archived_candidate, selection):
    root, project_id, run_id, _ = archived_candidate
    store = GraphModelReportStore(root)
    run = store.runs.load(project_id=project_id, run_id=run_id)
    published = store.publications.load(
        project_id=project_id, release_id=run.release_id
    )
    eval_node = published.nodes[0]
    training = ProjectNode(
        id="sft",
        type="train",
        title="SFT",
        executor="train_runtime",
        config={"train_runtime": {"artifact_selection": selection}},
        inputs={
            "base_model": ProjectNodeInput(
                artifact_type="model.checkpoint",
                schema_ref="test://input",
                binding=ProjectNodeInputBinding(
                    kind="literal", value="/workspace/models/training-start"
                ),
            )
        },
        outputs={
            "trained_model": ProjectNodeOutput(
                artifact_type="model.checkpoint", schema_ref="test://input"
            )
        },
    )
    input_model = eval_node.inputs["candidate_model"].model_copy(
        update={
            "binding": ProjectNodeInputBinding(
                kind="node_output", node_id=training.id, port="trained_model"
            )
        }
    )
    node = eval_node.model_copy(
        update={
            "inputs": {
                "candidate_model": input_model,
                "validation_dataset": eval_node.inputs["validation_dataset"],
            },
            "config": {"evaluator_runtime": {}},
        }
    )
    replacement = PublishedGraph.build(
        release_id=str(uuid4()),
        project_id=project_id,
        source_graph_id=published.source_graph_id,
        source_graph_digest=published.source_graph_digest,
        runtime_requirements=published.runtime_requirements,
        promotion_policy=published.promotion_policy,
        nodes=[training, node],
        edges=[ProjectEdge(source=training.id, target=node.id)],
        published_by="owner",
    )
    store.publications.save(replacement)
    store.runs.save(
        run.model_copy(
            update={
                "release_id": replacement.release_id,
                "release_digest": replacement.content_sha256,
            }
        )
    )
    (evaluation,) = store.stages.list_for_graph_run(
        project_id=project_id, graph_run_id=run_id
    )
    trained_model = "/workspace/runs/selected-output"
    store.stages.save(
        evaluation.model_copy(
            update={
                "run_id": str(uuid4()),
                "node_id": training.id,
                "node_type": "train",
                "executor": training.executor,
                "artifacts": [],
                "output_refs": [
                    ArtifactRef(
                        artifact_type="model.checkpoint",
                        uri=trained_model,
                        metadata={"port": "trained_model", "source_uri": trained_model},
                    )
                ],
            }
        )
    )
    (record,) = store.list_candidates(project_id)
    store.save_report(
        record.model_copy(
            update={"deployment_model_uri": None, "report_status": "ready"}
        )
    )
    (cached,) = store.list_candidates(project_id)
    assert cached.report_status == "ready"
    assert cached.model_uri == trained_model
    assert cached.training_base_uri == "/workspace/models/training-start"
    assert cached.deployment_model_uri == (
        trained_model if selection == "merged_model" else None
    )


def test_serving_training_base_is_retained_in_report_and_lineage(
    archived_candidate, monkeypatch
):
    root, project_id, run_id, _ = archived_candidate
    store = GraphModelReportStore(root)
    run = store.runs.load(project_id=project_id, run_id=run_id)
    evidence = {
        "model_uri": "/workspace/model/promoted",
        "inference_resource_id": "inference-1",
        "deployment_id": "deployment-2",
        "candidate_id": "candidate-3",
    }
    training_base = GraphRunTrainingBase.model_validate(evidence)
    run = store.runs.save(
        run.model_copy(
            update={
                "inputs": {**run.inputs, SERVING_MODEL_INPUT: training_base.model_uri},
                "training_base": training_base,
            }
        )
    )
    release = store.publications.load(project_id=project_id, release_id=run.release_id)
    (node,) = release.nodes
    slot = node.inputs["base_model"].model_copy(
        update={
            "binding": ProjectNodeInputBinding(
                kind="runtime_slot", name=SERVING_MODEL_INPUT
            )
        }
    )
    bound = node.model_copy(update={"inputs": {**node.inputs, "base_model": slot}})

    assert _input_uri(bound, "base_model", run, []) == training_base.model_uri
    assert get_lineage_run(root, project_id, run_id)["run"]["training_base"] == evidence

    box = Mock()
    box.entry.return_value = None
    lineage_module = "pyromind_agent_server.echomind_run_lineage"
    monkeypatch.setattr(f"{lineage_module}.ArchiveOutbox", lambda *args: box)
    monkeypatch.setattr(f"{lineage_module}.lineage_enabled", lambda *_: True)
    archive_graph_run(root, run.model_copy(update={"lineage_recording": True}))

    path, manifest = box.record.call_args_list[0].args
    assert path == f"runs/{run_id}/manifest.json"
    assert manifest["training_base"] == evidence
    _, revision = box.revision.call_args.args
    assert revision["run"]["training_base"] == evidence


@pytest.fixture
def checkpoint_candidates(tmp_path):
    root, project_id, run_id, _ = _archived_candidate(tmp_path, native=True)
    store = GraphModelReportStore(root)
    run = store.runs.load(project_id=project_id, run_id=run_id)
    store.runs.save(
        run.model_copy(
            update={"status": "paused", "finished_at": None, "outcome": None}
        )
    )
    (stage,) = store.stages.list_for_graph_run(
        project_id=project_id, graph_run_id=run_id
    )
    reports = [
        {
            "step": step,
            "status": "completed" if step == 55 else "failed",
            "checkpoint_uri": f"/workspace/train/checkpoint-{step}",
            "model_uri": f"/workspace/train/merged-{step}" if step == 55 else None,
            "report_uri": f"/workspace/eval/{step}/report.html" if step == 55 else None,
            "metrics_uri": f"/workspace/eval/{step}/metrics.json"
            if step == 55
            else None,
            "platform_receipt": {},
            "error": None if step == 55 else "Evaluation failed",
            "attempt": 1,
        }
        for step in (55, 95)
    ]

    def save(rows, status="failed"):
        artifact, _ = store.stages.write_artifact(
            stage,
            StageArtifactPayload(
                kind="evaluation.report", content={"checkpoint_reports": rows}
            ),
        )
        store.stages.save(
            stage.model_copy(
                update={
                    "status": status,
                    "error": "A checkpoint failed" if status == "failed" else None,
                    "artifacts": [artifact],
                    "output_refs": [
                        ArtifactRef(
                            artifact_type="evaluation.report",
                            uri=artifact.uri,
                            metadata={"artifact_id": artifact.artifact_id},
                        )
                    ],
                }
            )
        )

    save(reports)
    return SimpleNamespace(
        root=root,
        project_id=project_id,
        run_id=run_id,
        store=store,
        reports=reports,
        save=save,
    )


@pytest.mark.parametrize("stage_status", ["failed", "canceled"])
def test_partial_checkpoint_catalog_preserves_successful_siblings(
    checkpoint_candidates, stage_status
):
    case = checkpoint_candidates
    case.save(case.reports, stage_status)
    records = case.store.list_candidates(case.project_id)
    assert [item.checkpoint_step for item in records] == [55, 95]
    assert len({item.candidate_id for item in records}) == 2
    assert all(str(UUID(item.candidate_id)) == item.candidate_id for item in records)
    assert all(item.candidate_id != case.run_id for item in records)
    assert GraphModelReportStore(case.root).list_candidates(case.project_id) == records
    completed, failed = records
    assert completed.deployment_model_uri == "/workspace/train/merged-55"
    assert failed.checkpoint_status == "failed" and failed.deployment_model_uri is None
    assert failed.report_uri is None
    assert failed.issues == ("Evaluation failed",)
    reader = Mock()
    reader.read.return_value = b'{"accuracy":0.75}'
    service = ProjectModelReports(case.store)
    refreshed = service.refresh(case.project_id, completed.candidate_id, reader)
    assert refreshed.evaluation_completed
    reader.reset_mock()
    with pytest.raises(ModelReportError, match="has not completed"):
        service.refresh(case.project_id, failed.candidate_id, reader)
    reader.read.assert_not_called()
    api = ProjectFlywheelServices(
        projects_root=case.root,
        conversations_dir=case.root / "conversations",
        credential_store=None,
        cipher=None,
    )
    assert api._candidate(case.project_id, completed.candidate_id).model_uri == (
        "/workspace/train/merged-55"
    )
    with pytest.raises(ValueError, match="Deployment requires"):
        api._candidate(case.project_id, failed.candidate_id)
    with pytest.raises(LookupError):
        api._candidate(case.project_id, case.run_id)


def test_quick_checkpoint_keeps_archive_but_cannot_deploy(checkpoint_candidates):
    case = checkpoint_candidates
    case.save(case.reports[:1], "succeeded")
    run = case.store.runs.load(project_id=case.project_id, run_id=case.run_id)
    case.store.runs.save(run.model_copy(update={"training_strategy": "quick"}))
    api = ProjectFlywheelServices(
        projects_root=case.root,
        conversations_dir=case.root / "conversations",
        credential_store=None,
        cipher=None,
    )
    (record,) = api.report_service.catalog(case.project_id).candidates
    assert record.training_strategy == "quick"
    assert record.deployment_model_uri is None
    storage = Mock()
    storage.read.return_value = b'{"accuracy":0.75}'
    assert api._report_archived(case.project_id, case.run_id, storage)
    cached = api.report_service.get(case.project_id, record.candidate_id)
    assert cached.evaluation_completed and cached.metrics == {"accuracy": 0.75}
    assert cached.deployment_model_uri is None
    detail = get_lineage_run(case.root, case.project_id, case.run_id)
    assert detail["run"]["training_strategy"] == "quick"
    assert detail["report_candidate_id"] == record.candidate_id
    with pytest.raises(ValueError, match="快速验收"):
        api._candidate(case.project_id, record.candidate_id)


def test_checkpoint_retry_keeps_candidate_ids_and_successful_cached_metrics(
    checkpoint_candidates,
):
    case = checkpoint_candidates
    completed, failed = case.store.list_candidates(case.project_id)
    case.store.save_report(
        completed.model_copy(
            update={
                "report_status": "ready",
                "evaluation_status": "completed",
                "metrics": {"accuracy": 0.75},
            }
        )
    )
    (prior_stage,) = case.store.stages.list_for_graph_run(
        project_id=case.project_id, graph_run_id=case.run_id
    )
    case.store.stages.save(
        prior_stage.model_copy(
            update={
                "run_id": str(uuid4()),
                "attempt": 2,
                "status": "waiting_external",
                "finished_at": None,
                "error": None,
                "artifacts": [],
                "output_refs": [],
            }
        )
    )
    retained = case.store.list_candidates(case.project_id)
    assert retained[0].candidate_id == completed.candidate_id
    assert retained[0].evaluation_completed
    retried = {
        **case.reports[1],
        "attempt": 2,
        "status": "completed",
        "model_uri": "/workspace/train/merged-95",
        "report_uri": "/workspace/eval/95/retry/report.html",
        "metrics_uri": "/workspace/eval/95/retry/metrics.json",
        "error": None,
    }
    case.save([case.reports[0], retried], "succeeded")
    records = GraphModelReportStore(case.root).list_candidates(case.project_id)
    assert [item.candidate_id for item in records] == [
        completed.candidate_id,
        failed.candidate_id,
    ]
    assert records[0].metrics == {"accuracy": 0.75}
    assert records[0].evaluation_completed
    assert records[1].checkpoint_attempt == 2 and records[1].report_status == "pending"
