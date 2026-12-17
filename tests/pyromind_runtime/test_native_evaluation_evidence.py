import json

import pytest

from pyromind_common.platform.evaluation_jobs import CheckpointEvalRequest
from pyromind_runtime.application.consolidation_evidence import (
    ConsolidationEvidence,
    ConsolidationEvidenceError,
    select_consolidation_evidence,
)
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.native_evaluation import FrozenNativeEvaluation
from pyromind_runtime.domain.preparation import ProjectView

from .test_consolidation_evidence import (
    approved_evidence as approved_evidence,
    evidence_store as evidence_store,
    inference_graph as inference_graph,
)


@pytest.fixture
def native_evidence(approved_evidence):
    store, project = approved_evidence
    document = project.model_dump(mode="json")
    document["cluster"] = "east"
    train, scoring = document["plan"]["tasks"]
    train["outputs"] = [{"name": "lora_adapter", "kind": "model"}]
    scoring["inputs"][0] = {
        "name": "model",
        "task_id": "train",
        "output_name": "lora_adapter",
    }
    scoring["outputs"] = [{"name": "metrics", "kind": "report"}]
    document["plan"]["tasks"].append(
        {
            "id": "comparison",
            "name": "Compare",
            "stage_id": "eval",
            "kind": "analysis",
            "inputs": [
                {"name": "metrics", "task_id": "scoring", "output_name": "metrics"}
            ],
            "outputs": [{"name": "eval_report", "kind": "report"}],
        }
    )
    project = ProjectView.model_validate(document)
    snapshot = store.load_snapshot.return_value
    store.load_snapshot.return_value = snapshot.model_copy(
        update={
            "external_tasks": snapshot.external_tasks[:2],
            "experiment_executions": tuple(
                run for run in snapshot.experiment_executions if run.task_id == "train"
            ),
        }
    )
    store.load_workflow_execution_requests.return_value.pop("sdk:30")
    store.owner_id.return_value = "42"
    native = FrozenNativeEvaluation(
        owner_user_id="42",
        conversation_id=project.conversation_id,
        project_id=project.project_id,
        cluster="east",
        plan_sequence=3,
        task_id="scoring",
        training_task_id="train",
        training_attempt=1,
        config=CheckpointEvalRequest(
            training_run="project:train:1",
            node_id="eval",
            step=4,
            recipe="fixed-quality",
            rubric="Compare against the fixed references.",
            sample_data=json.dumps({"dataset_path": "/workspace/val.jsonl"}),
            checkpoint="/workspace/train/checkpoint-4",
            model_path="/workspace/train/checkpoint-4/merged",
            gpu_product="H20",
            attempt=2,
        ),
        script_uri=f"/workspace/eval/versions/{'a' * 64}/score.py",
        script_sha256="a" * 64,
        job_id=8,
        run_id=20,
        report_uri="/workspace/evaluations/reports/run-20/report.html",
        metrics_uri="/workspace/evaluations/reports/run-20/metrics.json",
        model_uri="/workspace/train/checkpoint-4/merged",
    )
    return store, project, native


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
@pytest.mark.parametrize("task_id", ["scoring", "comparison"])
def test_native_eval_is_selected_without_a_studio_archive(native_evidence, task_id):
    store, project, native = native_evidence
    native = native.model_copy(update={"task_id": task_id})
    evidence = select_consolidation_evidence(
        store,
        approved_project=project,
        native_evaluations=[native],
        task_ids={"eval": "20"},
    )

    assert evidence.dataset.task_id == "10"
    assert evidence.train.task_id == evidence.eval.task_id == "20"
    assert evidence.eval.source == "checkpoint_evaluation"
    assert evidence.eval.native_evaluation == native
    assert evidence.eval.revision == 2
    assert (
        ConsolidationEvidence.model_validate_json(evidence.model_dump_json())
        == evidence
    )
    assert "sdk:20" in store.load_workflow_execution_requests.return_value
    assert "sdk:30" not in store.load_workflow_execution_requests.return_value


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
@pytest.mark.parametrize(
    "delivered_path", ["/workspace/val.jsonl", "/workspace/other.jsonl"]
)
def test_native_eval_uses_dataset_delivery_without_plan_write(
    native_evidence, delivered_path
):
    store, project, native = native_evidence
    document = project.model_dump(mode="json")
    document["plan"]["stages"].insert(
        0, {"id": "dataset", "name": "Dataset", "kind": "dataset"}
    )
    document["plan"]["tasks"].insert(
        0,
        {
            "id": "prepare",
            "name": "Prepare",
            "stage_id": "dataset",
            "outputs": [{"name": "validation_data", "kind": "dataset"}],
        },
    )
    scoring = next(
        task for task in document["plan"]["tasks"] if task["id"] == "scoring"
    )
    scoring["inputs"][1] = {
        "name": "dataset",
        "task_id": "prepare",
        "output_name": "validation_data",
    }
    project = ProjectView.model_validate(document)
    dataset_run = ExperimentExecutionView(
        run_id="project:prepare:1",
        project_id=project.project_id,
        plan_sequence=project.plan_sequence,
        plan_attempt=1,
        stage_id="dataset",
        task_id="prepare",
        task_name="Prepare",
        role_id="main",
        state="succeeded",
        report_state="ready",
        delivery_outputs={"validation_data": delivered_path},
    )
    snapshot = store.load_snapshot.return_value
    store.load_snapshot.return_value = snapshot.model_copy(
        update={"experiment_executions": (dataset_run, *snapshot.experiment_executions)}
    )

    if delivered_path != "/workspace/val.jsonl":
        with pytest.raises(
            ConsolidationEvidenceError, match="No verified successful eval"
        ):
            select_consolidation_evidence(
                store, approved_project=project, native_evaluations=[native]
            )
    else:
        evidence = select_consolidation_evidence(
            store, approved_project=project, native_evaluations=[native]
        )
        assert evidence.eval.native_evaluation == native


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
@pytest.mark.parametrize(
    "update",
    [
        {"owner_user_id": "other"},
        {"conversation_id": "other"},
        {"project_id": "other"},
        {"cluster": "other"},
        {"plan_sequence": 4},
        {"task_id": "unapproved"},
        {"training_attempt": 2},
    ],
)
def test_native_eval_must_belong_to_the_approved_attempt(native_evidence, update):
    store, project, native = native_evidence
    native = native.model_copy(update=update)
    with pytest.raises(ConsolidationEvidenceError, match="No verified successful eval"):
        select_consolidation_evidence(
            store, approved_project=project, native_evaluations=[native]
        )


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
def test_native_eval_requires_the_fixed_dataset_and_an_explicit_run_when_ambiguous(
    native_evidence,
):
    store, project, native = native_evidence
    changed = native.model_copy(
        update={
            "config": native.config.model_copy(
                update={"sample_data": "/workspace/other.jsonl"}
            )
        }
    )
    with pytest.raises(ConsolidationEvidenceError, match="No verified successful eval"):
        select_consolidation_evidence(
            store, approved_project=project, native_evaluations=[changed]
        )
    second = native.model_copy(update={"run_id": 21})
    with pytest.raises(ConsolidationEvidenceError, match="Select one of 20, 21"):
        select_consolidation_evidence(
            store, approved_project=project, native_evaluations=[native, second]
        )
    evidence = select_consolidation_evidence(
        store,
        approved_project=project,
        native_evaluations=[native, second],
        task_ids={"eval": "21"},
    )
    assert evidence.eval.native_evaluation == second
    document = evidence.model_dump(mode="json")
    document["eval"]["native_evaluation"]["script_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="evidence differs from its recipe"):
        ConsolidationEvidence.model_validate(document)
