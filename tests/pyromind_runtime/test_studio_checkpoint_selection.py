import json
from unittest.mock import Mock

import pytest

from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_runtime.application import studio_checkpoint_selection
from pyromind_runtime.application.model_evaluation_plan import (
    frozen_checkpoint_training,
    validate_evaluation_inputs,
)
from pyromind_runtime.application.studio_checkpoint_selection import (
    verify_studio_selection,
)
from pyromind_runtime.ports.storage import EvaluationStorage

from .test_candidate_delivery_source import RECEIPTS, selection as selection


def test_only_this_rounds_checkpoints_can_use_the_validation_binding(selection):
    project = selection.project
    train, task = project.plan.tasks
    assert frozen_checkpoint_training(project, task) == train
    model, data = RECEIPTS["first"]
    rows = [{"id": train.id, "verified_outputs": {"final_model": "/run/final_model"}}]
    with pytest.raises(ValueError):
        validate_evaluation_inputs(project, task, rows, model, data)

    def validate(model, dataset, evaluation=task):
        validate_evaluation_inputs(
            project,
            evaluation,
            rows,
            model,
            dataset,
            checkpoint_directory="/workspace/run",
            require_bindings=True,
        )

    validate(model, data)
    for path in (
        "/other/checkpoint-10",
        "/run/sub/checkpoint-10",
        "/run/checkpoint-01",
        "/run/final_model",
    ):
        with pytest.raises(ValueError):
            validate(path, data)
    with pytest.raises(ValueError):
        validate(model, "/holdout.jsonl")
    holdout = task.model_copy(
        update={
            "inputs": (
                task.inputs[0],
                task.inputs[1].model_copy(update={"resource_id": "holdout"}),
            )
        }
    )
    assert frozen_checkpoint_training(project, holdout) is None
    with pytest.raises(ValueError):
        validate(model, "/holdout.jsonl", holdout)


@pytest.fixture
def selection_check(selection, monkeypatch):
    project = selection.project
    train, task = project.plan.tasks
    (run,) = selection.experiment_executions
    monkeypatch.setattr(
        studio_checkpoint_selection,
        "studio_checkpoint_producer",
        Mock(return_value=CheckpointProducer("/workspace/run", "full")),
    )
    files = {}
    requests = {}
    for identity, (model, dataset) in RECEIPTS.items():
        root = f"/eval/{identity}"
        requests[f"sdk:{identity}"] = Mock(evaluation_output_dir="/workspace" + root)
        metrics = {
            "model_reference": model,
            "dataset_path": dataset,
            "total": 120,
            "successful_predictions": 120,
            "evaluated_cases": 120,
        }
        files[f"{root}/metrics.json"] = metrics
        files[f"{root}/report.json"] = {
            "status": "succeeded",
            "evaluation_status": "validated",
            "metrics": metrics,
        }
        files[f"{root}/run_manifest.json"] = {
            "run_id": identity,
            "model_reference": model,
            "dataset_role": "validation",
            "reward_manifest_sha256": project.reward_bundle.manifest_digest,
            "dataset_sha256": "b" * 64,
            "evaluation_config_sha256": "c" * 64,
            "generation": {"temperature": 0},
        }
    storage = Mock(spec=EvaluationStorage)
    storage.list.return_value = {"checkpoint-10", "checkpoint-20", "final_model"}
    storage.read.side_effect = lambda path: json.dumps(files[path]).encode()
    store = Mock()
    store.load_workflow_execution_requests.return_value = requests

    def verify(ids=tuple(RECEIPTS), selected="/run/checkpoint-10"):
        row = {
            "verified_outputs": {"selected_model": selected},
            "evidence_paths": ["/workspace/decision.json"],
        }
        source = run.model_copy(
            update={"platform_task_id": "first", "platform_task_ids": ids}
        )
        verify_studio_selection(
            store, project, selection, train, task, source, RECEIPTS, row, storage
        )
        return row

    return verify, files


def test_all_steps_required_and_report_evidence_follows_the_receipts(selection_check):
    verify, _ = selection_check
    with pytest.raises(ValueError, match="checkpoint-20"):
        verify(ids=("first",))
    with pytest.raises(ValueError, match="selected_model"):
        verify(selected="/run/checkpoint-20")
    row = verify()
    assert row["verified_outputs"] == {"selected_model": RECEIPTS["first"][0]}
    assert row["evidence_paths"] == ["/workspace/decision.json"] + [
        f"/workspace/eval/{identity}/{name}"
        for identity in RECEIPTS
        for name in ("metrics.json", "predictions.jsonl", "report.json")
    ]


@pytest.mark.parametrize(
    ("artifact", "field", "value"),
    [
        ("run_manifest", "reward_manifest_sha256", "d" * 64),
        ("run_manifest", "dataset_role", "test"),
        ("run_manifest", "dataset_sha256", "d" * 64),
        ("run_manifest", "generation", {"temperature": 1}),
        ("metrics", "model_reference", "/run/checkpoint-10"),
        ("metrics", "evaluated_cases", 119),
        ("report", "evaluation_status", "failed"),
    ],
)
def test_unverified_or_incomparable_candidate_blocks_selection(
    selection_check,
    artifact,
    field,
    value,
):
    verify, files = selection_check
    files[f"/eval/second/{artifact}.json"][field] = value
    with pytest.raises(ValueError):
        verify()
