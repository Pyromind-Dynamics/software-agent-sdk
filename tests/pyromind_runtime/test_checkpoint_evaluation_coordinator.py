import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_runtime.application.checkpoint_evaluation_coordinator import (
    CheckpointEvaluationCoordinator,
)
from pyromind_runtime.application.checkpoint_ready import CheckpointMergeFailed
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
)


@pytest.fixture
def checkpoint_coordinator(tmp_path):
    files = {}

    def read(path):
        if path not in files:
            raise EvaluationStorageMissingError(path)
        return files[path]

    storage = Mock(spec=EvaluationStorage)
    storage.read.side_effect = read
    storage.write.side_effect = files.__setitem__
    storage.list.side_effect = lambda prefix: {
        key.removeprefix(prefix + "/").split("/", 1)[0]
        for key in files
        if key.startswith(prefix + "/")
    }
    ledger = CheckpointEvaluations(tmp_path)
    watch = {
        "owner": "owner",
        "conversation": "conversation",
        "project": "project",
        "route": "cn-east-1",
        "training_run": "graph:round:train-task",
        "training_node": "train",
        "directory": "/workspace/train-round",
        "config": {
            "training_run": "graph:round:train-task",
            "node_id": "evaluate",
            "recipe": "frozen",
            "rubric": "Match the fixed ground truth",
            "gpu_product": "Test GPU",
            "sample_data": "/workspace/validation.jsonl",
            "managed": True,
        },
    }
    ledger.watch(**watch)
    coordinator = CheckpointEvaluationCoordinator(ledger, watch, storage)
    return SimpleNamespace(
        files=files,
        coordinator=coordinator,
        ledger=ledger,
        watch=watch,
        storage=storage,
        producer=CheckpointProducer(watch["directory"], "full"),
    )


def save_checkpoint(case, step, *, adapter=False):
    directory = f"/train-round/checkpoint-{step}"
    case.files[f"{directory}/trainer_state.json"] = json.dumps(
        {"global_step": step}
    ).encode()
    if adapter:
        case.files[f"{directory}/adapter_config.json"] = b"{}"
        case.files[f"{directory}/adapter_model.safetensors"] = b"weights"
    else:
        case.files[f"{directory}/config.json"] = b"{}"
        case.files[f"{directory}/model.safetensors"] = b"weights"


def advance(case, attempts, evaluate, **kwargs):
    return case.coordinator.advance(
        producer=case.producer,
        training_terminal=kwargs.pop("terminal", False),
        attempts=attempts,
        save_attempts=lambda value: attempts.update(value),
        evaluate=evaluate,
        **kwargs,
    )


def test_saved_checkpoints_overlap_training_and_survive_reconstruction(
    checkpoint_coordinator,
):
    case = checkpoint_coordinator
    attempts = {}
    evaluate = Mock(return_value={"phase": "report_ready"})
    save_checkpoint(case, 10)
    first = advance(case, attempts, evaluate)
    assert not first.settled and first.rows[0]["status"] == "completed"
    case.coordinator = CheckpointEvaluationCoordinator(
        CheckpointEvaluations(case.ledger.path.parent), case.watch, case.storage
    )
    advance(case, attempts, evaluate)
    evaluate.assert_called_once()
    save_checkpoint(case, 20)
    final = advance(case, attempts, evaluate, terminal=True)
    assert final.settled and final.steps == {10, 20}
    assert evaluate.call_count == 2
    assert {row["attempt"] for row in final.rows} == {1}


def test_incomplete_save_waits_during_training_and_fails_only_its_step_at_end(
    checkpoint_coordinator,
):
    case = checkpoint_coordinator
    save_checkpoint(case, 10)
    save_checkpoint(case, 20)
    case.files["/train-round/checkpoint-20/trainer_state.json"] = b"{"
    evaluate = Mock(return_value={"phase": "report_ready"})
    attempts = {}
    pending = advance(case, attempts, evaluate)
    assert not pending.settled and [row["step"] for row in pending.rows] == [10]
    final = advance(case, attempts, evaluate, terminal=True)
    assert final.settled
    assert [(row["step"], row["status"]) for row in final.rows] == [
        (10, "completed"),
        (20, "failed"),
    ]
    evaluate.assert_called_once()
    retried = advance(case, {}, evaluate, terminal=True)
    assert retried.rows[1]["attempt"] == 2
    assert retried.rows[1]["status"] == "failed"
    evaluate.assert_called_once()
    save_checkpoint(case, 20)
    repaired = advance(case, {}, evaluate, terminal=True)
    assert repaired.rows[1]["attempt"] == 3
    assert repaired.rows[1]["status"] == "completed"
    assert evaluate.call_count == 2


def test_transient_save_finishes_and_terminal_empty_does_not_settle(
    checkpoint_coordinator,
):
    case = checkpoint_coordinator
    evaluate = Mock(return_value={"phase": "report_ready"})
    empty = advance(case, {}, evaluate, terminal=True)
    assert empty.training_terminal and not empty.steps and not empty.settled
    save_checkpoint(case, 10)
    case.files["/train-round/checkpoint-10/trainer_state.json"] = b"{"
    attempts = {}
    assert not advance(case, attempts, evaluate).rows
    save_checkpoint(case, 10)
    assert advance(case, attempts, evaluate, terminal=True).settled
    evaluate.assert_called_once()


def test_retry_only_failed_checkpoint_and_once_per_eval_operation(
    checkpoint_coordinator,
):
    case = checkpoint_coordinator
    save_checkpoint(case, 10)
    save_checkpoint(case, 20)
    evaluate = Mock(
        side_effect=lambda row: {
            "phase": "failed" if row["step"] == 20 else "report_ready"
        }
    )
    attempts = {}
    assert advance(case, attempts, evaluate, terminal=True).settled
    advance(case, attempts, evaluate, terminal=True)
    assert evaluate.call_count == 2
    retry = {}
    final = advance(case, retry, evaluate, terminal=True)
    assert [(row["step"], row["attempt"]) for row in final.rows] == [(10, 1), (20, 2)]
    advance(case, retry, evaluate, terminal=True)
    assert evaluate.call_count == 3


def test_failed_merge_retry_waits_for_new_merged_model_before_evaluation(
    checkpoint_coordinator,
):
    case = checkpoint_coordinator
    case.producer = CheckpointProducer(
        case.watch["directory"], "lora", "/workspace/base"
    )
    save_checkpoint(case, 10, adapter=True)
    prepare = Mock(side_effect=CheckpointMergeFailed("Merge failed"))
    evaluate = Mock(return_value={"phase": "report_ready"})
    first = advance(case, {}, evaluate, prepare_adapter=prepare, terminal=True)
    assert first.settled and first.rows[0]["status"] == "failed"
    assert first.rows[0]["config"]["model_path"].endswith("checkpoint-10")
    evaluate.assert_not_called()
    prepare.side_effect = None
    prepare.return_value = None
    retry = {}
    pending = advance(case, retry, evaluate, prepare_adapter=prepare, terminal=True)
    assert not pending.settled and pending.pending_steps == {10} and not retry
    prepare.assert_called_with("/workspace/train-round/checkpoint-10", 10, 2)
    evaluate.assert_not_called()
    prepare.return_value = "/workspace/train-round/checkpoint-10/merged-attempt-2"
    final = advance(case, retry, evaluate, prepare_adapter=prepare, terminal=True)
    assert final.settled and final.rows[0]["attempt"] == 2
    assert evaluate.call_args.args[0]["config"]["model_path"] == prepare.return_value
    advance(case, retry, evaluate, prepare_adapter=prepare, terminal=True)
    evaluate.assert_called_once()


def test_cancel_preserves_completed_siblings_and_unknown_submission(
    checkpoint_coordinator,
):
    case = checkpoint_coordinator
    save_checkpoint(case, 10)
    save_checkpoint(case, 20)

    def evaluate(row):
        return {"phase": "report_ready" if row["step"] == 10 else "creating_run"}

    advance(case, {}, evaluate)
    stop = Mock(return_value=False)
    assert not case.coordinator.cancel(stop)
    assert case.coordinator.rows()[0]["status"] == "completed"
    stop.assert_called_once()
    stop.return_value = True
    assert case.coordinator.cancel(stop)
    assert case.coordinator.rows()[1]["receipt"]["canceled"]
