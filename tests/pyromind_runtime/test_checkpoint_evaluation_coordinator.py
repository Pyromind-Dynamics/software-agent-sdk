import json
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from harness_adapter.pi_adapter.checkpoint_gate import checkpoint_gate
from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_runtime.application.checkpoint_evaluation_coordinator import (
    CheckpointEvaluationCoordinator,
)
from pyromind_runtime.application.checkpoint_ready import (
    CheckpointMergeFailed,
    record_missing_checkpoints,
    refresh_watch,
)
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


@pytest.mark.parametrize("category", ["checkpoint_save", "model_preparation"])
def test_preparation_failure_is_terminal_at_registration_and_never_pilots(
    checkpoint_coordinator, category, monkeypatch
):
    case = checkpoint_coordinator
    ledger, watch = case.ledger, case.watch
    scope = [watch[k] for k in ("owner", "conversation", "project", "route")]
    ledger.mark_progress(watch, "merge", 10, status="running")
    (started,) = ledger.progress(*scope)
    register = ledger.register

    def observe_registration(*args, **kwargs):
        key, worker = register(*args, **kwargs)
        if kwargs["step"] == 10:
            assert ledger.claim_attempt(key, None) is None
        return key, worker

    monkeypatch.setattr(ledger, "register", observe_registration)
    if category == "checkpoint_save":
        record_missing_checkpoints(ledger, watch, {10})
    else:
        save_checkpoint(case, 10, adapter=True)
    for step in (20, 30):
        save_checkpoint(case, step, adapter=True)

    def prepare(path, step):
        if step == 10:
            raise CheckpointMergeFailed("Merge failed")
        return f"{path}/merged"

    producer = CheckpointProducer(watch["directory"], "lora", "/workspace/base")
    refresh_watch(
        ledger, watch, case.storage, producer=producer, prepare_adapter=prepare
    )
    restarted = CheckpointEvaluations(ledger.path.parent)
    rows = restarted.attempts(*scope)
    failed, pilot, peer = rows
    assert failed["status"] == "failed"
    assert failed["receipt"]["failure_category"] == category
    progress = restarted.progress(*scope)[0]
    assert progress["status"] == "failed" and progress["reason"] == category
    assert progress["started_at"] == started["started_at"] <= progress["ended_at"]
    assert pilot["step"] == 20 and not checkpoint_gate(rows, pilot).waiting_for
    assert checkpoint_gate(rows, peer).waiting_for == pilot["id"]
    restarted.record(
        pilot["id"], {"phase": "failed", "failure_category": "script_binding"}
    )
    rows = restarted.attempts(*scope)
    assert checkpoint_gate(rows, peer).reason == "checkpoint_script_repair_required"


def test_stale_merge_failure_does_not_replace_a_submitted_attempt(
    checkpoint_coordinator,
):
    case = checkpoint_coordinator
    ledger, watch = case.ledger, case.watch
    save_checkpoint(case, 10, adapter=True)
    producer = CheckpointProducer(watch["directory"], "lora", "/workspace/base")
    prepare = Mock(return_value="/workspace/train-round/checkpoint-10/merged")
    refresh_watch(
        ledger, watch, case.storage, producer=producer, prepare_adapter=prepare
    )
    (row,) = case.coordinator.rows()
    ledger.record(row["id"], {"phase": "submitted", "run_id": 7})
    before = case.coordinator.rows()
    del case.files["/train-round/checkpoint-10/checkpoint-ready.json"]
    prepare.side_effect = CheckpointMergeFailed("Stale failure")
    refresh_watch(
        ledger, watch, case.storage, producer=producer, prepare_adapter=prepare
    )
    assert case.coordinator.rows() == before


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


@pytest.mark.parametrize("release", ["explicit", "expired"])
def test_waiting_attempt_cannot_be_superseded_during_submission(
    checkpoint_coordinator, monkeypatch, release
):
    from pyromind_runtime.infrastructure import sqlite_checkpoint_evaluations as store
    from pyromind_runtime.ports.checkpoint_evaluations import current_eval_claim

    case = checkpoint_coordinator
    clock = Mock(return_value=1000)
    monkeypatch.setattr(store, "time", clock)
    first = case.coordinator._register(10, attempt=1)
    ledger = CheckpointEvaluations(case.ledger.path.parent)
    generation = ledger.claim_attempt(first["id"], {})
    assert generation
    assert case.coordinator._register(10, attempt=1) == first
    with pytest.raises(ValueError, match="still active"):
        case.coordinator._register(10, attempt=2)
    assert case.coordinator.rows() == [first]
    assert case.coordinator._register(20, attempt=1)["status"] == "waiting"

    if release == "explicit":
        ledger.release_attempt(first["id"], generation)
    else:
        clock.return_value += 901
    retry = case.coordinator._register(10, attempt=2)
    assert retry["status"] == "waiting"
    terminal = ledger.terminal_receipt(first["id"])
    assert terminal and terminal["reason"] == "superseded"
    stale = current_eval_claim.set((first["id"], generation))
    try:
        assert not ledger.mark_progress(case.watch, "submission", 10, status="running")
    finally:
        current_eval_claim.reset(stale)


def test_reopening_preflight_only_updates_the_invalidated_attempt(
    checkpoint_coordinator, monkeypatch
):
    from pyromind_runtime.infrastructure import sqlite_checkpoint_evaluations as store

    case = checkpoint_coordinator
    ledger, watch = case.ledger, case.watch
    scope = [watch[k] for k in ("owner", "conversation", "project", "route")]
    clock = Mock(return_value=1000)
    monkeypatch.setattr(store, "time", clock)
    key = case.coordinator._register(10, attempt=1)["id"]

    def phases():
        return {
            row["attempt"]: row
            for row in ledger.progress(*scope)
            if row["phase"] == "preflight"
        }

    for attempt in (1, 2):
        ledger.mark_progress(
            watch, "preflight", None, attempt=attempt, status="completed"
        )
    before = phases()
    clock.return_value += 300
    for step in (10, 20):
        ledger.mark_progress(watch, "submission", step, status="running")

    def submissions():
        return {
            row["step"]: row
            for row in ledger.progress(*scope)
            if row["phase"] == "submission"
        }

    sibling = submissions()[20]
    pending = {"phase": "waiting_submission", "reason": "preflight_in_progress"}
    ledger.record(key, pending)
    assert phases() == before
    assert 10 in submissions()
    ledger.record(key, {**pending, "preflight_reopened": True})
    assert submissions() == {20: sibling}
    assert phases()[1]["ended_at"] is None
    assert phases()[1]["started_at"] == clock.return_value
    assert phases()[2] == before[2]
    ledger = CheckpointEvaluations(ledger.path.parent)
    assert ledger.mark_progress(
        watch, "preflight", None, status="running", reason="preflight_repair_1"
    )
    clock.return_value += 5
    assert ledger.mark_progress(
        watch, "preflight", None, status="completed", reason="preflight_repaired_1"
    )
    end = phases()
    assert end[1]["ended_at"] - end[1]["started_at"] == 5
    assert end[1]["reason"] == "preflight_repaired_1"
    assert not ledger.mark_progress(watch, "preflight", None, status="running")
    assert ledger.mark_progress(watch, "submission", 10, status="running")
    ledger.record(key, {"phase": "creating_run", "job_id": 3})
    ledger.record(key, {**pending, "preflight_reopened": True})
    assert phases() == end
    assert case.coordinator.rows()[0]["receipt"]["job_id"] == 3
    clock.return_value += 2
    ledger.record(key, {"phase": "submitted", "job_id": 3, "run_id": 7})
    actual = submissions()[10]
    assert actual["ended_at"] - actual["started_at"] == 2
    assert submissions()[20] == sibling


@pytest.mark.parametrize("case_kind", ["ready", "wrong_step", "missing_shard"])
def test_full_checkpoint_overlaps_remote_reads_and_still_checks_all_files(
    checkpoint_coordinator, case_kind
):
    case = checkpoint_coordinator
    save_checkpoint(case, 2)
    path = "/train-round/checkpoint-2"
    del case.files[path + "/model.safetensors"]
    case.files[path + "/model.safetensors.index.json"] = json.dumps(
        {"weight_map": {"a": "first.safetensors", "b": "second.safetensors"}}
    ).encode()
    case.files[path + "/first.safetensors"] = b"a"
    if case_kind != "missing_shard":
        case.files[path + "/second.safetensors"] = b"b"
    if case_kind == "wrong_step":
        case.files[path + "/trainer_state.json"] = b'{"global_step":1}'
    storage = case.storage
    storage.parallel_evaluation_io = True
    read, listing = storage.read.side_effect, storage.list.side_effect
    together = Barrier(2, timeout=3)

    def probe(name):
        if name.endswith("/trainer_state.json"):
            together.wait()
        return read(name)

    def files(directory):
        assert directory == path
        together.wait()
        return listing(directory)

    storage.read.side_effect, storage.list.side_effect = probe, files
    invalid = refresh_watch(
        case.ledger, case.watch, storage, producer=case.producer, steps={2}
    )
    assert not invalid
    assert len(case.coordinator.rows()) == int(case_kind == "ready")
    assert (path + "/checkpoint-ready.json" in case.files) == (case_kind == "ready")
    storage.list.assert_called_once_with(path)


def test_terminal_watch_reuses_read_without_importing_manifest_metrics(
    checkpoint_coordinator,
):
    case = checkpoint_coordinator
    path = "/train-round/checkpoint-2"
    save_checkpoint(case, 2)
    case.files[path + "/trainer_state.json"] = json.dumps(
        dict(
            global_step=2,
            max_steps=2,
            epoch=1,
            secret="ignore",
            log_history=[
                {"step": 1, "reward": 0, "loss": 1, "prompt": "ignore"},
                {"step": 2, "reward": 0, "loss": 3, "grad_norm": -1},
                {"step": 3, "reward": 1},
                {"step": True, "loss": -99},
            ],
        )
    ).encode()
    assert not refresh_watch(
        case.ledger, case.watch, case.storage, producer=case.producer
    )
    keys = [
        case.watch[k]
        for k in ("owner", "conversation", "project", "route", "training_run")
    ]
    assert case.ledger.trainer_observation(*keys) == {
        "step": 2,
        "path": "/workspace" + path,
        "trainer_state": dict(global_step=2, max_steps=2, epoch=1),
        "training_log_summary": {
            "loss": dict(count=2, zero=0, mean=2, max=3),
            "reward": dict(count=2, zero=2, mean=0, max=0),
        },
    }
    assert (
        sum(
            c.args[0].endswith("/trainer_state.json")
            for c in case.storage.read.call_args_list
        )
        == 1
    )
    assert b"trainer_state" not in case.files[path + "/checkpoint-ready.json"]
    for idx in range(len(keys)):
        assert (
            case.ledger.trainer_observation(*keys[:idx], "other", *keys[idx + 1 :])
            is None
        )
