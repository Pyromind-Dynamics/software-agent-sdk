import json
from datetime import UTC, datetime, timedelta
from threading import Barrier, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pyromind_sdk.client.base import PyroMindAPIError

from harness_adapter import checkpoint_merge
from harness_adapter.checkpoint_merge import (
    prepare_checkpoint_adapter,
    refresh_checkpoint_adapters,
)
from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_common.platform.evaluation_jobs import digest
from pyromind_runtime.application.native_evaluation_delivery import (
    watched_checkpoint_models,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


@pytest.fixture
def merge_scan(tmp_path):
    ledger = CheckpointEvaluations(tmp_path)
    scope = dict(owner="u", conversation="c", project="p", route="east")
    directory = "/workspace/train"
    watch = dict(
        **scope,
        training_run="run",
        training_node="sft",
        directory=directory,
        config={
            "training_run": "run",
            "node_id": "eval",
            "recipe": "fixed",
            "rubric": "GT",
            "gpu_product": "Test GPU",
            "sample_data": "/workspace/val.jsonl",
            "managed": True,
        },
    )
    context = RequestContext(user_id="u", x_cluster="east")
    producer = CheckpointProducer(directory, "lora", "/workspace/base")
    path = "/train/checkpoint-10"
    key = digest(f"east:training:/workspace{path}")
    receipt = tmp_path / f"{key}.json"
    receipt.write_text('{"task_id":"merge"}')
    merged = f"{path}/merged-model-{key[:12]}"
    task = SimpleNamespace(
        status="Succeeded",
        task_id="merge",
        completed_at=datetime.now(UTC) - timedelta(seconds=3),
    )
    output = {
        "parameters": [{"name": "merged_model_path", "value": "/workspace" + merged}]
    }
    files = {
        path + "/trainer_state.json": b'{"global_step":10}',
        path + "/adapter_config.json": b"{}",
        path + "/adapter_model.safetensors": b"weights",
        merged + "/config.json": b"{}",
        merged + "/model.safetensors": b"weights",
    }
    storage = Mock(spec=EvaluationStorage)
    storage.parallel_evaluation_io = True
    client = Mock()
    events = []
    owner = get_ident()

    def read(name):
        events.append(name)
        if name not in files:
            raise EvaluationStorageMissingError(name)
        return files[name]

    def listing(prefix):
        events.append(prefix)
        return {
            name.split("/")[-1] for name in files if name.rsplit("/", 1)[0] == prefix
        }

    def get_output(task_id, node):
        assert get_ident() == owner
        assert (task_id, node) == ("merge", "1")
        events.append("node")
        return output

    storage.read.side_effect = read
    storage.list.side_effect = listing
    storage.write.side_effect = files.__setitem__
    client.studio.get_task.return_value = task
    client.studio.get_node_output.side_effect = get_output

    def scan():
        return refresh_checkpoint_adapters(
            client,
            context,
            storage,
            tmp_path,
            producer,
            ledger,
            watch,
            training_task="training",
            steps={10},
        )

    yield SimpleNamespace(
        scan=scan,
        watch=watch,
        ledger=ledger,
        scope=scope,
        client=client,
        context=context,
        files=files,
        output=output,
        task=task,
        receipt=receipt,
        storage=storage,
        studio=client.studio,
        events=events,
        path=path,
        merged=merged,
        rows=lambda: ledger.attempts(**scope),
    )
    if client.studio.create.side_effect is None:
        client.studio.create.assert_not_called()


def test_successful_merge_overlaps_all_reads_and_still_validates(merge_scan):
    case = merge_scan
    barrier = Barrier(5, timeout=2)

    def overlap(fn):
        def read(*args):
            barrier.wait()
            return fn(*args)

        return read

    for method in (case.storage.read, case.storage.list, case.studio.get_node_output):
        method.side_effect = overlap(method.side_effect)
    assert not case.scan()
    (row,) = case.rows()
    assert row["config"]["model_path"] == "/workspace" + case.merged
    case.studio.get_task.assert_called_once_with("merge")
    case.storage.write.assert_called_once()
    assert len(case.events) == 5
    receipt = json.loads(case.receipt.read_bytes())
    assert receipt["ready"]
    timings = receipt["merge_timings_ms"]
    assert timings["platform_end_to_observed"] >= 3000
    assert timings["observed_to_ready"] >= timings["node_output"] >= 0
    for part in ("trainer_state", "manifest", "adapter_files", "model_files"):
        assert timings["observed_to_ready"] >= timings[part] >= 0


@pytest.mark.parametrize("defect", ["source", "weights", "destination", "exit"])
def test_read_ahead_cannot_authorize_invalid_checkpoint(merge_scan, defect):
    case = merge_scan
    if defect == "source":
        case.files[case.path + "/trainer_state.json"] = b'{"global_step":11}'
    elif defect == "weights":
        del case.files[case.merged + "/model.safetensors"]
    elif defect == "destination":
        case.output["parameters"][0]["value"] = "/workspace/other"
    else:
        case.output["exit_code"] = 1
    assert not case.scan()
    assert not case.rows()
    assert not json.loads(case.receipt.read_bytes()).get("ready")
    assert "/other" not in case.events
    case.storage.write.assert_not_called()


def test_live_merge_never_starts_file_checks(merge_scan):
    case = merge_scan
    case.task.status = "Running"
    assert not case.scan()
    assert not case.events
    assert not case.rows()


@pytest.mark.parametrize("replacement", [None, '{"task_id":"different"}'])
def test_receipt_change_during_verification_cannot_launch_or_publish(
    merge_scan, replacement
):
    case = merge_scan

    def replace(*_):
        if replacement is not None:
            case.receipt.write_text(replacement)
        else:
            case.receipt.unlink()
        return case.output

    case.studio.get_node_output.side_effect = replace
    assert not case.scan()
    assert not case.rows()
    case.storage.write.assert_not_called()
    case.studio.get_node_info.assert_not_called()
    if replacement is None:
        assert not case.receipt.exists()
    else:
        assert case.receipt.read_text() == replacement


def test_different_task_status_is_not_proof_of_success(merge_scan):
    case = merge_scan
    case.task.task_id = "other"
    assert not case.scan()
    assert not case.rows()
    case.studio.get_node_output.assert_not_called()
    case.storage.write.assert_not_called()


def test_merge_requires_all_shards_and_rereads_incomplete_output(
    merge_scan, monkeypatch
):

    case = merge_scan
    observed = case.task.completed_at + timedelta(seconds=3)
    now = observed

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(checkpoint_merge, "datetime", Clock)
    case.task.completed_at = case.task.completed_at.isoformat()
    del case.files[case.merged + "/model.safetensors"]
    case.files[case.merged + "/model.safetensors.index.json"] = (
        b'{"weight_map":{"a":"1.safetensors","b":"2.safetensors"}}'
    )
    case.files[case.merged + "/1.safetensors"] = b"weights"
    assert not case.scan()
    assert not case.rows()
    assert (
        json.loads(case.receipt.read_bytes())["succeeded_observed_at"]
        == observed.isoformat()
    )
    now += timedelta(seconds=15)
    case.files[case.merged + "/2.safetensors"] = b"weights"
    assert not case.scan()
    assert len(case.rows()) == 1
    assert case.studio.get_node_output.call_count == 2
    case.storage.write.assert_called_once()
    receipt = json.loads(case.receipt.read_bytes())
    assert receipt["succeeded_observed_at"] == observed.isoformat()
    assert receipt["ready_at"] == now.isoformat()
    assert receipt["merge_timings_ms"]["platform_end_to_observed"] == 3000
    assert receipt["merge_timings_ms"]["observed_to_ready"] == 15000


def test_receipt_survives_manifest_write_failure_without_resubmission(merge_scan):
    case = merge_scan
    case.storage.write.side_effect = EvaluationStorageUnavailableError("interrupted")
    with pytest.raises(EvaluationStorageUnavailableError, match="interrupted"):
        case.scan()
    assert not case.rows()
    receipt = json.loads(case.receipt.read_bytes())
    assert receipt["ready"]
    case.storage.write.side_effect = case.files.__setitem__
    assert not case.scan()
    assert len(case.rows()) == 1
    case.studio.get_task.assert_called_once()
    case.studio.get_node_output.assert_called_once()
    assert receipt == json.loads(case.receipt.read_bytes())


def test_manifest_read_error_does_not_trigger_fallback(merge_scan):
    case = merge_scan
    read = case.storage.read.side_effect

    def unavailable(name):
        if name.endswith("checkpoint-ready.json"):
            raise EvaluationStorageUnavailableError("offline")
        return read(name)

    case.storage.read.side_effect = unavailable
    with pytest.raises(EvaluationStorageUnavailableError, match="offline"):
        case.scan()
    assert not case.rows()
    assert not json.loads(case.receipt.read_bytes()).get("ready")
    case.storage.write.assert_not_called()


def test_no_parallel_reads_without_explicit_support(merge_scan):
    case = merge_scan
    case.storage.parallel_evaluation_io = False
    assert not case.scan()
    assert len(case.rows()) == 1
    assert case.events == [
        case.path + "/checkpoint-ready.json",
        case.path + "/trainer_state.json",
        case.path,
        "node",
        case.merged,
    ]


def test_launch_overlaps_base_config_and_schema_before_creating_task(
    tmp_path, checkpoint_merge_node_schema
):
    client = Mock()
    storage = Mock(spec=EvaluationStorage)
    storage.parallel_evaluation_io = True
    barrier = Barrier(2, timeout=2)
    owner = get_ident()

    def read(path):
        assert path == "/base/config.json"
        barrier.wait()
        return b'{"model_type":"qwen3_vl"}'

    def schema(*, names):
        assert names == "ModelMergeLoraNode"
        assert get_ident() == owner
        barrier.wait()
        return checkpoint_merge_node_schema

    storage.read.side_effect = read
    client.studio.get_node_info.side_effect = schema
    client.studio.create.return_value = SimpleNamespace(task_id="merge")
    assert (
        prepare_checkpoint_adapter(
            client,
            RequestContext(user_id="u", x_cluster="east"),
            storage,
            tmp_path,
            CheckpointProducer("/workspace/train", "lora", "/workspace/base"),
            training_task="t",
            checkpoint="/workspace/train/checkpoint-10",
            gpu_product="test",
        )
        is None
    )
    client.studio.create.assert_called_once()
    task = client.studio.create.call_args.args[0]
    assert task.workflow["nodes"][0]["data"]["config"]["model_type"] == "qwen3vl"


@pytest.mark.parametrize("status", [400, 429])
def test_merge_rejection_waits_and_reuses_identity(
    merge_scan, checkpoint_merge_node_schema, monkeypatch, status
):
    case = merge_scan
    case.receipt.unlink()
    case.files["/base/config.json"] = b'{"model_type":"qwen3_vl"}'
    case.studio.get_node_info.return_value = checkpoint_merge_node_schema
    error = PyroMindAPIError(
        "rejected",
        status,
        {
            "detail": {
                "error": {
                    "message": (
                        "Instance quota exceeded: studio allows 10 "
                        "instances, already have 10"
                    )
                    if status == 400
                    else "throttled",
                    "metadata": "private",
                }
            }
        },
    )
    case.studio.create.side_effect = [error, error, case.task]
    now = 1000
    from pyromind_common.platform import workflows

    monkeypatch.setattr(checkpoint_merge, "time", lambda: now)
    monkeypatch.setattr(workflows.time, "time", lambda: now)
    monkeypatch.setattr(workflows, "sleep", pytest.fail)
    for delay in (30, 60):
        case.scan()
        state = json.loads(case.receipt.read_text())
        assert state["retry_at"] == now + delay
        assert "private" not in case.receipt.read_text()
        now += delay - 1
        case.scan()
        assert not case.rows()
        assert json.loads(case.receipt.read_text()) == state
        now += 1
    case.scan()
    case.scan()
    case.scan()
    assert case.studio.create.call_count == 3
    assert len({call.args[0].name for call in case.studio.create.call_args_list}) == 1
    (row,) = case.rows()
    assert (row["attempt"], row["status"]) == (1, "waiting")


def test_legacy_rejection_requires_absent_task_and_preserves_failure(
    merge_scan, checkpoint_merge_node_schema
):
    case = merge_scan
    case.receipt.unlink()
    case.files["/base/config.json"] = b'{"model_type":"qwen3_vl"}'
    case.studio.get_node_info.return_value = checkpoint_merge_node_schema
    case.studio.create.side_effect = [
        PyroMindAPIError("invalid", 400, {"detail": "invalid model"}),
        case.task,
    ]
    case.scan()
    case.scan()
    (first,) = case.rows()
    assert first["status"] == "failed"
    assert case.studio.create.call_count == 1
    args = (case.client, case.context, case.receipt.parent, "training", first)
    page = SimpleNamespace(items=[case.task], next_cursor=None)
    case.studio.list_tasks_by_out_id.return_value = page
    assert not checkpoint_merge.reopen_rejected_merge(*args)
    page.items.clear()
    assert checkpoint_merge.reopen_rejected_merge(*args)
    assert not checkpoint_merge.reopen_rejected_merge(*args)
    case.scan()
    case.scan()
    case.scan()
    old, new = case.rows()
    assert old["receipt"].pop("recovered_model_path") == "/workspace" + case.merged
    assert old == first
    assert watched_checkpoint_models(case.watch, case.rows(), {10}) == {
        (first["checkpoint"], "/workspace" + case.merged, 10)
    }
    assert not watched_checkpoint_models(case.watch, case.rows(), set())
    assert (
        first["checkpoint"],
        "/workspace" + case.merged,
        10,
    ) not in watched_checkpoint_models(case.watch, [first, new], {10})
    progress = case.ledger.progress(**case.scope)
    assert [(x["attempt"], x["status"]) for x in progress] == [
        (1, "failed"),
        (2, "completed"),
    ]
    assert (new["attempt"], new["config"]["attempt"], new["status"]) == (
        2,
        2,
        "waiting",
    )
    assert case.studio.create.call_count == 2


@pytest.mark.parametrize("code", [403, 422, 429, 503])
def test_merge_no_duplicate_after_exhaustion_or_ambiguous_response(
    merge_scan, checkpoint_merge_node_schema, code
):
    case = merge_scan
    case.receipt.write_text('{"retries":12}')
    case.files["/base/config.json"] = b'{"model_type":"qwen3_vl"}'
    case.studio.get_node_info.return_value = checkpoint_merge_node_schema
    case.studio.create.side_effect = PyroMindAPIError("rejected", code)
    case.studio.list.return_value = []
    case.scan()
    case.scan()
    case.studio.create.assert_called_once()
    state = json.loads(case.receipt.read_text())
    if code == 503:
        assert state["creating"] and not case.rows()
    else:
        assert state["failed"] and case.rows()[0]["status"] == "failed"


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"live": True},
        {"task_id": 8},
        {"workflow_id": "accepted"},
        {"error": "Unknown response"},
    ],
)
def test_only_confirmed_run_quota_queues_a_bounded_successor(
    merge_scan, change, monkeypatch
):
    from pyromind_common.platform import workflows
    from pyromind_runtime.ports.checkpoint_evaluations import current_eval_claim

    case = merge_scan
    case.scan()
    ledger = case.ledger
    now = 1000
    monkeypatch.setattr(workflows.time, "time", lambda: now)
    for attempt, delay in enumerate([30, 60, 120, None], 1):
        row = case.rows()[-1]
        assert row["attempt"] == attempt
        submitted = {"phase": "submitted", "run_id": attempt, "script_sha256": "a" * 64}
        ledger.record(row["id"], submitted)
        claim = ledger.claim_attempt(row["id"], submitted)
        assert claim
        token = current_eval_claim.set((row["id"], claim))
        try:
            failure = {
                **submitted,
                "phase": "failed",
                "live": False,
                "task_status": "Error",
                "error": "Instance quota exceeded: studio busy",
                **change,
            }
            ledger.record(row["id"], failure)
            ledger.record(row["id"], failure)
        finally:
            current_eval_claim.reset(token)
            ledger.release_attempt(row["id"], claim)
        rows = case.rows()
        assert rows[attempt - 1]["receipt"] == failure
        if change or delay is None:
            assert len(rows) == attempt
            return
        assert len(rows) == attempt + 1
        successor = rows[-1]
        assert successor["worker"] == row["worker"]
        assert successor["config"] == {**row["config"], "attempt": attempt + 1}
        assert successor["status"] == "waiting"
        assert successor["receipt"]["submission_retry_at"] == now + delay
        now += delay


def test_incomplete_quota_callback_cannot_forget_accepted_task(merge_scan):
    from pyromind_runtime.ports.checkpoint_evaluations import current_eval_claim

    case = merge_scan
    case.scan()
    (row,) = case.rows()
    ledger = case.ledger
    key = row["id"]
    submitted = {"phase": "submitted", "run_id": 1, "task_id": 42}
    ledger.record(key, submitted)
    claim = ledger.claim_attempt(key, submitted)
    assert claim
    token = current_eval_claim.set((key, claim))
    try:
        ledger.record(
            key,
            {
                "phase": "failed",
                "run_id": 1,
                "script_sha256": "a" * 64,
                "live": False,
                "task_status": "Error",
                "error": "Instance quota exceeded: studio busy",
            },
        )
    finally:
        current_eval_claim.reset(token)
        ledger.release_attempt(key, claim)
    (failed,) = case.rows()
    assert failed["receipt"]["task_id"] == 42
