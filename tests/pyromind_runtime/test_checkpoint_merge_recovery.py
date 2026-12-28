import json
from datetime import UTC, datetime, timedelta
from threading import Barrier, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from harness_adapter.checkpoint_merge import (
    prepare_checkpoint_adapter,
    refresh_checkpoint_adapters,
)
from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_common.platform.evaluation_jobs import digest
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
    from harness_adapter import checkpoint_merge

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
