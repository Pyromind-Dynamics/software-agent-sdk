import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from harness_adapter.pi_adapter.checkpoint_gate import checkpoint_gate
from pyromind_common.platform.evaluation_dataset_loader import (
    echomind_read_runner_config,
)
from pyromind_common.platform.evaluation_html import InvalidEvaluationHtml
from pyromind_common.platform.evaluation_jobs import stage_report_assets
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)


SCOPE = dict(owner="u", conversation="c", project="p", route="east")


def register(db, step, attempt=1, **extra):
    checkpoint = f"/workspace/ck-{step}"
    config = dict(
        checkpoint=checkpoint,
        step=step,
        attempt=attempt,
        model_path=f"{checkpoint}/merged",
        sample_data="x",
        **extra,
    )
    return db.register(
        **SCOPE,
        training_run="train",
        node="evaluation",
        kind="checkpoint",
        checkpoint=checkpoint,
        step=step,
        attempt=attempt,
        config=config,
    )[0]


def test_gate_survives_restart_pilot_failure_and_explicit_repair(tmp_path):
    db = CheckpointEvaluations(tmp_path)
    pilot = register(db, 132)
    db.record(pilot, dict(phase="submitted", run_id=1, script_sha256="a" * 64))
    follower = register(db, 66)
    db = CheckpointEvaluations(tmp_path)
    rows = db.attempts(**SCOPE)
    assert checkpoint_gate(rows, rows[1]).waiting_for == pilot
    db.record(pilot, dict(phase="failed", script_sha256="a" * 64))
    rows = db.attempts(**SCOPE)
    assert rows[0]["receipt"]["run_id"] == 1
    assert checkpoint_gate(rows, rows[1]).reason == "checkpoint_script_repair_required"
    retry = register(db, 132, 2)
    rows = db.attempts(**SCOPE)
    assert not checkpoint_gate(rows, rows[-1]).waiting_for
    assert checkpoint_gate(rows, rows[1]).waiting_for == retry
    receipt = dict(
        phase="waiting_report",
        run_id=2,
        script_sha256="b" * 64,
        dataset_sha256="c" * 64,
        expected_sample_ids_sha256="ids",
        scoring_verified=True,
    )
    db.record(retry, receipt)
    rows = db.attempts(**SCOPE)
    assert not checkpoint_gate(rows, rows[1]).script
    db.record(retry, {**receipt, "verified_sample_ids_sha256": "ids"})
    rows = db.attempts(**SCOPE)
    gate = checkpoint_gate(rows, rows[1])
    assert gate.script == "b" * 64 and gate.dataset == "c" * 64
    db.record(follower, dict(phase="submitted", run_id=3))
    db.record(follower, dict(phase="waiting_submission", pilot_attempt_id=pilot))
    assert db.attempts(**SCOPE)[1]["receipt"]["run_id"] == 3


def test_gate_isolates_criteria_and_requires_execution_evidence(tmp_path):
    db = CheckpointEvaluations(tmp_path)
    first = register(db, 1)
    register(db, 2)
    register(db, 3, rubric="other")
    register(db, 4, inference_mode="external", model="a")
    register(db, 5, inference_mode="external", model="b")
    proof = dict(phase="report_ready", run_id=5, script_sha256="a" * 64)
    db.record(first, proof)
    rows = db.attempts(**SCOPE)
    assert checkpoint_gate(rows, rows[1]).waiting_for == first
    for row in rows[2:]:
        gate = checkpoint_gate(rows, row)
        assert not gate.script and not gate.waiting_for
    rows[0]["receipt"].update(
        verified_execution={"step": 1}, aggregate_metrics={"accuracy": 0}
    )
    assert checkpoint_gate(rows, rows[1]).script == "a" * 64
    rows[0]["receipt"]["result_validation_failed"] = True
    assert not checkpoint_gate(rows, rows[1]).script


def test_runner_unwraps_uploaded_descriptor_preserving_mapping(tmp_path):
    descriptor = {
        "dataset_path": "/workspace/val.jsonl",
        "dataset_mapping": {"id_field": "sid"},
        "generation": {"limit": 0},
    }
    (tmp_path / "upload.json").write_text(json.dumps(descriptor))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"sample_data": "upload.json"}))
    assert echomind_read_runner_config(config)["sample_data"] == descriptor
    (tmp_path / "upload.json").write_text(json.dumps({"id": "1", "path": "input.png"}))
    assert echomind_read_runner_config(config)["sample_data"] == {
        "dataset": {"path": "upload.json"}
    }


def test_relative_assets_are_scoped_to_the_record_and_deduplicated():
    asset = "../../images/p.png"
    run = "/workspace/evaluations/output/runs/8"
    records = [
        dict(path=f"{run}/{name}/atif/sub/s.json", atif={"image": asset})
        for name in ("one", "two", "one")
    ]
    copy = Mock(side_effect=lambda files: set(files))
    mapping, missing = stage_report_assets(
        Mock(), Mock(), 8, "/evaluations/reports/run-8", records, copy_assets=copy
    )
    assert not missing and len(set(mapping.values())) == 2
    assert all(".." not in path for path in mapping.values())
    assert set(copy.call_args.args[0]) == {
        f"/evaluations/output/runs/8/{name}/images/p.png" for name in ("one", "two")
    }


@pytest.mark.parametrize(
    "target",
    [
        "data/private.png",
        "evaluations/output/runs/9/secret.jpg",
        "../workspace/data/ok.png",
    ],
)
def test_relative_asset_outside_bound_images_never_reaches_copy_or_download(target):
    storage = Mock()
    storage.read.return_value = b'{"id": 1,"images":["ok.png"]}'
    copy, client = Mock(), Mock()
    records = [
        dict(
            path="/workspace/evaluations/output/runs/8/atif/s.json",
            atif={"image": "../../../../../" + target},
        )
    ]
    with pytest.raises(InvalidEvaluationHtml, match="sample 1"):
        stage_report_assets(
            client,
            storage,
            8,
            "/evaluations/reports/run-8",
            records,
            sample_data="/workspace/data/val.jsonl",
            copy_assets=copy,
        )
    copy.assert_not_called()
    client.evaluations.read_asset.assert_not_called()


def test_manual_and_monitor_claims_conflict_only_on_the_same_attempt(tmp_path):
    db = CheckpointEvaluations(tmp_path)
    keys = [register(db, step) for step in range(1, 14)]
    db.record(keys[0], dict(phase="submitted", run_id=1))
    db.record(keys[1], dict(phase="creating_run", job_id=2))
    assert db.claim_attempt(keys[0], {}) is None
    with ThreadPoolExecutor(max_workers=8) as pool:
        manual = [pool.submit(db.claim_attempt, key, None) for key in keys[2:]]
        monitor = [pool.submit(db.claim_attempt, key, {}) for key in keys[2:]]
    for key, left, right in zip(keys[2:], manual, monitor, strict=True):
        assert bool(left.result()) != bool(right.result())
        assert db.claim_attempt(key, None) is None
        lease = left.result() or right.result()
        assert lease
        db.release_attempt(key, lease)
    assert db.claim_attempt(keys[0], dict(phase="submitted", run_id=1))
    assert db.claim_attempt(keys[1], dict(phase="creating_run", job_id=2))
