import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import uuid4

import pytest

from pyromind_agent_server.echomind_acquisition_runtime import TracerCollectionStatus
from pyromind_agent_server.echomind_batch_archive import archive_tracer_batch
from pyromind_agent_server.echomind_platform_tracer_batches import (
    PlatformTracerBatchControl,
)
from pyromind_agent_server.echomind_sandbox_storage import SandboxEvaluationStorage
from pyromind_runtime.domain.batch_schedule import BatchReceipt
from pyromind_runtime.ports.batch_schedule import BatchScheduleBlocked
from tests.pyromind_runtime.test_project_storage import storage_setup as storage_setup


@pytest.fixture
def batch_control_setup(storage_setup):
    mount, client, binding, _ = storage_setup
    conversation = uuid4().hex
    storage = SandboxEvaluationStorage(
        client=client,
        binding=binding,
        write_prefixes=(f"/workspace/.pyromind-agent/{conversation}/project-batches",),
    )
    status = Mock(
        return_value=TracerCollectionStatus(batch_mode=True, current_batch_index=3)
    )
    control = PlatformTracerBatchControl(
        storage=storage,
        project_id=binding.project_id,
        owner_user_id=binding.owner_user_id,
        conversation_id=conversation,
        tracer_resource_id="em-test",
        status=status,
    )
    source = mount / "EchoMind/em-test/data/spans/2"
    (source / "media").mkdir(parents=True)
    (source / "media/photo.jpg").write_bytes(b"image")
    (source / "spans_test.parquet").write_bytes(b"sealed-data")
    (source / "batch.json").write_text(
        json.dumps(
            {
                "index": 2,
                "state": "ready",
                "collected": 5,
                "ready_at": "2026-11-18T11:30:00Z",
                "buffer_size": 5,
            }
        )
    )
    current = source.parent / "3"
    current.mkdir()
    (current / "batch.json").write_bytes(b'{"index":3,"state":"collecting"}')
    receipt = BatchReceipt(
        batch_id="batch-00000002",
        batch_index=2,
        tracer_resource_id="em-test",
        release_id=str(uuid4()),
        created_at=datetime(2026, 11, 18, 11, 31, tzinfo=UTC),
    )

    def archive():
        archive_tracer_batch(
            storage,
            tracer_resource_id="em-test",
            batch_index=2,
            archive_directory=control.archive_directory(receipt),
            sealed_before=receipt.created_at,
        )

    directory = mount / control.archive_directory(receipt).removeprefix("/workspace/")
    return control, receipt, source, directory, archive, status


def test_claim_and_archived_release_are_idempotent(batch_control_setup):
    control, receipt, source, directory, archive, _ = batch_control_setup
    current = (source.parent / "3/batch.json").read_bytes()
    (source / "batch.json").chmod(0o640)
    original = (source / "batch.json").stat()
    control.claim(receipt)
    replaced = (source / "batch.json").stat()
    assert (replaced.st_mode, replaced.st_uid, replaced.st_gid) == (
        original.st_mode,
        original.st_uid,
        original.st_gid,
    )
    claimed = (source / "batch.json").read_bytes()
    metadata = json.loads(claimed)
    assert metadata["state"] == "in_training" and metadata["collected"] == 5
    assert metadata["ready_at"] == "2026-11-18T11:30:00Z"
    assert metadata["pyromind_claim"]["project_id"] == control.project_id
    control.claim(receipt)
    assert (source / "batch.json").read_bytes() == claimed
    assert control.release_archived(receipt, archive)
    assert not source.exists()
    manifest = (directory / "manifest.json").read_bytes()
    assert control.release_archived(receipt, archive)
    assert (directory / "manifest.json").read_bytes() == manifest
    assert (directory / "batch/media/photo.jpg").read_bytes() == b"image"
    assert (source.parent / "3/batch.json").read_bytes() == current


def test_current_batch_is_archived_but_never_released(batch_control_setup):
    control, receipt, source, directory, archive, status = batch_control_setup
    status.return_value = TracerCollectionStatus(batch_mode=True, current_batch_index=2)
    control.claim(receipt)
    claimed = (source / "batch.json").read_bytes()
    assert not control.release_archived(receipt, archive)
    assert directory.is_dir() and source.is_dir()
    assert (source / "batch.json").read_bytes() == claimed


@pytest.mark.parametrize("problem", ["collecting", "unknown_claim", "empty", "link"])
def test_claim_preserves_batches_without_verified_ready_ownership(
    batch_control_setup, problem
):
    control, receipt, source, _, _, _ = batch_control_setup
    meta = source / "batch.json"
    payload = json.loads(meta.read_bytes())
    if problem == "collecting":
        payload["state"] = "collecting"
    elif problem == "unknown_claim":
        payload["state"] = "in_training"
    elif problem == "empty":
        (source / "spans_test.parquet").write_bytes(b"")
    else:
        meta.unlink()
        meta.symlink_to(source.parent / "3/batch.json")
    if problem != "link":
        meta.write_text(json.dumps(payload))
    before = meta.read_bytes()
    with pytest.raises(BatchScheduleBlocked, match="claim could not be verified"):
        control.claim(receipt)
    assert meta.read_bytes() == before


@pytest.mark.parametrize(
    "problem",
    ["missing_archive", "source_changed", "archive_changed", "link", "identity"],
)
def test_release_rechecks_archive_and_source_before_deleting(
    batch_control_setup, problem
):
    control, receipt, source, directory, archive, _ = batch_control_setup
    control.claim(receipt)
    if problem != "missing_archive":
        archive()
    if problem == "source_changed":
        (source / "spans_test.parquet").write_bytes(b"new-unarchived-data")
    elif problem == "archive_changed":
        (directory / "batch/media/photo.jpg").write_bytes(b"corrupt")
    elif problem == "link":
        (source / "media/linked").symlink_to(source.parent / "3")
    elif problem == "identity":
        manifest = json.loads((directory / "manifest.json").read_bytes())
        manifest["tracer_resource_id"] = "another-tracer"
        (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BatchScheduleBlocked, match="release could not be verified"):
        control.release_archived(receipt, lambda: None)
    assert source.is_dir() and (source / "spans_test.parquet").is_file()


def test_competing_claims_do_not_take_over_the_same_batch(batch_control_setup):
    control, receipt, source, _, _, _ = batch_control_setup
    other = receipt.model_copy(update={"release_id": str(uuid4())})

    def claim(candidate):
        try:
            control.claim(candidate)
        except BatchScheduleBlocked:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(claim, [receipt, other]))
    assert sum(results) == 1
    winner, loser = (receipt, other) if results[0] else (other, receipt)
    control.claim(winner)
    with pytest.raises(BatchScheduleBlocked):
        control.claim(loser)
    metadata = json.loads((source / "batch.json").read_bytes())
    assert metadata["pyromind_claim"]["release_id"] == winner.release_id


def test_release_recovers_after_rename_and_partial_cleanup(batch_control_setup):
    control, receipt, source, directory, archive, _ = batch_control_setup
    control.claim(receipt)
    archive()
    identity = json.loads((source / "batch.json").read_bytes())["pyromind_claim"]
    token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    tombstone = source.with_name(f".project-releasing-2-{token}")
    source.rename(tombstone)
    (tombstone / "batch.json").unlink()
    resumed = PlatformTracerBatchControl(
        storage=control.storage,
        project_id=control.project_id,
        owner_user_id=control.owner_user_id,
        conversation_id=control.conversation,
        tracer_resource_id=control.tracer_resource_id,
        status=control.status,
    )
    assert resumed.release_archived(receipt, archive)
    assert not source.exists() and not tombstone.exists()
    assert (directory / "batch/batch.json").is_file()


@pytest.mark.parametrize("scope", ["owner", "project", "tracer"])
def test_control_does_not_cross_owner_project_or_tracer(batch_control_setup, scope):
    control, receipt, source, _, _, _ = batch_control_setup
    if scope == "tracer":
        with pytest.raises(BatchScheduleBlocked, match="another Tracer"):
            control.claim(receipt.model_copy(update={"tracer_resource_id": "em-other"}))
    else:
        with pytest.raises(BatchScheduleBlocked, match="owner's bound Storage"):
            PlatformTracerBatchControl(
                storage=control.storage,
                project_id=str(uuid4()) if scope == "project" else control.project_id,
                owner_user_id="other" if scope == "owner" else control.owner_user_id,
                conversation_id=control.conversation,
                tracer_resource_id=control.tracer_resource_id,
                status=control.status,
            )
    assert json.loads((source / "batch.json").read_bytes())["state"] == "ready"
