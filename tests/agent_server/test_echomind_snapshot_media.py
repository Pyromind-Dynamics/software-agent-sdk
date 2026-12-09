import hashlib
import json
import os
import stat

import pytest

from pyromind_agent_server.echomind_sandbox_storage import SandboxEvaluationStorage
from pyromind_agent_server.echomind_snapshot_media import MAX_SNAPSHOT_MEDIA_BYTES
from pyromind_runtime.ports.storage import EvaluationStorageUnavailableError

from ..pyromind_runtime.test_project_storage import storage_setup as storage_setup


@pytest.fixture
def snapshot_storage(storage_setup):
    mount, client, binding, _ = storage_setup
    prefix = "/workspace/.pyromind-agent/conversation/tracer-batches/selection"
    storage = SandboxEvaluationStorage(
        client=client, binding=binding, write_prefixes=(prefix,)
    )
    (mount / "source").mkdir()
    return mount, client, storage, prefix + "/source/images"


def test_snapshot_media_copies_and_verifies_twenty_four_images_in_one_exec(
    snapshot_storage,
):
    mount, client, storage, directory = snapshot_storage
    sources = []
    for index in range(24):
        (mount / f"source/{index}.JPG").write_bytes(f"image-{index}".encode())
        sources.append(f"/workspace/source/{index}.JPG")
    copied = storage.copy_snapshot_media(sources, directory)
    assert set(copied) == set(sources)
    client.exec_command.assert_called_once()
    client.read_file.assert_not_called()
    client.write_file.assert_not_called()
    command = client.exec_command.call_args.args[1]
    assert len(command[4].encode()) < 128 * 1024
    assert len(json.loads(command[4])["files"]) == 24
    for index, source in enumerate(sources):
        metadata = copied[source]
        digest = hashlib.sha256(f"image-{index}".encode()).hexdigest()
        assert metadata["path"] == directory + f"/{digest}.jpg"
        assert metadata["sha256"] == digest
        assert metadata["size"] == len(f"image-{index}")
        target = mount / metadata["path"].removeprefix("/workspace/")
        assert stat.S_IMODE(target.stat().st_mode) == 0o644
    first = mount / copied[sources[0]]["path"].removeprefix("/workspace/")
    before = first.stat()
    assert storage.copy_snapshot_media(sources, directory) == copied
    assert first.stat().st_ino == before.st_ino
    assert first.stat().st_mtime_ns == before.st_mtime_ns
    (mount / "source/0.JPG").write_bytes(b"source changed after freeze")
    client.exec_command.reset_mock()
    storage.verify_snapshot_media(list(copied.values()))
    client.exec_command.assert_called_once()
    first.write_bytes(b"tampered")
    with pytest.raises(EvaluationStorageUnavailableError, match="verification failed"):
        storage.verify_snapshot_media(list(copied.values()))
    assert first.read_bytes() == b"tampered"


@pytest.mark.parametrize(
    "kind", ["symlink", "parent_symlink", "fifo", "empty", "oversize"]
)
def test_snapshot_media_rejects_unsafe_or_invalid_sources(snapshot_storage, kind):
    mount, _, storage, directory = snapshot_storage
    source = mount / "source/image.jpg"
    if kind == "symlink":
        (mount / "source/real.jpg").write_bytes(b"image")
        source.symlink_to(mount / "source/real.jpg")
    elif kind == "parent_symlink":
        (mount / "real").mkdir()
        (mount / "real/image.jpg").write_bytes(b"image")
        (mount / "source/linked").symlink_to(mount / "real", target_is_directory=True)
        source = mount / "source/linked/image.jpg"
    elif kind == "fifo":
        os.mkfifo(source)
    else:
        with source.open("wb") as output:
            output.truncate(MAX_SNAPSHOT_MEDIA_BYTES + 1 if kind == "oversize" else 0)
    path = "/workspace/" + str(source.relative_to(mount))
    with pytest.raises(EvaluationStorageUnavailableError):
        storage.copy_snapshot_media([path], directory)


def test_snapshot_media_does_not_overwrite_existing_target_or_follow_destination_link(
    snapshot_storage, tmp_path
):
    mount, _, storage, directory = snapshot_storage
    (mount / "source/image.jpg").write_bytes(b"image")
    source = "/workspace/source/image.jpg"
    metadata = storage.copy_snapshot_media([source], directory)[source]
    target = mount / metadata["path"].removeprefix("/workspace/")
    target.write_bytes(b"tampered")
    with pytest.raises(EvaluationStorageUnavailableError):
        storage.copy_snapshot_media([source], directory)
    assert target.read_bytes() == b"tampered"
    target.unlink()
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"outside")
    target.symlink_to(outside)
    with pytest.raises(EvaluationStorageUnavailableError):
        storage.copy_snapshot_media([source], directory)
    assert outside.read_bytes() == b"outside"
    target.unlink()
    target.parent.rmdir()
    target.parent.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(EvaluationStorageUnavailableError):
        storage.copy_snapshot_media([source], directory)
    assert not (tmp_path / target.name).exists()


def test_snapshot_media_rejects_unauthorized_paths_and_oversized_arguments(
    snapshot_storage,
):
    mount, client, storage, directory = snapshot_storage
    (mount / "source/image.jpg").write_bytes(b"image")
    source = "/workspace/source/image.jpg"
    for destination in (
        "/workspace/evaluations/reports/run-1",
        "/workspace/.pyromind-agent/conversation/tracer-batches/other/images",
        "/workspace/../outside",
    ):
        with pytest.raises(EvaluationStorageUnavailableError):
            storage.copy_snapshot_media([source], destination)
    with pytest.raises(EvaluationStorageUnavailableError):
        storage.copy_snapshot_media(["/workspace/../outside"], directory)
    with pytest.raises(EvaluationStorageUnavailableError, match="argument exceeds"):
        storage.copy_snapshot_media(["/workspace/" + "x" * (100 * 1024)], directory)
    with pytest.raises(EvaluationStorageUnavailableError):
        storage.verify_snapshot_media([{"path": source, "sha256": "a" * 64, "size": 5}])
    exact = SandboxEvaluationStorage(
        client=client,
        binding=storage.binding,
        write_paths=(directory + "/.snapshot-media",),
    )
    with pytest.raises(
        EvaluationStorageUnavailableError, match="destination directory"
    ):
        exact.copy_snapshot_media([source], directory)
    readonly = SandboxEvaluationStorage(
        client=client,
        binding=storage.binding,
        write_prefixes=storage.write_prefixes,
        require_writable_mount=False,
    )
    with pytest.raises(EvaluationStorageUnavailableError, match="Read-only"):
        readonly.copy_snapshot_media([source], directory)
    client.exec_command.assert_not_called()
