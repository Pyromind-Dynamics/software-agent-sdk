"""Control sealed platform Tracer batches through the owner's bound Storage."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from uuid import UUID

from pyromind_agent_server.echomind_acquisition_runtime import TracerCollectionStatus
from pyromind_agent_server.echomind_sandbox_storage import (
    SandboxEvaluationStorage,
    _require_sandbox,
)
from pyromind_runtime.domain.batch_schedule import BatchReceipt
from pyromind_runtime.ports.batch_schedule import BatchScheduleBlocked


_BATCH_SCRIPT = """
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def require(condition):
    if not condition:
        raise ValueError


def safe(path):
    require(path == path.resolve() and root in path.parents)
    return path


def read_json(path):
    safe(path)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as source:
        require(stat.S_ISREG(os.fstat(source.fileno()).st_mode))
        result = json.loads(source.read(8 * 1024 * 1024))
    require(isinstance(result, dict))
    return result


def walk_error(error):
    raise error


def snapshot(directory):
    safe(directory)
    require(directory.is_dir())
    result = {}
    for current, dirs, names in os.walk(
        directory, onerror=walk_error, followlinks=False
    ):
        current = safe(Path(current))
        require(current.stat().st_dev == device)
        for name in dirs:
            safe(current / name)
        for name in names:
            path = safe(current / name)
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(path, flags), "rb") as source:
                info = os.fstat(source.fileno())
                require(stat.S_ISREG(info.st_mode) and info.st_dev == device)
                digest, size = hashlib.sha256(), 0
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
                require(size == info.st_size)
            result[str(path.relative_to(directory))] = {
                "size": size, "sha256": digest.hexdigest()
            }
    return result


def metadata(directory):
    result = read_json(directory / "batch.json")
    require(
        type(result.get("index")) is int and result["index"] == index
        and result.get("state") in ("ready", "in_training")
        and type(result.get("collected")) is int and result["collected"] > 0
    )
    return result


def claim():
    meta = metadata(batch)
    previous = meta.get("pyromind_claim")
    require(previous is None or previous == identity)
    if meta["state"] == "in_training":
        require(previous == identity)
        return
    require(any(
        re.fullmatch(r"spans_[A-Za-z0-9_-]+[.]parquet", path.name)
        and path.is_file() and not path.is_symlink() and path.stat().st_size > 0
        for path in batch.iterdir()
    ))
    now = datetime.now(timezone.utc).isoformat()
    meta.update(state="in_training", claimed_at=now, updated_at=now,
                pyromind_claim=identity)
    original = (batch / "batch.json").stat()
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=batch, delete=False) as target:
            staged = Path(target.name)
            os.fchown(target.fileno(), original.st_uid, original.st_gid)
            os.fchmod(target.fileno(), stat.S_IMODE(original.st_mode))
            target.write(json.dumps(meta).encode())
            target.flush()
            os.fsync(target.fileno())
        os.replace(staged, safe(batch / "batch.json"))
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def release():
    require(index < current and safe(spans / str(current)).is_dir())
    archived = safe(root / archive / "batch")
    files = snapshot(archived)
    require(metadata(archived).get("pyromind_claim") == identity)
    require(read_json(root / archive / "manifest.json") == {
        "version": 1, "tracer_resource_id": tracer,
        "batch_index": index, "files": files,
    })
    require(not (batch.exists() and tombstone.exists()))
    if batch.exists():
        require(metadata(batch).get("pyromind_claim") == identity)
        require(snapshot(batch) == files)
        os.rename(batch, tombstone)
    if tombstone.exists():
        remaining = snapshot(tombstone)
        require(all(files.get(name) == info for name, info in remaining.items()))
        shutil.rmtree(tombstone)


try:
    (
        mount, tracer, raw_index, operation, raw_identity, archive, raw_current
    ) = sys.argv[1:]
    root = Path(mount).resolve(strict=True)
    device = root.stat().st_dev
    identity = json.loads(raw_identity)
    index, current = int(raw_index), int(raw_current)
    data = safe(root / "EchoMind" / tracer / "data")
    spans = safe(data / "spans")
    require(data.stat().st_dev == device and spans.stat().st_dev == device)
    batch = safe(spans / str(index))
    token = hashlib.sha256(raw_identity.encode()).hexdigest()
    tombstone = safe(spans / f".project-releasing-{index}-{token}")
    locks = safe(data / ".project-batch-locks")
    locks.mkdir(exist_ok=True)
    lock = safe(locks / f"{index}.lock")
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    with os.fdopen(os.open(lock, flags, 0o600), "a") as lease:
        require(stat.S_ISREG(os.fstat(lease.fileno()).st_mode))
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if operation == "claim":
            require(index <= current and not tombstone.exists())
            claim()
        else:
            require(operation == "release")
            release()
except (OSError, ValueError, TypeError):
    print("unverified")
else:
    print("verified")
"""


class PlatformTracerBatchControl:
    def __init__(
        self,
        *,
        storage: SandboxEvaluationStorage,
        project_id: str,
        owner_user_id: str,
        conversation_id: str,
        tracer_resource_id: str,
        status: Callable[[], TracerCollectionStatus],
    ) -> None:
        if (
            UUID(storage.binding.project_id) != UUID(project_id)
            or storage.binding.owner_user_id != owner_user_id
            or storage.binding.status != "ready"
            or not storage.require_writable_mount
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", tracer_resource_id)
        ):
            raise BatchScheduleBlocked(
                "Tracer control requires its owner's bound Storage."
            )
        self.storage = storage
        self.project_id = str(UUID(project_id))
        self.owner_user_id = owner_user_id
        self.conversation = UUID(conversation_id).hex
        self.tracer_resource_id = tracer_resource_id
        self.status = status

    def claim(self, receipt: BatchReceipt) -> None:
        self._identity(receipt)
        self._operate(receipt, "claim", self._current())

    def archive_directory(self, receipt: BatchReceipt) -> str:
        self._identity(receipt)
        return (
            f"/workspace/.pyromind-agent/{self.conversation}/project-batches/archives/"
            f"{self.tracer_resource_id}/{receipt.batch_index}"
        )

    def release_archived(
        self, receipt: BatchReceipt, verify_archive: Callable[[], None]
    ) -> bool:
        self._identity(receipt)
        verify_archive()
        current = self._current()
        if receipt.batch_index >= current:
            return False
        self._operate(receipt, "release", current)
        return True

    def _current(self) -> int:
        try:
            status = self.status()
        except Exception:
            raise BatchScheduleBlocked(
                "Tracer batch status could not be verified."
            ) from None
        if not status.batch_mode:
            raise BatchScheduleBlocked("Tracer does not expose the batch lifecycle.")
        return status.current_batch_index

    def _identity(self, receipt: BatchReceipt) -> dict[str, str]:
        if (
            receipt.tracer_resource_id != self.tracer_resource_id
            or receipt.batch_index < 0
        ):
            raise BatchScheduleBlocked("Batch belongs to another Tracer.")
        return {
            "project_id": self.project_id,
            "owner_user_id": self.owner_user_id,
            "release_id": receipt.release_id,
            "batch_id": receipt.batch_id,
        }

    def _operate(self, receipt: BatchReceipt, operation: str, current: int) -> None:
        identity = self._identity(receipt)
        archive = self.archive_directory(receipt).removeprefix("/workspace/")
        config = self.storage.binding.config
        try:
            _require_sandbox(self.storage.client, config)
            response = self.storage.client.exec_command(
                config.sandbox_id,
                [
                    "python3",
                    "-c",
                    _BATCH_SCRIPT,
                    config.mount_root,
                    self.tracer_resource_id,
                    str(receipt.batch_index),
                    operation,
                    json.dumps(identity, sort_keys=True),
                    archive,
                    str(current),
                ],
                timeout=180,
            )
        except Exception:
            raise BatchScheduleBlocked(
                "Tracer batch control is unconfirmed in the bound Storage Sandbox."
            ) from None
        if response.returncode != 0 or response.output.strip() != "verified":
            raise BatchScheduleBlocked(
                f"Tracer batch {operation} could not be verified; preserve the batch."
            )
