"""Read replay evidence from an already registered development workspace."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
from contextlib import suppress
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any
from uuid import uuid4

import httpx

from harness_adapter.pi_adapter.actor_workspace import (
    ActorStartupUnconfirmed,
    ActorWorkspace,
    _transient,
)
from harness_adapter.pi_adapter.sandbox_workspace import RemoteSandboxWorkspace
from pyromind_common.platform.dataset_replay import (
    MAX_DECODE_BYTES,
    MAX_DECODE_IMAGES,
    DatasetReplayPaths,
)
from pyromind_common.platform.pcb_collection import pcb_selection_command
from pyromind_common.platform.sample_batch import (
    sample_batch_command,
    sampled_source_path,
)
from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.domain.storage_paths import to_storage_api_path
from pyromind_runtime.ports.storage import (
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


_MAX_READ_BYTES = 8 * 1024 * 1024
# The Actor retains 256 KiB of command output. Each encoded page fits in it.
_PAGE_BYTES = 128 * 1024
_MAX_ENTRIES = 10_000
_MAX_LIST_BYTES = 60 * 1024
_MAX_VERIFICATION_BYTES = 4 * MAX_DECODE_BYTES // 3 + MAX_DECODE_IMAGES * 8192
_INSPECT_PATH = """
import base64, hashlib, json, os, stat, sys
action, path = sys.argv[1:3]
fd = os.open("/", os.O_DIRECTORY)
try:
    for part in path.strip("/").split("/"):
        child = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        os.close(fd)
        fd = child
    attrs = os.fstat(fd)
    if action == "list":
        if not stat.S_ISDIR(attrs.st_mode):
            sys.exit(2)
        names = []
        with os.scandir(fd) as entries:
            for index, entry in enumerate(entries):
                if index >= int(sys.argv[3]):
                    sys.exit(2)
                if entry.is_file(follow_symlinks=False) or entry.is_dir(
                    follow_symlinks=False
                ):
                    names.append(entry.name)
        result = json.dumps(names, separators=(",", ":"))
        if len(result) > int(sys.argv[4]):
            sys.exit(2)
        print(result)
    else:
        limit = int(sys.argv[3])
        if not stat.S_ISREG(attrs.st_mode) or attrs.st_size > limit:
            sys.exit(2)
        if action == "page":
            offset, length = map(int, sys.argv[4:6])
            print(base64.b64encode(os.pread(fd, length, offset)).decode("ascii"))
            sys.exit(0)
        digest, size = hashlib.sha256(), 0
        with os.fdopen(fd, "rb", closefd=False) as file:
            while chunk := file.read(min(1024 * 1024, limit + 1 - size)):
                size += len(chunk)
                if size > limit:
                    sys.exit(2)
                digest.update(chunk)
        if size != attrs.st_size:
            sys.exit(2)
        print(digest.hexdigest())
except FileNotFoundError:
    sys.exit(44)
finally:
    os.close(fd)
"""


@dataclass(frozen=True)
class RecordedActorReplayReader:
    """Use the conversation mount and server-owned verifier on any remote backend."""

    workspace: RemoteSandboxWorkspace
    max_read_bytes: int = _MAX_READ_BYTES
    timeout: float = 30

    def _mounted(self, path: str) -> PurePosixPath:
        mounted = PurePosixPath(self.workspace.storage_path + to_storage_api_path(path))
        if mounted.is_relative_to(
            PurePosixPath(self.workspace.storage_path) / ".pyromind-agent"
        ) and not mounted.is_relative_to(self.workspace.working_dir):
            raise ValueError("Replay paths must belong to the source conversation")
        return mounted

    def _artifact_path(self, path: str) -> PurePosixPath:
        mounted = self._mounted(path)
        if not mounted.is_relative_to(self.workspace.working_dir):
            raise ValueError("Replay assets must belong to the source conversation")
        return mounted

    def _inspect(self, action: str, mounted: PurePosixPath, *limits: int) -> str:
        command = shlex.join(
            ["python3", "-I", "-c", _INSPECT_PATH, action, str(mounted)]
            + [str(limit) for limit in limits]
        )
        retried = False
        while True:
            try:
                result = self.workspace.execute_command(command, timeout=self.timeout)
                break
            except (ActorStartupUnconfirmed, RuntimeError) as exc:
                raise EvaluationStorageUnavailableError(
                    "Replay workspace read could not be confirmed"
                ) from exc
            except (httpx.HTTPError, TimeoutError) as exc:
                recoverable = (
                    isinstance(exc, TimeoutError)
                    or _transient(exc)
                    or (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code == 404
                        and exc.request.method == "GET"
                        and re.fullmatch(r".*/exec/[0-9a-f]{32}", exc.request.url.path)
                        is not None
                    )
                )
                if retried or not recoverable:
                    raise EvaluationStorageUnavailableError(
                        "Replay workspace is unavailable"
                    ) from exc
                retried = True
        if result.exit_code == 44:
            raise EvaluationStorageMissingError("Replay evidence is missing")
        if result.exit_code:
            raise EvaluationStorageUnavailableError("Replay evidence is unreadable")
        return result.stdout.strip()

    def list(self, prefix: str) -> set[str]:
        output = self._inspect(
            "list", self._artifact_path(prefix), _MAX_ENTRIES, _MAX_LIST_BYTES
        )
        try:
            if len(output) > _MAX_LIST_BYTES:
                raise ValueError
            names = json.loads(output)
            if (
                not isinstance(names, list)
                or len(names) > _MAX_ENTRIES
                or any(
                    not isinstance(name, str)
                    or name in {"", ".", ".."}
                    or "/" in name
                    or "\\" in name
                    for name in names
                )
            ):
                raise ValueError
        except ValueError as exc:
            raise EvaluationStorageUnavailableError(
                "Invalid Actor directory listing"
            ) from exc
        return set(names)

    def file_sha256(self, path: str) -> str:
        return self._inspect("read", self._mounted(path), self.max_read_bytes)

    def read_mounted_file(self, path: str) -> bytes:
        """Read from the writer's mount, where file bytes and sizes agree."""
        return self._read_mounted_bytes(self._artifact_path(path), self.max_read_bytes)

    def _read_mounted_bytes(self, mounted: PurePosixPath, limit: int) -> bytes:
        data = bytearray()
        while True:
            encoded = self._inspect("page", mounted, limit, len(data), _PAGE_BYTES)
            part = base64.b64decode(encoded, validate=True)
            if len(part) > _PAGE_BYTES or len(data) + len(part) > limit:
                raise EvaluationStorageUnavailableError(
                    "Workspace file exceeds the read limit"
                )
            data.extend(part)
            if len(part) < _PAGE_BYTES:
                break
        if len(data) >= _PAGE_BYTES:
            digest = self._inspect("read", mounted, limit)
            if hashlib.sha256(data).hexdigest() != digest:
                raise EvaluationStorageUnavailableError(
                    "Workspace file changed while reading"
                )
        return bytes(data)

    def read(self, path: str) -> bytes:
        mounted = self._artifact_path(path)
        if not isinstance(self.workspace, ActorWorkspace):
            return self._read_mounted_bytes(mounted, self.max_read_bytes)
        digest = self._inspect("read", mounted, self.max_read_bytes)
        content: bytes | None = None
        try:
            content = self.workspace.transport.read_file(
                str(mounted), max_bytes=self.max_read_bytes
            )
        except httpx.HTTPError as exc:
            if (
                isinstance(exc, httpx.HTTPStatusError)
                and exc.response.status_code == 404
            ):
                raise EvaluationStorageMissingError(
                    "Replay evidence is missing"
                ) from exc
            if not _transient(exc):
                raise EvaluationStorageUnavailableError(
                    "Replay workspace is unavailable"
                ) from exc
        except TimeoutError:
            pass
        except ValueError as exc:
            raise EvaluationStorageUnavailableError(
                "Replay workspace is unavailable"
            ) from exc
        if content is None or hashlib.sha256(content).hexdigest() != digest:
            content = self.read_mounted_file(path)
        if hashlib.sha256(content).hexdigest() != digest:
            raise EvaluationStorageUnavailableError(
                "Replay evidence changed while reading"
            )
        return content

    def materialize_sample_batch(
        self,
        *,
        source_path: str,
        output_root: str,
        offset: int,
        limit: int,
        train_fields: dict[str, str] | None = None,
    ) -> str:
        self._mounted(source_path)
        target = self._artifact_path(output_root)
        batch_root = PurePosixPath(self.workspace.working_dir) / "project-batches"
        if target == batch_root or not target.is_relative_to(batch_root):
            raise ValueError("采集批次必须写入当前 Project 的批次目录。")
        command = sample_batch_command(
            self.workspace.storage_path,
            to_storage_api_path(source_path),
            to_storage_api_path(output_root),
            offset,
            limit,
            train_fields=train_fields,
        )
        try:
            result = self.workspace.execute_command(shlex.join(command), timeout=180)
        except (
            ActorStartupUnconfirmed,
            RuntimeError,
            httpx.HTTPError,
            TimeoutError,
        ) as exc:
            raise EvaluationStorageUnavailableError("采集工作区暂不可用。") from exc
        if result.timeout_occurred:
            raise EvaluationStorageUnavailableError("准备采集批次超时。")
        if result.exit_code or len(result.stdout) > 8192:
            raise EvaluationStorageUnavailableError(
                "准备采集批次失败，请检查 Storage。"
            )
        return sampled_source_path(
            result.stdout, source_path=source_path, output_root=output_root
        )

    def select_pcb_groups(
        self, image_directory: str, validation_uri: str, offset: int
    ) -> list[dict[str, Any]]:
        raw, heldout = (
            to_storage_api_path(p) for p in (image_directory, validation_uri)
        )
        if offset < 0 or not all(p.startswith("/datasets/") for p in (raw, heldout)):
            raise ValueError(
                "PCB selection requires a datasets directory and fixed Eval file"
            )
        command = pcb_selection_command(
            self.workspace.storage_path, raw, heldout, offset
        )
        try:
            result = self.workspace.execute_command(shlex.join(command), timeout=180)
        except (
            ActorStartupUnconfirmed,
            RuntimeError,
            httpx.HTTPError,
            TimeoutError,
        ) as exc:
            raise EvaluationStorageUnavailableError("PCB 选图工作区不可用") from exc
        if result.timeout_occurred:
            raise EvaluationStorageUnavailableError("PCB 图片分组或评测集校验超时")
        if result.exit_code or "[Actor output truncated]" in result.stdout:
            raise ValueError("所选范围缺少 5 组可用三图，或固定评测集图片无法校验")
        rows = json.loads(result.stdout)
        if not isinstance(rows, list) or len(rows) != 5:
            raise ValueError("PCB selection returned an incomplete page")
        return rows

    def verify_training_data(self, spec: TrainingDataSpec) -> dict:
        for path in spec.splits.values():
            self._mounted(path)
        command = shlex.join(
            [
                "sh",
                "-c",
                'for py in "$PYROMIND_SDK_PYTHON" /workspace/.conda/bin/python '
                "/opt/pyromind/dataflow-venv/bin/python "
                "/opt/pyromind/sdk-venv/bin/python python3; do "
                '[ -n "$py" ] || continue; '
                '"$py" -I -c "from PIL import Image" >/dev/null 2>&1 || continue; '
                'exec "$py" "$@"; done; '
                "echo training_image_decoder_missing >&2; exit 1",
                "verify-training-data",
                *spec.verification_command(self.workspace.storage_path),
            ]
        )
        try:
            result = self.workspace.execute_command(command, timeout=180)
        except (
            ActorStartupUnconfirmed,
            RuntimeError,
            httpx.HTTPError,
            TimeoutError,
        ) as exc:
            raise EvaluationStorageUnavailableError(
                "Training verification could not reach the conversation sandbox"
            ) from exc
        if result.timeout_occurred:
            raise EvaluationStorageUnavailableError(
                "Training data verification timed out"
            )
        if result.exit_code or "[Actor output truncated]" in result.stdout:
            detail = (result.stderr or result.stdout).strip()
            if "training_image_decoder_missing" in detail:
                raise EvaluationStorageUnavailableError(
                    "Pillow is unavailable in the training sandbox"
                )
            raise ValueError(detail[-1500:] or "Training data verification failed")
        try:
            receipt = json.loads(result.stdout)
        except ValueError as exc:
            raise EvaluationStorageUnavailableError(
                "Invalid training verification receipt from sandbox"
            ) from exc
        if (
            not isinstance(receipt, dict)
            or not isinstance(receipt.get("splits"), dict)
            or set(receipt["splits"]) != set(spec.splits)
            or receipt.get("image_validation") != "decoded"
            or receipt.get("train_fields") != spec.train_fields
            or not re.fullmatch("[0-9a-f]{64}", str(receipt.get("media_sha256")))
            or any(
                not isinstance(item, dict)
                or type(item.get("n_records")) is not int
                or item["n_records"] < 1
                or item.get("file") != str(self._mounted(spec.splits[name]))
                or not re.fullmatch("[0-9a-f]{64}", str(item.get("sha256")))
                for name, item in receipt["splits"].items()
            )
        ):
            raise EvaluationStorageUnavailableError(
                "Incomplete training verification receipt from sandbox"
            )
        return receipt

    def verify_splits(self, paths: DatasetReplayPaths) -> tuple[int, str, str]:
        for path in (paths.source_batch, paths.approved_source, paths.fixed_validation):
            if path:
                self._mounted(path)
        if not self._mounted(paths.output_dir).is_relative_to(
            self.workspace.working_dir
        ):
            raise ValueError("Replay output must belong to the source conversation")
        output = (
            PurePosixPath("/tmp") / f"pyromind-dataset-verification-{uuid4().hex}.json"
        )
        verifier = shlex.join(paths.verification_command(self.workspace.storage_path))
        try:
            try:
                result = self.workspace.execute_command(
                    f"umask 077; set -C; {verifier} > {shlex.quote(str(output))}",
                    timeout=180,
                )
            except (
                ActorStartupUnconfirmed,
                RuntimeError,
                httpx.HTTPError,
                TimeoutError,
            ) as exc:
                raise EvaluationStorageUnavailableError(
                    "Replay workspace is unavailable"
                ) from exc
            if result.timeout_occurred:
                raise EvaluationStorageUnavailableError(
                    "Workspace verification timed out"
                )
            if result.exit_code:
                return result.exit_code, "", result.stderr
            content = self._read_mounted_bytes(output, _MAX_VERIFICATION_BYTES)
            return result.exit_code, content.decode("utf-8"), result.stderr
        finally:
            with suppress(
                ActorStartupUnconfirmed,
                RuntimeError,
                httpx.HTTPError,
                TimeoutError,
                ValueError,
            ):
                self.workspace.execute_command(
                    shlex.join(["rm", "-f", "--", str(output)]), timeout=self.timeout
                )
