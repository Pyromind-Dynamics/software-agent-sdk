"""Freeze a selected JSONL range and its media before Tracer collection."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import PurePosixPath
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from pyromind_agent_server.echomind_acquisition import AcquisitionSource
from pyromind_agent_server.echomind_sandbox_storage import SandboxEvaluationStorage
from pyromind_runtime.domain.echomind_resources import MAX_TRACER_BATCH_SIZE
from pyromind_runtime.domain.storage_paths import (
    normalize_workspace_path,
    to_storage_api_path,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
)


_MAX_SOURCE_BYTES = 32 * 1024 * 1024
_MAX_MEDIA_BYTES = 64 * 1024 * 1024


class _Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_path: str
    offset: int = Field(ge=0, le=2**53 - 1, strict=True)
    limit: int = Field(ge=1, le=MAX_TRACER_BATCH_SIZE, strict=True)


class _SnapshotFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(ge=0)


class _Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    selection: _Selection
    records: _SnapshotFile
    media: list[_SnapshotFile]


class _Row(BaseModel):
    model_config = ConfigDict(extra="allow", hide_input_in_errors=True)

    id: str = Field(min_length=1)
    user_prompt: str | None = None
    prompt: str | None = None
    gt: str | dict[str, JsonValue] | list[JsonValue]
    images: list[str] = Field(default_factory=list)

    @field_validator("id", mode="before")
    @classmethod
    def normalize_id(cls, value: object) -> str:
        if (
            isinstance(value, bool)
            or not isinstance(value, (str, int, float))
            or isinstance(value, float)
            and not math.isfinite(value)
        ):
            raise ValueError("JSONL sample id must be a string or a finite number")
        return str(value).strip()

    @model_validator(mode="after")
    def require_input_and_target(self) -> _Row:
        if not self.id.strip() or not (self.user_prompt or self.prompt or "").strip():
            raise ValueError("JSONL samples require an id and a prompt")
        if isinstance(self.gt, str) and not self.gt.strip():
            raise ValueError("JSONL samples require ground truth")
        return self


def _file(path: str, payload: bytes) -> _SnapshotFile:
    return _SnapshotFile(
        path=path, sha256=hashlib.sha256(payload).hexdigest(), size=len(payload)
    )


def _write_immutable(storage: EvaluationStorage, path: str, payload: bytes) -> None:
    target = to_storage_api_path(path)
    try:
        saved = storage.read(target)
    except EvaluationStorageMissingError:
        storage.write(target, payload)
        saved = storage.read(target)
    if saved != payload:
        raise ValueError(f"Collection snapshot differs from its source: {path}")


def _media_path(value: str, parent: PurePosixPath) -> str:
    path = PurePosixPath(value)
    if not value.strip() or ".." in path.parts:
        raise ValueError("Collection media must name a Storage file without '..'")
    return normalize_workspace_path(str(path if path.is_absolute() else parent / path))


def _rewrite_message_image_paths(
    record: dict, parent: PurePosixPath, snapshots: dict[str, str]
) -> None:
    messages = record.get("messages")
    if not snapshots or not isinstance(messages, list):
        return
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") not in (
                "image",
                "image_url",
            ):
                continue
            for field in ("image", "image_url", "value", "path"):
                reference = block.get(field)
                url = reference.get("url") if isinstance(reference, dict) else reference
                if not isinstance(url, str):
                    continue
                try:
                    source = _media_path(url, parent)
                except ValueError:
                    continue
                if target := snapshots.get(source):
                    block[field] = (
                        {**reference, "url": target}
                        if isinstance(reference, dict)
                        else target
                    )


class _MediaSnapshot:
    def __init__(self, storage: EvaluationStorage, root: PurePosixPath) -> None:
        self.storage = storage
        self.root = root
        self.sources: dict[str, str] = {}
        self.files: dict[str, _SnapshotFile] = {}

    def prepare(self, sources: list[str]) -> None:
        if isinstance(self.storage, SandboxEvaluationStorage):
            results = self.storage.copy_snapshot_media(sources, str(self.root))
            if set(results) != set(sources):
                raise ValueError("Collection media snapshot is incomplete")
            for source, result in results.items():
                entry = _SnapshotFile.model_validate(result)
                if PurePosixPath(entry.path).parent != self.root:
                    raise ValueError("Collection media is outside the snapshot")
                self.sources[source] = entry.path
                self.files[entry.path] = entry
            return
        for source in sources:
            self.copy(source)

    def copy(self, source: str) -> str:
        if source in self.sources:
            return self.sources[source]
        payload = self.storage.read(to_storage_api_path(source))
        if not payload or len(payload) > _MAX_MEDIA_BYTES:
            raise ValueError("Collection media is empty or exceeds the size limit")
        digest = hashlib.sha256(payload).hexdigest()
        suffix = PurePosixPath(source).suffix.lower()
        target = str(self.root / f"{digest}{suffix}")
        _write_immutable(self.storage, target, payload)
        self.sources[source] = target
        self.files[target] = _file(target, payload)
        return target


def _source(root: PurePosixPath) -> AcquisitionSource:
    path = str(root / "train.jsonl")
    return AcquisitionSource(
        train_uri=path,
        val_uri=path,
        image_root=str(root / "images"),
        input_format="labeled_jsonl",
    )


def _restore(
    storage: EvaluationStorage,
    manifest: _Manifest,
    selection: _Selection,
    root: PurePosixPath,
) -> AcquisitionSource:
    if manifest.selection != selection or manifest.records.path != str(
        root / "train.jsonl"
    ):
        raise ValueError("Collection snapshot belongs to another source or range")
    for record in manifest.media:
        if PurePosixPath(record.path).parent != root / "images":
            raise ValueError("Collection media is outside the snapshot")
    files = [manifest.records]
    if isinstance(storage, SandboxEvaluationStorage):
        storage.verify_snapshot_media(
            [record.model_dump(mode="json") for record in manifest.media]
        )
    else:
        files.extend(manifest.media)
    for record in files:
        payload = storage.read(to_storage_api_path(record.path))
        if _file(record.path, payload) != record:
            raise ValueError(f"Collection snapshot checksum differs: {record.path}")
    return _source(root)


def prepare_jsonl_collection(
    *,
    storage: EvaluationStorage,
    source_path: str,
    offset: int,
    limit: int,
    directory: str,
) -> AcquisitionSource:
    selection = _Selection(
        source_path=normalize_workspace_path(source_path), offset=offset, limit=limit
    )
    if PurePosixPath(selection.source_path).suffix.lower() != ".jsonl":
        raise ValueError("Tracer collection requires a Storage JSONL file")
    root = PurePosixPath(normalize_workspace_path(directory)) / "source"
    manifest_path = str(root / "manifest.json")
    try:
        manifest = storage.read(to_storage_api_path(manifest_path))
    except EvaluationStorageMissingError:
        pass
    else:
        return _restore(
            storage, _Manifest.model_validate_json(manifest), selection, root
        )

    raw = storage.read(to_storage_api_path(selection.source_path))
    if len(raw) > _MAX_SOURCE_BYTES:
        raise ValueError("Collection source JSONL exceeds the size limit")
    lines = [line for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    selected = lines[offset : offset + limit]
    if len(selected) != limit:
        raise ValueError("Collection source has fewer samples than the selected range")
    rows = [_Row.model_validate_json(line) for line in selected]
    ids = [row.id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Collection sample ids must be unique")
    parent = PurePosixPath(selection.source_path).parent
    prepared = []
    for row in rows:
        gt_image = None
        if isinstance(row.gt, dict) and row.gt.get("type") == "image":
            uri = row.gt.get("uri")
            if not isinstance(uri, str):
                raise ValueError("Image ground truth requires a Storage uri")
            gt_image = _media_path(uri, parent)
        prepared.append((row, [_media_path(p, parent) for p in row.images], gt_image))
    sources = sorted(
        {
            path
            for _, images, gt_image in prepared
            for path in [*images, *([gt_image] if gt_image else [])]
        }
    )
    media = _MediaSnapshot(storage, root / "images")
    media.prepare(sources)
    records = []
    for row, images, gt_image in prepared:
        record = row.model_dump(mode="json", exclude_unset=True)
        snapshots = {path: media.copy(path) for path in images}
        record["images"] = [snapshots[path] for path in images]
        _rewrite_message_image_paths(record, parent, snapshots)
        if gt_image is not None and isinstance(row.gt, dict):
            record["gt"] = {**row.gt, "uri": media.copy(gt_image)}
        records.append(record)
    payload = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records
    ).encode()
    path = str(root / "train.jsonl")
    _write_immutable(storage, path, payload)
    manifest = _Manifest(
        selection=selection,
        records=_file(path, payload),
        media=sorted(media.files.values(), key=lambda entry: entry.path),
    )
    _write_immutable(storage, manifest_path, manifest.model_dump_json().encode())
    return _source(root)
