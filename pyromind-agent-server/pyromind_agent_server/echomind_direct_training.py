"""Verify labeled batch files used directly by a published training reader."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import PurePosixPath

from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.storage_paths import (
    normalize_workspace_path,
    to_storage_api_path,
)
from pyromind_runtime.ports.storage import TrainingDataReader, WorkflowStorageReader


def training_rows(storage: WorkflowStorageReader, path: str) -> list[JsonObject]:
    if PurePosixPath(path).suffix.lower() != ".jsonl":
        raise ValueError("Train needs a JSONL file, not a batch directory")
    rows = []
    for line in (
        storage.read(to_storage_api_path(path)).decode("utf-8-sig").splitlines()
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("confirmed") is False:
            raise ValueError("Invalid or unconfirmed record in training input")
        rows.append(row)
    if not rows:
        raise ValueError("Train needs non-empty input and validation files")
    return rows


def _identities(
    rows: Iterable[JsonObject], path: str, image_field: str
) -> set[tuple[str, str]]:
    identities: set[tuple[str, str]] = set()
    for row in rows:
        if row.get("id") is not None:
            identities.add(("id", str(row["id"])))
        images = row.get(image_field)
        if isinstance(images, list):
            for image in images:
                if isinstance(image, str):
                    uri = str(PurePosixPath(path).parent / image)
                    identities.add(("image", normalize_workspace_path(uri)))
    return identities


def check_fixed_holdout(
    storage: WorkflowStorageReader,
    training: Iterable[JsonObject],
    *,
    train_path: str,
    holdout_path: str,
    image_field: str = "images",
) -> list[JsonObject]:
    holdout = training_rows(storage, holdout_path)
    if _identities(training, train_path, image_field) & _identities(
        holdout, holdout_path, image_field
    ):
        raise ValueError("Training and fixed Eval data share sample IDs or images")
    return holdout


def verify_direct_training(
    storage: WorkflowStorageReader, data: TrainingDataSpec
) -> None:
    train = data.splits["train"]
    fields = data.train_fields
    rows = training_rows(storage, train)
    for i, row in enumerate(rows, 1):
        for role, field in fields.items():
            value = row.get(field)
            if role == "messages_field":
                valid = (
                    isinstance(value, list)
                    and bool(value)
                    and isinstance(value[-1], dict)
                    and value[-1].get("role") == "assistant"
                    and bool(value[-1].get("content"))
                )
            elif role == "image_field":
                valid = (
                    isinstance(value, list)
                    and bool(value)
                    and all(isinstance(v, str) and v.strip() for v in value)
                )
            else:
                valid = isinstance(value, str) and (
                    role == "system_prompt_field" or bool(value.strip())
                )
            if not valid:
                raise ValueError(f"Direct Train row {i} cannot read field {field}")
    check_fixed_holdout(
        storage,
        rows,
        train_path=train,
        holdout_path=data.splits["val"],
        image_field=fields.get("image_field", "images"),
    )
    if isinstance(storage, TrainingDataReader):
        storage.verify_training_data(data)
