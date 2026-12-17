"""Read-only training input checks shared by planning and SFT submission."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from pyromind_common.platform.paths import to_storage_api_path


VERIFIER = Path(__file__).with_name("_training_verifier.py")
if not VERIFIER.is_file():
    _root = vars(sys).get("_MEIPASS") or Path(__file__).resolve().parents[3]
    VERIFIER = (
        Path(_root)
        / ".agents/skills/data-processing/scripts/preparation/verify_training_splits.py"
    )


def normalized_collator(value: str | None) -> str | None:
    if value is None or value.strip() in ("", "train.sft_collator:make_collate_fn"):
        return None
    return value.strip()


class TrainingDataSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    splits: dict[str, str] = Field(
        description="Files read by the training reader. When validation is only "
        "used by checkpoint Watch, keep the training_validation resource input "
        "but omit val here."
    )
    train_fields: dict[str, str]
    # Preserve previously approved image isolation without offering it to planners.
    split_unit: SkipJsonSchema[Literal["record", "media"]] = "record"
    allow_train_oversampling: bool = Field(
        default=False,
        exclude_if=lambda value: not value,
        description=(
            "Permit repeated training records for reviewed oversampling; "
            "validation and test remain unique and isolated."
        ),
    )
    group_fields: tuple[str, ...] = Field(
        default=(),
        exclude_if=lambda value: not value,
        description="Optional scalar business IDs for grouping across splits. "
        "Do not include image lists.",
    )
    message_media: Literal["inline", "top_level"] = Field(
        default="inline", exclude_if=lambda value: value == "inline"
    )
    collator_entry: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("group_fields")
    @classmethod
    def validate_groups(cls, fields: tuple[str, ...]) -> tuple[str, ...]:
        if any(not field.strip() for field in fields) or len(set(fields)) != len(
            fields
        ):
            raise ValueError("Use unique nonempty group field names")
        return fields

    @field_validator("collator_entry")
    @classmethod
    def normalize_collator(cls, value: str | None) -> str | None:
        return normalized_collator(value)

    @model_validator(mode="after")
    def validate_media_reader(self) -> TrainingDataSpec:
        if self.message_media == "top_level" and (
            not self.collator_entry or "messages_field" not in self.train_fields
        ):
            raise ValueError(
                "Top-level message media requires an explicit custom collator"
            )
        return self

    @field_validator("splits")
    @classmethod
    def validate_splits(cls, paths: dict[str, str]) -> dict[str, str]:
        if "train" not in paths or set(paths) - {"train", "val", "test"}:
            raise ValueError("Provide train and optional val/test files")
        for path in paths.values():
            to_storage_api_path(path)
        return paths

    @field_validator("train_fields")
    @classmethod
    def validate_fields(cls, fields: dict[str, str]) -> dict[str, str]:
        runpy.run_path(str(VERIFIER))["validate_train_fields"](fields)
        fields = {
            role: name
            for role, name in fields.items()
            if role not in {"user_prompt_field", "system_prompt_field"} or name.strip()
        }
        if not fields:
            raise ValueError("Specify the actual training reader fields")
        return fields

    def mounted_splits(self, mount: str) -> dict[str, Path]:
        return {
            split: Path(mount) / to_storage_api_path(path).lstrip("/")
            for split, path in self.splits.items()
        }

    def verification_command(self, mount: str) -> list[str]:
        arguments = ["-I", "-c", VERIFIER.read_text(), "existing-splits"]
        for split, path in self.mounted_splits(mount).items():
            arguments.extend(["--" + split, str(path)])
        if self.allow_train_oversampling:
            arguments.append("--allow-train-oversampling")
        return [
            *arguments,
            "--mount-root",
            mount,
            "--train-fields",
            json.dumps(self.train_fields),
            "--split-unit",
            self.split_unit,
            "--decode-images",
            "--group-fields",
            json.dumps(self.group_fields),
            "--message-media",
            self.message_media,
        ]


def verify_training_data(spec: TrainingDataSpec, mount: str) -> dict:
    return runpy.run_path(str(VERIFIER))["verify_existing_splits"](
        spec.mounted_splits(mount),
        Path(mount),
        train_fields=spec.train_fields,
        split_unit=spec.split_unit,
        decode_images=True,
        group_fields=spec.group_fields,
        message_media=spec.message_media,
        allow_train_oversampling=spec.allow_train_oversampling,
    )
