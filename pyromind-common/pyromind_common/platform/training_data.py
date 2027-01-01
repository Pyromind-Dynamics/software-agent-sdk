"""Read-only training input checks shared by planning and submission."""

from __future__ import annotations

import argparse
import json
import math
import re
import runpy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from pyromind_common.platform.paths import (
    WORKSPACE_ROOT,
    from_storage_api_path,
    platform_skills_root,
    to_storage_api_path,
)


VERIFIER = Path(__file__).with_name("_training_verifier.py")
if not VERIFIER.is_file():
    VERIFIER = (
        platform_skills_root()
        / "data-processing/scripts/preparation/verify_training_splits.py"
    )


def inspect_training_model(
    model_path: str, *, mount: str = WORKSPACE_ROOT
) -> dict[str, object]:
    """Inspect an approved local HF base without loading weights or model code.

    Template locations are hints. Only the offline processor check at submission
    determines whether the model can render the training conversations.
    """
    root = Path(mount).resolve(strict=True)
    path = (root / to_storage_api_path(model_path).lstrip("/")).resolve()
    if not path.is_relative_to(root) or path == root or not path.is_dir():
        raise ValueError("Expected a mounted model directory")

    def size(name: str) -> int:
        file = (path / name).resolve()
        if not file.is_relative_to(root):
            raise ValueError("Model asset outside the training mount")
        return file.stat().st_size if file.is_file() else 0

    def metadata(name: str) -> dict:
        if not 0 < size(name) <= 16 * 1024 * 1024:
            raise ValueError(f"Missing, empty or oversized model metadata: {name}")
        data = json.loads((path / name).read_bytes())
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object in {name}")
        return data

    config = metadata("config.json")
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type.strip():
        raise ValueError("Missing model_type in config.json")
    for base in ("model.safetensors", "pytorch_model.bin"):
        if size(base):
            names = [base]
            break
        index = base + ".index.json"
        if size(index):
            shards = metadata(index).get("weight_map")
            if (
                not isinstance(shards, dict)
                or not shards
                or any(
                    not isinstance(name, str)
                    or Path(name).name != name
                    or not name.endswith(Path(base).suffix)
                    for name in shards.values()
                )
            ):
                raise ValueError(f"Invalid weight_map in {index}")
            names = sorted(set(shards.values()))
            break
    else:
        raise ValueError("No supported base weights or shard index")
    weights = {name: size(name) for name in names}
    if not all(weights.values()):
        raise ValueError("Missing or empty model weight shard")

    templates = [
        name for name in ("chat_template.jinja", "chat_template.json") if size(name)
    ]
    if not templates and size("tokenizer_config.json"):
        if metadata("tokenizer_config.json").get("chat_template"):
            templates.append("tokenizer_config.json")
    return {
        "model_path": from_storage_api_path(model_path),
        "model_type": model_type,
        "architectures": config.get("architectures", []),
        "weight_files": len(weights),
        "weight_bytes": sum(weights.values()),
        "template_sources": templates,
    }


def check_grpo_epoch(
    *,
    train_rows: int,
    batch_size: int,
    grad_accum: int,
    data_parallel: int,
    num_generations: int,
) -> dict[str, int | None]:
    """Check one epoch when a GRPO generation batch spans one update.

    Count prompt rows after filtering. A partial group can be dropped or
    padded by the sampler, so do not convert it to a positive max_steps.
    This does not change the approved batch or assume a sampler policy.
    """
    for name, value in (
        ("train_rows", train_rows),
        ("batch_size", batch_size),
        ("grad_accum", grad_accum),
        ("data_parallel", data_parallel),
        ("num_generations", num_generations),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    completions = batch_size * grad_accum * data_parallel
    prompts, remainder = divmod(completions, num_generations)
    if remainder:
        raise ValueError("GRPO generation batch must be divisible by num_generations")
    full, tail = divmod(train_rows, prompts)
    return {
        "prompts_per_update": prompts,
        "full_updates": full,
        "tail_prompts": tail,
        "exact_updates_per_epoch": None if tail else full,
    }


def estimate_sft_schedule(
    *,
    train_rows: int,
    batch_size: int,
    grad_accum: int,
    data_parallel: int,
    num_epochs: int | float,
    train_max_samples: int = 0,
    max_steps: int | None = None,
    save_steps: int | None = None,
    target_checkpoints: int | None = None,
) -> dict[str, int]:
    """Estimate unpacked SFT updates with partial batches retained each epoch.

    Use the final reader row count and data-parallel replica count, not the
    number of images or the total number of devices in a sharded model.
    The dataset node's train_max_samples caps rows (zero means all).
    Only supply max_steps for a trainer that supports an explicit step limit.
    The trainer and its actual save manifest remain authoritative.
    """
    for name, value in (
        ("train_rows", train_rows),
        ("batch_size", batch_size),
        ("grad_accum", grad_accum),
        ("data_parallel", data_parallel),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (
        type(num_epochs) not in (int, float)
        or not math.isfinite(num_epochs)
        or num_epochs <= 0
    ):
        raise ValueError("num_epochs must be finite and positive")
    if type(train_max_samples) is not int or train_max_samples < 0:
        raise ValueError("train_max_samples must be a nonnegative integer")
    if train_max_samples:
        train_rows = min(train_rows, train_max_samples)
    if max_steps is not None and type(max_steps) is not int:
        raise ValueError("max_steps must be an integer")
    if save_steps is not None and (type(save_steps) is not int or save_steps < 1):
        raise ValueError("save_steps must be a positive integer")
    if target_checkpoints is not None and (
        type(target_checkpoints) is not int or target_checkpoints < 1
    ):
        raise ValueError("target_checkpoints must be a positive integer")

    batch = batch_size * grad_accum * data_parallel
    per_epoch = (train_rows + batch - 1) // batch
    total = (
        max_steps
        if max_steps is not None and max_steps > 0
        else math.ceil(per_epoch * num_epochs)
    )
    result = {
        "effective_batch_size": batch,
        "updates_per_epoch": per_epoch,
        "total_updates": total,
    }
    # A chosen evaluation budget is advisory. Preserve an explicit cadence.
    if save_steps is None and target_checkpoints is not None:
        save_steps = (total + target_checkpoints - 1) // target_checkpoints
    if save_steps is not None:
        periodic, remainder = divmod(total, save_steps)
        result.update(
            save_steps=save_steps,
            periodic_saves=periodic,
            updates_after_last_interval=remainder,
            checkpoints_if_final_saved=periodic + int(remainder > 0),
        )
    return result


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
        fields = {
            role: name
            for role, name in fields.items()
            if role not in {"user_prompt_field", "system_prompt_field"} or name.strip()
        }
        if not fields:
            raise ValueError("Specify the actual training reader fields")
        if "messages_field" not in fields and (
            "user_prompt_field" in fields or "image_field" in fields
        ):
            fields.setdefault("assistant_response_field", "gt")
        runpy.run_path(str(VERIFIER))["validate_train_fields"](fields)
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


def verify_training_data(
    spec: TrainingDataSpec,
    mount: str,
    *,
    reviewed_fields: dict[str, str] | None = None,
) -> dict:
    return runpy.run_path(str(VERIFIER))["verify_existing_splits"](
        spec.mounted_splits(mount),
        Path(mount),
        train_fields=spec.train_fields,
        reviewed_fields=reviewed_fields,
        split_unit=spec.split_unit,
        decode_images=True,
        group_fields=spec.group_fields,
        message_media=spec.message_media,
        allow_train_oversampling=spec.allow_train_oversampling,
    )


def check_base_cache(
    models: list[str], *, mount: str = WORKSPACE_ROOT
) -> dict[str, dict]:
    """Probe named catalog entries only. Never enumerate the shared model tree."""
    # Canonical mounted model paths and catalog IDs name the same entry.
    # Strip only this exact prefix before validation. Never resolve user paths.
    ids = list(
        dict.fromkeys(name.removeprefix("/workspace/models/") for name in models)
    )
    if not 1 <= len(ids) <= 12 or any(
        not re.fullmatch(
            r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}/"
            r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}",
            name,
        )
        for name in ids
    ):
        raise ValueError("Provide 1 to 12 distinct provider/model IDs")
    root = Path(mount).resolve(strict=True)

    def probe(name: str) -> dict:
        path = root / "models" / name
        try:
            if path.resolve() != path:
                return {"status": "unverified"}
            if not path.is_dir():
                return {"status": "not_found"}
            info = inspect_training_model(f"/workspace/models/{name}", mount=mount)
            return {"status": "weights_present", **info}
        except (OSError, ValueError, RuntimeError):
            return {"status": "unverified"}

    with ThreadPoolExecutor(max_workers=min(len(ids), 4)) as pool:
        return dict(zip(ids, pool.map(probe, ids), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-bases",
        nargs="+",
        required=True,
        metavar="PROVIDER/MODEL",
        help="Also accepts /workspace/models/PROVIDER/MODEL. Results use catalog IDs.",
    )
    args = parser.parse_args()
    print(json.dumps(check_base_cache(args.check_bases)))
