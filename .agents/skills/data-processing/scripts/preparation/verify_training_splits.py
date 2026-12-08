"""Read the Dataset exports and verify their SFT and source identity contracts."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path


try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def regular_file(path: Path) -> Path:
    if path.resolve() != path.absolute():
        raise ValueError("Expected a regular Storage file without symlinks")
    if not path.exists():
        raise ValueError(f"Missing required Storage file: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a regular Storage file: {path}")
    return path


def file_sha(path: Path) -> str:
    path = regular_file(path)
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def rows(path: Path):
    with regular_file(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path.name} line {number}: expected object")
            yield row


def media_path(value: object, base: Path, mount: Path | None) -> Path:
    if not isinstance(value, str) or not value or "://" in value:
        raise ValueError("Expected a local Storage media path")
    path = Path(value)
    if mount is None:
        mount = next(
            (
                Path(m)
                for m in ("/target-workspace", "/workspace")
                if base.is_relative_to(m)
            ),
            None,
        )
    if mount:
        for alias in ("/target-workspace", "/workspace"):
            if path.is_relative_to(alias):
                path = mount / path.relative_to(alias)
                break
        if not (base / path).resolve().is_relative_to(mount):
            raise ValueError("Media resolves outside Storage")
    resolved = regular_file(base / path)
    return resolved


def media_identity(paths: list[Path]) -> str:
    return digest(sorted(file_sha(path) for path in paths))


def strings(row: dict, fields: tuple[str, ...]) -> set[str]:
    return {
        str(value)
        for field in fields
        if isinstance((value := row.get(field)), (str, int)) and str(value).strip()
    }


def message_image_reference(
    block: dict, *, require_inline_images: bool = False
) -> object:
    kind = block["type"]
    if require_inline_images:
        value = block.get(kind)
        if not value:
            raise ValueError(
                f"The Message Train reader requires an {kind} field "
                "on each image block."
            )
    else:
        value = block.get("value", block.get("image_url", block.get("image")))
        if value is None and kind == "image":
            value = block.get("path")
    return value.get("url") if isinstance(value, dict) else value


def source_message_evidence(messages: object) -> tuple[set[str], list[object]]:
    texts: set[str] = set()
    images: list[object] = []
    if not isinstance(messages, list):
        return texts, images
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        from_user = message.get("role") == "user"
        if isinstance(content, str) and from_user:
            texts.add(content)
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind in ("image", "image_url"):
                images.append(message_image_reference(block))
            if kind == "text" and from_user:
                value = block.get("value", block.get("text"))
                if isinstance(value, str) and value.strip():
                    texts.add(value)
    return texts, images


def jsonl_source_ids(path: Path, mount: Path | None) -> dict[str, str]:
    identities = {}
    seen = set()
    for row in rows(path):
        keys = strings(row, ("id", "task_id", "sample_id", "source_id"))
        texts = strings(row, ("text", "prompt", "user_prompt", "question", "input"))
        message_texts, message_images = source_message_evidence(row.get("messages"))
        texts.update(message_texts)
        aliases = {"id:" + item for item in keys} | {"text:" + item for item in texts}
        images = row.get("images")
        if isinstance(images, dict):
            images = list(images.values())
        if not images:
            images = message_images
        if isinstance(images, list) and images:
            paths = []
            for image in images:
                try:
                    paths.append(media_path(image, path.parent, mount))
                except ValueError as error:
                    if (
                        isinstance(image, str)
                        and not Path(image).is_absolute()
                        and str(error).startswith("Missing required Storage file:")
                    ):
                        raise ValueError(
                            f"Missing relative image in the input manifest: {path}"
                        ) from error
                    raise
            aliases.add("media:" + media_identity(paths))
        if not aliases:
            raise ValueError(
                "JSONL sample needs stable identity, source text or images"
            )
        primary = next(
            (key for key in aliases if key.startswith("media:")),
            digest([sorted(keys), sorted(texts)]),
        )
        if primary in seen:
            raise ValueError("Duplicate source sample")
        seen.add(primary)
        for alias in aliases:
            if alias in identities and identities[alias] != primary:
                identities[alias] = ""
            else:
                identities[alias] = primary
    return identities


def source_ids(source: Path, mount: Path | None) -> tuple[str, dict[str, str]]:
    if source.is_dir() and (source / "train.jsonl").is_file():
        return "record_directory", jsonl_source_ids(source / "train.jsonl", mount)
    if source.is_file() and source.suffix.lower() == ".jsonl":
        return "jsonl", jsonl_source_ids(source, mount)
    if not source.is_dir():
        raise ValueError("Expected an image directory or a JSONL source")
    groups: dict[Path, list[Path]] = {}
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
            groups.setdefault(
                path.parent if path.parent != source else path, []
            ).append(path)
    ids = {"media:" + media_identity(paths) for paths in groups.values()}
    if len(ids) != len(groups) or not ids:
        raise ValueError("Image source has empty or ambiguous sample identities")
    return "image_directory", {item: item for item in ids}


def decoded_image_sha(path: Path) -> str:
    if Image is None:
        raise ModuleNotFoundError("Pillow is required to decode training images")
    with Image.open(path) as image:
        image.load()
    return file_sha(path)


class DeferredImages:
    def __init__(self, mount: Path, limits: list[int]):
        self.mount = mount
        self.max_count, self.max_file, self.max_total = limits
        self.media: dict[str, dict[str, str]] = {}
        self.total = 0

    def collect(self, path: Path) -> str:
        relative = regular_file(path).relative_to(self.mount)
        with path.open("rb") as stream:
            raw = stream.read(self.max_file + 1)
        if not raw or len(raw) > self.max_file:
            raise ValueError("Replay image exceeds the file limit")
        sha = hashlib.sha256(raw).hexdigest()
        if sha not in self.media:
            self.total += len(raw)
            if len(self.media) >= self.max_count or self.total > self.max_total:
                raise ValueError("Replay images exceed the batch limit")
            self.media[sha] = {
                "path": relative.as_posix(),
                "data": base64.b64encode(raw).decode("ascii"),
            }
        return sha


def read_message_row(
    row: dict,
    base: Path,
    mount: Path | None,
    image_sha: Callable[[Path], str] = decoded_image_sha,
    *,
    messages_field: str = "messages",
    require_inline_images: bool = False,
) -> set[str]:
    messages = row.get(messages_field)
    if not isinstance(messages, list) or not messages:
        raise ValueError(
            "Missing messages"
            if messages_field == "messages"
            else f"cannot read {messages_field}"
        )
    expected_images = []
    placeholders = 0
    user_texts = set()
    roles = set()
    for item in messages:
        if not isinstance(item, dict) or item.get("role") not in {
            "system",
            "user",
            "assistant",
            "tool",
        }:
            raise ValueError("Invalid message role")
        role = item["role"]
        content = item.get("content")
        blocks = (
            [{"type": "text", "value": content}]
            if isinstance(content, str)
            else content
        )
        if not isinstance(blocks, list) or not blocks:
            raise ValueError("Invalid message content")
        for block in blocks:
            if not isinstance(block, dict):
                raise ValueError("Invalid message block")
            kind = block.get("type")
            if kind in ("image", "image_url"):
                value = message_image_reference(
                    block, require_inline_images=require_inline_images
                )
                expected_images.append(media_path(value, base, mount))
            elif kind == "text":
                value = block.get("value", block.get("text"))
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Empty message supervision or prompt")
                placeholders += value.count("<image>")
                roles.add(role)
                if role == "user":
                    user_texts.add(value)
            else:
                raise ValueError("Unsupported SFT content block")
    if not {"user", "assistant"} <= roles:
        raise ValueError("Missing user prompt or assistant supervision")
    if require_inline_images and (
        placeholders or (row.get("images") and not expected_images)
    ):
        raise ValueError(
            "The Message Train reader requires inline image blocks. "
            "Use the Vision reader for a top-level images column."
        )
    paths = expected_images
    if "images" in row or placeholders:
        images = row.get("images")
        if (
            not isinstance(images, list)
            or len(images) != len(expected_images) + placeholders
        ):
            raise ValueError("Message image placeholders do not match top-level images")
        paths = [media_path(item, base, mount) for item in images]
        if expected_images and expected_images != paths:
            raise ValueError("Message images do not match training media order")
    if paths:
        return {"media:" + digest(sorted(image_sha(path) for path in paths))}
    keys = strings(row, ("id", "source_id", "sample_id", "task_id"))
    return {"id:" + key for key in keys} | {"text:" + text for text in user_texts}


def read_training_row(
    row: dict,
    base: Path,
    mount: Path | None,
    image_sha: Callable[[Path], str],
    fields: dict[str, str],
) -> set[str]:
    if not fields or "messages_field" in fields:
        return read_message_row(
            row,
            base,
            mount,
            image_sha,
            messages_field=fields.get("messages_field", "messages"),
            require_inline_images="messages_field" in fields,
        )
    for role in (
        "user_prompt_field",
        "assistant_response_field",
        "system_prompt_field",
    ):
        if role == "system_prompt_field" and role not in fields:
            continue
        value = row.get(fields[role])
        if not isinstance(value, str) or (
            role != "system_prompt_field" and not value.strip()
        ):
            raise ValueError(f"cannot read {fields[role]}")
    images = row.get(fields["image_field"])
    if not isinstance(images, list) or not images:
        raise ValueError(f"cannot read {fields['image_field']}")
    placeholders = row[fields["user_prompt_field"]].count("<image>")
    if placeholders and placeholders != len(images):
        raise ValueError("Vision image placeholders do not match training media")
    paths = [media_path(image, base, mount) for image in images]
    return {"media:" + digest(sorted(image_sha(path) for path in paths))}


def validate_train_fields(fields: dict[str, str]) -> None:
    roles = {
        "messages_field",
        "image_field",
        "user_prompt_field",
        "assistant_response_field",
        "system_prompt_field",
    }
    if not isinstance(fields, dict) or any(
        role not in roles or not isinstance(name, str) or not name.strip()
        for role, name in fields.items()
    ):
        raise ValueError("Invalid Train reader fields")
    if (
        fields
        and "messages_field" not in fields
        and not {
            "image_field",
            "user_prompt_field",
            "assistant_response_field",
        }
        <= fields.keys()
    ):
        raise ValueError("Vision reader requires image, prompt and answer fields")


def check_train_column_types(
    value: object, path: tuple[str, ...], types: dict[tuple[str, ...], str]
) -> None:
    """Check JSON types before the trainer builds its Arrow table."""
    if value is None:
        return
    kind = "number" if type(value) in (int, float) else type(value).__name__
    previous = types.setdefault(path, kind)
    if previous != kind:
        column = ".".join(path)
        raise ValueError(
            f"Incompatible Train reader types in {column}: {previous} and {kind}"
        )
    if isinstance(value, dict):
        for key, item in value.items():
            check_train_column_types(item, (*path, key), types)
    elif isinstance(value, list):
        for item in value:
            check_train_column_types(item, (*path, "[]"), types)


def verify(
    source: Path,
    output: Path,
    fixed_validation: Path | None,
    mount: Path | None = None,
    image_sha: Callable[[Path], str] = decoded_image_sha,
    *,
    decode_fixed_media: bool = True,
    prepared_manifest: Path | None = None,
    train_fields: dict[str, str] | None = None,
    train_only: bool = False,
) -> dict:
    if train_only and fixed_validation is not None:
        raise ValueError("Train-only verification cannot take fixed validation")
    fields = train_fields if train_fields is not None else {}
    validate_train_fields(fields)
    source = source.resolve(strict=True)
    output = output.resolve(strict=True)
    if output == source or output.is_relative_to(source):
        raise ValueError("Replay output must be separate from its input")
    if prepared_manifest is None:
        kind, expected = source_ids(source, mount)
    else:
        manifest = regular_file(
            prepared_manifest.parent.resolve(strict=True) / prepared_manifest.name
        )
        if not manifest.is_relative_to(output):
            raise ValueError("Prepared manifest must be inside the recipe output")
        kind, expected = "jsonl", jsonl_source_ids(manifest, mount)
    assigned: dict[str, list[str]] = {"train": []}
    if not train_only:
        assigned["val"] = []
    fingerprints: dict[str, str] = {}
    seen: set[str] = set()
    for split in assigned:
        path = output / f"{split}_messages.jsonl"
        if (
            split == "val"
            and fixed_validation is None
            and not path.exists()
            and not path.is_symlink()
        ):
            fingerprints[split] = hashlib.sha256(b"").hexdigest()
            continue
        fingerprints[split] = file_sha(path)
        split_image_sha = image_sha
        if split == "val" and fixed_validation:
            if fingerprints[split] != file_sha(fixed_validation):
                raise ValueError("Fixed train-time validation has changed")
            if not decode_fixed_media:
                split_image_sha = file_sha
        column_types: dict[tuple[str, ...], str] = {}
        for number, row in enumerate(rows(path), 1):
            if number == 1:
                # Dataset.from_list includes all columns present in the first row.
                columns = tuple(row)
            try:
                for name in columns:
                    check_train_column_types(row.get(name), (name,), column_types)
                aliases = read_training_row(
                    row, path.parent, mount, split_image_sha, fields
                )
                matches = {expected[a] for a in aliases if expected.get(a)}
                if split == "val" and fixed_validation:
                    if matches.intersection(assigned["train"]):
                        raise ValueError("Fixed validation overlaps with this batch")
                    identity = digest(sorted(aliases))
                elif len(matches) == 1:
                    identity = matches.pop()
                else:
                    raise ValueError("Sample does not identify one source record")
                if identity in seen:
                    raise ValueError("Sample duplicated across training or validation")
            except (OSError, ValueError) as exc:
                raise ValueError(f"{path.name} line {number}: {exc}") from exc
            seen.add(identity)
            assigned[split].append(identity)
    required = set(expected.values()) - {""}
    validation_rows = assigned.get("val", [])
    if train_only:
        validation_path = output / "val_messages.jsonl"
        if validation_path.exists() or validation_path.is_symlink():
            fingerprints["val"] = file_sha(validation_path)
            if any(rows(validation_path)):
                raise ValueError("Train-only export requires an empty validation split")
    consumed = assigned["train"] + ([] if fixed_validation else validation_rows)
    if not assigned["train"]:
        raise ValueError("Empty training split")
    if train_only and set(consumed) != required:
        raise ValueError("Exported splits do not cover the input batch exactly once")
    print(
        f"PYROMIND_DATASET_COUNTS source={len(required)} retained={len(consumed)} "
        f"train={len(assigned['train'])} val={len(validation_rows)} "
        f"unconsumed={len(required) - len(consumed)}",
        file=sys.stderr,
    )
    return {
        "schema_version": 1,
        "source_kind": kind,
        "source_sha256": digest(sorted(required)),
        "train_identity_sha256": digest(sorted(assigned["train"])),
        "train_sha256": fingerprints["train"],
        "val_sha256": fingerprints.get("val"),
        "train_rows": len(assigned["train"]),
        "val_rows": len(assigned.get("val", [])),
    }


def approved_members(source: Path, approved: Path, mount: Path | None = None) -> bool:
    source = source.resolve(strict=True)
    approved = approved.resolve(strict=True)
    if approved == source:
        return True
    if source.is_file() and approved.is_file():
        if source.suffix != ".jsonl" or approved.suffix != ".jsonl":
            return False
        pending = {digest(row) for row in rows(source)}
        if not pending:
            return False
        for row in rows(approved):
            pending.discard(digest(row))
            if not pending:
                return True
        return False
    if (
        source.is_file()
        and source.suffix.lower() == ".jsonl"
        and approved.is_dir()
        and not (approved / "train.jsonl").is_file()
    ):
        has_rows = False
        try:
            for row in rows(source):
                images = row.get("images")
                if isinstance(images, dict):
                    images = list(images.values())
                if (
                    not isinstance(images, list)
                    or not images
                    or any(
                        not media_path(image, source.parent, mount).is_relative_to(
                            approved
                        )
                        for image in images
                    )
                ):
                    return False
                has_rows = True
        except (OSError, ValueError):
            return False
        return has_rows
    if source.is_dir() and approved.is_dir():
        if (approved / "train.jsonl").is_file() and (source / "train.jsonl").is_file():
            return approved_members(source / "train.jsonl", approved / "train.jsonl")
        if (source / "train.jsonl").is_file():
            return False
        images = [p for p in source.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        return bool(images) and all(
            (candidate := approved / p.relative_to(source)).is_file()
            and file_sha(candidate) == file_sha(p)
            for p in images
        )
    return False


def verify_existing_splits(
    splits: dict[str, Path], mount: Path, prompt_field: str, answer_field: str
) -> dict:
    """Check existing splits in place, using byte identity for cross-split images."""
    mount = mount.resolve(strict=True)
    seen: dict[str, str] = {}
    summary = {}

    @cache
    def image_sha(path: Path) -> str:
        if path.stat().st_size == 0:
            raise ValueError(f"Empty image: {path}")
        return file_sha(path)

    for split, path in splits.items():
        if not path.is_absolute() or not path.is_relative_to(mount):
            raise ValueError(f"{split} requires an absolute Storage path: {path}")
        fingerprint = file_sha(path)
        count = 0
        for count, row in enumerate(rows(path), 1):
            try:
                if "messages" in row:
                    read_message_row(row, path.parent, mount, image_sha)
                elif not all(
                    isinstance(row.get(field), str) and row[field].strip()
                    for field in (prompt_field, answer_field)
                ):
                    raise ValueError(f"Missing {prompt_field} or {answer_field}")
                images = row.get("images", [])
                if not isinstance(images, list):
                    raise ValueError("Expected an images list")
                identities = {
                    "image:" + image_sha(media_path(image, path.parent, mount))
                    for image in images
                }
                identities.update(
                    "id:" + value
                    for value in strings(row, ("id", "source_id", "sample_id"))
                )
                for identity in identities:
                    previous = seen.setdefault(identity, split)
                    if previous != split:
                        raise ValueError(f"Image or ID also appears in {previous}")
            except (OSError, ValueError) as exc:
                raise ValueError(f"{split} ({path.name}) row {count}: {exc}") from exc
        if count == 0:
            raise ValueError(f"{split} contains no records: {path}")
        summary[split] = {"file": str(path), "n_records": count, "sha256": fingerprint}
    return {"schema_version": 1, "splits": summary}


def _existing_splits_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Verify train, validation and test splits without editing them"
    )
    for split in ("train", "val", "test"):
        parser.add_argument(f"--{split}", type=Path, required=True)
    parser.add_argument("--mount-root", type=Path, default=Path("/workspace"))
    parser.add_argument("--prompt-field", default="user_prompt")
    parser.add_argument("--answer-field", default="gt")
    args = parser.parse_args(sys.argv[2:])
    try:
        report = verify_existing_splits(
            {"train": args.train, "val": args.val, "test": args.test},
            args.mount_root,
            args.prompt_field,
            args.answer_field,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset verification failed: {exc}\n")
    print(json.dumps(report, ensure_ascii=False))


def main() -> None:
    if sys.argv[1:2] == ["existing-splits"]:
        _existing_splits_cli()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-batch", type=Path, required=True)
    parser.add_argument("--prepared-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fixed-validation", type=Path)
    parser.add_argument("--approved-source", type=Path)
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--mount-root", type=Path)
    parser.add_argument("--train-fields", type=json.loads)
    parser.add_argument(
        "--defer-image-decode", nargs=3, type=int, metavar=("COUNT", "FILE", "TOTAL")
    )
    args = parser.parse_args()
    if args.train_only and args.fixed_validation:
        parser.error("Train-only verification cannot take --fixed-validation")
    if args.read_only and not args.train_only and not args.approved_source:
        parser.error("Read-only replay verification requires --approved-source")
    deferred = None
    if args.defer_image_decode:
        if (
            not args.read_only
            or not args.mount_root
            or min(args.defer_image_decode) < 1
        ):
            parser.error("Deferred decoding requires read-only mount verification")
        if Image is None:
            deferred = DeferredImages(
                args.mount_root.resolve(strict=True), args.defer_image_decode
            )
    if args.mount_root:
        root = args.mount_root.resolve(strict=True)
        for path in (
            args.source_batch,
            args.prepared_manifest,
            args.output_dir,
            args.fixed_validation,
            args.approved_source,
        ):
            if path and not path.resolve(strict=True).is_relative_to(root):
                raise ValueError("Verification input escaped Storage")
    receipt = verify(
        args.source_batch,
        args.output_dir,
        args.fixed_validation,
        args.mount_root,
        deferred.collect if deferred else decoded_image_sha,
        decode_fixed_media=not args.defer_image_decode,
        prepared_manifest=args.prepared_manifest,
        train_fields=args.train_fields,
        train_only=args.train_only,
    )
    if args.read_only:
        if args.approved_source:
            receipt["approved_source_member"] = approved_members(
                args.source_batch, args.approved_source, args.mount_root
            )
        if deferred and deferred.media:
            receipt["deferred_media"] = deferred.media
        print(json.dumps(receipt, sort_keys=True))
        return
    path = args.output_dir / "verification.json"
    if path.exists() and json.loads(regular_file(path).read_bytes()) == receipt:
        return
    with path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True)


if __name__ == "__main__":
    main()
