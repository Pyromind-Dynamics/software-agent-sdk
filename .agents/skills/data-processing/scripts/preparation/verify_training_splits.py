"""Read the Dataset exports and verify their SFT and source identity contracts."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import Formatter
from threading import Lock


try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def regular_file(path: Path) -> Path:
    if path.is_symlink():
        raise ValueError(f"Expected a regular Storage file without symlinks: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Missing required Storage file: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a regular Storage file: {path}")
    if path.resolve(strict=True) != path.absolute():
        raise ValueError(f"Expected a regular Storage file without symlinks: {path}")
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
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path.name} line {number}: invalid JSON: {exc.msg}"
                ) from exc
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


def question_texts(row: dict, fields: dict[str, str]) -> list[str]:
    prompt = row.get(fields.get("user_prompt_field", ""))
    if isinstance(prompt, str) and prompt.strip():
        return [value] if (value := prompt.replace("<image>", "").strip()) else []
    messages = row.get(fields.get("messages_field", "messages"))
    texts = []
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                texts.append(
                    "\n".join(
                        value
                        for block in content
                        if isinstance(block, dict)
                        and block.get("type") == "text"
                        and isinstance(
                            value := block.get("value", block.get("text")), str
                        )
                    )
                )
    else:
        for field in (
            fields.get("user_prompt_field"),
            "user_prompt",
            "question",
            "prompt",
            "text",
            "input",
        ):
            if field and isinstance(value := row.get(field), str) and value.strip():
                texts.append(value)
                break
    return [text for value in texts if (text := value.replace("<image>", "").strip())]


def input_context(
    row: dict,
    fields: dict[str, str],
    *,
    infer: bool = False,
    normalize_images: bool = False,
) -> list:
    """Canonical model context, excluding only the final supervised response."""
    messages = row.get(fields.get("messages_field", "messages"))
    mapped_flat = "messages_field" not in fields and any(
        fields.get(role) in row
        for role in (
            "image_field",
            "user_prompt_field",
            "system_prompt_field",
            "assistant_response_field",
        )
        if fields.get(role)
    )
    if isinstance(messages, list) and (
        "messages_field" in fields or not fields or (infer and not mapped_flat)
    ):
        if any(not isinstance(message, dict) for message in messages):
            raise ValueError("Invalid message context")
        context = (
            messages[:-1]
            if messages and messages[-1].get("role") == "assistant"
            else messages
        )
        result = []
        for message in context:
            content = message.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(block.get("value", block.get("text", "")))
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
            if isinstance(content, str):
                text = (
                    content.replace("<image>", "")
                    if normalize_images and message.get("role") == "user"
                    else content
                )
            else:
                text = ""
            if text.strip():
                text = text.strip()
                entry = [message.get("role"), text]
                metadata = {
                    key: message[key]
                    for key in ("name", "tool_calls", "tool_call_id")
                    if key in message
                }
                if metadata:
                    entry.append(metadata)
                result.append(entry)
        return result
    result = []
    for role, candidates in (
        ("system", ("system_prompt", "system")),
        ("user", ("user_prompt", "question", "prompt", "text", "input")),
    ):
        field = fields.get(role + "_prompt_field")
        if not field and (infer or not fields):
            field = next(
                (name for name in candidates if isinstance(row.get(name), str)), None
            )
        if field and isinstance(value := row.get(field), str):
            text = (
                value.replace("<image>", "")
                if normalize_images and role == "user"
                else value
            )
            text = text.strip()
            if text:
                result.append([role, text])
    return result


def input_alias(
    shas: list[str], row: dict, fields: dict[str, str], *, infer: bool = False
) -> set[str]:
    context = input_context(row, fields, infer=infer, normalize_images=bool(shas))
    return (
        {"input:" + digest([shas, context])}
        if context or (shas and not infer)
        else set()
    )


def media_aliases(shas: list[str], texts: list[str]) -> set[str]:
    aliases = {"media:" + digest(sorted(shas)), "image_input:" + digest(shas)} | {
        "image:" + sha for sha in shas
    }
    if texts:
        aliases.add("media_text:" + digest([shas, texts]))
    return aliases


class ImageOverlap:
    """Track shared image content independently of duplicate model inputs."""

    def __init__(self) -> None:
        self.seen: dict[str, str] = {}
        self.shared: set[str] = set()

    def observe(self, aliases: set[str], split: str, *, disjoint: bool = False) -> None:
        for alias in aliases:
            if not alias.startswith("image:"):
                continue
            previous = self.seen.setdefault(alias, split)
            if previous != split:
                if disjoint:
                    raise ValueError(f"Image also appears in {previous}")
                self.shared.add(alias)

    def report(self) -> dict:
        if not self.shared:
            return {}
        return {
            "image_overlap": {
                "shared_images": len(self.shared),
                "unique_images": len(self.seen),
                "ratio": len(self.shared) / len(self.seen),
                "warning": (
                    "Scores on shared images may overstate generalization "
                    "to unseen images."
                ),
            }
        }


def project_source_row(row: dict, fields: dict[str, str]) -> dict:
    row = dict(row)
    if image_path_field := fields.get("image_path_field"):
        images = row.get(fields["image_field"])
        if not isinstance(images, list) or not images:
            raise ValueError("Source image field must contain a nonempty list")
        references = []
        for image in images:
            if not isinstance(image, dict) or not isinstance(
                reference := image.get(image_path_field), str
            ):
                raise ValueError(
                    f"Source image items require a string {image_path_field!r} field"
                )
            references.append(reference)
        row[fields["image_field"]] = references
    if template := fields.get("user_prompt_template"):
        field = fields["user_prompt_field"]
        value = row.get(field)
        if not isinstance(value, str):
            raise ValueError(f"Source {field!r} must contain a string prompt")
        row[field] = template.format(value=value)
    return row


def jsonl_source_ids(
    path: Path,
    mount: Path | None,
    fields: dict[str, str] | None = None,
    *,
    strict_fields: bool = False,
) -> dict[str, str]:
    configured = fields or {}
    identities = {}
    seen = set()
    for number, row in enumerate(rows(path), 1):
        # Export column names are only hints when no source mapping was supplied.
        fields = (
            configured
            if strict_fields
            else {role: name for role, name in configured.items() if name in row}
        )
        row = project_source_row(row, fields)
        for role in ("user_prompt_field", "system_prompt_field"):
            if (
                strict_fields
                and role in fields
                and not isinstance(row.get(fields[role]), str)
            ):
                raise ValueError(
                    f"{path.name} line {number}: source {fields[role]!r} "
                    "must contain a string prompt"
                )
        if strict_fields:
            for role in ("image_field", "messages_field"):
                if role in fields and not row.get(fields[role]):
                    raise ValueError(
                        f"{path.name} line {number}: missing source {fields[role]!r}"
                    )
        keys = strings(row, ("id", "task_id", "sample_id", "source_id"))
        texts = strings(row, ("text", "prompt", "user_prompt", "question", "input"))
        prompts = question_texts(row, fields)
        texts.update(prompts)
        aliases = {"id:" + item for item in keys} | {"text:" + item for item in texts}
        images = row.get(fields.get("image_field", "images"), row.get("images"))
        if isinstance(images, dict):
            images = list(images.values())
        if not images:
            _, images = source_message_evidence(
                row.get(fields.get("messages_field", "messages"))
            )
        shas = []
        if isinstance(images, list) and images:
            paths = []
            for image in images:
                try:
                    paths.append(media_path(image, path.parent, mount))
                except (ValueError, FileNotFoundError) as error:
                    if (
                        isinstance(image, str)
                        and not Path(image).is_absolute()
                        and not (path.parent / image).exists()
                    ):
                        raise ValueError(
                            f"Missing relative image in the input manifest: {path}"
                        ) from error
                    raise
            shas = [file_sha(p) for p in paths]
            aliases.update(media_aliases(shas, prompts))
        aliases.update(input_alias(shas, row, fields, infer=True))
        if (
            not shas
            and not input_context(row, fields, infer=True)
            and isinstance(
                answer := row.get(fields.get("assistant_response_field", "")), str
            )
            and answer.strip()
        ):
            aliases.add("supervision:" + digest(answer))
        if not aliases:
            raise ValueError(
                "JSONL sample needs stable identity, source text or images"
            )
        primary = next(
            (
                alias
                for prefix in (
                    "input:",
                    "media_text:",
                    "image_input:",
                    "media:",
                    "supervision:",
                )
                for alias in aliases
                if alias.startswith(prefix)
            ),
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


def selected_source_manifest(source: Path, fields: dict[str, str]) -> Path:
    if source.is_dir() and (selection := fields.get("records_path")):
        selected = source / selection
        if Path(selection).is_absolute() or not selected.resolve().is_relative_to(
            source
        ):
            raise ValueError(
                "Source records_path must stay inside the source directory"
            )
        return regular_file(selected)
    return source


def source_ids(
    source: Path,
    mount: Path | None,
    fields: dict[str, str] | None = None,
    *,
    strict_fields: bool = False,
) -> tuple[str, dict[str, str]]:
    if source.is_dir() and fields and fields.get("records_path"):
        return "record_directory", jsonl_source_ids(
            selected_source_manifest(source, fields),
            mount,
            fields,
            strict_fields=strict_fields,
        )
    if source.is_dir() and (source / "train.jsonl").is_file():
        return "record_directory", jsonl_source_ids(
            source / "train.jsonl", mount, fields, strict_fields=strict_fields
        )
    if source.is_file() and source.suffix.lower() == ".jsonl":
        return "jsonl", jsonl_source_ids(
            source, mount, fields, strict_fields=strict_fields
        )
    if not source.is_dir():
        raise ValueError("Expected an image directory or a JSONL source")
    if strict_fields and next(source.rglob("*.jsonl"), None) is not None:
        raise ValueError(
            "Source directory contains record manifests; select records_path "
            "or pass the training source JSONL instead of an image directory"
        )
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
    # Training storage is often remote. Decode and hash the same bytes in
    # one read for small images. Keep the streaming path for larger files.
    # media_path has already checked the mount and rejected symlinks.
    before = path.stat()
    if not before.st_size:
        raise ValueError(f"Empty image: {path}")
    if before.st_size > 4 * 1024 * 1024:
        with Image.open(path) as image:
            image.load()
        return file_sha(path)
    with path.open("rb") as stream:
        raw = stream.read(before.st_size + 1)
    if len(raw) != before.st_size:
        raise ValueError(f"Image changed during verification: {path}")
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
    after = regular_file(path).stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError(f"Image changed during verification: {path}")
    return hashlib.sha256(raw).hexdigest()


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
    image_field: str = "images",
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
                if role != "assistant":
                    roles.add(role)
            elif kind == "text":
                value = block.get("value", block.get("text"))
                if role == "system" and value == "":
                    continue
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Empty message supervision or prompt")
                placeholders += value.count("<image>")
                roles.add(role)
            else:
                raise ValueError("Unsupported SFT content block")
    if not {"user", "assistant"} <= roles or messages[-1]["role"] != "assistant":
        raise ValueError("Missing user prompt or assistant supervision")
    if require_inline_images and (
        placeholders or (row.get(image_field) and not expected_images)
    ):
        raise ValueError(
            "The Message Train reader requires inline image blocks. "
            "Use the Vision reader for a top-level images column."
        )
    paths = expected_images
    if image_field in row or placeholders:
        images = row.get(image_field)
        if (
            not isinstance(images, list)
            or len(images) != len(expected_images) + placeholders
        ):
            raise ValueError("Message image placeholders do not match top-level images")
        paths = [media_path(item, base, mount) for item in images]
        if expected_images and expected_images != paths:
            raise ValueError("Message images do not match training media order")
    user_texts = question_texts(row, {"messages_field": messages_field})
    shas = [image_sha(path) for path in paths]
    identities = input_alias(shas, row, {"messages_field": messages_field})
    if paths:
        return media_aliases(shas, user_texts) | identities
    keys = strings(row, ("id", "source_id", "sample_id", "task_id"))
    return (
        identities
        | {"id:" + key for key in keys}
        | {"text:" + text for text in user_texts}
    )


def read_training_row(
    row: dict,
    base: Path,
    mount: Path | None,
    image_sha: Callable[[Path], str],
    fields: dict[str, str],
    *,
    message_media: str = "inline",
) -> set[str]:
    if message_media not in {"inline", "top_level"}:
        raise ValueError("message_media must be inline or top_level")
    if not fields or "messages_field" in fields:
        return read_message_row(
            row,
            base,
            mount,
            image_sha,
            messages_field=fields.get("messages_field", "messages"),
            require_inline_images="messages_field" in fields
            and message_media == "inline",
            image_field=fields.get("image_field", "images"),
        )
    for role in (
        "user_prompt_field",
        "assistant_response_field",
        "system_prompt_field",
    ):
        if role != "assistant_response_field" and not fields.get(role):
            continue
        value = row.get(fields[role])
        if not isinstance(value, str) or (
            role == "assistant_response_field" and not value.strip()
        ):
            raise ValueError(f"cannot read {fields[role]}")
    if "image_field" not in fields:
        identities = input_alias([], row, fields)
        return identities or {
            "supervision:" + digest(row[fields["assistant_response_field"]])
        }
    images = row.get(fields["image_field"])
    if not isinstance(images, list) or not images:
        raise ValueError(f"cannot read {fields['image_field']}")
    placeholders = row.get(fields.get("user_prompt_field", ""), "").count("<image>")
    if placeholders and placeholders != len(images):
        raise ValueError("Vision image placeholders do not match training media")
    paths = []
    for index, image in enumerate(images):
        try:
            paths.append(media_path(image, base, mount))
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Image field {fields['image_field']!r} item {index}: {exc}; "
                f"received {type(image).__name__}, expected a local file path string"
            ) from exc
    shas = [image_sha(path) for path in paths]
    prompts = [
        text
        for role, text in input_context(row, fields, normalize_images=True)
        if role == "user"
    ]
    return media_aliases(shas, prompts) | input_alias(shas, row, fields)


def validate_train_fields(fields: dict[str, str]) -> None:
    roles = {
        "messages_field",
        "image_field",
        "user_prompt_field",
        "assistant_response_field",
        "system_prompt_field",
    }
    if not isinstance(fields, dict) or any(
        role not in roles
        or not isinstance(name, str)
        or (
            role in {"messages_field", "image_field", "assistant_response_field"}
            and not name.strip()
        )
        for role, name in fields.items()
    ):
        raise ValueError("Invalid Train reader fields")
    if (
        fields
        and "messages_field" not in fields
        and "assistant_response_field" not in fields
    ):
        raise ValueError(
            "Flat reader requires an answer field. Set "
            "training_data.train_fields.assistant_response_field to the existing "
            "answer column, or use messages_field for message records."
        )


def validate_source_fields(fields: dict[str, str]) -> None:
    roles = {
        "messages_field",
        "image_field",
        "image_path_field",
        "user_prompt_template",
        "records_path",
        "user_prompt_field",
        "system_prompt_field",
        "assistant_response_field",
    }
    if (
        not isinstance(fields, dict)
        or not fields
        or any(
            key not in roles or not isinstance(value, str) or not value.strip()
            for key, value in fields.items()
        )
    ):
        raise ValueError("Invalid source fields: use nonempty field names")
    if "image_path_field" in fields and "image_field" not in fields:
        raise ValueError("Source image_path_field requires image_field")
    if template := fields.get("user_prompt_template"):
        parts = [
            (name, spec, conversion)
            for _, name, spec, conversion in Formatter().parse(template)
            if name is not None
        ]
        if (
            parts != [("value", "", None)]
            or "user_prompt_field" not in fields
            or "messages_field" in fields
        ):
            raise ValueError(
                "Source user_prompt_template requires a flat user_prompt_field "
                "and exactly one {value} placeholder without formatting"
            )


def supervised_answer(row: dict, fields: dict[str, str]) -> str:
    if fields and "messages_field" not in fields:
        value = row.get(fields.get("assistant_response_field", ""))
    else:
        messages = row.get(fields.get("messages_field", "messages"))
        value = (
            messages[-1].get("content")
            if isinstance(messages, list) and messages
            else None
        )
        if isinstance(value, list):
            value = "\n".join(
                block.get("value", block.get("text", ""))
                for block in value
                if isinstance(block, dict) and block.get("type") == "text"
            )
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Supervision requires an explicit answer mapping")
    return value


def mapped_validation_records(
    path: Path, mount: Path | None, source_fields: dict[str, str]
) -> list[tuple[str, str]]:
    result = []
    for row in rows(path):
        projected = project_source_row(row, source_fields)
        answer = supervised_answer(projected, source_fields)
        aliases = read_training_row(
            projected, path.parent, mount, file_sha, source_fields
        )
        result.append(
            (
                record_identity(aliases, projected, source_fields),
                answer,
            )
        )
    return result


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


def check_prepared_coverage(
    source: Path, source_fields: dict[str, str] | None, prepared_count: int
) -> None:
    source = selected_source_manifest(source, source_fields or {})
    if source.is_dir():
        source = source / "train.jsonl"
    if source.suffix.lower() != ".jsonl" or not source.is_file():
        return
    with regular_file(source).open("rb") as stream:
        source_count = sum(1 for line in stream if line.strip())
    if source_count > prepared_count:
        raise ValueError(
            f"Prepared manifest dropped source records (source={source_count}, "
            f"prepared={prepared_count}). Train-only preparation must cover the "
            "entire input. Sample the input separately and remove prepare limits."
        )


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
    source_fields: dict[str, str] | None = None,
    train_only: bool = False,
    allow_train_oversampling: bool = False,
    message_media: str = "inline",
) -> dict:
    if train_only and fixed_validation is not None:
        raise ValueError("Train-only verification cannot take fixed validation")
    fields = train_fields if train_fields is not None else {}
    validate_train_fields(fields)
    source = source.resolve(strict=True)
    output = output.resolve(strict=True)
    if output == source or output.is_relative_to(source):
        raise ValueError("Replay output must be separate from its input")
    if source_fields is not None:
        validate_source_fields(source_fields)
    effective_source_fields = source_fields if source_fields is not None else fields
    if prepared_manifest is None:
        kind, expected = source_ids(
            source,
            mount,
            effective_source_fields,
            strict_fields=source_fields is not None,
        )
    else:
        manifest = regular_file(
            prepared_manifest.parent.resolve(strict=True) / prepared_manifest.name
        )
        if not manifest.is_relative_to(output):
            raise ValueError("Prepared manifest must be inside the recipe output")
        kind, expected = (
            "jsonl",
            jsonl_source_ids(
                manifest,
                mount,
                effective_source_fields,
                strict_fields=source_fields is not None,
            ),
        )
    assigned: dict[str, list[str]] = {"train": []}
    if not train_only:
        assigned["val"] = []
    fingerprints: dict[str, str] = {}
    seen_train: dict[str, str | None] = {}
    seen_val: set[str] = set()
    overlap = ImageOverlap()
    fixed_records: list[tuple[str, str]] | None = None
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
                if source_fields is None:
                    raise ValueError("Fixed train-time validation has changed")
                fixed_records = mapped_validation_records(
                    fixed_validation, mount, source_fields
                )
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
                    row,
                    path.parent,
                    mount,
                    split_image_sha,
                    fields,
                    message_media=message_media,
                )
                overlap.observe(aliases, split)
                media = {a for a in aliases if a.startswith("media:")}
                joint = {
                    expected[a]
                    for a in aliases
                    if a.startswith("input:") and expected.get(a)
                }
                if joint:
                    matches = joint
                elif media:
                    # Question-bearing sources require a joint match; image-only
                    # sources retain their directory/image identity contract.
                    matches = {
                        expected[a]
                        for a in aliases
                        if expected.get(a)
                        and (
                            (
                                a.startswith("media_text:")
                                and (
                                    source_fields is None
                                    or expected[a].startswith("media_text:")
                                )
                            )
                            or (
                                a.startswith("image_input:")
                                and expected[a].startswith("image_input:")
                            )
                            or (a in media and expected[a].startswith("media:"))
                        )
                    }
                else:
                    matches = {
                        expected[a]
                        for a in aliases
                        if expected.get(a)
                        and (
                            source_fields is None
                            or a.startswith("input:")
                            or not expected[a].startswith("input:")
                        )
                    }
                if split == "val" and fixed_validation:
                    if matches.intersection(assigned["train"]):
                        raise ValueError("Fixed validation overlaps with this batch")
                    identity = record_identity(aliases, row, fields)
                    if fixed_records is not None and (
                        number > len(fixed_records)
                        or (identity, supervised_answer(row, fields))
                        != fixed_records[number - 1]
                    ):
                        raise ValueError(
                            "Fixed train-time validation has changed: "
                            "mapped input, label or row order differs"
                        )
                elif len(matches) == 1:
                    identity = matches.pop()
                else:
                    raise ValueError(
                        "Sample does not identify one source record; "
                        f"matched {len(matches)} source identities. "
                        "Check source_fields against the original input, "
                        "train_fields against the export, and preserve image order "
                        "and prompt context. Declare deterministic prompt wrapping "
                        "with source_fields.user_prompt_template using {value}. "
                        "Matching IDs alone is insufficient."
                    )
                if split == "train":
                    if identity in seen_val or (
                        not allow_train_oversampling and identity in seen_train
                    ):
                        raise ValueError(
                            "Sample duplicated across training or validation"
                        )
                    signature = (
                        digest(supervised_answer(row, fields))
                        if allow_train_oversampling
                        else None
                    )
                    if identity in seen_train and seen_train[identity] != signature:
                        raise ValueError(
                            "Conflicting supervision labels for oversampled "
                            "training sample"
                        )
                elif identity in seen_train or identity in seen_val:
                    raise ValueError("Sample duplicated across training or validation")
            except (OSError, ValueError) as exc:
                raise ValueError(f"{path.name} line {number}: {exc}") from exc
            if split == "train":
                seen_train[identity] = signature
            else:
                seen_val.add(identity)
            assigned[split].append(identity)
    if fixed_records is not None and len(assigned.get("val", [])) != len(fixed_records):
        raise ValueError("Fixed train-time validation has changed: row count differs")
    required = set(expected.values()) - {""}
    if train_only and prepared_manifest is not None:
        check_prepared_coverage(source, source_fields, len(required))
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
        f"unconsumed={len(required) - len(set(consumed))}",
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
        **overlap.report(),
    }


def approved_members(
    source: Path,
    approved: Path,
    mount: Path | None = None,
    source_fields: dict[str, str] | None = None,
) -> bool:
    source = source.resolve(strict=True)
    approved = approved.resolve(strict=True)
    if source_fields:
        source = selected_source_manifest(source, source_fields)
        approved = selected_source_manifest(approved, source_fields)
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


def record_identity(aliases: set[str], row: dict, fields: dict[str, str]) -> str:
    """Identify the model input; IDs and answer changes do not hide duplicates."""
    for prefix in ("input:", "media_text:", "media:", "supervision:"):
        values = [value for value in aliases if value.startswith(prefix)]
        if values:
            return values[0]
    prompts = question_texts(row, fields)
    if not prompts:
        raise ValueError("Missing user prompt")
    return "text:" + digest(prompts)


def _ordered_training_rows(path: Path, read: Callable, *, parallel: bool):
    """Keep validation and errors in manifest order, with bounded I/O ahead."""
    if not parallel:
        for row in rows(path):
            yield row, None
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = deque()
        try:
            for row in rows(path):
                pending.append((row, pool.submit(read, row)))
                if len(pending) >= 8:
                    yield pending.popleft()
        except (OSError, ValueError):
            # Deliver any earlier invalid media before a later JSON error.
            yield from pending
            raise
        yield from pending


def verify_existing_splits(
    splits: dict[str, Path],
    mount: Path,
    prompt_field: str = "user_prompt",
    answer_field: str = "gt",
    *,
    train_fields: dict[str, str] | None = None,
    reviewed_fields: dict[str, str] | None = None,
    split_unit: str = "record",
    decode_images: bool = False,
    group_fields: tuple[str, ...] = (),
    message_media: str = "inline",
    allow_train_oversampling: bool = False,
) -> dict:
    """Read existing training inputs without changing files or official splits.

    Always check model inputs. Older plans may also require disjoint images.
    Decoding is explicit so metadata-only checks remain usable without Pillow.
    """
    if "train" not in splits or any(
        name not in {"train", "val", "test"} for name in splits
    ):
        raise ValueError("Provide train and optional val/test splits")
    if split_unit not in {"media", "record"}:
        raise ValueError("split_unit must be media or record")
    if message_media not in {"inline", "top_level"}:
        raise ValueError("message_media must be inline or top_level")
    if any(not isinstance(field, str) or not field.strip() for field in group_fields):
        raise ValueError("group_fields must contain nonempty field names")
    if train_fields is not None:
        validate_train_fields(train_fields)
    mount = mount.resolve(strict=True)
    seen_records: dict[str, tuple[str, int]] = {}
    seen_answers: dict[str, str] = {}
    overlap = ImageOverlap()
    seen_groups: dict[str, str] = {}
    media_fingerprints: dict[str, str] = {}
    summary = {}

    # Coalesce concurrent reads of a shared image. Release the registry
    # lock during remote I/O and keep locks only for in-flight paths.
    registry = Lock()
    in_flight = {}

    def image_sha(path: Path) -> str:
        key = path.relative_to(mount).as_posix()
        with registry:
            if key in media_fingerprints:
                return media_fingerprints[key]
            lock = in_flight.setdefault(key, Lock())
        with lock:
            if key not in media_fingerprints:
                if not decode_images and path.stat().st_size == 0:
                    raise ValueError(f"Empty image: {path}")
                sha = decoded_image_sha(path) if decode_images else file_sha(path)
                with registry:
                    media_fingerprints[key] = sha
                    del in_flight[key]
            return media_fingerprints[key]

    for split, path in splits.items():
        if not path.is_absolute() or not path.is_relative_to(mount):
            raise ValueError(f"{split} requires an absolute Storage path: {path}")
        fingerprint = file_sha(path)
        count = 0
        column_types: dict[tuple[str, ...], str] = {}

        def read(
            row: dict, base: Path = path.parent
        ) -> tuple[dict[str, str], set[str]]:
            fields = train_fields
            if fields is None:
                fields = (
                    {}
                    if "messages" in row
                    else {
                        "user_prompt_field": prompt_field,
                        "assistant_response_field": answer_field,
                        **({"image_field": "images"} if "images" in row else {}),
                    }
                )
            aliases = read_training_row(
                row,
                base,
                mount,
                image_sha,
                fields,
                message_media=message_media,
            )
            return fields, aliases

        parallel = decode_images and (
            train_fields is None
            or "image_field" in train_fields
            or "messages_field" in train_fields
        )
        stream = _ordered_training_rows(path, read, parallel=parallel)
        try:
            for count, (row, future) in enumerate(stream, 1):
                if count == 1:
                    columns = tuple(row)
                for name in columns:
                    check_train_column_types(row.get(name), (name,), column_types)
                fields, aliases = future.result() if future is not None else read(row)
                identity = record_identity(aliases, row, fields)
                if reviewed_fields is not None and reviewed_fields != fields:
                    reviewed = read_training_row(
                        row,
                        path.parent,
                        mount,
                        image_sha,
                        reviewed_fields,
                        message_media=message_media,
                    )
                    if identity != record_identity(
                        reviewed, row, reviewed_fields
                    ) or supervised_answer(row, fields) != supervised_answer(
                        row, reviewed_fields
                    ):
                        raise ValueError(
                            "Reader changes the reviewed model input or supervision"
                        )
                if allow_train_oversampling and split == "train":
                    # Earlier messages are part of record_identity. Compare only
                    # the same supervised target as the Dataset export verifier.
                    signature = digest(supervised_answer(row, fields))
                    if seen_answers.setdefault(identity, signature) != signature:
                        raise ValueError(
                            "Repeated training input has conflicting supervision"
                        )
                previous = seen_records.get(identity)
                if previous is not None and not (
                    allow_train_oversampling and split == previous[0] == "train"
                ):
                    raise ValueError(
                        f"Sample duplicated; also appears in {previous[0]} "
                        f"row {previous[1]}"
                    )
                seen_records[identity] = (split, count)
                if group_fields:
                    values = []
                    for field in group_fields:
                        value = row.get(field)
                        if type(value) not in (str, int) or not str(value).strip():
                            raise ValueError(f"Missing or invalid group field {field}")
                        values.append(str(value).strip())
                    previous_split = seen_groups.setdefault(digest(values), split)
                    if previous_split != split:
                        raise ValueError(f"Group also appears in {previous_split}")
                overlap.observe(aliases, split, disjoint=split_unit == "media")
        except (OSError, ValueError) as exc:
            raise ValueError(f"{split} ({path.name}) row {count or 1}: {exc}") from exc
        finally:
            stream.close()
        if count == 0:
            raise ValueError(f"{split} contains no records: {path}")
        summary[split] = {"file": str(path), "n_records": count, "sha256": fingerprint}
    return {
        "schema_version": 1,
        "split_unit": split_unit,
        "group_fields": list(group_fields),
        "group_count": len(seen_groups),
        "message_media": message_media,
        "image_validation": "decoded" if decode_images else "bytes",
        "unique_images": len(overlap.seen),
        **overlap.report(),
        "media_sha256": digest(sorted(media_fingerprints.items())),
        "train_fields": train_fields,
        "splits": summary,
    }


def _existing_splits_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Verify existing training inputs without editing them"
    )
    parser.add_argument("--train", type=Path, required=True)
    for split in ("val", "test"):
        parser.add_argument(f"--{split}", type=Path)
    parser.add_argument("--mount-root", type=Path, default=Path("/workspace"))
    parser.add_argument("--prompt-field", default="user_prompt")
    parser.add_argument("--answer-field", default="gt")
    parser.add_argument("--train-fields", type=json.loads)
    # Accept the old explicit default, but never select image isolation in the CLI.
    parser.add_argument("--split-unit", choices=("record",), help=argparse.SUPPRESS)
    parser.add_argument("--decode-images", action="store_true")
    parser.add_argument("--allow-train-oversampling", action="store_true")
    parser.add_argument("--group-fields", type=json.loads, default=[])
    parser.add_argument(
        "--message-media", choices=("inline", "top_level"), default="inline"
    )
    args = parser.parse_args(sys.argv[2:])
    try:
        report = verify_existing_splits(
            {
                split: path
                for split in ("train", "val", "test")
                if (path := getattr(args, split)) is not None
            },
            args.mount_root,
            args.prompt_field,
            args.answer_field,
            train_fields=args.train_fields,
            allow_train_oversampling=args.allow_train_oversampling,
            decode_images=args.decode_images,
            group_fields=tuple(args.group_fields),
            message_media=args.message_media,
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
    parser.add_argument("--source-fields", type=json.loads)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fixed-validation", type=Path)
    parser.add_argument("--approved-source", type=Path)
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--allow-train-oversampling", action="store_true")
    parser.add_argument("--mount-root", type=Path)
    parser.add_argument("--train-fields", type=json.loads)
    parser.add_argument(
        "--message-media", choices=("inline", "top_level"), default="inline"
    )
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
        source_fields=args.source_fields,
        train_only=args.train_only,
        allow_train_oversampling=args.allow_train_oversampling,
        message_media=args.message_media,
    )
    # Both stored and live replay receipts have a strict, versioned schema.
    if overlap := receipt.pop("image_overlap", None):
        print(json.dumps({"image_overlap": overlap}), file=sys.stderr)
    if args.read_only:
        if args.approved_source:
            receipt["approved_source_member"] = approved_members(
                args.source_batch,
                args.approved_source,
                args.mount_root,
                args.source_fields,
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
