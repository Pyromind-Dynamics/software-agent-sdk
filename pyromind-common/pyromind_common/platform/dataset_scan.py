"""Resumable, offline JSONL and image audit for an EchoMind workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from itertools import islice
from pathlib import Path
from time import monotonic
from uuid import uuid4

from PIL import Image, UnidentifiedImageError, __version__ as pillow_version


_IMAGE_BUFFER_LIMIT = 4 * 1024 * 1024


def _stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _images(row: object, field: str | None, root: Path, line: int) -> list[Path]:
    if not isinstance(row, dict):
        raise ValueError(f"Line {line}: expected a JSON object")
    if not field:
        return []
    column, nested, key = field.partition("[].")
    values = row.get(column)
    if nested:
        if not column or not key or not isinstance(values, list):
            raise ValueError(f"Line {line}: expected image records in {field}")
        if any(
            not isinstance(item, dict)
            or item.get("type", "image") != "image"
            or not isinstance(item.get(key), str)
            for item in values
        ):
            raise ValueError(f"Line {line}: expected ordered local images in {field}")
        values = [item[key] for item in values]
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list) or not values:
        raise ValueError(f"Line {line}: expected image path(s) in {field}")
    paths = []
    for value in values:
        if not isinstance(value, str) or not value or "://" in value:
            raise ValueError(f"Line {line}: expected a local image path in {field}")
        path = (root / value).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(
                f"Line {line}: expected a file inside the media root. "
                "Check the resolved image parent against the selected dataset "
                "directory. Do not widen the root to bypass this check."
            )
        paths.append(path)
    return paths


def _publish(target: Path, payload: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        name = Path(temp.name)
        try:
            temp.write(payload)
            temp.close()
            os.replace(name, target)
        finally:
            name.unlink(missing_ok=True)


def _external_media(value: object, root: Path) -> bool:
    # Lexical warning only. Never stat a path supplied by a preview row.
    # _images still resolves symlinks and verifies every selected file.
    if isinstance(value, dict):
        value = value.get("url", value.get("path"))
    if not isinstance(value, str) or not value:
        return False
    if "://" in value:
        return True
    return not Path(os.path.abspath(root / value)).is_relative_to(root)


def _paired_split_candidates(manifests: dict) -> dict:
    """Show compatible schemas without selecting files or guessing media order."""
    train, validation = [], []
    for path, summary in manifests.items():
        pair = summary.get("paired_images")
        if not pair or summary.get("partial") or summary.get("error"):
            continue
        count = summary["media_counts"]["images"][2]
        if pair["nonempty_text_answers"] != count:
            continue
        tokens = set(re.split("[^a-z]+", Path(path).stem.lower()))
        if tokens & {"train", "training", "sft"} and not tokens & {
            "validation",
            "valid",
            "val",
            "dev",
            "eval",
        }:
            if pair["system_prompt"] == "uniform_nonempty":
                train.append(path)
        elif (
            tokens & {"validation", "valid", "val", "dev"}
            and pair["system_prompt"] == "absent"
        ):
            validation.append(path)
    if not train or not validation:
        return {}
    return {
        "paired_split_candidates": {
            "train": train,
            "validation": validation,
            "scope": "Schema only: images[2] and text answer. For --media-field images "
            "--select-images 2 --copy-train-system verify roles, order and split. "
            "A media array is not an images field.",
        }
    }


def preview_training_manifests(root: str | Path) -> dict:
    """Summarize common training and validation manifests, without opening media."""
    base = Path(root).resolve(strict=True)
    if not base.is_dir():
        raise ValueError("Manifest preview expects a dataset directory")
    candidates: list[Path] = []
    directories = [base]
    truncated = False
    for directory in directories:
        try:
            with os.scandir(directory) as files:
                for index, entry in enumerate(files):
                    if index >= 512:
                        truncated = True
                        break
                    if entry.name.startswith(".") or entry.is_symlink():
                        continue
                    path = Path(entry.path)
                    tokens = set(re.split("[^a-z]+", path.stem.lower()))
                    if tokens & {"test", "testset", "holdout"}:
                        continue
                    if directory == base and entry.is_dir(follow_symlinks=False):
                        if tokens & {
                            "images",
                            "image",
                            "media",
                            "assets",
                            "videos",
                            "audio",
                            "checkpoints",
                        }:
                            continue
                        if len(directories) < 33:
                            directories.append(path)
                        else:
                            truncated = True
                    elif (
                        path.suffix.lower() == ".jsonl"
                        and tokens
                        & {
                            "sft",
                            "train",
                            "training",
                            "validation",
                            "valid",
                            "val",
                            "dev",
                            "eval",
                        }
                        and entry.is_file(follow_symlinks=False)
                    ):
                        candidates.append(path.relative_to(base))
        except OSError:
            if directory == base:
                raise
            truncated = True
    files_to_check = sorted(candidates, key=lambda x: (len(x.parts), str(x)))[:24]
    manifests = (
        preview_jsonl_schemas(base, files_to_check, layout=True)
        if files_to_check
        else {}
    )
    result = {
        **_paired_split_candidates(manifests),
        "manifests": manifests,
        "truncated": truncated or len(candidates) > 24,
    }
    if any(
        1 in counts and 2 in counts
        for item in manifests.values()
        for counts in item.get("media_counts", {}).values()
    ):
        result["mixed_image_counts"] = (
            "Check the roles of single and paired rows before staging Init. "
            "For an ordered two-image task with standalone auxiliary templates, "
            "pass TRAIN --validation VAL with --select-images 2 on the original files. "
            "Check paired_images on each complete manifest, even across directories. "
            "For --copy-train-system, train needs uniform_nonempty and validation "
            "should lack system_prompt. Verify matching inputs and image order. "
            "A training prefix shorter than first_paired_row_1based has no pairs. "
            "For a paired smoke test, bind the audited paired train manifest "
            "before applying a sample cap. Keep derived files in the conversation. "
            "For confirmed first-image pixel boxes and a single mounted model, "
            "pass the verified absolute path to --stage-box-init "
            "(e.g. /workspace/models/ORG/MODEL), never the model ID alone."
        )
    return result


def preview_jsonl_schemas(
    root: Path | str,
    files: Sequence[str | Path],
    *,
    rows: int = 8,
    layout: bool = False,
) -> dict[str, dict]:
    """Sample each manifest independently. No row values or media reads."""
    if not 1 <= rows <= 32 or not 1 <= len(files) <= 24:
        raise ValueError("Provide 1–24 manifests and sample 1–32 rows per file")
    base = Path(root).resolve(strict=True)
    result = {}
    for name in files:
        source = Path(name)
        summary: dict = {"sampled": 0}
        result[str(source)] = summary
        try:
            path = (base / source).resolve(strict=True)
            if (
                not path.is_relative_to(base)
                or not path.is_file()
                or path.suffix.lower() != ".jsonl"
            ):
                summary["error"] = "expected_jsonl_inside_root"
                continue
            fields: Counter[str] = Counter()
            arities: dict[str, set[int]] = {}
            media_counts: dict[str, Counter[int]] = {}
            outside: Counter[str] = Counter()
            # Summarize the rows --select-images 2 would retain. An auxiliary
            # template may use a different instruction. Never echo row contents.
            paired_system: str | None = None
            uniform = True
            system_present = False
            text_answers = 0
            with path.open("rb") as stream:
                for _ in range(4096 if layout else rows):
                    if layout and stream.tell() >= 4 * 1024 * 1024:
                        break
                    raw = stream.readline(1_048_577)
                    if not raw:
                        break
                    if len(raw) > 1_048_576:
                        summary["error"] = "oversize_line"
                        break
                    row = json.loads(raw)
                    if not isinstance(row, dict) or not row:
                        summary["error"] = "expected_nonempty_object"
                        break
                    if (
                        len(row) > 128
                        or any(len(k) > 128 for k in row)
                        or len(fields.keys() | row.keys()) > 128
                    ):
                        summary["error"] = "oversize_schema"
                        break
                    summary["sampled"] += 1
                    fields.update(row.keys())
                    images = row.get("images")
                    if layout and isinstance(images, list) and len(images) == 2:
                        summary.setdefault(
                            "first_paired_row_1based", summary["sampled"]
                        )
                        system_present |= "system_prompt" in row
                        instruction = row.get("system_prompt")
                        if not isinstance(instruction, str) or not instruction.strip():
                            uniform = False
                        elif paired_system is None:
                            paired_system = instruction
                        elif instruction != paired_system:
                            uniform = False
                        answer = row.get("answer")
                        if isinstance(answer, str) and answer.strip():
                            text_answers += 1
                    for key, value in row.items():
                        if isinstance(value, list):
                            arities.setdefault(key, set()).add(len(value))
                        if key in {
                            "image",
                            "images",
                            "media",
                            "image_path",
                            "image_paths",
                        }:
                            items = value if isinstance(value, list) else [value]
                            if layout:
                                media_counts.setdefault(key, Counter())[len(items)] += 1
                            if any(_external_media(item, base) for item in items):
                                outside[key] += 1
                if layout:
                    summary["partial"] = bool(stream.read(1)) or "error" in summary
                    summary["media_counts"] = {
                        k: dict(counts) for k, counts in media_counts.items()
                    }
                    if not summary["partial"] and media_counts.get("images", {}).get(2):
                        summary["paired_images"] = {
                            "system_prompt": (
                                "absent"
                                if not system_present
                                else "uniform_nonempty"
                                if uniform
                                else "inconsistent_or_empty"
                            ),
                            "nonempty_text_answers": text_answers,
                        }
            if outside:
                summary["outside_root_rows"] = dict(outside)
            if not summary["sampled"] and "error" not in summary:
                summary["error"] = "empty"
            summary["fields"] = dict(fields)
            summary["array_lengths"] = {k: sorted(v) for k, v in arities.items()}
        except (OSError, RuntimeError):
            summary["error"] = "unreadable"
        except (ValueError, RecursionError):
            summary["error"] = "invalid_json"
    return result


def scan_jsonl(
    source: Path,
    *,
    cache: Path,
    media_field: str | None = None,
    media_root: Path | None = None,
    shard_size: int = 128,
    limit: int | None = None,
    refresh: bool = False,
) -> dict:
    """Audit non-empty JSON objects and optional images. No training approval."""
    if shard_size < 1 or (limit is not None and limit < 1):
        raise ValueError("shard_size and limit must be positive")
    source = source.resolve(strict=True)
    before = _stamp(source)
    root = (media_root or source.parent).resolve(strict=True)
    rules = [1, pillow_version, str(source), str(root), media_field, shard_size]
    directory = cache / hashlib.sha256(json.dumps(rules).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    rows = images = hits = shards = 0
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        while limit is None or rows < limit:
            size = min(shard_size, limit - rows) if limit else shard_size
            lines = list(islice(stream, size))
            if not lines:
                break
            block = hashlib.sha256()
            files = []
            for offset, data in enumerate(lines, rows + 1):
                block.update(data)
                digest.update(data)
                files.extend(_images(json.loads(data), media_field, root, offset))
            stamps = {file: _stamp(file) for file in dict.fromkeys(files)}
            for file, stamp in stamps.items():
                block.update(json.dumps([str(file), stamp]).encode())
            target = directory / f"{shards}.sha256"
            signature = block.digest()
            if (
                not refresh
                and target.is_file()
                and target.stat().st_size == len(signature)
                and target.read_bytes() == signature
            ):
                hits += 1
            else:
                for file in stamps:
                    try:
                        with Image.open(file) as image:
                            image.verify()
                    except (OSError, UnidentifiedImageError, SyntaxError) as error:
                        raise ValueError(
                            f"Invalid image in shard {shards}: {file.name}"
                        ) from error
                if any(_stamp(file) != stamp for file, stamp in stamps.items()):
                    raise ValueError(
                        "Image changed during verification. Resume the scan"
                    )
                if _stamp(source) != before:
                    raise ValueError(
                        "JSONL changed during verification. Resume the scan"
                    )
                _publish(target, signature)
            rows += len(lines)
            images += len(files)
            shards += 1
    if not rows or _stamp(source) != before:
        raise ValueError("Empty or changing JSONL input")
    return {
        "scope": "sample" if limit is not None else "full",
        "rows": rows,
        "image_references": images,
        "shards": shards,
        "reused_shards": hits,
        "scanned_bytes_sha256": digest.hexdigest(),
    }


def _fingerprint(path: Path) -> bytes:
    return _image_details(path)[0]


def _image_details(path: Path) -> tuple[bytes, tuple[int, int]]:
    before = _stamp(path)
    _, _, size, _, _ = before
    with path.open("rb") as stream:
        # Pillow seeks during decoding. Keep those reads off the mount for small files.
        if size <= _IMAGE_BUFFER_LIMIT:
            data = stream.read(size + 1)
            if len(data) != size:
                raise ValueError(f"Image changed during verification: {path.name}")
            digest = hashlib.sha256(data).digest()
            source = BytesIO(data)
        else:
            digest = hashlib.file_digest(stream, "sha256").digest()
            stream.seek(0)
            source = stream
        with Image.open(source) as image:
            image.load()
            size_px = image.size
    if before != _stamp(path):
        raise ValueError(f"Image changed during verification: {path.name}")
    return digest, size_px


def _audit_rows(
    source: Path, stream: Iterable[bytes], field: str, root: Path
) -> Iterator[tuple[int, bytes, dict, list[Path]]]:
    """Overlap remote stat calls, keeping manifest order and the first error."""

    def parse(record: tuple[int, bytes]) -> tuple[int, bytes, dict, list[Path]]:
        line, raw = record
        try:
            row = json.loads(raw)
        except ValueError as error:
            raise ValueError(
                f"{source.name}: invalid JSON at line {line}. Verify the "
                "original input and rebuild derived files at a fresh path. "
                "Do not overwrite or reuse a partial manifest."
            ) from error
        try:
            paths = _images(row, field, root, line)
        except ValueError as error:
            raise ValueError(f"{source.name}: {error}") from error
        return line, raw, row, paths

    records = enumerate(stream, 1)
    # Thread dispatch costs more than cached local path lookups. Sample in
    # order without repeating any rows, using a 0.5 ms per-row threshold.
    started = monotonic()
    yield from map(parse, islice(records, 8))
    if monotonic() - started < 0.004:
        yield from map(parse, records)
        return
    # One small, ordered batch at a time. Do not enqueue a whole dataset.
    with ThreadPoolExecutor(max_workers=4) as pool:
        while batch := list(islice(records, 16)):
            yield from pool.map(parse, batch)


def audit_image_splits(
    train: str | Path,
    validation: str | Path,
    *,
    media_root: str | Path,
    media_field: str,
    prompt_fields: tuple[str, ...],
    validation_media_field: str | None = None,
    check_square_size: bool = False,
) -> dict:
    """Read-only comparison by exact prompt fields and ordered media content.

    Report 1-based line numbers. Do not choose splits, drop rows or certify
    labels. Reuse image reads only inside this call. For an array of image
    objects use the explicit field "media[].url". Both splits must resolve
    inside media_root. No remote media is fetched or inferred.
    """
    if validation_media_field is None:
        validation_media_field = media_field
    if (
        not media_field
        or not validation_media_field
        or not prompt_fields
        or isinstance(prompt_fields, str)
    ):
        raise ValueError("Specify the ordered prompt fields and media field")
    root = Path(media_root).resolve(strict=True)
    sources = [Path(train), Path(validation)]
    versions = [_stamp(path) for path in sources]
    digests: list[bytes] = []
    files: dict[Path, bytes] = {}
    groups = []
    can_select = media_field == validation_media_field and "[]." not in media_field
    paired_system: str | None = None
    uniform_system = True
    validation_has_system = False
    for source, field in zip(
        sources, (media_field, validation_media_field), strict=True
    ):
        entries = []
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for line, raw, row, paths in _audit_rows(source, stream, field, root):
                digest.update(raw)
                for key in prompt_fields:
                    if not isinstance(row.get(key), str):
                        raise ValueError(
                            f"{source.name}: Line {line}: expected prompt string "
                            f"in {key}. Available fields include "
                            f"{sorted(row)[:16]}. Check both manifests independently."
                            " Preserve system prompts when constructing aligned inputs."
                        )
                if can_select:
                    array = row.get(field)
                    if not isinstance(array, list) or not all(
                        isinstance(item, str) for item in array
                    ):
                        can_select = False
                    elif len(array) == 2:
                        if not groups:
                            system = row.get("system_prompt")
                            if not isinstance(system, str) or not system.strip():
                                uniform_system = False
                            elif paired_system is None:
                                paired_system = system
                            elif system != paired_system:
                                uniform_system = False
                        else:
                            validation_has_system |= "system_prompt" in row
                for path in paths:
                    files.setdefault(path, b"")
                entries.append((tuple(row[key] for key in prompt_fields), paths))
        if not entries:
            raise ValueError(f"Empty input: {source.name}")
        groups.append(entries)
        digests.append(digest.digest())

    # Reuse the decoded dimensions for pixel overlays. Never infer the
    # scale from one convenient example, or decode the media twice.
    square_side = None
    # Bound outstanding work on network mounts even for large manifests.
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = iter(files)
        while batch := list(islice(pending, 64)):
            if not check_square_size:
                files.update(zip(batch, pool.map(_fingerprint, batch), strict=True))
                continue
            for path, (digest_bytes, (width, height)) in zip(
                batch, pool.map(_image_details, batch), strict=True
            ):
                if width != height or square_side not in (None, width):
                    raise ValueError("Pixel box Init requires one square image size")
                square_side = width
                files[path] = digest_bytes
    for path, before, expected in zip(sources, versions, digests, strict=True):
        if before != _stamp(path):
            # A mount can finalize metadata after close. Always compare the
            # complete bytes actually parsed, never trust a changed file by size.
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").digest() != expected:
                    raise ValueError(
                        f"{path.name}: JSONL changed during verification. "
                        "Rebuild derived files at a fresh path."
                    )

    result: dict = {
        "unique_paths": len(files),
        "sha256": dict(
            zip(("train", "validation"), (d.hex() for d in digests), strict=True)
        ),
    }
    if square_side is not None:
        result["square_side"] = square_side
    training = set()
    media = set()
    for name, group in zip(("train", "validation"), groups, strict=True):
        keys = [(prompt, tuple(files[p] for p in paths)) for prompt, paths in group]
        result[name] = {
            "rows": len(keys),
            "duplicates": len(keys) - len(set(keys)),
            "media_count_histogram": dict(Counter(len(images) for _, images in keys)),
        }
        for line, (_, paths) in enumerate(group, 1):
            if len(paths) == 2:
                result.setdefault("first_pair", {})[name] = {
                    "line": line,
                    "ordered_media": [
                        {"path": str(path), "sha256": files[path].hex()}
                        for path in paths
                    ],
                }
                break
        if name == "train":
            training = set(keys)
            media = {item for _, images in keys for item in images}
        else:
            overlap = [i for i, key in enumerate(keys, 1) if key in training]
            result.update(
                overlapping_inputs=len(overlap),
                overlapping_inputs_by_image_count=dict(
                    Counter(len(keys[i - 1][1]) for i in overlap)
                ),
                first_validation_lines=overlap[:16],
                shared_media_by_position=dict(
                    Counter(
                        index
                        for _, images in keys
                        for index, image in enumerate(images, 1)
                        if image in media
                    )
                ),
            )
    train_counts = result["train"]["media_count_histogram"]
    validation_counts = result["validation"]["media_count_histogram"]
    if (
        can_select
        and 2 in train_counts
        and 2 in validation_counts
        and (1 in train_counts or 1 in validation_counts)
    ):
        # Counts alone cannot decide whether a single image is an auxiliary
        # template or a real example. Never filter or modify a read-only audit.
        flags = ["--select-images", "2"]
        if uniform_system and paired_system and not validation_has_system:
            flags.append("--copy-train-system")
        result["paired_input_option"] = {
            "when": (
                "Only for ordered two-image inputs with standalone auxiliary "
                "templates. Rerun this split audit with these additional flags "
                "on the original files. Removing only overlapping lines leaves "
                "the other auxiliary rows in both splits."
            ),
            "append_flags": flags,
            "train_rows": train_counts[2],
            "validation_rows": validation_counts[2],
            "overlapping_inputs": result["overlapping_inputs_by_image_count"].get(2, 0),
            "staging": (
                "Read back manifests.train, manifests.validation and mapping. "
                "Use those exact conversation paths. Keep the source dataset "
                "directory unchanged."
            ),
        }
    return result


@dataclass(frozen=True)
class PairedBoxInit:
    """Explicit prediction-only choice for first-image pixel boxes."""

    model_path: str
    gpu_product: str
    reference_field: str

    def stage(self, result: dict, instruction: str) -> dict:
        from pyromind_common.platform.evaluation import stage_prediction_init
        from pyromind_common.platform.evaluation_html import validate_report_fragment

        audit = result["audit"]
        if (
            audit["overlapping_inputs"]
            or audit["shared_media_by_position"]
            or any(audit[name]["duplicates"] for name in ("train", "validation"))
        ):
            raise ValueError("Review duplicate inputs or shared media before Init")
        side = audit["square_side"]
        layout = validate_report_fragment(
            "<h2>双图定位对照</h2>"
            "<p>第一张为待检图，第二张为参考图。"
            f"定位框使用待检图的 {side} × {side} 原图像素坐标。</p>"
            f'<div data-eval="comparison" data-scale="{side}"></div>'
            '<section class="columns">'
            '<div class="panel"><h3>参考标注</h3>'
            '<div data-eval="reference"></div></div>'
            '<div class="panel"><h3>模型预测</h3>'
            '<div data-eval="prediction"></div></div>'
            '</section><div class="panel" data-eval="scores"></div>'
        )
        staged = stage_prediction_init(
            source_path=result["manifests"]["validation"],
            mapping=result["mapping"],
            expected_dataset_sha256=audit["sha256"]["validation"],
            model_path=self.model_path,
            model_source={"type": "storage"},
            task_prompt=instruction,
            gpu_count=1,
            gpu_product=self.gpu_product,
            max_model_len="auto",
            report_reference_field=self.reference_field,
            report_html=layout,
        )
        # Reuse the same template on later Watches without replacing edits.
        with Path("public_data/eval-report-layout.html").open(
            "x", encoding="utf-8"
        ) as f:
            f.write(layout)
        return staged


def prepare_image_splits(
    train: Path,
    validation: Path,
    *,
    media_root: Path,
    media_field: str,
    prompt_fields: tuple[str, ...],
    image_count: int,
    copy_train_system: bool = False,
    validation_count: int | None = None,
    box_init: PairedBoxInit | None = None,
) -> dict:
    """Create fresh, verified manifests for an explicitly chosen image count.

    Only flat image arrays are supported. Do not change labels, prompt text,
    roles, image order or source files. A constant system instruction can be
    copied to absent validation fields only by explicit request.
    """
    if (
        type(image_count) is not int
        or image_count <= 0
        or not media_field
        or "[]." in media_field
    ):
        raise ValueError("Select a positive image count and a flat image array field")
    if validation_count is not None and (
        type(validation_count) is not int or validation_count <= 0
    ):
        raise ValueError("validation_count must be a positive integer")
    root = media_root.resolve(strict=True)
    if box_init:
        if not box_init.model_path.startswith("/workspace/"):
            raise ValueError(
                "--stage-box-init needs the verified absolute mounted model path "
                "(e.g. /workspace/models/ORG/MODEL), not a registry ID. "
                "No split files or workflow were created."
            )
        layout = Path("public_data/eval-report-layout.html")
        if layout.exists() or layout.is_symlink():
            raise ValueError("Reuse the existing report layout in a separate Init")
        if (
            image_count != 2
            or not copy_train_system
            or len(prompt_fields) != 1
            or prompt_fields[0] in ("system_prompt", "id", media_field)
            or not box_init.reference_field.strip()
            or box_init.reference_field
            in (*prompt_fields, media_field, "id", "system_prompt")
            or not box_init.gpu_product.strip()
        ):
            raise ValueError(
                "Expected paired inputs, shared instruction, separate GT, "
                "mounted model and GPU"
            )
    parent = Path.cwd() / "public_data" / "image-splits"
    if parent.resolve() != parent:
        raise ValueError("Expected a conversation-local output directory")
    directory = parent / uuid4().hex
    directory.mkdir(parents=True)
    manifests = {}
    expected = {}
    system = None
    copied = 0
    has_system = False
    uniform_train_system = True
    excluded = {}
    training_ids: set[str] = set()
    for name, source in (("train", train), ("validation", validation)):
        target = directory / (name + ".jsonl")
        before = _stamp(source)
        written = hashlib.sha256()
        ids: set[str] = set()
        skipped: Counter[int] = Counter()
        with source.open("rb") as stream, target.open("xb") as output:
            for line, raw in enumerate(stream, 1):
                row = json.loads(raw)
                if not isinstance(row, dict) or not isinstance(
                    row.get(media_field), list
                ):
                    raise ValueError(
                        f"{source.name}: line {line} needs image array {media_field}"
                    )
                images = row[media_field]
                if not images or not all(
                    isinstance(item, str) and item for item in images
                ):
                    raise ValueError(
                        f"{source.name}: line {line} needs local image paths"
                    )
                if len(images) != image_count:
                    if box_init and len(images) != 1:
                        raise ValueError("Review unexpected media counts before Init")
                    skipped[len(images)] += 1
                    continue
                key = row.get("id")
                if (
                    type(key) not in (str, int)
                    or not str(key).strip()
                    or str(key) in ids
                ):
                    raise ValueError(
                        f"{source.name}: missing or duplicate id at line {line}"
                    )
                ids.add(str(key))
                if (
                    name == "validation"
                    and validation_count is not None
                    and len(ids) > validation_count
                ):
                    continue
                if box_init:
                    if name == "train":
                        training_ids.add(str(key))
                    elif str(key) in training_ids:
                        raise ValueError("Review shared training and validation IDs")
                    gt = row.get(box_init.reference_field)
                    if not isinstance(gt, str) or not gt.strip():
                        raise ValueError(
                            "Box Init requires a nonempty text label on each pair"
                        )
                # Detect an incompatible validation schema before copying and
                # decoding the entire validation split. Never change it implicitly.
                if not copy_train_system:
                    if name == "train":
                        value = row.get("system_prompt")
                        if len(ids) == 1:
                            system = value
                        uniform_train_system &= (
                            isinstance(value, str)
                            and bool(value.strip())
                            and value == system
                        )
                    elif uniform_train_system and "system_prompt" not in row:
                        raise ValueError(
                            f"{source.name}: Line {line}: "
                            "expected prompt string in system_prompt. "
                            "Training has one shared instruction. If the tasks match, "
                            "add --copy-train-system to fill missing validation fields."
                        )
                # Preserve the original array order and resolve relative paths
                # against the authorized media root before moving the manifest.
                row[media_field] = [
                    str(path) for path in _images(row, media_field, root, line)
                ]
                if copy_train_system:
                    if name == "train" and system is None:
                        system = row.get("system_prompt")
                        if not isinstance(system, str) or not system.strip():
                            raise ValueError(
                                "Expected a nonempty training system_prompt. Check "
                                "the training manifest in --preview before using "
                                "--copy-train-system. Do not invent instructions."
                            )
                    if name == "validation" and "system_prompt" not in row:
                        row["system_prompt"] = system
                        copied += 1
                    if row.get("system_prompt") != system:
                        raise ValueError(
                            "Conflicting system prompts. Review both splits."
                        )
                has_system |= "system_prompt" in row
                encoded = (
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                ).encode()
                written.update(encoded)
                output.write(encoded)
        if (
            name == "validation"
            and validation_count is not None
            and len(ids) < validation_count
        ):
            raise ValueError(
                f"Expected {validation_count} validation rows, found {len(ids)}"
            )
        if not ids or before != _stamp(source):
            raise ValueError(f"{source.name}: selection empty or source changed")
        expected[name] = written.hexdigest()
        manifests[name] = str(target)
        excluded[name] = dict(skipped)
    if has_system and "system_prompt" not in prompt_fields:
        prompt_fields = (*prompt_fields, "system_prompt")
    audit = audit_image_splits(
        **manifests,
        check_square_size=box_init is not None,
        media_root=root,
        media_field=media_field,
        prompt_fields=prompt_fields,
    )
    if audit["sha256"] != expected:
        raise ValueError("Derived JSONL is incomplete. Rebuild at a fresh path.")
    result = {
        "manifests": manifests,
        "selected_split_audit": {
            "train_rows": audit["train"]["rows"],
            "validation_rows": audit["validation"]["rows"],
            "validation_sha256": audit["sha256"]["validation"],
            "overlapping_inputs": audit["overlapping_inputs"],
            "shared_media_occurrences": sum(audit["shared_media_by_position"].values()),
            "scope": "Exported rows only. Report full-source overlap separately.",
        },
        "excluded_by_image_count": excluded,
        "validation_system_prompts_copied": copied,
        "prompt_fields": prompt_fields,
        "audit": audit,
    }
    if validation_count is not None:
        result["validation_selection"] = {"order": "source", "count": validation_count}
    user_fields = [key for key in prompt_fields if key != "system_prompt"]
    if len(user_fields) == 1:
        result["mapping"] = {
            "user_prompt_field": user_fields[0],
            "media_field": media_field,
            "id_field": "id",
            **({"system_prompt_field": "system_prompt"} if has_system else {}),
        }
    if box_init:
        assert isinstance(system, str)
        result["init"] = box_init.stage(result, system)
        result["init_submission"] = (
            "Staged only. First validate_workflow_dsl on init.workflow_path. "
            "After validation and authorization, use platform mode and "
            "pyromind_common.platform.workflows.submit_prediction_init("
            "validated_workflow_path, replay_declaration_path) with exactly "
            "those two paths. Use init.replay_declaration_path as the second. "
            "No client or out_id argument. Returns None, prints the task ID "
            "and checks the receipt. Wait for the callback, never resubmit "
            "an uncertain request."
        )
    return result


def prepare_vision_grpo(
    source: Path,
    sft: Path,
    image_count: int,
    *,
    media_root: Path | None = None,
    validation: Path | None = None,
) -> dict:
    """Apply the approved uniform instruction without changing the GRPO split."""
    if image_count < 1 or not source.is_file() or not sft.is_file():
        raise ValueError("Expected two manifests and a positive image count")
    root = media_root.resolve(strict=True) if media_root is not None else None
    if root is not None and not root.is_dir():
        raise ValueError("Expected a directory for --media-root")
    if validation is not None and root is None:
        raise ValueError("GRPO validation requires --media-root")
    audit = None
    before = _stamp(source), _stamp(sft)
    system = None
    with sft.open("rb") as stream:
        for i, raw in enumerate(stream, 1):
            row = json.loads(raw)
            value = row.get("system_prompt") if isinstance(row, dict) else None
            if (
                not isinstance(value, str)
                or not value.strip()
                or (system is not None and value != system)
            ):
                raise ValueError(f"SFT line {i}: expected one uniform system_prompt")
            system = value
    if not system:
        raise ValueError("Empty SFT manifest")
    parent = Path.cwd() / "public_data"
    if parent.resolve() != parent:
        raise ValueError("Expected a conversation-local output directory")
    parent.mkdir(exist_ok=True)
    target = parent / f"grpo-{uuid4().hex}.jsonl"
    src_hash, out_hash = hashlib.sha256(), hashlib.sha256()
    ids: set[str] = set()
    copied = 0
    with (
        source.open("rb") as stream,
        tempfile.NamedTemporaryFile(dir=parent, delete=False) as output,
    ):
        temp = Path(output.name)
        try:
            for i, raw in enumerate(stream, 1):
                src_hash.update(raw)
                row = json.loads(raw)
                if not isinstance(row, dict):
                    raise ValueError(f"GRPO line {i}: expected an object")
                key = row.get("id")
                images = row.get("images")
                if (
                    type(key) not in (str, int)
                    or not str(key).strip()
                    or str(key) in ids
                    or not isinstance(images, list)
                    or len(images) != image_count
                    or not all(isinstance(x, str) and x.strip() for x in images)
                    or not all(
                        isinstance(row.get(k), str) and row[k].strip()
                        for k in ("gt", "prompt")
                    )
                ):
                    raise ValueError(
                        f"GRPO line {i}: expected unique id, {image_count} image "
                        "paths, text prompt and gt"
                    )
                if root is not None and validation is None:
                    _images(row, "images", root, i)
                if row.get("system_prompt", system) != system:
                    raise ValueError(f"GRPO line {i}: conflicting system_prompt")
                copied += "system_prompt" not in row
                ids.add(str(key))
                encoded = (
                    json.dumps(
                        {**row, "system_prompt": system},
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                ).encode()
                out_hash.update(encoded)
                output.write(encoded)
            output.close()
            if validation is not None and root is not None:
                # Check the bytes about to be published. Different IDs, labels or
                # system instructions cannot hide reused inputs across splits.
                audit = audit_image_splits(
                    temp,
                    validation,
                    media_root=root,
                    media_field="images",
                    prompt_fields=("prompt",),
                )
                if audit["sha256"]["train"] != out_hash.hexdigest():
                    raise ValueError("Derived GRPO manifest changed during audit")
                if set(audit["validation"]["media_count_histogram"]) != {image_count}:
                    raise ValueError(
                        f"Expected {image_count} images per validation row"
                    )
                if audit["overlapping_inputs"]:
                    raise ValueError(
                        "GRPO and validation share inputs at validation lines "
                        f"{audit['first_validation_lines']}"
                    )
            if not ids or before != (_stamp(source), _stamp(sft)):
                raise ValueError("Empty GRPO manifest or source changed")
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
    return {
        "manifest": str(target),
        "rows": len(ids),
        "source_sha256": src_hash.hexdigest(),
        "sha256": out_hash.hexdigest(),
        "system_prompts_copied": copied,
        "images_per_row": image_count,
        "media_paths_checked": root is not None,
        **({"split_audit": audit} if audit is not None else {}),
        "scope": (
            "Manifest, paths and exact prompt + ordered media content overlap."
            if audit is not None
            else "Manifest and media paths only. Content and split checks are separate."
            if root is not None
            else "Manifest only. Media and split checks remain separate."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "validation_path", nargs="?", type=Path, help="Alias for --validation VAL"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Preview training and validation JSONL in the dataset and its subfolders",
    )
    parser.add_argument(
        "--grpo-system-from",
        type=Path,
        metavar="SFT",
        help="Copy one uniform SFT system_prompt to a fresh vision GRPO manifest "
        "with id/images/prompt/gt. Requires --expect-images K. Never filters rows. "
        "Optional --media-root checks that every image file is under ROOT. "
        "Add --validation VAL with --media-root to reject overlapping prompts "
        "with identical ordered image content before publishing.",
    )
    parser.add_argument("--expect-images", type=int)
    parser.add_argument("--media-field")
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard-size", type=int)
    parser.add_argument("--validation", type=Path, action="append")
    parser.add_argument("--prompt-field", action="append")
    parser.add_argument(
        "--select-images",
        type=int,
        help="Export rows with this image count to fresh manifests and audit them",
    )
    parser.add_argument(
        "--copy-train-system",
        action="store_true",
        help="Copy one uniform system_prompt to missing validation fields",
    )
    parser.add_argument(
        "--stage-box-init",
        metavar="MOUNTED_MODEL_PATH",
        help=(
            "Pass the verified /workspace/models/... path, not a model ID. "
            "Stage prediction-only paired pixel boxes with one GPU and a uniform "
            "instruction. Requires an unused report layout path. Writes fresh "
            "train and validation manifests under public_data/image-splits, "
            "then creates the layout. Does not submit a workflow."
        ),
    )
    parser.add_argument(
        "--validation-count",
        type=int,
        metavar="N",
        help="With --select-images, select exactly the first N matching validation "
        "rows in source order. Does not limit training rows.",
    )
    parser.add_argument("--gpu-product")
    parser.add_argument("--reference-field")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if Path.cwd() == Path("/workspace"):
        parser.error(
            "Run dataset_scan from the conversation directory, not the shared "
            "/workspace root. Remove cd /workspace and pass absolute input paths."
        )
    validations = args.validation or []
    if args.validation_path is not None:
        validations.append(args.validation_path)
    if len(validations) > 1:
        parser.error(
            "Provide one validation manifest using TRAIN --validation VAL or TRAIN VAL"
        )
    args.validation = validations[0] if validations else None
    if args.grpo_system_from is not None or args.expect_images is not None:
        if (
            args.grpo_system_from is None
            or not args.expect_images
            or (args.validation is not None and args.media_root is None)
            or args.media_field not in (None, "images")
            or args.prompt_field not in (None, ["prompt"])
            or any(
                value is not None and value is not False
                for key, value in vars(args).items()
                if key
                not in {
                    "source",
                    "grpo_system_from",
                    "expect_images",
                    "media_root",
                    "validation",
                    "validation_path",
                    "media_field",
                    "prompt_field",
                }
            )
        ):
            parser.error(
                "Use GRPO --grpo-system-from SFT --expect-images K "
                "[--media-root ROOT [--validation VAL]]. Fields: images and prompt."
            )
        print(
            json.dumps(
                prepare_vision_grpo(
                    args.source,
                    args.grpo_system_from,
                    args.expect_images,
                    media_root=args.media_root,
                    validation=args.validation,
                )
            )
        )
        return
    if args.validation_count is not None and (
        not args.validation or args.select_images is None or args.validation_count < 1
    ):
        parser.error(
            "--validation-count requires positive N, --validation and --select-images"
        )
    if args.preview:
        if any(
            val is not None and val is not False
            for key, val in vars(args).items()
            if key not in {"source", "preview"}
        ):
            parser.error("--preview only accepts a dataset directory")
        preview = preview_training_manifests(args.source)
        preview["validation_selection"] = (
            "Only for an explicit sample budget, append --validation-count N "
            "to --select-images K. Selects the first N matching validation rows "
            "in source order. Reuse the returned validation manifest."
        )
        # A fresh session normally has no layout. Return that fact with the
        # preview so callers need not probe an optional path with a shell.
        layout = Path("public_data/eval-report-layout.html")
        try:
            layout.lstat()
        except FileNotFoundError:
            preview["report_layout"] = "absent"
        else:
            preview["report_layout"] = "occupied"
        print(json.dumps(preview))
        return
    box_init = None
    if any(
        v is not None
        for v in (args.stage_box_init, args.gpu_product, args.reference_field)
    ):
        if not (
            args.validation
            and args.select_images == 2
            and args.copy_train_system
            and args.stage_box_init
            and args.gpu_product
            and args.reference_field
        ):
            parser.error(
                "Box Init requires paired split audit, --copy-train-system, "
                "--stage-box-init MODEL, --gpu-product and --reference-field"
            )
        box_init = PairedBoxInit(
            args.stage_box_init, args.gpu_product, args.reference_field
        )
    if args.validation is not None:
        if (
            not args.media_root
            or not args.media_field
            or args.limit is not None
            or args.refresh
            or args.shard_size is not None
        ):
            parser.error("Full split audits require --media-root and --media-field")
        fields = tuple(args.prompt_field or ["prompt"])
        if args.select_images is not None:
            result = prepare_image_splits(
                args.source,
                args.validation,
                media_root=args.media_root,
                media_field=args.media_field,
                prompt_fields=fields,
                image_count=args.select_images,
                copy_train_system=args.copy_train_system,
                validation_count=args.validation_count,
                box_init=box_init,
            )
        elif args.copy_train_system:
            parser.error("--copy-train-system requires --select-images")
        else:
            result = audit_image_splits(
                args.source,
                args.validation,
                media_root=args.media_root,
                media_field=args.media_field,
                prompt_fields=fields,
            )
    else:
        if (
            args.prompt_field
            or args.select_images is not None
            or args.copy_train_system
        ):
            parser.error("Split options require --validation")
        result = scan_jsonl(
            args.source,
            cache=Path("public_data/.dataset-scan"),
            media_field=args.media_field,
            media_root=args.media_root,
            limit=args.limit,
            refresh=args.refresh,
            shard_size=128 if args.shard_size is None else args.shard_size,
        )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
