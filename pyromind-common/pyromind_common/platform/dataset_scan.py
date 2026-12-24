"""Resumable, offline JSONL and image audit for an EchoMind workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from PIL import Image, UnidentifiedImageError, __version__ as pillow_version


def _stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _images(row: object, field: str | None, root: Path, line: int) -> list[Path]:
    if not isinstance(row, dict):
        raise ValueError(f"Line {line}: expected a JSON object")
    if not field:
        return []
    values = row.get(field)
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list) or not values:
        raise ValueError(f"Line {line}: expected image path(s) in {field}")
    paths = []
    for value in values:
        if not isinstance(value, str) or not value:
            raise ValueError(f"Line {line}: invalid image path")
        path = (root / value).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Line {line}: expected a file inside the media root")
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
    before = _stamp(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").digest()
        stream.seek(0)
        with Image.open(stream) as image:
            image.load()
    if before != _stamp(path):
        raise ValueError(f"Image changed during verification: {path.name}")
    return digest


def audit_image_splits(
    train: str | Path,
    validation: str | Path,
    *,
    media_root: str | Path,
    media_field: str,
    prompt_fields: tuple[str, ...],
) -> dict:
    """Read-only comparison by exact prompt fields and ordered media content.

    Report 1-based line numbers. Do not choose splits, drop rows or certify
    labels. Reuse image reads only inside this call.
    """
    if not media_field or not prompt_fields or isinstance(prompt_fields, str):
        raise ValueError("Specify the ordered prompt fields and media field")
    root = Path(media_root).resolve(strict=True)
    sources = [Path(train), Path(validation)]
    versions = [_stamp(path) for path in sources]
    files: dict[Path, bytes] = {}
    groups = []
    for source in sources:
        entries = []
        with source.open("rb") as stream:
            for line, raw in enumerate(stream, 1):
                row = json.loads(raw)
                paths = _images(row, media_field, root, line)
                if any(not isinstance(row.get(key), str) for key in prompt_fields):
                    raise ValueError(f"Line {line}: expected prompt strings")
                for path in paths:
                    files.setdefault(path, b"")
                entries.append((tuple(row[key] for key in prompt_fields), paths))
        if not entries:
            raise ValueError(f"Empty input: {source.name}")
        groups.append(entries)

    # Bound outstanding work on network mounts even for large manifests.
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = iter(files)
        while batch := list(islice(pending, 64)):
            files.update(zip(batch, pool.map(_fingerprint, batch), strict=True))
    if versions != [_stamp(path) for path in sources]:
        raise ValueError("JSONL changed during verification")

    result: dict = {"unique_paths": len(files)}
    training = set()
    media = set()
    for name, group in zip(("train", "validation"), groups, strict=True):
        keys = [(prompt, tuple(files[p] for p in paths)) for prompt, paths in group]
        result[name] = {
            "rows": len(keys),
            "duplicates": len(keys) - len(set(keys)),
            "media_count_histogram": dict(Counter(len(images) for _, images in keys)),
        }
        if name == "train":
            training = set(keys)
            media = {item for _, images in keys for item in images}
        else:
            overlap = [i for i, key in enumerate(keys, 1) if key in training]
            result.update(
                overlapping_inputs=len(overlap),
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
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--media-field")
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    print(json.dumps(scan_jsonl(cache=Path("public_data/.dataset-scan"), **vars(args))))


if __name__ == "__main__":
    main()
