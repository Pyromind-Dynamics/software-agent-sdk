"""Select a bounded batch from a path on the Project's mounted Storage."""

import json
from pathlib import PurePosixPath
from typing import Protocol, runtime_checkable


_SAMPLE_BATCH = """
import errno
import json
import os
import shutil
import stat
import sys
import tempfile
from itertools import islice
from pathlib import Path

mount, source, target, offset, limit, fields = sys.argv[1:]
fields = json.loads(fields)
offset, limit = map(int, (offset, limit))
scope = Path(target.lstrip("/")).parts[:2]

def scoped(root, relative, *, exists):
    path = root / relative.lstrip("/")
    parts = path.relative_to(root).parts
    if parts[:1] == (".pyromind-agent",) and parts[:2] != scope:
        raise ValueError("outside")
    resolved = path.resolve(strict=exists)
    if resolved != path or root not in resolved.parents:
        raise ValueError("outside")
    return resolved

READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK

def copy_regular(descriptor, destination):
    with os.fdopen(descriptor, "rb", closefd=False) as reader:
        with destination.open("xb") as writer:
            shutil.copyfileobj(reader, writer)

def copy_entry(parent, name, destination):
    descriptor = os.open(name, READ_FLAGS, dir_fd=parent)
    try:
        mode = os.fstat(descriptor).st_mode
        if stat.S_ISDIR(mode):
            destination.mkdir()
            with os.scandir(descriptor) as entries:
                for item in entries:
                    copy_entry(descriptor, item.name, destination / item.name)
        elif stat.S_ISREG(mode):
            copy_regular(descriptor, destination)
        else:
            raise ValueError("unsupported")
    finally:
        os.close(descriptor)

def image_path(value, original):
    if not isinstance(value, str) or not value.strip() or "://" in value:
        raise ValueError("media")
    path = Path(value)
    if ".." in path.parts:
        raise ValueError("outside")
    if path.is_absolute():
        if not path.is_relative_to("/workspace"):
            raise ValueError("outside")
        path = path.relative_to("/workspace")
    else:
        path = original.parent.relative_to(root) / path
    if not scoped(root, str(path), exists=True).is_file():
        raise ValueError("media")
    return str(Path("/workspace") / path)

def training_row(line, original):
    row = json.loads(line)
    if not isinstance(row, dict):
        raise ValueError("media")
    image_key = fields.get("image_field", "images")
    if image_key in row:
        if not isinstance(row[image_key], list):
            raise ValueError("media")
        row[image_key] = [image_path(item, original) for item in row[image_key]]
    messages = row.get(fields["messages_field"]) if "messages_field" in fields else None
    if isinstance(messages, list):
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            for block in content:
                kind = block.get("type") if isinstance(block, dict) else None
                if kind not in ("image", "image_url"):
                    continue
                ref = block.get(kind)
                if isinstance(ref, dict):
                    ref["url"] = image_path(ref.get("url"), original)
                else:
                    block[kind] = image_path(ref, original)
    return (json.dumps(row, ensure_ascii=False) + "\\n").encode("utf-8")

def select(source, original, data):
    mode = os.fstat(source).st_mode
    if fields and (not stat.S_ISREG(mode) or original.suffix.lower() != ".jsonl"):
        raise ValueError("jsonl")
    if stat.S_ISDIR(mode):
        with os.scandir(source) as entries:
            names = sorted(
                item.name for item in entries if not item.name.startswith(".")
            )
        names = names[offset:offset + limit]
        if len(names) != limit:
            raise ValueError("range")
        for name in names:
            copy_entry(source, name, data / name)
        return "data"
    if not stat.S_ISREG(mode):
        raise ValueError("unsupported")
    output = data / original.name
    if original.suffix.lower() in {".jsonl", ".ndjson"}:
        count = 0
        with os.fdopen(source, "rb", closefd=False) as reader:
            with output.open("xb") as writer:
                rows = (line for line in reader if line.strip())
                for row in islice(rows, offset, offset + limit):
                    writer.write(training_row(row, original) if fields else row)
                    count += 1
        if count != limit:
            raise ValueError("range")
    else:
        if offset != 0 or limit != 1:
            raise ValueError("range")
        copy_regular(source, output)
    return "data/" + original.name

def open_source(root, original):
    descriptor = os.open(root, os.O_DIRECTORY | READ_FLAGS)
    try:
        for part in original.relative_to(root).parts:
            item = os.open(part, READ_FLAGS, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = item
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise

try:
    root = Path(mount).resolve(strict=True)
    destination = scoped(root, target, exists=False)
    request = {"source": source, "offset": offset, "limit": limit}
    if fields:
        request["train_fields"] = fields
    if destination.is_dir():
        meta = json.loads((destination / "selection.json").read_text())
        if meta["request"] != request:
            raise ValueError("conflict")
        selected = meta["selected"]
        if selected not in {"data", "data/" + Path(source).name}:
            raise ValueError("conflict")
        scoped(root, target.rstrip("/") + "/" + selected, exists=True)
    else:
        original = scoped(root, source, exists=True)
        if original == destination or original in destination.parents:
            raise ValueError("outside")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            prepared = Path(temporary) / "batch"
            data = prepared / "data"
            data.mkdir(parents=True)
            source_fd = open_source(root, original)
            try:
                selected = select(source_fd, original, data)
            finally:
                os.close(source_fd)
            (prepared / "selection.json").write_text(json.dumps({
                "request": request, "selected": selected,
            }, ensure_ascii=False), encoding="utf-8")
            prepared.rename(destination)
    print(json.dumps({"selected": selected}, ensure_ascii=False))
except FileNotFoundError:
    print(json.dumps({"error": "missing"}))
except ValueError as error:
    code = str(error)
    errors = {"outside", "unsupported", "range", "conflict", "media", "jsonl"}
    print(json.dumps({"error": code if code in errors else "unavailable"}))
except OSError as error:
    code = {errno.EEXIST: "conflict", errno.ENOTEMPTY: "conflict",
            errno.ELOOP: "unsupported"}.get(error.errno, "unavailable")
    print(json.dumps({"error": code}))
"""

_SELECTION_ERRORS = {
    "jsonl": "直连训练需要带标签的 JSONL 文件。",
    "media": "训练样本或引用的图片格式无效。",
    "range": "采集路径中的样本不足，请调整采集条数或起始组。",
    "missing": "采集路径不存在，或已选批次无法读取。",
    "outside": "采集路径或批次目录超出当前 Project 的 Storage 范围。",
    "unsupported": "采集路径中含无法复制的链接或特殊文件。",
    "conflict": "本次请求已关联其他采集范围，请重新提交。",
}


@runtime_checkable
class SampleBatchStorage(Protocol):
    def materialize_sample_batch(
        self,
        *,
        source_path: str,
        output_root: str,
        offset: int,
        limit: int,
        train_fields: dict[str, str] | None = None,
    ) -> str: ...


def sample_batch_command(
    mount: str,
    source: str,
    target: str,
    offset: int,
    limit: int,
    *,
    train_fields: dict[str, str] | None = None,
) -> list[str]:
    return [
        "python3",
        "-I",
        "-c",
        _SAMPLE_BATCH,
        mount,
        source,
        target,
        str(offset),
        str(limit),
        json.dumps(train_fields),
    ]


def sampled_source_path(output: str, *, source_path: str, output_root: str) -> str:
    result = json.loads(output)
    if not isinstance(result, dict):
        raise ValueError("无法读取采集结果。")
    error = result.get("error")
    if isinstance(error, str):
        raise ValueError(
            _SELECTION_ERRORS.get(error, "批次文件准备失败，请检查 Storage。")
        )
    selected = result.get("selected")
    if selected not in ("data", f"data/{PurePosixPath(source_path).name}"):
        raise ValueError("采集结果中的批次目录无效。")
    return f"{output_root}/{selected}"
