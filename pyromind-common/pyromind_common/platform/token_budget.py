"""Check model-visible token lengths with an offline processor."""

from __future__ import annotations

import base64
import json
import logging
import os
import runpy
import shutil
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from io import BytesIO
from itertools import islice
from pathlib import Path
from typing import Any

from PIL import Image


@cache
def _inference_reader() -> dict[str, Any]:
    path = Path(__file__).with_name("_inference_reader.py")
    if not path.is_file():
        from pyromind_common.platform.paths import platform_skills_root

        path = (
            platform_skills_root()
            / "inference-evaluation/scripts/evaluate_inference.py"
        )
    return runpy.run_path(str(path))


def _processor_pythons() -> Iterator[str]:
    dedicated = Path("/opt/pyromind/processor-venv/bin/python")
    candidates = (
        os.getenv("PYROMIND_TRAIN_PROCESSOR_PYTHON"),
        str(dedicated) if dedicated.is_file() else None,
        sys.executable if find_spec("transformers") and find_spec("torch") else None,
        shutil.which("python3"),
        shutil.which("python"),
    )
    # Resolving symlinks here would discard the selected virtual environment.
    for python in dict.fromkeys(candidates):
        if python:
            yield python


def _processor_error(stderr: str, returncode: int) -> str:
    # Only the caller has the SDK. The separate processor interpreter needs
    # neither platform packages nor access to the host application.
    last = stderr.strip().rsplit("\n", 1)[-1]
    kind = last.partition(":")[0]
    if not kind.isidentifier() or not kind.endswith(("Error", "Exception")):
        return f"offline processor exited with code {returncode}"
    try:
        from pyromind_sdk.log_redaction import redact_text
    except ImportError:
        return kind
    return redact_text(last)[:512]


@dataclass
class InitImageBatch:
    """Evidence for sizing a new batch without a second pass over its images."""

    rows: int = 0
    max_tokens: int | None = None
    _layout: tuple | None = field(default=None, init=False, repr=False)
    _uniform: bool = True

    def observe(self, messages: list[dict], shapes: list[tuple[int, int]]) -> None:
        self.rows += 1
        if not shapes or not self._uniform:
            self._uniform = False
            return

        # Compare actual text and ordered dimensions. Equal character or pixel
        # counts alone do not establish an equal processor input length.
        def text(message: dict):
            content = message["content"]
            if isinstance(content, str):
                return content
            return tuple(part.get("text") for part in content)

        layout = (tuple(shapes), tuple((m["role"], text(m)) for m in messages))
        if self._layout is None:
            self._layout = layout
        elif layout != self._layout:
            self._uniform = False

    @property
    def fits_eight_requests(self) -> bool:
        return (
            self.rows >= 128
            and self._uniform
            and self._layout is not None
            and self.max_tokens is not None
            and 0 < self.max_tokens <= 4096
        )


def check_token_budget(
    *,
    stage: str,
    model: str,
    datasets: dict[Path, int],
    fields: dict[str, Any],
    capacity: int | None,
    reserve: int = 0,
    prompt_limit: int | None = None,
    instruction: str = "",
    mount: str = "/workspace",
    init_batch: InitImageBatch | None = None,
) -> None:
    """Require processor measurements for image inputs with a local model."""
    if capacity and reserve >= capacity:
        raise ValueError(
            f"{stage}: output budget {reserve} leaves no input in {capacity}"
        )
    root = Path(mount).resolve()
    request: dict[str, Any] = {
        "model": model,
        "datasets": {str(path): limit for path, limit in datasets.items()},
        "fields": fields,
        "instruction": instruction,
        "mount": str(root),
        "stage": stage,
    }
    # Inspect the selected rows once. A messages column may contain only text.
    if (
        (stage in {"Init", "Eval"} or model)
        and root.is_dir()
        and (
            fields.get("media_field")
            or fields.get("image_field")
            or fields.get("messages_field")
        )
    ):
        request["samples"] = list(_samples(request, init_batch))
    require_measurement = bool(model) and any(
        vision for _, _, _, vision in request.get("samples", ())
    )

    def unmeasured(reason: str) -> None:
        message = f"{stage} token length unmeasured: {reason}"
        if require_measurement:
            raise ValueError(
                f"{message}. Check the mounted model and processor dependencies "
                "(transformers, torch, torchvision, Pillow). Use a working Python "
                "via PYROMIND_TRAIN_PROCESSOR_PYTHON and rerun the check."
            )
        logging.warning("%s", message)

    if (
        not model
        or not Path(model).is_absolute()
        or not Path(model).resolve().is_relative_to(root)
        or not Path(model).is_dir()
    ):
        unmeasured(f"model directory unavailable under {root}")
        return
    failures = []
    for python in _processor_pythons():
        try:
            result = subprocess.run(
                [python, "-I", str(Path(__file__).resolve())],
                input=json.dumps(request),
                text=True,
                capture_output=True,
                timeout=90,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""},
            )
        except OSError as exc:
            failures.append(f"{python}: {type(exc).__name__} (errno={exc.errno})")
            continue
        except subprocess.TimeoutExpired:
            failures.append(f"{python}: processor timed out after 90s")
            continue
        if result.returncode:
            error = _processor_error(result.stderr, result.returncode)
            failures.append(f"{python}: {error}")
            continue
        measurements = json.loads(result.stdout)
        if require_measurement and not measurements:
            failures.append(f"{python}: processor returned no measurements")
            continue
        # A completed measurement is authoritative, even when over budget.
        break
    else:
        reason = "no Python with usable processor dependencies"
        unmeasured(reason + (". " + " | ".join(failures) if failures else ""))
        return
    for path, line, tokens, model_limit in measurements:
        limit = capacity or model_limit
        logging.info(
            "%s measured %s line %d: input_tokens=%d reserved_output_tokens=%d "
            "context_limit=%s python=%s",
            stage,
            path,
            line,
            tokens,
            reserve,
            limit,
            python,
        )
        if (prompt_limit and tokens > prompt_limit) or (
            limit and tokens + reserve > limit
        ):
            raise ValueError(
                f"{stage} {path} line {line}: input_tokens={tokens}, "
                f"reserved_output_tokens={reserve}, context_limit={limit}, "
                f"prompt_limit={prompt_limit}. Check image resolution, prompt and "
                "sequence limits before submitting."
            )

    if init_batch is not None and measurements:
        init_batch.max_tokens = max(row[2] for row in measurements) + reserve


def _messages(row: dict, spec: dict) -> list[dict]:
    fields = spec["fields"]
    stage = spec["stage"]
    if field := fields.get("messages_field"):
        messages = row[field]
        if stage == "Init":
            messages = [m for m in messages if m["role"] == "user"]
        elif stage == "GRPO" and messages[-1]["role"] == "assistant":
            messages = messages[:-1]
    else:
        messages = []
        if system := row.get(fields.get("system_prompt_field")):
            messages.append({"role": "system", "content": str(system)})
        prompt = str(row.get(fields.get("user_prompt_field"), ""))
        field = fields.get("media_field") or fields.get("image_field")
        if stage in {"Init", "Eval"} and field:
            images = _inference_reader()["_media_values"](row, fields)
        else:
            images = row.get(field) or []
        if isinstance(images, str):
            images = [images]
        content = [{"type": "image", "path": image} for image in images]
        if images and stage in ("SFT", "GRPO"):
            prompt = prompt.replace("<image>", "")
        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        if stage == "SFT":
            messages.append(
                {
                    "role": "assistant",
                    "content": row[fields["assistant_response_field"]],
                }
            )
    if spec["instruction"] and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": spec["instruction"]})
    return messages


def _prepare(
    messages: list[dict],
    dataset: Path,
    spec: dict,
    shapes: list[tuple[int, int]] | None = None,
) -> tuple[int, int, int]:
    """Rank by text, total pixels and image count, never infer tokens from bytes."""
    chars = pixels = count = 0
    fields = spec["fields"]
    root = Path(spec["mount"])
    evaluation = spec["stage"] in {"Init", "Eval"}
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            chars += len(content)
            continue
        for part in content:
            if part["type"] == "text":
                chars += len(part["text"])
                continue
            if evaluation:
                reader = _inference_reader()
                image = reader["_image_reference"](part)
                if image.startswith(("http://", "https://")):
                    raise ValueError("evaluation media must be frozen Storage files")
                path = (
                    reader["_media_path"](image, dataset, fields)
                    if not image.startswith("data:")
                    else None
                )
            else:
                image = part.get("image") or part.get("path") or part["image_url"]
                if isinstance(image, dict):
                    image = image["url"]
                path = dataset.parent / (fields.get("media_base_dir") or "") / image
            source: Path | BytesIO
            if path is None:
                source = BytesIO(
                    base64.b64decode(image.split(",", 1)[-1], validate=True)
                )
            else:
                path = path.resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f"Expected a mounted image: {path}")
                if not path.is_file():
                    raise ValueError(f"Image file not found: {path}")
                source = path
                image = str(path)
            with Image.open(source) as info:
                pixels += info.width * info.height
                if shapes is not None:
                    shapes.append(info.size)
                if evaluation:
                    info.verify()
            count += 1
            part.clear()
            part.update(type="image", image=image)
    return chars, pixels, count


def _ranked_rows(
    path: Path,
    spec: dict,
    rows: Iterator[tuple[int, str]],
    *,
    track_shapes: bool = False,
) -> Iterator[tuple[int, list[dict], tuple[int, int, int], list[tuple[int, int]]]]:
    def read(item: tuple[int, str]):
        line, raw = item
        try:
            messages = _messages(json.loads(raw), spec)
            shapes: list[tuple[int, int]] = []
            sizes = _prepare(messages, path, spec, shapes if track_shapes else None)
            return line, messages, sizes, shapes
        except (KeyError, TypeError, ValueError, OSError, SyntaxError) as exc:
            raise ValueError(f"{spec['stage']} {path} line {line}: {exc}") from exc

    # The first row initializes the inference reader (runpy) on this thread.
    # Only overlap file IO for explicit image columns. Keep inline messages
    # serial, stream bounded batches and choose ties/errors in source order.
    first = next(rows, None)
    if first is None:
        return
    yield read(first)
    fields = spec["fields"]
    if fields.get("messages_field") or not (
        fields.get("media_field") or fields.get("image_field")
    ):
        yield from map(read, rows)
        return
    with ThreadPoolExecutor(max_workers=4) as workers:
        while batch := list(islice(rows, 8)):
            yield from workers.map(read, batch)


def _samples(
    spec: dict, init_batch: InitImageBatch | None = None
) -> Iterator[tuple[str, int, list[dict], bool]]:
    root = Path(spec["mount"])
    for name, limit in spec["datasets"].items():
        path = Path(name).resolve(strict=True)
        if path.is_dir():
            path = (path / "val.jsonl").resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Expected a mounted dataset")
        longest = {}
        with path.open(encoding="utf-8-sig") as stream:
            rows = ((n, raw) for n, raw in enumerate(stream, 1) if raw.strip())
            for line, messages, sizes, shapes in _ranked_rows(
                path,
                spec,
                islice(rows, limit or None),
                track_shapes=init_batch is not None,
            ):
                if init_batch is not None:
                    init_batch.observe(messages, shapes)
                for key, size in enumerate(sizes):
                    if key not in longest or longest[key][0] < size:
                        longest[key] = (size, line, messages, bool(sizes[2]))
        measured = set()
        for _, line, messages, vision in longest.values():
            if line in measured:
                continue
            measured.add(line)
            yield name, line, messages, vision


def _measure(spec: dict, progress: dict | None = None) -> list:
    # Run only in the processor interpreter. No model weights or remote code.
    if progress is None:
        progress = {}
    progress["step"] = "import transformers"
    hf = import_module("transformers")
    progress["step"] = "import torch"
    import_module("torch")  # return_tensors="pt" requires it even for text-only rows.
    model = Path(spec["model"])
    options = {"local_files_only": True, "trust_remote_code": False}
    processors = {}
    results = []
    for name, line, messages, vision in spec.get("samples", _samples(spec)):
        progress["sample"] = f"{Path(name).name}:{line}"
        if vision not in processors:
            progress["step"] = "load AutoProcessor" if vision else "load AutoTokenizer"
            loader = hf.AutoProcessor if vision else hf.AutoTokenizer
            processors[vision] = loader.from_pretrained(model, **options)
        processor = processors[vision]
        if not vision:
            for msg in messages:
                if isinstance(msg["content"], list):
                    msg["content"] = "".join(part["text"] for part in msg["content"])
        progress["step"] = "apply_chat_template"
        encoded = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            truncation=False,
            add_generation_prompt=spec["stage"] != "SFT",
        )
        tokenizer = processor.tokenizer if vision else processor
        results.append(
            (
                name,
                line,
                int(encoded["input_ids"].shape[-1]),
                tokenizer.model_max_length,
            )
        )
    return results


def _main() -> None:
    progress: dict[str, str] = {}
    try:
        measurements = _measure(json.load(sys.stdin), progress)
    except Exception as exc:
        step = progress.get("step", "read inputs")
        sample = progress.get("sample", "")
        # Template exceptions can interpolate entire prompts and training labels.
        # Only dependency and loader failures include their first diagnostic line.
        reason = ""
        if step.startswith(("import ", "load ")):
            cause = exc.__cause__ or exc
            reason = str(cause).partition("\n")[0]
        message = f"{type(exc).__name__}: {step} {sample} {reason}"
        raise SystemExit(message) from None
    print(json.dumps(measurements))


if __name__ == "__main__":
    _main()
