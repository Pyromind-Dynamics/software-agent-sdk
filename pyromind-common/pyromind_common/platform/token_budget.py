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
from collections import deque
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from io import BytesIO
from itertools import islice
from pathlib import Path
from time import monotonic
from typing import Any

from PIL import Image


_STEP = "[processor step] "


def _last_step(stderr: bytes | str | None) -> str:
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    _, marker, tail = (stderr or "").rpartition(_STEP)
    return tail.partition("\n")[0] if marker else "processor startup"


def _processor_error(exc: Exception) -> str:
    # Lazy imports often wrap the actual library error in a generic ImportError.
    cause = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    message = f"{type(exc).__name__}: {exc}"
    if cause:
        message += f" (caused by {type(cause).__name__}: {cause})"
    return " ".join(message.splitlines())


def _safe_reason(reason: str) -> str:
    # The standalone processor interpreter does not need platform helpers.
    from pyromind_common.platform.credentials import redact_failure_text

    secrets = (
        value
        for key, value in os.environ.items()
        if key.upper().endswith(
            ("KEY", "TOKEN", "PASSWORD", "SECRET", "COOKIE", "AUTHORIZATION")
        )
    )
    detail = redact_failure_text(reason.partition(";base64,")[0], secrets)
    return " ".join(detail.split())[:512]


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


def _input_request(
    stage: str,
    model: str,
    datasets: Mapping[Path, int] | Mapping[str, int],
    fields: dict[str, Any],
    instruction: str,
    mount: str,
) -> dict[str, Any]:
    root = Path(mount).resolve()
    return {
        "model": model,
        "datasets": {str(path): limit for path, limit in datasets.items()},
        "fields": fields,
        "instruction": instruction,
        "mount": str(root),
        "stage": stage,
    }


def _measure_inputs(request: dict[str, Any]) -> tuple[list, str] | str:
    """Return measurements and interpreter, or the same safe reason sent to logs."""
    stage, model, root = request["stage"], request["model"], Path(request["mount"])
    failures: list[str] = []

    def unmeasured(reason: str) -> str:
        # Redact each failure before joining so a header cannot mask later attempts.
        detail = " | ".join(map(_safe_reason, [reason, *dict.fromkeys(failures)]))[:512]
        logging.warning(
            "%s token length unmeasured: %s. Continuing without a length measurement.",
            stage,
            detail,
        )
        return detail

    if (
        not model
        or not Path(model).is_absolute()
        or not Path(model).resolve().is_relative_to(root)
        or not Path(model).is_dir()
    ):
        return unmeasured(f"model directory unavailable under {root}: {model}")
    deadline = monotonic() + request.get("processor_timeout", 90)
    for python in _processor_pythons():
        remaining = deadline - monotonic()
        if remaining <= 0:
            return unmeasured("processor timed out during interpreter selection")
        try:
            result = subprocess.run(
                [python, "-I", str(Path(__file__).resolve())],
                input=json.dumps(request),
                text=True,
                errors="replace",
                capture_output=True,
                timeout=remaining,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""},
            )
        except OSError as exc:
            failures.append(f"{python}: processor startup: {type(exc).__name__}: {exc}")
            continue
        except subprocess.TimeoutExpired as exc:
            step = _last_step(exc.stderr)
            reason = f"{python}: processor timed out during {step}"
            # Preserve the last real step if there is no time for a fallback.
            if monotonic() >= deadline:
                return unmeasured(reason)
            failures.append(reason)
            continue
        if result.returncode:
            message = result.stderr.strip().rpartition("\n")[2]
            kind = message.partition(":")[0]
            if not kind.isidentifier() or not kind.endswith(("Error", "Exception")):
                message = f"offline processor exited with code {result.returncode}"
            if _STEP in result.stderr:
                message = f"{_last_step(result.stderr)}: {message}"
            failures.append(f"{python}: {message}")
            continue
        try:
            measurements = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            failures.append(f"{python}: processor returned invalid output: {exc}")
            continue
        if not measurements:
            failures.append(f"{python}: processor returned no measurements")
            continue
        if not isinstance(measurements, list) or any(
            not isinstance(row, list)
            or len(row) != 4
            or not isinstance(row[0], str)
            or type(row[1]) is not int
            or not _positive(row[2])
            or (row[3] is not None and type(row[3]) is not int)
            for row in measurements
        ):
            failures.append(
                f"{python}: processor returned invalid output: "
                "expected token count rows"
            )
            continue
        # A completed measurement is authoritative, even when over budget.
        return measurements, python
    return unmeasured("no Python with usable processor dependencies")


@dataclass
class _TokenEstimate:
    stride: int
    fixed_image_tokens: int | None
    rows: int = 0
    peak: int = 0

    def observe(self, chars: int, messages: int, shapes: list[tuple[int, int]]) -> int:
        # Approximate text + chat template overhead and a patch grid per image.
        def patches(length: int) -> int:
            return (length + self.stride - 1) // self.stride

        tokens = (
            chars
            + 16 * (messages + 1)
            + sum(self.fixed_image_tokens or patches(w) * patches(h) for w, h in shapes)
        )
        self.rows += 1
        self.peak = max(self.peak, tokens)
        return tokens


def _positive(value: Any) -> int | None:
    # Ignore tokenizer sentinels for an unspecified context window.
    return value if type(value) is int and 0 < value < 2**31 else None


def _model_hints(model: str, root: Path) -> tuple[_TokenEstimate, int | None]:
    config: dict = {}
    path = Path(model) / "config.json"
    try:
        if (
            path.is_absolute()
            and path.resolve().is_relative_to(root)
            and path.is_file()
            and path.stat().st_size <= 1024 * 1024
        ):
            data = json.loads(path.read_bytes())
            if isinstance(data, dict):
                config = data
    except (OSError, ValueError, RuntimeError) as exc:
        logging.warning(
            "Cannot read token limits from config.json: %s",
            _safe_reason(_processor_error(exc)),
        )
    vision = config.get("vision_config")
    vision = vision if isinstance(vision, dict) else {}
    text = config.get("text_config")
    text = text if isinstance(text, dict) else {}
    stride = (_positive(vision.get("patch_size")) or 16) * (
        _positive(vision.get("spatial_merge_size")) or 1
    )
    limit = _positive(text.get("max_position_embeddings")) or _positive(
        config.get("max_position_embeddings")
    )
    return _TokenEstimate(stride, _positive(config.get("image_seq_length"))), limit


def plan_token_budget(
    *,
    stage: str,
    model: str,
    datasets: Mapping[Path, int] | Mapping[str, int],
    fields: dict[str, Any],
    reserve: int = 0,
    instruction: str = "",
    mount: str = "/workspace",
    chat_template_kwargs: dict[str, bool] | None = None,
    processor_timeout: float = 90,
    _init_batch: InitImageBatch | None = None,
) -> dict[str, Any]:
    """Size a new configuration only. Dataset limits are row counts (0 = all).

    Set reserve to the positive completion token budget for GRPO, Init or Eval
    (for example, reserve=1024 for max_completion_length=1024). Use 0 for SFT.
    """
    # Planning tools also receive lowercase method names from the project.
    # Canonicalize before checking reserves or assembling supervised answers.
    stages = {"init": "Init", "eval": "Eval", "sft": "SFT", "grpo": "GRPO"}
    stage = stages.get(stage.lower(), "") if isinstance(stage, str) else ""
    if not stage:
        raise ValueError("Expected Init, Eval, SFT or GRPO")
    if type(reserve) is not int or (reserve != 0 if stage == "SFT" else reserve <= 0):
        expected = "reserve=0" if stage == "SFT" else "reserve > 0 (completion tokens)"
        raise ValueError(f"Reserve output tokens: {stage} requires {expected}")
    request = _input_request(stage, model, datasets, fields, instruction, mount)
    if (
        chat_template_kwargs
        and type(thinking := chat_template_kwargs.get("enable_thinking")) is bool
    ):
        request["enable_thinking"] = thinking
    estimate, limit = _model_hints(model, Path(request["mount"]))
    samples = list(_samples(request, _init_batch, estimate=estimate))
    if not samples:
        raise ValueError("No inputs to size")
    request["samples"] = samples
    request["processor_timeout"] = min(90, processor_timeout)
    result = _measure_inputs(request)
    peak = estimate.peak
    measured = not isinstance(result, str)
    if measured:
        rows, _ = result
        peak = max(row[2] for row in rows)
        for row in rows:
            if window := _positive(row[3]):
                limit = min(window, limit or window)

    # Keep the answer budget independent of input size. Never silently truncate.
    required = peak + reserve
    if measured and _init_batch is not None:
        _init_batch.max_tokens = required
    target = required + (peak * 15 + 99) // 100
    capacity = ((target + 255) // 256) * 256
    if limit:
        capacity = min(capacity, limit)
    suggested = {}
    if capacity > reserve and (capacity >= required or not measured):
        if stage in {"Init", "Eval"}:
            suggested["max_model_len"] = capacity
        else:
            suggested["max_seq_length"] = capacity
            if stage == "GRPO":
                suggested.update(
                    max_prompt_length=capacity - reserve, max_completion_length=reserve
                )
    return {
        "source": "measured" if measured else "estimated",
        **({} if measured else {"warning": result}),
        "scanned_rows": estimate.rows,
        "sample_count": len(samples) if measured else 0,
        "input_tokens": peak,
        "reserved_output_tokens": reserve,
        "model_limit": limit,
        "required_context": required,
        "margin_tokens": max(0, capacity - required),
        "exceeds_model_limit": capacity < required,
        "suggested": suggested,
    }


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
) -> int | None:
    """Enforce measured limits and return the input peak, excluding output."""
    if capacity and reserve >= capacity:
        raise ValueError(
            f"{stage}: output budget {reserve} leaves no input in {capacity}"
        )
    request = _input_request(stage, model, datasets, fields, instruction, mount)
    root = Path(request["mount"])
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

    result = _measure_inputs(request)
    if isinstance(result, str):
        return
    measurements, python = result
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

    peak = max(row[2] for row in measurements)
    if init_batch is not None:
        init_batch.max_tokens = peak + reserve
    return peak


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
        pending = deque(workers.submit(read, row) for row in islice(rows, 8))
        while pending:
            yield pending.popleft().result()
            if (row := next(rows, None)) is not None:
                pending.append(workers.submit(read, row))


def _samples(
    spec: dict,
    init_batch: InitImageBatch | None = None,
    *,
    estimate: _TokenEstimate | None = None,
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
                track_shapes=init_batch is not None or estimate is not None,
            ):
                if init_batch is not None:
                    init_batch.observe(messages, shapes)
                # Also sample the largest combined text + image estimate when planning.
                ranks: tuple[int, ...] = sizes
                if estimate is not None:
                    ranks = (*sizes, estimate.observe(sizes[0], len(messages), shapes))
                for key, size in enumerate(ranks):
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

    def step(name: str) -> None:
        progress["step"] = name
        print(_STEP + name, file=sys.stderr, flush=True)

    step("import transformers")
    hf = import_module("transformers")
    step("import torch")
    import_module("torch")  # return_tensors="pt" requires it even for text-only rows.
    model = Path(spec["model"])
    options = {"local_files_only": True, "trust_remote_code": False}
    processors = {}
    results = []
    step("read samples")
    for name, line, messages, vision in spec.get("samples", _samples(spec)):
        progress["sample"] = f"{Path(name).name}:{line}"
        if vision not in processors:
            loader_name = "AutoProcessor" if vision else "AutoTokenizer"
            step(f"{loader_name}.from_pretrained (line {line})")
            loader = hf.AutoProcessor if vision else hf.AutoTokenizer
            processors[vision] = loader.from_pretrained(model, **options)
        processor = processors[vision]
        if not vision:
            for msg in messages:
                if isinstance(msg["content"], list):
                    msg["content"] = "".join(part["text"] for part in msg["content"])
        step(f"apply_chat_template (line {line})")
        encoded = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            truncation=False,
            add_generation_prompt=spec["stage"] != "SFT",
            **(
                {"enable_thinking": spec["enable_thinking"]}
                if "enable_thinking" in spec
                else {}
            ),
        )
        step(f"read input_ids (line {line})")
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
        if step.startswith("import ") or ".from_pretrained" in step:
            message = _processor_error(exc)
            if sample:
                message = f"{message} ({sample})"
        else:
            operation = step.partition(" (line ")[0]
            message = f"{type(exc).__name__}: {operation} {sample}".rstrip()
        raise SystemExit(message) from None
    print(json.dumps(measurements))


if __name__ == "__main__":
    _main()
