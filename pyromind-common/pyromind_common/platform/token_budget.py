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
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from io import BytesIO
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
        request["samples"] = list(_samples(request))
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
        except OSError:
            continue
        except subprocess.TimeoutExpired:
            unmeasured("processor timed out")
            return
        if not result.returncode:
            break
        reason = result.stderr.strip().split("\n")[-1].partition(":")[0]
        if reason in {"ModuleNotFoundError", "ImportError"}:
            continue
        error = reason if reason.isidentifier() else result.returncode
        unmeasured(f"offline processor failed ({error})")
        return
    else:
        unmeasured("no Python with usable processor dependencies")
        return
    measurements = json.loads(result.stdout)
    if require_measurement and not measurements:
        unmeasured("processor returned no measurements")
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


def _prepare(messages: list[dict], dataset: Path, spec: dict) -> tuple[int, int, int]:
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
                if evaluation:
                    info.verify()
            count += 1
            part.clear()
            part.update(type="image", image=image)
    return chars, pixels, count


def _samples(spec: dict) -> Iterator[tuple[str, int, list[dict], bool]]:
    root = Path(spec["mount"])
    for name, limit in spec["datasets"].items():
        path = Path(name).resolve(strict=True)
        if path.is_dir():
            path = (path / "val.jsonl").resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Expected a mounted dataset")
        longest = {}
        seen = 0
        with path.open(encoding="utf-8-sig") as stream:
            for line, raw in enumerate(stream, 1):
                if not raw.strip():
                    continue
                try:
                    messages = _messages(json.loads(raw), spec)
                    sizes = _prepare(messages, path, spec)
                except (KeyError, TypeError, ValueError, OSError, SyntaxError) as exc:
                    raise ValueError(
                        f"{spec['stage']} {path} line {line}: {exc}"
                    ) from exc
                for key, size in enumerate(sizes):
                    if key not in longest or longest[key][0] < size:
                        longest[key] = (size, line, messages, bool(sizes[2]))
                seen += 1
                if limit and seen >= limit:
                    break
        measured = set()
        for _, line, messages, vision in longest.values():
            if line in measured:
                continue
            measured.add(line)
            yield name, line, messages, vision


def _measure(spec: dict) -> list:
    # Run only in the processor interpreter. No model weights or remote code.
    hf = import_module("transformers")
    import_module("torch")  # return_tensors="pt" requires it even for text-only rows.
    model = Path(spec["model"])
    options = {"local_files_only": True, "trust_remote_code": False}
    processors = {}
    results = []
    for name, line, messages, vision in spec.get("samples", _samples(spec)):
        if vision not in processors:
            loader = hf.AutoProcessor if vision else hf.AutoTokenizer
            processors[vision] = loader.from_pretrained(model, **options)
        processor = processors[vision]
        if not vision:
            for msg in messages:
                if isinstance(msg["content"], list):
                    msg["content"] = "".join(part["text"] for part in msg["content"])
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


if __name__ == "__main__":
    print(json.dumps(_measure(json.load(sys.stdin))))
