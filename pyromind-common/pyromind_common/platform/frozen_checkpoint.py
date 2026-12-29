"""Build a self-contained platform Eval worker from trusted inference sources."""

from __future__ import annotations

import ast
import hashlib
import json

from pyromind_common.platform.evaluation_core import GenerationOptions
from pyromind_common.platform.paths import platform_skills_root


# /evaluations/runs/{id}/atif and /evaluations/runs/{id}/atifs cap the
# registered preview, never the number of samples scored or stored.
MAX_ATIF_PREVIEW_FILES = 50
# Share the exact selection with the CPU label proof without changing the bytes
# of pinned frozen workers. A size-limited subset cannot use the full proof.
_PREVIEW_INDEX = (
    "round(i * (count - 1) / max(1, min(__ATIF_LIMIT__, count) - 1))"
).replace("__ATIF_LIMIT__", str(MAX_ATIF_PREVIEW_FILES))


def inference_helpers(
    *,
    legacy: bool = False,
    prediction_fields: bool = False,
    response_fields: bool = False,
) -> list[str]:
    scripts = platform_skills_root() / "inference-evaluation/scripts"
    inference = (scripts / "evaluate_inference.py").read_text(encoding="utf-8")
    # Only include the same input adapter used for baseline inference. In
    # particular, the platform worker has no generic or local rubric scorer.
    helpers = {
        "_required_field",
        "_optional_field",
        "_image_reference",
        "_media_values",
        "_input_media",
        "_media_path",
        "_media_url",
        "_normalize_content",
        "_generation_input",
        "_default_request",
    }
    if not legacy:
        helpers.add("_context_overflow")
    if prediction_fields or response_fields:
        helpers.add("_prediction_fields")
    if response_fields:
        helpers.update({"_mapped_message", "_response_fields"})
    lines = inference.splitlines(keepends=True)
    definitions = [
        "".join(lines[node.lineno - 1 : node.end_lineno])
        for node in ast.parse(inference).body
        if isinstance(node, ast.FunctionDef) and node.name in helpers
    ]
    if len(definitions) != len(helpers):
        raise ValueError("Missing frozen evaluation inference adapter")
    return definitions


def checkpoint_output_helpers() -> tuple[str, str]:
    """Share the platform ATIF layout and bounded preview with GT workers."""
    # GT scoring follows inference. Stage the exact request images immediately,
    # retain just their relative paths, then add diagnostics after scoring.
    writer = _WORKER[_WORKER.index("def save(") : _WORKER.index("def trajectory(")]
    writer += "def stage_messages(path, messages):\n    steps = []\n    extra = {}\n"
    writer += _MESSAGES + _STORAGE_IMAGE_HEADER + _STAGE_MEDIA.lstrip("\n")
    writer += """    return steps, extra


def trajectory(path, row, prepared):
    steps, media = prepared
    extra = {
        "eval": {"overall_score": row["overall_score"], "passed": row["passed"]},
        **media,
    }
    extra["eval"].update(row["diagnostics"])
"""
    writer += _SAVE_TRAJECTORY
    writer += f"""

def preview_ids(ids):
    count = len(ids)
    for i in range(min({MAX_ATIF_PREVIEW_FILES}, count)):
        yield ids[{_PREVIEW_INDEX}]
"""
    outputs = _METRICS[_METRICS.index("    selected = []") :].split("\ndef main(")[0]
    # Timing lives in the runner manifest and never participates in ranking.
    outputs = outputs.replace(
        '            "result_display_type": "custom_html",',
        '            "result_display_type": "custom_html",\n'
        '            "worker_started_at_ms": worker_started_at_ms,\n'
        '            "request_counts": request_counts,\n'
        '            "worker_timings_ms": worker_timings(),',
    )
    return writer, outputs


def frozen_checkpoint_script(
    binding: dict[str, str],
    *,
    descriptor: dict | None = None,
    envelope_sha256: str | None = None,
    legacy_media: bool = False,
    legacy_diagnostics: bool = False,
    legacy: bool = False,
) -> str:
    scripts = platform_skills_root() / "inference-evaluation/scripts"
    loader = (scripts / "frozen_reward.py").read_text(encoding="utf-8")
    generation = (descriptor or {}).get("generation", {})
    thinking = isinstance(generation, dict) and bool(
        generation.keys() & {"chat_template_kwargs", "require_reasoning"}
    )
    strict = thinking and generation.get(
        "require_reasoning",
        (generation.get("chat_template_kwargs") or {}).get("enable_thinking"),
    )
    mapped = isinstance(generation, dict) and "response_parser" in generation
    if mapped:
        GenerationOptions.model_validate(generation)
    definitions = inference_helpers(
        legacy=legacy, prediction_fields=thinking, response_fields=mapped
    )
    media = "" if legacy_media else _STORAGE_IMAGE_HEADER
    worker = _WORKER
    if not legacy_diagnostics:
        worker += '    extra["eval"].update(row["diagnostics"])\n'
    worker += _MESSAGES + media + _TRAJECTORY.lstrip("\n")
    if descriptor is not None:
        checksum = hashlib.sha256(
            json.dumps(descriptor, sort_keys=True).encode()
        ).hexdigest()
        worker += _DESCRIPTOR.replace("__DESCRIPTOR_SHA256__", checksum)
    worker += _DATASET
    # Keep earlier, pinned workers byte-identical when rebuilding them.
    if descriptor is not None and not legacy_media:
        worker += _MOUNT_CHECK
    worker += "    raw = dataset.read_bytes()\n"
    if envelope_sha256:
        worker += _UPLOADED_ENVELOPE.format(checksum=json.dumps(envelope_sha256))
    worker += _SCORING
    if mapped:
        worker += '    params.pop("response_parser")\n'
    worker += _THINKING_OPTIONS if thinking else _LEGACY_OPTIONS
    worker += _INFERENCE
    if mapped:
        worker += _MAPPED_ANSWER
    else:
        if strict:
            worker += _CHECK_THINKING_LENGTH
        worker += _THINKING_ANSWER if thinking else _LEGACY_ANSWER
    worker += _SCORE
    if thinking:
        worker += "        row.update(answer)\n"
    worker += _LEGACY_RESULTS if legacy_diagnostics else _DIAGNOSTIC_RESULTS
    if strict:
        worker = worker.replace(_PARALLEL_INFERENCE, _CHECK_FIRST_INFERENCE)
    worker += _PREDICTIONS
    if not legacy_diagnostics:
        worker += "            **diagnostic_metrics,\n"
    if legacy:
        worker = worker.replace(
            _CHECK_HTTP_ERROR, "        except (OSError, urllib.error.URLError):"
        )
    return "\n\n".join(
        [
            loader,
            worker + _METRICS,
            *definitions,
            'if __name__ == "__main__":\n'
            f"    main({json.dumps(binding, sort_keys=True)})\n",
        ]
    )


_PARALLEL_INFERENCE = "zip(*executor.map(infer, range(len(samples))))"
_CHECK_FIRST_INFERENCE = "zip(infer(0), *executor.map(infer, range(1, len(samples))))"


def previous_length_worker(trusted: str) -> str | None:
    """Rebuild pinned Thinking workers that did not reject truncated answers."""
    if _CHECK_THINKING_LENGTH not in trusted:
        return None
    return trusted.replace(_CHECK_THINKING_LENGTH, "", 1)


def previous_thinking_worker(trusted: str) -> str | None:
    """Reproduce pinned workers that required structured reasoning fields."""
    if _MAPPED_ANSWER in trusted:
        return None
    trusted = previous_length_worker(trusted) or trusted
    start, marker, rest = trusted.partition("def _prediction_fields(")
    before, content, rest = rest.partition('    content = message.get("content")')
    body, required, rest = rest.partition(
        '    required = generation.get("require_reasoning", thinking)'
    )
    _, final, end = rest.partition("    if not answer:\n")
    if not (marker and content and required and final):
        return None
    start = start.replace(_CHECK_FIRST_INFERENCE, _PARALLEL_INFERENCE)
    guard = """    if generation.get("require_reasoning", thinking) and not reasoning:
        raise ValueError("assistant message has no nonempty reasoning")
"""
    strip = """    while answer.lower().startswith("<think>"):
        end = answer.lower().find("</think>")
        if end < 0:
            raise ValueError("assistant message has unclosed thinking block")
        answer = answer[end + len("</think>") :].lstrip()
"""
    return start + marker + before + guard + content + body + strip + final + end


def previous_diagnostic_worker(trusted: str) -> str | None:
    """Rebuild workers that only emitted diagnostics with strict dimension F1."""
    if _SCORE_DIAGNOSTICS not in trusted:
        return None
    return trusted.replace(_SCORE_DIAGNOSTICS, _PREVIOUS_SCORE_DIAGNOSTICS, 1)


def previous_media_worker(trusted: str) -> str | None:
    """Rebuild pinned workers that accepted only string image paths."""
    start, marker, rest = trusted.partition("def _image_reference(")
    _, values, rest = rest.partition("def _media_values(")
    before, mime, rest = rest.partition(
        '    if mime_type == "application/octet-stream":'
    )
    _, result, end = rest.partition('    return f"data:{mime_type};base64,{encoded}"')
    if not (marker and values and mime and result):
        return None
    return (
        (start + values + before + result + end)
        .replace(
            "    values = [_image_reference(item) for item in values]",
            "    if not all(isinstance(item, str) for item in values):\n"
            '        raise TypeError("configured media field must contain '
            'string paths or URLs")',
        )
        .replace(
            'if part.get("type") == "image":',
            'if part.get("type") == "image" and isinstance(part.get("path"), str):',
        )
        .replace(
            'if kind == "image":',
            'if kind == "image" and isinstance(part.get("path"), str):',
        )
        .replace("_image_reference(part)", 'part["path"]')
    )


def previous_generation_worker(trusted: str) -> str | None:
    """Reproduce workers pinned before the optional Init generation fallback."""
    start, marker, rest = trusted.partition("        # Preserve both runner aliases")
    _, assignment, end = rest.partition("    return config\n")
    return start + assignment + end if marker and assignment else None


def previous_descriptor_worker(trusted: str) -> str | None:
    """Rebuild pre-unwrapping code from the trusted worker for pinned retries."""
    start, marker, rest = trusted.partition(
        "    # The platform can upload the descriptor"
    )
    _, assignment, end = rest.partition('    config["sample_data"] = sample_data')
    if not marker or not assignment:
        return None
    return (start + assignment + end).replace(
        "    # Re-read the upload at execution to verify the frozen binding.\n"
        '    sample_data = config.get("_uploaded_sample_data", config["sample_data"])',
        '    sample_data = config["sample_data"]',
        1,
    )


def previous_label_worker(trusted: str) -> str | None:
    """Reproduce the pre-mapping scorer from trusted code, never from storage."""
    start, marker, rest = trusted.partition("    def parse_record(raw, context):")
    _, call, end = rest.partition("        case = reward.parse_record(record)\n")
    if not marker or not call:
        return None
    return (
        start
        + "    def parse_record(raw, _context):\n"
        + "        case = reward.parse_record(raw)\n"
        + end
    )


_DESCRIPTOR = r"""
    # Studio may replace the JSON envelope with a mounted upload path.
    expected_descriptor = "__DESCRIPTOR_SHA256__"
    actual = _digest(json.dumps(sample_data, sort_keys=True).encode())
    if actual != expected_descriptor and set(sample_data) == {"dataset"}:
        upload = Path(evaluation_sample_source(sample_data) or "")
        if not upload.is_absolute() or not upload.resolve().is_relative_to(
            mount.resolve()
        ):
            raise ValueError("Frozen Eval descriptor must be in mounted Storage")
        sample_data = json.loads(upload.read_text(encoding="utf-8-sig"))
        actual = _digest(json.dumps(sample_data, sort_keys=True).encode())
    if actual != expected_descriptor:
        raise ValueError("Frozen Eval sample descriptor changed")
    generation = sample_data.get("generation", {})
    if not isinstance(generation, dict):
        raise ValueError("Frozen generation options must be an object")
    for key in ("temperature", "max_tokens", "limit"):
        if key in sample_data:
            if key in generation and sample_data[key] != generation[key]:
                raise ValueError("Conflicting frozen generation option: " + key)
            generation = {**generation, key: sample_data[key]}
    sample_data = {**sample_data, "generation": generation}
"""


_CHECK_HTTP_ERROR = """        except (OSError, urllib.error.URLError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 400:
                detail = exc.read().decode("utf-8", "replace")
                if _context_overflow(detail):
                    raise ValueError(detail[:500]) from exc"""


_WORKER = (
    r"""
import argparse
import base64
import mimetypes
import os
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any


def configure_judge(binding, mount):
    directory = mount / binding["directory"].lstrip("/")
    raw = (directory / "manifest.json").read_bytes()
    if _digest(raw) != binding["manifest_sha256"]:
        raise ValueError("frozen Reward manifest digest changed")
    manifest = json.loads(raw)
    if manifest["judge_kind"] == "code":
        return
    raw = (directory / "calibration.json").read_bytes()
    if _digest(raw) != manifest["files"]["calibration.json"]:
        raise ValueError("frozen Reward calibration digest changed")
    calibration = json.loads(raw)
    config = calibration[0] if calibration else {}
    requested = config.get("judge_profile")
    model = config.get("judge_model")
    profiles = json.loads(os.environ.get("PYROMIND_DATAFLOW_PROFILES", "{}"))
    names = (requested,) if requested else (("vision", "text") if model else ())
    candidates = [profiles[name] for name in names if name in profiles]
    if not requested or model or not profiles:
        candidates.append(os.environ)
    for values in candidates:
        if "DF_API_KEY" in manifest.get("requirements", "") and not values.get(
            "DF_API_KEY"
        ):
            continue
        name = values.get("DF_MODEL_NAME")
        if not name or not values.get("DF_API_URL"):
            continue
        if model and name.rsplit("/", 1)[-1] != model.rsplit("/", 1)[-1]:
            continue
        for field in ("DF_MODEL_NAME", "DF_API_URL", "DF_API_BASE_URL", "DF_API_KEY"):
            os.environ[field] = values.get(field, "")
        return
    raise ValueError(
        "Platform Eval worker has no matching frozen Judge profile "
        "(DF_API_URL and DF_MODEL_NAME, plus DF_API_KEY when required)"
    )


def api(base, route, controls, payload=None):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("EVAL_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(
        base + route,
        headers=headers,
        data=json.dumps(payload).encode() if payload is not None else None,
    )
    retries = controls.get("max_retries", 3)
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(
                request, timeout=controls.get("timeout_seconds", 240)
            ) as response:
                return json.load(response)
"""
    + _CHECK_HTTP_ERROR
    + r"""
            if attempt == retries:
                raise RuntimeError("Platform checkpoint inference failed") from None
            time.sleep(min(2**attempt, 10))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def trajectory(path, row, messages):
    steps = []
    extra = {"eval": {"overall_score": row["overall_score"], "passed": row["passed"]}}
"""
)

_MESSAGES = r"""    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            for index, part in enumerate(content):
                if part.get("type") != "image_url":
                    continue
                header, encoded = part["image_url"]["url"].split(",", 1)
"""

# Storage can use extensionless content hashes. Keep inference input byte-for-byte
# identical to Init and recover the type only when packaging the trajectory.
_STORAGE_IMAGE_HEADER = r"""
                if header == "data:application/octet-stream;base64":
                    signature = base64.b64decode(encoded[:16], validate=True)
                    if signature.startswith(b"\xff\xd8\xff"):
                        header = "data:image/jpeg;base64"
                    elif signature.startswith(b"\x89PNG\r\n\x1a\n"):
                        header = "data:image/png;base64"
                    elif signature.startswith((b"GIF87a", b"GIF89a")):
                        header = "data:image/gif;base64"
                    elif signature[:4] == b"RIFF" and signature[8:12] == b"WEBP":
                        header = "data:image/webp;base64"
"""

_STAGE_MEDIA = r"""
                if not header.startswith("data:image/") or not header.endswith(
                    ";base64"
                ):
                    raise ValueError("Frozen Eval expects images in mounted Storage")
                ext = mimetypes.guess_extension(header[5:-7]) or ".png"
                image = f"image-{len(steps)}-{index}{ext}"
                path.parent.mkdir(parents=True, exist_ok=True)
                (path.parent / image).write_bytes(
                    base64.b64decode(encoded, validate=True)
                )
                content[index] = {"type": "image", "path": image}
                extra.setdefault("image", image)
        steps.append({"index": len(steps), "role": "user", "content": content})
"""
_SAVE_TRAJECTORY = r"""    steps.append(
        {"index": len(steps), "role": "assistant", "content": row["prediction"]}
    )
    save(
        path,
        {
            "schema_version": "ATIF-v1.2",
            "trajectory_id": row["id"],
            "steps": steps,
            "extra": extra,
        },
    )
"""

# Preserve the exact source of existing frozen workers.
_TRAJECTORY = (
    _STAGE_MEDIA
    + _SAVE_TRAJECTORY
    + r"""

def run(config, binding, mount=Path("/workspace")):
    configure_judge(binding, mount)
    reward, spec, prompt = load_reward(binding, mount)
    # Re-read the upload at execution to verify the frozen binding.
    sample_data = config.get("_uploaded_sample_data", config["sample_data"])
"""
)

_DATASET = r"""    dataset = Path(evaluation_sample_source(sample_data))
    if not dataset.is_relative_to(mount) or ".." in dataset.parts:
        raise ValueError("Frozen Eval requires a dataset in mounted Storage")
"""

_MOUNT_CHECK = r"""    if not dataset.resolve().is_relative_to(mount.resolve()):
        raise ValueError("Frozen Eval requires a dataset in mounted Storage")
"""

# Earlier workers verified the raw upload bytes rather than a JSON descriptor.
_UPLOADED_ENVELOPE = r"""    if dataset.is_relative_to(mount / "evaluations/uploads"):
        if _digest(raw) != {checksum}:
            raise ValueError("Eval upload differs from the approved sample envelope")
        sample_data = json.loads(raw)
        dataset = Path(evaluation_sample_source(sample_data))
        if (
            not dataset.is_relative_to(mount) or ".." in dataset.parts
            or not dataset.resolve().is_relative_to(mount.resolve())
        ):
            raise ValueError("Frozen Eval requires a dataset in mounted Storage")
        raw = dataset.read_bytes()
"""

_SCORING = r"""    samples = echomind_load_samples(raw.decode("utf-8-sig"))
    if not samples:
        raise ValueError("Frozen Eval dataset is empty")
    mapping = sample_data.get("dataset_mapping", {})
    if not mapping:
        first = samples[0]
        if "messages" in first:
            mapping = {"messages_field": "messages"}
        else:
            field = next(
                (
                    f
                    for f in ("user_prompt", "prompt", "question", "input")
                    if f in first
                ),
                None,
            )
            mapping = {"user_prompt_field": field}
        mapping["media_field"] = "images" if "images" in first else "image"
    params, controls = echomind_split_generation(sample_data.get("generation", {}))
"""

_LEGACY_OPTIONS = (
    '    if controls.get("limit") or params.keys() - {"temperature", "max_tokens"}:\n'
    '        raise ValueError("Frozen Eval needs complete data and bound options")\n'
)

_THINKING_OPTIONS = r"""    params.pop("require_reasoning", None)
    if controls.get("limit") or params.keys() - {
        "temperature", "max_tokens", "chat_template_kwargs"
    }:
        raise ValueError("Frozen Eval needs complete data and bound options")
"""

_INFERENCE = r"""    base = echomind_openai_endpoint(config)
    model = api(base, "/models", controls)["data"][0]["id"]
    if not isinstance(model, str) or not model:
        raise ValueError("Platform inference advertised no model")
    out = Path(config["output_path"])
    out.mkdir(parents=True, exist_ok=True)

    def infer(index):
        sample = samples[index]
        inputs = _generation_input(sample, mapping)
        for media in _input_media(inputs, mapping):
            if media.startswith("data:image/"):
                continue
            path = _media_path(media, dataset, mapping)
            if "://" in media or not path.resolve().is_relative_to(mount.resolve()):
                raise ValueError("Frozen Eval expects media in mounted Storage")
        request = _default_request(inputs, dataset, model, mapping)
        user = [
            {"role": "user", "content": m["content"]}
            for m in request["messages"]
            if m["role"] == "user"
        ]
        if not user:
            raise ValueError("Frozen evaluation needs user input")
        if mapping.get("messages_field") and _media_values(inputs, mapping):
            if not any(
                part.get("type") == "image_url"
                for message in user if isinstance(message["content"], list)
                for part in message["content"]
            ):
                raise ValueError("Visual messages need inline media references")
        request["messages"] = [{"role": "system", "content": prompt}, *user]
        request.update({"temperature": 0, "max_tokens": 1024, **params})
        response = api(base, "/chat/completions", controls, request)
"""

_LEGACY_ANSWER = r"""        prediction = response["choices"][0]["message"]["content"]
        if not isinstance(prediction, str):
            raise ValueError("Platform inference produced no text")
"""

_CHECK_THINKING_LENGTH = (
    '        if response["choices"][0].get("finish_reason") == "length":\n'
    '            raise ValueError("Thinking output truncated (finish_reason=length)")\n'
)

_THINKING_ANSWER = r"""        answer = _prediction_fields(
            response["choices"][0]["message"], sample_data["generation"]
        )
        prediction = answer["prediction"]
"""

_MAPPED_ANSWER = r"""        answer = _response_fields(
            response["choices"][0], sample_data["generation"]
        )
        prediction = answer["prediction"]
"""

_SCORE = r"""        try:
            case = reward.parse_record(sample, {})
            case["prediction"] = prediction
            score = reward.score_case(case, spec)
        except Exception:
            raise RuntimeError(f"Frozen Reward failed on sample {index}") from None
        if not isinstance(score["passed"], bool):
            raise ValueError("Frozen Reward passed must be boolean")
        row = {
            "id": sample.get("id", sample.get("sample_id")),
            "prediction": prediction,
            "overall_score": score["overall_score"],
            "passed": score["passed"],
        }
        path = out / f"atif/sample-{index:06d}/atif.json"
"""

_LEGACY_RESULTS = r"""        trajectory(path, row, user)
        return row, path

    with ThreadPoolExecutor(max_workers=controls.get("workers", 4)) as executor:
        rows, paths = zip(*executor.map(infer, range(len(samples))))
"""

_PREVIOUS_SCORE_DIAGNOSTICS = r"""        diagnostics = {}
        f1 = score.get("strict_dimension_f1")
        if type(f1) in (float, int) and 0 <= f1 <= 1:
            diagnostics["strict_dimension_f1"] = f1
            for field in (
                "components", "pairs", "false_positives", "false_negatives",
                "invalid_segments",
            ):
                if field in score:
                    diagnostics[field] = score[field]
"""

_SCORE_DIAGNOSTICS = r"""        def numeric_fields(values):
            if not isinstance(values, dict):
                return {}
            return {
                key: value for key, value in values.items()
                if isinstance(key, str) and key.strip()
                and type(value) in (float, int) and math.isfinite(value)
            }

        diagnostics = {}
        for field in ("components", "metrics"):
            if values := numeric_fields(score.get(field)):
                diagnostics[field] = values
        for field in ("false_positives", "false_negatives", "invalid_segments"):
            value = score.get(field)
            if type(value) is int and value >= 0:
                diagnostics[field] = value
        pairs = score.get("pairs")
        if isinstance(pairs, list):
            diagnostics["pairs"] = []
            for pair in pairs:
                if not isinstance(pair, dict):
                    continue
                indices = {k: pair.get(k) for k in ("reference", "prediction")}
                if not all(type(v) is int and v >= 0 for v in indices.values()):
                    continue
                if points := numeric_fields(pair.get("points")):
                    indices["points"] = points
                diagnostics["pairs"].append(indices)
        f1 = score.get("strict_dimension_f1")
        if type(f1) in (float, int) and 0 <= f1 <= 1:
            diagnostics["strict_dimension_f1"] = f1
"""

_DIAGNOSTIC_RESULTS = (
    _SCORE_DIAGNOSTICS
    + r"""        trajectory(path, {**row, "diagnostics": diagnostics}, user)
        return row, path, diagnostics.get("strict_dimension_f1")

    with ThreadPoolExecutor(max_workers=controls.get("workers", 4)) as executor:
        rows, paths, strict = zip(*executor.map(infer, range(len(samples))))
    diagnostic_metrics = {}
    if None not in strict:
        diagnostic_metrics["mean_strict_dimension_f1"] = sum(strict) / len(strict)
"""
)

_PREDICTIONS = r"""    count = len(rows)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    save(
        out / "metrics.json",
        {
"""

_METRICS = r"""            "num_samples": count,
            "ranking_order": ["mean_overall_score", "pass_rate"],
            "mean_overall_score": sum(r["overall_score"] for r in rows) / count,
            "pass_rate": sum(r["passed"] for r in rows) / count,
            "reward_manifest_sha256": binding["manifest_sha256"],
            "dataset_sha256": _digest(raw),
            "prediction_source": "inference",
            "model_id": model,
            "model_path": config.get("model_path"),
            "checkpoint_path": config.get("checkpoint_path"),
        },
    )
    selected = []
    remaining = 50_000_000
    for i in range(min(__ATIF_LIMIT__, count)):
        path = paths[__PREVIEW_INDEX__]
        size = path.stat().st_size
        if size <= min(20_000_000, remaining):
            selected.append(path)
            remaining -= size
    if not selected:
        raise ValueError("ATIF files exceed platform limits")
    atif = Path(config["atif_output_path"])
    if len(selected) == 1:
        atif.parent.mkdir(parents=True, exist_ok=True)
        for image in selected[0].parent.glob("image-*"):
            shutil.copyfile(image, atif.parent / image.name)
        save(atif, json.loads(selected[0].read_bytes()))
    else:
        save(atif, {"atif_files": [str(path) for path in selected]})
    save(
        Path(config["runner_result_path"]),
        {
            "num_samples": count,
            "result_display_type": "custom_html",
            "result_atif_paths": [str(path.relative_to(out)) for path in selected],
            "predictions_path": "predictions.jsonl",
            "metrics_path": "metrics.json",
        },
    )


def main(binding):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(echomind_read_runner_config(args.config), binding)
""".replace("__PREVIEW_INDEX__", _PREVIEW_INDEX).replace(
    "__ATIF_LIMIT__", str(MAX_ATIF_PREVIEW_FILES)
)


def frozen_probe_script(
    worker: str, descriptor: dict, binding: dict, expected: dict
) -> str:
    """Run only the frozen input and reward checks, with no inference endpoint."""
    prefix, marker, _ = worker.rpartition('if __name__ == "__main__":')
    if not marker:
        raise ValueError("Missing frozen worker entry point")
    arguments = json.dumps([descriptor, binding, expected], sort_keys=True)
    return prefix + _FROZEN_PROBE + f"    probe(*json.loads({arguments!r}))\n"


_FROZEN_PROBE = r"""
def probe(descriptor, binding, expected):
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", required=True)
    mount = Path(parser.parse_args().preflight)
    try:
        reward, spec, prompt = load_reward(binding, mount)
        if descriptor.get("task_prompt", prompt) != prompt:
            raise ValueError("Task prompt differs from frozen Reward")
        directory = mount / binding["directory"].lstrip("/")
        manifest = json.loads((directory / "manifest.json").read_bytes())
        source = evaluation_sample_source(descriptor)
        dataset = mount / Path(source).relative_to("/workspace")
        if not dataset.resolve().is_relative_to(mount.resolve()):
            raise ValueError("Invalid frozen dataset mount")
        raw = dataset.read_bytes()
        if _digest(raw) != expected["dataset_sha256"]:
            raise ValueError("Frozen dataset changed")
        samples = echomind_load_samples(raw.decode("utf-8-sig"))
        mapping = descriptor["dataset_mapping"]
        keys = [row.get("id", row.get("sample_id")) for row in samples]
        ids = _digest(json.dumps(sorted(keys), ensure_ascii=False).encode())
        if ids != expected["expected_sample_ids_sha256"]:
            raise ValueError("Frozen sample IDs changed")
        params, controls = echomind_split_generation(descriptor.get("generation", {}))
        params.pop("require_reasoning", None)
        params.pop("response_parser", None)
        if controls.get("limit") or params.keys() - {
            "temperature", "max_tokens", "chat_template_kwargs"
        }:
            raise ValueError("Frozen Eval needs complete data and bound options")
        scored = 0
        for index, sample in enumerate(samples):
            case = reward.parse_record(sample, {})
            if case.get("id") != keys[index]:
                raise ValueError(f"Reward ID mismatch on sample {index}")
            if index >= 3:
                continue
            inputs = _generation_input(sample, mapping)
            for media in _input_media(inputs, mapping):
                if media.startswith("data:image/"):
                    continue
                path = _media_path(media, dataset, mapping)
                if "://" in media or not path.resolve().is_relative_to(mount.resolve()):
                    raise ValueError("Frozen Eval expects mounted media")
            request = _default_request(inputs, dataset, "probe", mapping)
            if not any(m["role"] == "user" for m in request["messages"]):
                raise ValueError("Frozen Eval needs user input")
            if manifest["judge_kind"] == "code":
                text = sample.get("answer", sample.get("gt", ""))
                case["prediction"] = text if isinstance(text, str) else json.dumps(text)
                score = reward.score_case(case, spec)
                if not isinstance(score.get("passed"), bool):
                    raise ValueError("Frozen Reward passed must be boolean")
                scored += 1
        result = {
            "references_sha256": expected["dataset_sha256"],
            "sample_count": len(samples),
            "probe_count": min(3, len(samples)),
            "mock_scored": scored,
            "ranking_order": ["mean_overall_score", "pass_rate"],
        }
    except Exception as error:
        result = {"error": f"{type(error).__name__}: {str(error)[:500]}"}
    print("EVAL_PREFLIGHT=" + json.dumps(result))


if __name__ == "__main__":
"""
