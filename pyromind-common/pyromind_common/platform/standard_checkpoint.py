"""Build the same managed GT worker for the sandbox probe and platform Run."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import textwrap
from pathlib import PurePosixPath

from pyromind_common.platform.evaluation_dataset_loader import (
    echomind_checkpoint_options,
    evaluation_sample_source,
)
from pyromind_common.platform.evaluation_jobs import (
    InvalidEvaluationScript,
    read_checkpoint_inputs,
    sample_envelope,
    validated_submission_script,
)
from pyromind_common.platform.frozen_checkpoint import (
    checkpoint_output_helpers,
    inference_helpers,
)
from pyromind_common.platform.paths import to_storage_api_path
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
    EvidenceRangeReader,
)


SCORING_MODULES = frozenset(
    {
        "collections",
        "copy",
        "csv",
        "dataclasses",
        "decimal",
        "difflib",
        "enum",
        "fractions",
        "functools",
        "hashlib",
        "io",
        "itertools",
        "json",
        "math",
        "operator",
        "re",
        "statistics",
        "string",
        "typing",
        "unicodedata",
    }
)


def _table_columns(
    storage: EvaluationStorage, rubric: str, source: str
) -> dict[str, list[str]]:
    """Offer column names only. Full validation still runs inside the sandbox."""
    if not isinstance(storage, EvidenceRangeReader):
        return {}
    hints = {}
    paths = sorted(set(re.findall(r"/workspace/[\w./+-]+\.jsonl\b", rubric)) - {source})
    for path in paths[:3]:
        if ".." in PurePosixPath(path).parts:
            continue
        try:
            prefix = storage.read_evidence_range(to_storage_api_path(path), 0, 16_384)
            if not isinstance(prefix, bytes) or not prefix.strip():
                continue
            row = json.loads(prefix.lstrip().split(b"\n", 1)[0])
        except (
            EvaluationStorageMissingError,
            EvaluationStorageUnavailableError,
            ValueError,
            RecursionError,
        ):
            continue
        if isinstance(row, dict):
            hints[path] = sorted(
                name
                for name in row
                if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,63}", name)
            )[:64]
    return hints


def is_parity_reference(rubric: str, path: str, source: str) -> bool:
    """Only explicit reference-only uses qualify. Ambiguous programs stay CLIs."""
    if re.search(
        r"\b(?:argv|argparse|parse_args|click|typer|docopt|sys\.stdin)\b", source
    ):
        return False
    uses = list(re.finditer(re.escape(path) + r"(?![\w./+-])", rubric))
    return bool(uses) and all(
        re.search(
            r"(?:\bparity (?:against|with)|\breference (?:implementation|only)|"
            r"仅(?:作|用作)对照|一致性对照)\s*[:：]?\s*[`'\"]?$",
            rubric[: m.start()],
            re.IGNORECASE,
        )
        for m in uses
    )


def prepare_protocol(
    storage: EvaluationStorage, sample_data: str, rubric: str, baseline: dict
) -> tuple[dict, dict] | None:
    """Bind to the approved Init. Other tasks retain their own scorers."""
    source = evaluation_sample_source(sample_envelope(sample_data))
    if (
        not source
        or not source.startswith("/workspace/")
        or not baseline.get("dataset_mapping")
        or not baseline.get("task_prompt")
        or not baseline.get("evaluation_config_path")
    ):
        return None
    identity, examples, generation = read_checkpoint_inputs(
        storage, sample_data, baseline, examples=True
    )
    if not identity:
        raise EvaluationStorageUnavailableError(
            "Validation dataset is not readable yet"
        )
    checksum = identity["dataset_sha256"]
    if checksum != baseline.get("dataset_sha256"):
        if baseline.get("dataset_path") and to_storage_api_path(
            source
        ) == to_storage_api_path(baseline["dataset_path"]):
            raise InvalidEvaluationScript("The approved Init dataset has changed")
        return None
    if (
        identity["expected_sample_count"] != baseline.get("num_samples")
        or not identity.get("expected_sample_ids_sha256")
        or identity["expected_sample_ids_sha256"] != baseline.get("sample_ids_sha256")
    ):
        raise InvalidEvaluationScript("Validation count or sample IDs differ from Init")
    if not generation:
        raise EvaluationStorageUnavailableError(
            "Approved Init generation is not readable"
        )
    if generation.get("response_parser") and not baseline.get(
        "evaluation_config_sha256"
    ):
        raise InvalidEvaluationScript(
            "Response mapping requires a verified Init configuration"
        )
    options, *_ = echomind_checkpoint_options(
        {"generation": generation}, identity["expected_sample_count"]
    )
    if options.get("max_tokens", 1024) != baseline.get("max_tokens", 1024):
        raise InvalidEvaluationScript(
            "Generation max_tokens differs from the approved Init"
        )
    binding = {
        **identity,
        "dataset_path": source,
        "dataset_mapping": baseline["dataset_mapping"],
        "task_prompt": baseline["task_prompt"],
        "generation": generation,
        "scorers": {},
    }
    if baseline.get("evaluation_config_sha256"):
        binding["evaluation_config_sha256"] = baseline["evaluation_config_sha256"]
    evidence = {
        "dataset_identity": identity,
        "dataset_examples": examples,
        "scorer_sources": {},
        "allowed_imports": sorted(SCORING_MODULES),
        "input_mapping": baseline["dataset_mapping"],
        "table_first_row_columns": _table_columns(storage, rubric, source),
    }
    # A baseline implementation cited for parity may have fixed local inputs.
    # Running it as "program targets predictions" would score the wrong data.
    programs = sorted(set(re.findall(r"/workspace/[\w./+-]+\.py\b", rubric)))
    for path in programs:
        if ".." in PurePosixPath(path).parts or len(programs) > 3:
            raise InvalidEvaluationScript(
                "Invalid scoring program paths in approved rubric"
            )
        raw = storage.read(path.removeprefix("/workspace"))
        source_text = raw.decode("utf-8-sig")
        parity = is_parity_reference(rubric, path, source_text)
        programs_key = "parity_references" if parity else "scorers"
        source_key = "parity_sources" if parity else "scorer_sources"
        binding.setdefault(programs_key, {})[path] = hashlib.sha256(raw).hexdigest()
        evidence.setdefault(source_key, {})[path] = (
            source_text
            if len(source_text) <= 16000
            else source_text[:7000] + "\n…\n" + source_text[-9000:]
        )
    return binding, evidence


def _check_adapter(source: str) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise InvalidEvaluationScript(f"adapter:{exc.lineno}: {exc.msg}") from exc
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    for name, count in (("load_references", 1), ("score_predictions", 3)):
        if name not in functions or len(functions[name].args.args) != count:
            raise InvalidEvaluationScript(
                f"Define {name} with {count} positional arguments"
            )
    # The sandbox provides isolation. This check only constrains the API.
    for node in ast.walk(tree):
        imports = []
        if isinstance(node, ast.Import):
            imports = [n.name for n in node.names]
        elif isinstance(node, ast.ImportFrom):
            imports = [node.module or ""]
        for module in imports:
            if module.split(".")[0] not in SCORING_MODULES:
                if module in {"os", "os.path", "posixpath", "pathlib"}:
                    raise InvalidEvaluationScript(
                        f"Remove import {module}. Compare path strings with "
                        "removeprefix and rsplit without file access."
                    )
                raise InvalidEvaluationScript(
                    f"Remove import {module}. Use load_table or run_scorer"
                )
        if isinstance(node, (ast.Global, ast.Nonlocal)) or (
            isinstance(node, ast.Name)
            and node.id
            in {
                "open",
                "exec",
                "eval",
                "globals",
                "__import__",
                "compile",
                "api",
                "os",
                "sys",
                "subprocess",
                "urllib",
            }
        ):
            raise InvalidEvaluationScript(
                "Only implement task scoring. Use load_table or run_scorer"
            )


def standard_checkpoint_script(binding: dict, adapter: str) -> str:
    if not adapter or len(adapter.encode()) > 128_000:
        raise InvalidEvaluationScript("Provide a scoring adapter up to 128 KB")
    _check_adapter(adapter)
    writer, outputs = checkpoint_output_helpers()
    source = "\n\n".join(
        [
            _HEADER,
            *inference_helpers(response_fields=True),
            writer,
            _ADAPTER
            + textwrap.indent(adapter.strip(), "    ")
            + "\n    return load_references, score_predictions\n",
            _WORKER + outputs,
            _MAIN + f"    main(json.loads({json.dumps(binding, sort_keys=True)!r}))\n",
        ]
    )
    return validated_submission_script(
        source,
        failed_script_sha256=None,
        require_sample_loader=True,
        use_repair_script=False,
        require_checkpoint_options=True,
    )


_HEADER = r"""from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore, Event
from typing import Any


def checksum(value):
    return hashlib.sha256(value).hexdigest()


def fingerprint(value):
    return checksum(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, allow_nan=False
        ).encode()
    )


def mounted(path, mount):
    file = mount / Path(path).relative_to("/workspace")
    if not file.resolve().is_relative_to(mount.resolve()) or ".." in file.parts:
        raise ValueError("Expected a file in mounted Storage")
    return file


def api(base, route, timeout, retries, payload=None, retry_codes=None):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("EVAL_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(
        base + route,
        headers=headers,
        data=json.dumps(payload).encode() if payload is not None else None,
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.load(response)
        except (OSError, urllib.error.URLError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (
                408,
                429,
                500,
                502,
                503,
                504,
            ):
                if exc.code == 400 and _context_overflow(
                    exc.read().decode("utf-8", "replace")
                ):
                    raise ValueError(
                        "Checkpoint inference context length exceeded"
                    ) from exc
                raise RuntimeError(f"Checkpoint inference HTTP {exc.code}") from exc
            if attempt == retries:
                raise RuntimeError(
                    "Checkpoint inference transport retries exhausted"
                ) from exc
            if retry_codes is not None:
                retry_codes.append(getattr(exc, "code", None))
            time.sleep(min(2**attempt, 10))


def save_lines(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            )


def host_scorer(path, targets, predictions, args, binding, mount):
    script = mounted(path, mount)
    if (
        path not in binding["scorers"]
        or checksum(script.read_bytes()) != binding["scorers"][path]
    ):
        raise ValueError(
            "Scoring program missing or different from the approved program"
        )
    if not isinstance(args, (tuple, list)):
        raise ValueError("Expected a list or tuple of scorer CLI arguments")
    joined = "--manifest targets --gold targets --predictions predictions"
    target_count = args.count("targets")
    prediction_count = args.count("predictions")
    if (target_count, prediction_count) != (1, 1) and list(args) != joined.split():
        raise ValueError(
            f"Expected one targets and one predictions argument or {joined}, "
            f"got targets={target_count}, predictions={prediction_count}"
        )
    with tempfile.TemporaryDirectory(prefix="gt-") as directory:
        root = Path(directory)
        files = {
            "targets": root / "targets.jsonl",
            "predictions": root / "predictions.jsonl",
        }
        save_lines(files["targets"], targets)
        save_lines(files["predictions"], predictions)
        cmd = [
            sys.executable,
            "-I",
            "-B",
            str(script),
            *(str(files.get(x, x)) for x in args),
        ]
        result = subprocess.run(
            cmd,
            cwd=root,
            timeout=60,
            capture_output=True,
            text=True,
            env={"HOME": directory, "PATH": os.defpath, "TMPDIR": directory},
        )
        if result.returncode:
            detail = (result.stderr or result.stdout).strip().splitlines()
            raise ValueError(
                "Scorer CLI failed. Check positional targets predictions. "
                + (
                    " ".join(detail[-2:])[:320]
                    if detail
                    else f"exit={result.returncode}"
                )
            )
        return result.stdout


def build_request(sample, binding, dataset, model, mount, params):
    mapping = binding["dataset_mapping"]
    inputs = _generation_input(sample, mapping)
    for media in _input_media(inputs, mapping):
        if media.startswith("data:image/"):
            continue
        if "://" in media:
            raise ValueError("Expected mounted evaluation media")
        path = _media_path(media, dataset, mapping)
        if not path.resolve().is_relative_to(mount.resolve()) or not path.is_file():
            raise ValueError("Missing or unmounted evaluation media")
    request = _default_request(inputs, dataset, model, mapping)
    user = [
        {"role": "user", "content": m["content"]}
        for m in request["messages"]
        if m["role"] == "user"
    ]
    if not user:
        raise ValueError("Generation requires user input")
    system = [
        {"role": "system", "content": m["content"]}
        for m in request["messages"]
        if mapping.get("system_prompt_field") and m["role"] == "system"
    ]
    request["messages"] = [
        *(system or [{"role": "system", "content": binding["task_prompt"]}]),
        *user,
    ]
    request.update({"temperature": 0, "max_tokens": 1024, **params})
    return request, user
"""

_ADAPTER = r"""def task_adapter(mount, binding, scorer_calls):
    for reference, expected in binding.get("parity_references", {}).items():
        if checksum(mounted(reference, mount).read_bytes()) != expected:
            raise ValueError("Parity reference changed after approval")

    def load_table(path):
        return echomind_load_samples(
            mounted(path, mount).read_text(encoding="utf-8-sig")
        )

    def run_scorer(path, targets, predictions, args=("targets", "predictions")):
        output = host_scorer(path, targets, predictions, args, binding, mount)
        scorer_calls.add(path)
        return output
"""

_WORKER = r"""def check_scores(result, ids):
    if not isinstance(result, dict):
        raise ValueError("score_predictions must return a dict")
    metrics, order, details = (
        result.get(k) for k in ("metrics", "ranking_order", "per_sample")
    )
    if not isinstance(metrics, dict) or not isinstance(order, list) or not order:
        raise ValueError("Expected metrics dict and nonempty ranking_order list")
    if not isinstance(details, dict) or set(details) != set(ids):
        raise ValueError("per_sample keys must be all input IDs")
    if not all(isinstance(v, dict) for v in details.values()):
        raise ValueError("Each per_sample entry must be a dict")
    for field in order:
        name = field.removeprefix("-")
        value = metrics.get(name)
        if value is None:
            value = metrics
            for part in name.split("."):
                value = value.get(part) if isinstance(value, dict) else None
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Missing or non-numeric ranking metric: {field}")
    json.dumps(result, allow_nan=False)
    return metrics, order, details


def run(config, binding, mount, probe):
    worker_started_at_ms = round(time.time() * 1000)
    started = time.monotonic()
    dataset = mounted(binding["dataset_path"], mount)
    if (
        not probe
        and evaluation_sample_source(config["sample_data"])
        != binding["dataset_path"]
    ):
        raise ValueError("Evaluation requires the approved dataset path")
    raw = dataset.read_bytes()
    if checksum(raw) != binding["dataset_sha256"]:
        raise ValueError("Dataset bytes differ from Init")
    samples = echomind_load_samples(raw.decode("utf-8-sig"))
    id_field = binding["dataset_mapping"].get("id_field", "id")
    ids = [str(sample[id_field]) for sample in samples]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or len(ids) != binding["expected_sample_count"]
        or fingerprint(sorted(ids)) != binding["expected_sample_ids_sha256"]
    ):
        raise ValueError("Dataset count or IDs differ from Init")
    params, workers, timeout, retries = echomind_checkpoint_options(
        config, len(samples), binding["generation"]
    )
    scorer_calls = set()
    load_refs, score = task_adapter(mount, copy.deepcopy(binding), scorer_calls)
    references = load_refs(copy.deepcopy(samples))
    if not isinstance(references, dict) or set(references) != set(ids):
        raise ValueError(
            "load_references must return a dict keyed by all original string IDs"
        )
    if not all(isinstance(text, str) for text in references.values()):
        raise ValueError(
            "Every reference must be a string, serialize structured answers as JSON"
        )
    reference_hash = fingerprint(references)
    if not probe and reference_hash != binding["references_sha256"]:
        raise ValueError("References changed after preflight")
    if probe:
        preview_hash = fingerprint({k: references[k] for k in preview_ids(ids)})
        samples = samples[:3]
        ids = ids[: len(samples)]
        references = {k: references[k] for k in ids}
        for sample in samples:
            build_request(sample, binding, dataset, "preflight", mount, params)
        predictions = references.copy()
    else:
        validated = time.monotonic()
        base = echomind_openai_endpoint(config)
        model = api(base, "/models", timeout, retries)["data"][0]["id"]
        if not isinstance(model, str) or not model or not config.get("model_path"):
            raise ValueError("Missing bound model for checkpoint inference")
        out = Path(config["output_path"])
        out.mkdir(parents=True, exist_ok=True)

        paths = [out / f"atif/sample-{i:06d}/atif.json" for i in range(len(ids))]
        io_workers = min(4, workers)
        slots = BoundedSemaphore(io_workers)
        stop_dispatch = Event()

        def stage(index, user):
            try:
                return stage_messages(paths[index], copy.deepcopy(user))
            except Exception:
                stop_dispatch.set()
                raise
            finally:
                slots.release()

        def infer(pair):
            if stop_dispatch.is_set():
                return None
            try:
                return predict(*pair)
            except Exception:
                # A partial batch cannot be scored. Stop queued work at the
                # source rather than waiting for map() to yield this index.
                stop_dispatch.set()
                raise

        def predict(index, sample):
            payload, user = build_request(
                sample, binding, dataset, model, mount, params
            )
            retry_codes = []
            sent = time.monotonic()
            response = api(
                base, "/chat/completions", timeout, retries, payload, retry_codes
            )
            answer = _response_fields(response["choices"][0], binding["generation"])
            received = time.monotonic()
            # Never queue an entire dataset of base64 strings behind a slow mount.
            slots.acquire()
            try:
                pending = media.submit(stage, index, user)
            except BaseException:
                slots.release()
                raise
            duration = round(1000 * (received - sent))
            return (
                answer, received, pending, duration,
                len(retry_codes), retry_codes.count(429),
            )

        ready = time.monotonic()
        with ThreadPoolExecutor(max_workers=io_workers) as media:
            pairs = enumerate(samples)
            checked = []
            if binding["generation"].get("require_reasoning"):
                checked.append(infer(next(pairs)))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                results = executor.map(infer, pairs)
                answers, responses, pending, durations, attempts, limited = zip(
                    *checked, *filter(None, results)
                )
            # Rethrow the original write error before scoring a partial dataset.
            prepared = [future.result() for future in pending]
            if len(prepared) != len(ids):
                raise RuntimeError("Incomplete evaluation trajectories")
            predictions = {k: row["prediction"] for k, row in zip(ids, answers)}
        staged = time.monotonic()
        save_lines(
            out / "predictions.jsonl",
            [{"id": k, **row} for k, row in zip(ids, answers)],
        )
    scoring = time.monotonic()
    result = score(copy.deepcopy(samples), references.copy(), predictions.copy())
    metrics, order, details = check_scores(result, ids)
    if set(binding["scorers"]) - scorer_calls:
        raise ValueError(
            "Use run_scorer for the probe and the full evaluation"
        )
    if probe:
        return {
            "references_sha256": reference_hash,
            "preview_references_sha256": preview_hash,
            "probe_count": len(ids),
            "sample_count": binding["expected_sample_count"],
            "cli_count": len(scorer_calls),
            "ranking_order": order,
        }
    if order != binding["ranking_order"]:
        raise ValueError("Metric order changed after preflight")
    scored = time.monotonic()
    count = len(ids)
    save(
        out / "metrics.json",
        {
            **metrics,
            "num_samples": count,
            "ranking_order": order,
            "dataset_sha256": binding["dataset_sha256"],
            "sample_ids_sha256": binding["expected_sample_ids_sha256"],
            "references_sha256": reference_hash,
            "prediction_source": "inference",
            "num_successful_predictions": count,
            "num_inference_failures": 0,
            "model_id": model,
            "model_path": config["model_path"],
            "checkpoint_step": config["checkpoint_step"],
            "checkpoint_path": config["checkpoint_path"],
        },
    )

    def finalize(index):
        key = ids[index]
        row = {
            "id": key,
            "prediction": predictions[key],
            "overall_score": details[key].get("overall_score"),
            "passed": details[key].get("passed"),
            "diagnostics": {**details[key], "reference": references[key]},
        }
        trajectory(paths[index], row, prepared[index])

    with ThreadPoolExecutor(max_workers=io_workers) as io:
        list(io.map(finalize, range(count)))

    request_counts = {
        "samples": count,
        "retried_samples": sum(n > 0 for n in attempts),
        "retries": sum(attempts),
        "rate_limited": sum(limited),
    }

    def worker_timings():
        # Nearest-rank request latency includes recovered transport retries.
        # Concurrent requests overlap and are not additive with worker stages.
        elapsed = sorted(durations)
        now = time.monotonic()
        return {
            "input_validation": round(1000 * (validated - started)),
            "model_lookup": round(1000 * (ready - validated)),
            "first_response": round(1000 * (min(responses) - ready)),
            "inference": round(1000 * (max(responses) - ready)),
            "request_p50": elapsed[math.ceil(count * 0.50) - 1],
            "request_p95": elapsed[math.ceil(count * 0.95) - 1],
            "request_max": elapsed[-1],
            "media_drain": round(1000 * (staged - max(responses))),
            "scoring": round(1000 * (scored - scoring)),
            "output": round(1000 * (scoring - staged + now - scored)),
            "total": round(1000 * (now - started)),
        }
"""

_MAIN = r"""def main(binding):
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--preflight")
    args = parser.parse_args()
    if args.preflight:
        try:
            result = run(
                {"generation": binding["generation"]},
                binding,
                Path(args.preflight),
                True,
            )
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {str(error)[:500]}"}
        print("EVAL_PREFLIGHT=" + json.dumps(result))
    else:
        run(
            echomind_read_runner_config(args.config),
            binding,
            Path("/workspace"),
            False,
        )


if __name__ == "__main__":
"""
