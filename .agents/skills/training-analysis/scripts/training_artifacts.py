"""Executed workflow provenance and read-only discovery on the Storage mount."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from pathlib import Path, PurePosixPath
from typing import Any


def storage_path(value: str) -> str:
    if any(marker in value for marker in ("${", "{{", "}}")):
        raise ValueError(f"Unresolved Storage path: {value!r}")
    for mount in ("/workspace", "/target-workspace"):
        if value == mount or value.startswith(f"{mount}/"):
            value = value[len(mount) :] or "/"
            break
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or str(path) == "/":
        raise ValueError(f"Unresolved Storage path: {value!r}")
    return str(path)


def agent_storage_path(value: str) -> str:
    return f"/workspace{storage_path(value)}"


def resolve_artifacts(
    client: Any, task_id: str, training_node_id: str | None = None
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    import yaml
    from platform_output import parse_node_output
    from train_analysis import _find_nodes, _node_identifier, _node_type

    payload = client.task_workflow_result(task_id)

    def graph_from(value):
        if any(
            isinstance(value.get(key), list)
            for key in ("nodes", "node_list", "node_infos")
        ):
            return value
        for key in ("workflow", "data"):
            if isinstance(value.get(key), dict):
                nested = graph_from(value[key])
                if nested:
                    return nested
        return {}

    graph = graph_from(payload) or payload
    nodes = _find_nodes(graph)
    by_id = {_node_identifier(node): node for node in nodes}
    train_nodes = [
        node
        for node in nodes
        if ("Train" in _node_type(node) or "train" in _node_type(node))
        and "Config" not in _node_type(node)
    ]
    if training_node_id:
        train_nodes = [
            node for node in train_nodes if _node_identifier(node) == training_node_id
        ]
    if not train_nodes:
        raise ValueError("No matching training node in the executed task")
    # Whitelist provenance: training configs may contain credentials.
    allowed = (
        "model_path",
        "base_model",
        "model_config",
        "lora_config",
        "grpo_extra_config",
        "train_data_path",
        "val_data_path",
        "eval_data_path",
        "dataset_config",
        "training_config",
        "save_steps",
        "eval_steps",
    )
    needed = {*allowed, "output_path"}
    cache: dict[str, dict[str, Any]] = {}

    def fetch(node_id: str) -> dict[str, Any]:
        return parse_node_output(client.node_output(node_id, task_id))

    def output(node_id: str) -> dict[str, Any]:
        if node_id not in cache:
            cache[node_id] = fetch(node_id)
        return cache[node_id]

    def resolve(value: Any, seen: set[str]) -> Any:
        if isinstance(value, dict):
            source = value.get("node_id") or value.get("nodeId")
            key = value.get("output") or value.get("output_name")
            if source is not None and key:
                source = str(source)
                if source in seen:
                    return None
                return resolve(output(source).get(str(key)), seen | {source})
            return {k: resolve(v, seen) for k, v in value.items()}
        return value

    def parameters(node: dict[str, Any], *, training: bool = False) -> dict[str, Any]:
        data = node.get("data", {})
        combined = {}
        for owner in (data, node):
            if isinstance(owner, dict):
                for key in ("config", "inputs", "parameters", "resolved_inputs"):
                    raw = owner.get(key)
                    if isinstance(raw, str):
                        try:
                            raw = json.loads(raw)
                        except ValueError:
                            continue
                    if isinstance(raw, dict):
                        combined.update(raw)
        if training:
            combined = {k: v for k, v in combined.items() if k in needed}
        return resolve(combined, set())

    # Resolve graph-bound inputs from the executed graph, never the current DSL.
    edges = graph.get("edges", [])
    results = []
    for node in train_nodes:
        node_id = _node_identifier(node)
        config = parameters(node, training=True)
        inputs = [
            edge
            for edge in edges
            if str(edge.get("target")) == node_id
            and edge.get("targetHandle") in needed
            and edge.get("sourceHandle")
        ]
        # Fetch independent ports once per source. Apply values in graph order.
        sources = list(
            dict.fromkeys(
                str(edge.get("source"))
                for edge in inputs
                if str(edge.get("source")) not in cache
            )
        )
        if len(sources) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(sources))) as pool:
                cache.update(zip(sources, pool.map(fetch, sources), strict=True))
        for edge in inputs:
            source = str(edge.get("source"))
            field = edge["targetHandle"]
            source_field = edge["sourceHandle"]
            resolved = output(source).get(source_field)
            if resolved is not None:
                config[field] = resolved
            elif source in by_id:
                upstream = parameters(by_id[source])
                if source_field in upstream:
                    config[field] = upstream[source_field]
        issues = []
        raw_path = config.get("output_path")
        if not isinstance(raw_path, str) and node_id:
            raw_path = output(node_id).get("model_output_path")
        path = None
        try:
            if isinstance(raw_path, str):
                path = agent_storage_path(raw_path)
        except ValueError as exc:
            issues.append(str(exc))
        if path is None:
            issues.append(
                "output_path could not be resolved from executed inputs/outputs"
            )
        # Config builders emit JSON/YAML text on their named output ports.
        for key in ("model_config", "dataset_config", "training_config", "lora_config"):
            value = config.get(key)
            if isinstance(value, str):
                try:
                    parsed = yaml.safe_load(value)
                    if isinstance(parsed, dict):
                        config[key] = parsed
                except yaml.YAMLError:
                    issues.append(f"unparsed_{key}")
        model_config = config.get("model_config")
        if isinstance(model_config, dict):
            config.setdefault("model_path", model_config.get("model_path"))
        results.append(
            {
                "training_node_id": node_id,
                "training_type": _node_type(node),
                "training_method": "lora"
                if config.get("lora_config")
                else "full_or_unknown",
                "output_path": path,
                "inputs": {key: config[key] for key in allowed if key in config},
                "issues": issues,
            }
        )
    return {
        "schema_version": 1,
        "task_id": task_id,
        "training_nodes": results,
        "requires_node_selection": len(results) > 1,
    }


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _adapter_flags(chunk: bytes, width: int, exponent: int) -> tuple[bool, bool]:
    """Check packed little-endian floats without decoding individual values."""
    lanes = int.from_bytes(
        (b"\x01" + bytes(width - 1)) * (len(chunk) // width), "little"
    )
    bits = int.from_bytes(chunk, "little")
    signs = lanes << (width * 8 - 1)
    # Clearing sign and fraction isolates each exponent. Adding its low bit
    # reaches that lane's sign only for NaN/Inf, never spilling into the next.
    increment = exponent & -exponent
    finite = not (((bits & (lanes * exponent)) + lanes * increment) & signs)
    return finite, not (bits & (signs - lanes))


def _adapter_signal(path: Path) -> tuple[dict, dict]:
    """Bounded, CPU-only inspection. Do not load pickles or trust header offsets."""
    size = path.stat().st_size
    if size > 256 * 1024**2 or path.is_symlink():
        return {}, {}
    # Floating-point exponent masks detect NaN/Inf, including BF16.
    types = {
        "BF16": ("<H", 0x7F80),
        "F16": ("<H", 0x7C00),
        "F32": ("<I", 0x7F800000),
        "F64": ("<Q", 0x7FF0000000000000),
    }
    digests = {}
    b_count = zero_count = 0
    finite = True
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= min(size - 8, 8 * 1024**2):
            return {}, {}
        header = json.loads(stream.read(length))
        if not isinstance(header, dict):
            return {}, {}
        header.pop("__metadata__", None)
        position = 0
        for name, item in sorted(
            header.items(), key=lambda pair: pair[1]["data_offsets"][0]
        ):
            start, end = item["data_offsets"]
            shape = item["shape"]
            fmt, mask = types[item["dtype"]]
            width = struct.calcsize(fmt)
            if (
                type(start) is not int
                or type(end) is not int
                or start != position
                or not start < end <= size - 8 - length
                or not isinstance(shape, list)
                or len(shape) > 16
                or not all(type(n) is int and 0 < n <= size for n in shape)
                or end - start != math.prod(shape) * width
            ):
                return {}, {}
            sha = hashlib.sha256()
            zero = True
            while position < end:
                chunk = stream.read(min(end - position, 1024**2))
                if not chunk or len(chunk) % width:
                    return {}, {}
                position += len(chunk)
                sha.update(chunk)
                chunk_finite, chunk_zero = _adapter_flags(chunk, width, mask)
                finite = finite and chunk_finite
                zero = zero and chunk_zero
            digests[name] = (item["dtype"], shape, sha.hexdigest())
            if "lora_B" in name.split("."):
                b_count += 1
                zero_count += int(zero)
        if not digests or position != size - 8 - length:
            return {}, {}
    digest = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    return (
        {
            "sha256": digest,
            "finite": finite,
            "b_tensors": b_count,
            "zero_b_tensors": zero_count,
        },
        digests,
    )


def _training_log_summary(history: Any, step: int) -> dict:
    """Summarize observed log entries, not unlogged steps or evaluation scores."""
    if not isinstance(history, list):
        return {}
    metrics = (
        "step_time",
        "train_runtime",
        "train_samples_per_second",
        "train_steps_per_second",
        "learning_rate",
        "completions/mean_length",
        "completions/max_length",
        "completions/clipped_ratio",
        "loss",
        "reward",
        "reward_std",
        "grad_norm",
    )
    summary = {}
    for key in metrics:
        signed = key in {"reward", "loss"}
        values = [
            row[key]
            for row in history
            if isinstance(row, dict)
            and type(row.get("step")) is int
            and 0 < row["step"] <= step
            and type(row.get(key)) in (int, float)
            and abs(row[key]) < 1e100
            and (signed or row[key] >= 0)
        ]
        if values:
            summary[key] = {
                "count": len(values),
                "mean": sum(values) / len(values),
                "max": max(values),
                "zero": values.count(0),
            }
    return summary


def inspect_checkpoint(
    path: Path, step: int, reference: str, base_model: str | None = None
) -> dict[str, Any]:
    names = {entry.name for entry in path.iterdir() if entry.is_file()}
    kind = (
        "lora"
        if "adapter_config.json" in names
        else "full"
        if "config.json" in names
        else "unknown"
    )
    issues = []
    if kind == "lora":
        config = json.loads((path / "adapter_config.json").read_text())
        base_model = config.get("base_model_name_or_path") or base_model
        if isinstance(base_model, str) and base_model.startswith(
            ("/workspace/", "/target-workspace/")
        ):
            base_model = agent_storage_path(base_model)
        if not base_model:
            issues.append("missing_base_model")
        required = [
            name
            for name in ("adapter_model.safetensors", "adapter_model.bin")
            if name in names
        ]
    else:
        required = [
            name for name in ("model.safetensors", "pytorch_model.bin") if name in names
        ]
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            if name in names:
                index = json.loads((path / name).read_text())
                required.extend(set(index.get("weight_map", {}).values()))
        if "config.json" not in names:
            issues.append("missing_model_config")
    if not required:
        issues.append("missing_weights")
    for name in required:
        file = path / name
        if (
            PurePosixPath(name).name != name
            or not file.is_file()
            or file.stat().st_size == 0
        ):
            issues.append("missing_or_empty_weight:" + name)
    summary = {}
    counters = {}
    state_file = path / "trainer_state.json"
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if not isinstance(state, dict):
            raise ValueError("Expected a trainer state object")
        actual = state.get("global_step")
        if actual is not None and (type(actual) is not int or actual != step):
            issues.append("trainer_state_step_mismatch")
        elif actual == step:
            # Only expose numeric counters from this checkpoint, never raw state.
            counters = {
                key: value
                for key in (
                    "global_step",
                    "max_steps",
                    "train_batch_size",
                    "save_steps",
                )
                if type(value := state.get(key)) is int and 0 < value < 2**63
            }
            epoch = state.get("epoch")
            if type(epoch) in (int, float) and 0 <= epoch < 1e100:
                counters["epoch"] = epoch
            summary = _training_log_summary(state.get("log_history"), step)
    return {
        **({"trainer_state": counters} if counters else {}),
        **({"training_log_summary": summary} if summary else {}),
        "step": step,
        "path": reference,
        "kind": kind,
        "base_model": base_model,
        "complete": not issues,
        "issues": issues,
    }


def discover(
    directory: str, mount: str = "/workspace", base_model: str | None = None
) -> dict[str, Any]:
    logical_path = storage_path(directory)
    reference = agent_storage_path(directory)
    root = Path(mount) / logical_path.lstrip("/")
    if not root.is_dir():
        raise FileNotFoundError(
            f"Training output directory is unavailable: {reference}"
        )
    checkpoints = []
    evaluations = []
    for path in root.iterdir():
        if path.is_dir():
            checkpoint = re.fullmatch(r"checkpoint-(\d+)", path.name)
            if checkpoint:
                step = int(checkpoint[1])
            else:
                state_file = path / "trainer_state.json"
                if not state_file.is_file():
                    continue
                try:
                    state = json.loads(state_file.read_text())
                except (OSError, ValueError):
                    continue
                step = state.get("global_step") if isinstance(state, dict) else None
                if type(step) is not int or step < 0:
                    continue
            model_path = str(PurePosixPath(reference) / path.relative_to(root))
            try:
                checkpoints.append(
                    inspect_checkpoint(path, step, model_path, base_model)
                )
            except (OSError, ValueError, TypeError) as exc:
                checkpoints.append(
                    {
                        "step": step,
                        "path": model_path,
                        "kind": "unknown",
                        "complete": False,
                        "issues": [str(exc)],
                    }
                )
        elif path.is_file() and (
            evaluation := re.fullmatch(r"eval_step_(\d+)\.jsonl", path.name)
        ):
            samples, fields, errors, count = [], set(), [], 0
            with path.open() as stream:
                for line_no, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    count += 1
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            raise ValueError("record must be an object")
                        fields.update(row)
                        if len(samples) < 3:
                            samples.append(row)
                    except ValueError as exc:
                        if len(errors) < 10:
                            errors.append(f"line {line_no}: {exc}")
            evaluations.append(
                {
                    "step": int(evaluation[1]),
                    "path": reference + "/" + path.name,
                    "sha256": file_digest(path),
                    "rows": count,
                    "fields": sorted(fields),
                    "samples": samples,
                    "errors": errors,
                }
            )
    checkpoints.sort(key=lambda item: item["step"])
    initial = None
    for item in checkpoints:
        if not item["complete"] or item["kind"] != "lora":
            continue
        folder = root / PurePosixPath(item["path"]).name
        weights = folder / "adapter_model.safetensors"
        if folder.is_symlink() or not weights.is_file():
            continue
        try:
            signal, digests = _adapter_signal(weights)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
        if not signal:
            continue
        item["adapter_signal"] = signal
        if not signal["finite"]:
            item["issues"].append("nonfinite_adapter_weights")
            item["complete"] = False
        elif item["step"] == 0:
            initial = digests
        elif initial and digests.keys() == initial.keys():
            item["changed_from_step_zero"] = sum(
                digest != initial[name] for name, digest in digests.items()
            )
    return {
        "output_path": reference,
        "checkpoints": checkpoints,
        "evaluations": sorted(evaluations, key=lambda x: x["step"]),
    }
