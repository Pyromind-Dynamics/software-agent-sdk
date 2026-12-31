"""Turn atomic trainer save manifests into durable Eval attempts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import PurePosixPath
from threading import Lock
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_common.platform.evaluation_jobs import (
    CheckpointEvalRequest,
    is_checkpoint_tokenizer_load_error as is_checkpoint_tokenizer_load_error,
)
from pyromind_common.platform.paths import to_storage_api_path
from pyromind_runtime.domain.storage_paths import resolve_conversation_storage_path
from pyromind_runtime.ports.checkpoint_evaluations import (
    CheckpointEvaluationStore,
    CheckpointPreparationFailure,
)
from pyromind_runtime.ports.storage import (
    BoundedStorageReader,
    CheckpointDirectoryReader,
    EvaluationStorage,
    EvaluationStorageMissingError,
    EvaluationStorageTooLargeError,
    EvaluationStorageUnavailableError,
)


class CheckpointReady(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    training_run: str
    training_node: str
    step: int = Field(ge=0)
    checkpoint: str
    model_path: str
    base_model: str | None = None


class CheckpointMergeFailed(ValueError):
    """Studio rejected the merge or returned a terminal failure."""


def read_checkpoint_json(storage: EvaluationStorage, path: str, limit: int) -> dict:
    content = (
        storage.read_bounded(path, limit)
        if isinstance(storage, BoundedStorageReader)
        else storage.read(path)
    )
    if len(content) > limit or not isinstance(document := json.loads(content), dict):
        raise ValueError("Invalid checkpoint JSON")
    return document


def _saved_step(
    storage: EvaluationStorage, directory: str, observation: dict | None = None
) -> int | None:
    trainer = read_checkpoint_json(storage, f"{directory}/trainer_state.json", 16 << 20)
    step = trainer.get("global_step")
    if type(step) is not int:
        return None
    if (
        observation is not None
        and type(trainer.get("max_steps")) is int
        and step == trainer["max_steps"] > 0
    ):
        observation.update(_terminal_counters(trainer, step))
    return step


def _terminal_counters(trainer: dict, step: int) -> dict:
    """Keep only numeric facts from the existing bounded readiness read."""
    fields = ("global_step", "max_steps", "epoch", "train_batch_size", "save_steps")
    state = {
        k: v
        for k in fields
        if isinstance(v := trainer.get(k), (int, float))
        and not isinstance(v, bool)
        and 0 <= v < 1e100
    }
    logs: dict[str, dict] = {}
    history = trainer.get("log_history")
    if isinstance(history, list):
        for row in history:
            if (
                not isinstance(row, dict)
                or type(row.get("step")) is not int
                or not 0 < row["step"] <= step
            ):
                continue
            for key in (
                "loss",
                "grad_norm",
                "reward",
                "reward_std",
                "step_time",
                "train_runtime",
            ):
                v = row.get(key)
                if (
                    not isinstance(v, (int, float))
                    or isinstance(v, bool)
                    or not abs(v) < 1e100
                    or (v < 0 and key not in ("loss", "reward"))
                ):
                    continue
                acc = logs.setdefault(key, dict(count=0, zero=0, total=0.0, max=v))
                acc["count"] += 1
                acc["zero"] += int(v == 0)
                acc["total"] += v
                acc["max"] = max(acc["max"], v)
        for entry in logs.values():
            entry["mean"] = entry.pop("total") / entry["count"]
    return {"trainer_state": state, "training_log_summary": logs}


@dataclass(frozen=True)
class AdapterReads:
    """One scan's read-only probes, never shared across checkpoints or retries."""

    directory: str
    destination: str
    manifest: Future[dict]
    step: Future[int | None]
    files: Future[set[str]]
    model: Future[bool]
    timings_ms: dict[str, int]

    @classmethod
    def start(
        cls,
        pool: ThreadPoolExecutor,
        storage: EvaluationStorage,
        checkpoint: str,
        model: str,
    ) -> AdapterReads:
        path = to_storage_api_path(checkpoint)
        destination = to_storage_api_path(model)
        timings: dict[str, int] = {}
        lock = Lock()

        def timed[T](name: str, read: Callable[[], T]) -> T:
            start = perf_counter()
            try:
                return read()
            finally:
                # Missing manifests are expected for newly merged models.
                with lock:
                    timings[name] = round((perf_counter() - start) * 1000)

        return cls(
            path,
            destination,
            pool.submit(
                timed,
                "manifest",
                lambda: read_checkpoint_json(
                    storage, f"{path}/checkpoint-ready.json", 64 << 10
                ),
            ),
            pool.submit(timed, "trainer_state", lambda: _saved_step(storage, path)),
            pool.submit(timed, "adapter_files", lambda: storage.list(path)),
            pool.submit(
                timed, "model_files", lambda: complete_model(storage, destination)
            ),
            timings,
        )


def complete_model(storage: EvaluationStorage, directory: str) -> bool:
    return _complete_model_files(storage, directory, storage.list(directory))


def _complete_model_files(
    storage: EvaluationStorage, directory: str, files: set[str]
) -> bool:
    if "config.json" not in files:
        return False
    if {"model.safetensors", "pytorch_model.bin"} & files:
        return True
    for index in {
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    } & files:
        mapping = read_checkpoint_json(storage, f"{directory}/{index}", 2 << 20).get(
            "weight_map"
        )
        if (
            isinstance(mapping, dict)
            and mapping
            and all(
                isinstance(name, str) and name in files for name in mapping.values()
            )
        ):
            return True
    return False


def prepare_full_checkpoint_for_inference(
    storage: EvaluationStorage, watch: dict, request: CheckpointEvalRequest
) -> None:
    """Expose Qwen3 v5 tokenizer and processor metadata to the platform's v4 loader."""
    if (
        not watch["config"].get("managed")
        or request.kind != "checkpoint"
        or request.inference_mode != "local"
        or request.training_run != watch["training_run"]
        or request.node_id != watch["config"]["node_id"]
        or request.model_path != request.checkpoint
        or request.checkpoint != f"{watch['directory']}/checkpoint-{request.step}"
    ):
        return
    path = to_storage_api_path(request.checkpoint)
    ready = CheckpointReady.model_validate(
        read_checkpoint_json(storage, f"{path}/checkpoint-ready.json", 64 << 10)
    )
    if (
        ready.training_run,
        ready.training_node,
        ready.step,
        ready.checkpoint,
        ready.model_path,
    ) != (
        request.training_run,
        watch["training_node"],
        request.step,
        request.checkpoint,
        request.model_path,
    ):
        raise ValueError("Inference metadata requires the matching checkpoint receipt")

    model = read_checkpoint_json(storage, f"{path}/config.json", 2 << 20)
    model_type = model.get("model_type")
    if model_type not in ("qwen3", "qwen3_vl") or not str(
        model.get("transformers_version", "")
    ).startswith("5."):
        return

    tokenizer_path = f"{path}/tokenizer_config.json"
    tokenizer = read_checkpoint_json(storage, tokenizer_path, 2 << 20)
    tokens = tokenizer.get("extra_special_tokens")
    additional = tokenizer.get("additional_special_tokens", [])
    if isinstance(tokens, list) and isinstance(additional, list):
        tokenizer["additional_special_tokens"] = [
            *additional,
            *(token for token in tokens if token not in additional),
        ]
        del tokenizer["extra_special_tokens"]
        storage.write(tokenizer_path, json.dumps(tokenizer).encode())

    if model_type != "qwen3_vl":
        return

    # Older AutoProcessor loads its image and video components independently.
    files = storage.list(path)
    components = {
        "preprocessor_config.json": "image_processor",
        "video_preprocessor_config.json": "video_processor",
    }
    missing = components.keys() - files
    if missing and "processor_config.json" in files:
        processor = read_checkpoint_json(
            storage, f"{path}/processor_config.json", 2 << 20
        )
        for filename in sorted(missing):
            component = processor.get(components[filename])
            if isinstance(component, dict):
                config = {
                    **component,
                    "processor_class": processor.get("processor_class"),
                }
                storage.write(f"{path}/{filename}", json.dumps(config).encode())


def _native_checkpoint(
    storage: EvaluationStorage,
    watch: dict,
    producer: CheckpointProducer,
    path: str,
    step: int,
    prepare_adapter: Callable[[str, int], str | None] | None,
    reads: AdapterReads | None = None,
    observation: dict | None = None,
) -> dict | None:
    if reads is not None:
        if reads.step.result() != step:
            return None
        files = reads.files.result()
    elif getattr(storage, "parallel_evaluation_io", False) is True:
        # Overlap only the independent reads. Check shard indexes and publish
        # evidence only after the trainer confirms this checkpoint's step.
        with ThreadPoolExecutor(max_workers=1) as pool:
            listing = pool.submit(storage.list, path)
            if _saved_step(storage, path, observation) != step:
                return None
            files = listing.result()
    else:
        if _saved_step(storage, path, observation) != step:
            return None
        files = storage.list(path)
    checkpoint = f"/workspace{path}"
    if producer.kind == "full":
        if not _complete_model_files(storage, path, files):
            return None
        model = checkpoint
    else:
        if (
            not prepare_adapter
            or "adapter_config.json" not in files
            or not {"adapter_model.safetensors", "adapter_model.bin"} & files
        ):
            return None
        model = prepare_adapter(checkpoint, step)
        if model is None:
            return None
    return CheckpointReady(
        training_run=watch["training_run"],
        training_node=watch["training_node"],
        step=step,
        checkpoint=checkpoint,
        model_path=model,
        base_model=producer.base_model,
    ).model_dump(exclude_none=True)


def register_ready(
    ledger: CheckpointEvaluationStore,
    watch: dict,
    evidence: dict,
    *,
    directory: str,
    recovered_model: str | None = None,
    preparation_failure: CheckpointPreparationFailure | None = None,
    observation: dict | None = None,
) -> tuple[str, str]:
    ready = CheckpointReady.model_validate(evidence)
    if (ready.training_run, ready.training_node) != (
        watch["training_run"],
        watch["training_node"],
    ):
        raise ValueError("Checkpoint belongs to a different training execution")
    root = PurePosixPath(watch["directory"])
    path = PurePosixPath(ready.checkpoint)
    if (
        not path.is_relative_to(root)
        or ".." in path.parts
        or path.name != f"checkpoint-{ready.step}"
        or str(path) != directory
    ):
        raise ValueError("Checkpoint does not match the watched directory and step")
    model = PurePosixPath(ready.model_path)
    if not model.is_relative_to("/workspace") or ".." in model.parts:
        raise ValueError("Expected a deployable /workspace model")
    if recovered_model and ready.model_path != recovered_model:
        raise ValueError("Recovered model differs from the verified merge")
    attempt = 2 if recovered_model else 1
    request = CheckpointEvalRequest.model_validate(
        dict(
            {key: value for key, value in watch["config"].items() if key != "managed"},
            checkpoint=ready.checkpoint,
            model_path=ready.model_path,
            kind="checkpoint",
            step=ready.step,
            attempt=attempt,
        )
    )
    return ledger.register(
        preparation_failure,
        recovered_model=recovered_model,
        terminal_observation=observation or None,
        owner=watch["owner"],
        conversation=watch["conversation"],
        project=watch["project"],
        route=watch["route"],
        training_run=ready.training_run,
        node=request.node_id,
        checkpoint=ready.checkpoint,
        step=ready.step,
        kind="checkpoint",
        attempt=attempt,
        config=request.model_dump(exclude={"operation", "expected_cluster"}),
    )


def checkpoint_steps(storage: EvaluationStorage, directory: str) -> set[int]:
    prefix = to_storage_api_path(directory)
    names = (
        storage.list_checkpoints(prefix)
        if isinstance(storage, CheckpointDirectoryReader)
        else storage.list(prefix)
    )
    return {
        int(name[11:])
        for name in names
        if name.startswith("checkpoint-")
        and name[11:].isascii()
        and name[11:].isdecimal()
        and name == f"checkpoint-{int(name[11:])}"
    }


def suggested_checkpoint_directory(conversation_id: str, training_run: str) -> str:
    """Suggest a path for this Train attempt without reserving it."""
    # Do not use a model-supplied task name as a path component.
    key = hashlib.sha256(training_run.encode("utf-8")).hexdigest()[:20]
    return resolve_conversation_storage_path(
        conversation_id, f"public_data/training/{key}"
    )


def contains_saved_checkpoints(
    storage: EvaluationStorage, directory: str, *, verified_file: str | None = None
) -> bool:
    # A successful digest read in this same Watch proves every ancestor of
    # that file. Never skip a divergent component or the checkpoint scan.
    target = PurePosixPath(to_storage_api_path(directory))
    current = PurePosixPath("/")
    known = PurePosixPath(verified_file).parent if verified_file else current
    for part in target.parts[1:]:
        child = current / part
        if not known.is_relative_to(child) and part not in storage.list(str(current)):
            return False
        current = child
    return bool(checkpoint_steps(storage, directory))


def _register_preparation_failure(
    ledger: CheckpointEvaluationStore,
    watch: dict,
    step: int,
    failure: CheckpointPreparationFailure,
) -> None:
    checkpoint = f"{watch['directory'].rstrip('/')}/checkpoint-{step}"
    register_ready(
        ledger,
        watch,
        {
            "training_run": watch["training_run"],
            "training_node": watch["training_node"],
            "step": step,
            "checkpoint": checkpoint,
            "model_path": checkpoint,
        },
        directory=checkpoint,
        preparation_failure=failure,
    )


def record_missing_checkpoints(
    ledger: CheckpointEvaluationStore,
    watch: dict,
    steps: set[int],
    *,
    error: str = "Saved checkpoint disappeared before Eval",
) -> None:
    if not steps:
        return
    attempted = {
        row["step"]
        for row in ledger.attempts(
            watch["owner"], watch["conversation"], watch["project"], watch["route"]
        )
        if row["training_run"] == watch["training_run"]
        and row["node"] == watch["config"]["node_id"]
        and row["kind"] == "checkpoint"
    }
    for step in sorted(steps - attempted):
        _register_preparation_failure(
            ledger, watch, step, CheckpointPreparationFailure("checkpoint_save", error)
        )


def _ready_manifests(
    storage: EvaluationStorage,
    directory: str,
    steps: list[int],
    read_ahead: dict[int, AdapterReads],
) -> Iterator[tuple[int, str, dict | Exception]]:
    """Overlap remote reads only. Keep validation and registration in step order."""

    def read(step: int) -> tuple[int, str, dict | Exception]:
        path = f"{directory}/checkpoint-{step}"
        manifest = f"{path}/checkpoint-ready.json"
        try:
            if step in read_ahead:
                probe = read_ahead[step]
                if probe.directory != path:
                    raise ValueError("Checkpoint read belongs to a different directory")
                return step, manifest, probe.manifest.result()
            return step, manifest, read_checkpoint_json(storage, manifest, 64 * 1024)
        except (
            EvaluationStorageMissingError,
            EvaluationStorageUnavailableError,
            ValueError,
        ) as error:
            return step, manifest, error

    if (
        len(steps) > 1
        and not set(steps) <= read_ahead.keys()
        and getattr(storage, "parallel_evaluation_io", False) is True
    ):
        with ThreadPoolExecutor(max_workers=4) as pool:
            yield from pool.map(read, steps)
    else:
        yield from map(read, steps)


def refresh_watch(
    ledger: CheckpointEvaluationStore,
    watch: dict,
    storage: EvaluationStorage,
    *,
    producer: CheckpointProducer | None = None,
    prepare_adapter: Callable[[str, int], str | None] | None = None,
    steps: set[int] | None = None,
    read_ahead: dict[int, AdapterReads] | None = None,
    recovered_steps: dict[int, str] | None = None,
) -> list[str]:
    directory = to_storage_api_path(watch["directory"])
    invalid = []
    observed = (
        steps if steps is not None else checkpoint_steps(storage, watch["directory"])
    )
    deferred: EvaluationStorageUnavailableError | None = None
    probes = read_ahead or {}
    for step, manifest, value in _ready_manifests(
        storage, directory, sorted(observed), probes
    ):
        name = f"checkpoint-{step}"
        path = f"{directory}/{name}"
        # Never import trainer values from a user-provided ready manifest.
        observation: dict = {}
        try:
            if isinstance(value, EvaluationStorageMissingError):
                if producer is None:
                    continue
                evidence = _native_checkpoint(
                    storage,
                    watch,
                    producer,
                    path,
                    step,
                    prepare_adapter,
                    probes.get(step),
                    observation if producer.kind == "full" else None,
                )
                if evidence is None:
                    continue
                storage.write(manifest, json.dumps(evidence).encode())
            elif isinstance(value, Exception):
                raise value
            else:
                evidence = value
                # A pre-existing manifest cannot authorize a new binding on its own.
                if recovered_steps and step in recovered_steps:
                    if (
                        not prepare_adapter
                        or prepare_adapter(f"/workspace{path}", step)
                        != recovered_steps[step]
                    ):
                        continue
            if producer is not None:
                ready = CheckpointReady.model_validate(evidence)
                if producer.kind == "full" and ready.model_path != ready.checkpoint:
                    raise ValueError("Full checkpoint must be evaluated in place")
                if producer.kind == "lora" and (
                    ready.base_model != producer.base_model
                    or ready.model_path == ready.checkpoint
                ):
                    raise ValueError(
                        "LoRA evaluation requires the corresponding merged model"
                    )
            register_ready(
                ledger,
                watch,
                evidence,
                directory=f"/workspace{path}",
                recovered_model=(recovered_steps or {}).get(step),
                observation=observation,
            )
        except EvaluationStorageMissingError:
            continue
        except CheckpointMergeFailed as error:
            if recovered_steps and step in recovered_steps:
                ledger.mark_progress(
                    watch,
                    "merge",
                    step,
                    attempt=2,
                    status="failed",
                    reason="model_preparation",
                )
                continue
            _register_preparation_failure(
                ledger,
                watch,
                step,
                CheckpointPreparationFailure("model_preparation", str(error)),
            )
        except (ValueError, EvaluationStorageTooLargeError):
            invalid.append(name)
        except EvaluationStorageUnavailableError as error:
            # A transient read must not starve the other checkpoints or allow
            # an incomplete comparison. Retry the watch after registering peers.
            if error.retryable is False:
                raise
            deferred = deferred or error
    if deferred:
        raise deferred
    return invalid
