"""Prepare a deployable checkpoint with Studio's existing LoRA merge node."""

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from time import perf_counter, time
from uuid import NAMESPACE_URL, uuid5

from filelock import FileLock
from pyromind_sdk import PyroMindAPIClient
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.models import TrainingTaskResponse
from pyromind_sdk.client.workflow import DslConverter, validate_workflow

from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_common.platform.evaluation_core import lora_merge_model_type
from pyromind_common.platform.evaluation_jobs import (
    digest,
    has_submission_evidence,
    write_receipt,
)
from pyromind_common.platform.inspection import workflow_execution_state
from pyromind_common.platform.paths import to_storage_api_path
from pyromind_common.platform.workflows import (
    SubmissionCapacityError,
    create_studio_task,
    sdk_request_logging,
    studio_task_request,
)
from pyromind_runtime.application.checkpoint_ready import (
    AdapterReads,
    CheckpointMergeFailed,
    complete_model,
    refresh_watch,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.ports.checkpoint_evaluations import CheckpointEvaluationStore
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
)


class _BaseModelFiles:
    def __init__(self, storage: EvaluationStorage) -> None:
        self.storage = storage

    def read_text(self, path: str) -> str:
        try:
            return self.storage.read(to_storage_api_path(path)).decode("utf-8")
        except EvaluationStorageMissingError:
            raise FileNotFoundError(path) from None


@dataclass(frozen=True)
class _MergeProbe:
    key: str
    task_id: str
    start: float
    lookup_ms: int
    inputs: AdapterReads
    output: dict | None | Exception
    output_ms: int

    def timings(self, current: dict, ready_at: datetime) -> dict[str, int]:
        times = {
            **self.inputs.timings_ms,
            "status_lookup": self.lookup_ms,
            "node_output": self.output_ms,
            "probe_to_ready": round((perf_counter() - self.start) * 1000),
        }
        # A successful task can precede the last visible shard by several scans.
        try:
            observed = datetime.fromisoformat(current.get("succeeded_observed_at", ""))
            elapsed = (ready_at - observed).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return times
        if elapsed >= 0:
            times["observed_to_ready"] = round(elapsed * 1000)
        # Wall-clock differences across hosts are only meaningful for
        # timezone-aware timestamps with no apparent negative interval.
        end = current.get("completed_at") or current.get("finished_at")
        if isinstance(end, str):
            try:
                lag = observed - datetime.fromisoformat(end)
            except (ValueError, TypeError, OverflowError):
                return times
            if lag.total_seconds() >= 0:
                times["platform_end_to_observed"] = round(lag.total_seconds() * 1000)
        return times


def refresh_checkpoint_adapters(
    client: PyroMindAPIClient,
    context: RequestContext,
    storage: EvaluationStorage,
    receipt_directory: Path,
    producer: CheckpointProducer,
    ledger: CheckpointEvaluationStore,
    watch: dict,
    *,
    training_task: str,
    steps: set[int],
) -> list[str]:
    """Share the Studio task snapshot within one scan, including validation."""
    lookup = cache(client.studio.get_task)
    parallel = getattr(storage, "parallel_evaluation_io", False) is True
    ready_to_scan: set[int] = set()
    recovered_steps: dict[int, str] = {}
    probes: dict[int, _MergeProbe] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for step in sorted(steps):
            checkpoint = f"{watch['directory'].rstrip('/')}/checkpoint-{step}"
            key = _merge_key(context, training_task, checkpoint, 1)
            before = perf_counter()
            receipt = receipt_directory / f"{key}.json"
            poll = _poll_merge(receipt, lookup)
            if recovered := poll.get("recovered_attempt"):
                ledger.mark_progress(
                    watch,
                    "merge",
                    step,
                    attempt=recovered,
                    status="failed" if poll.get("failed") else "running",
                    reason="model_preparation" if poll.get("failed") else "model_merge",
                )
                if poll.get("failed"):
                    continue
                recovered_steps[step] = _model_path(checkpoint, key)
            if poll.get("retry_at", 0) > time():
                continue
            if poll.get("status") in {"pending", "running"}:
                continue
            ready_to_scan.add(step)
            if not parallel or poll.get("status") != "succeeded":
                continue
            # Only Storage permits concurrent requests. Keep SDK calls on
            # their owner thread and all validation and writes in step order.
            start = perf_counter()
            inputs = AdapterReads.start(
                pool, storage, checkpoint, _model_path(checkpoint, key)
            )
            output_start = perf_counter()
            try:
                output = client.studio.get_node_output(poll["task_id"], "1")
            except Exception as error:
                # An existing manifest remains authoritative. Propagate the
                # SDK error only if the native adapter requires this output.
                output = error
            probes[step] = _MergeProbe(
                key=key,
                task_id=poll["task_id"],
                start=start,
                lookup_ms=round((start - before) * 1000),
                inputs=inputs,
                output=output,
                output_ms=round((perf_counter() - output_start) * 1000),
            )
        return refresh_watch(
            ledger,
            watch,
            storage,
            producer=producer,
            steps=ready_to_scan,
            recovered_steps=recovered_steps,
            read_ahead={step: probe.inputs for step, probe in probes.items()},
            prepare_adapter=lambda checkpoint, step: prepare_checkpoint_adapter(
                client,
                context,
                storage,
                receipt_directory,
                producer,
                training_task=training_task,
                checkpoint=checkpoint,
                lookup=lookup,
                gpu_product=watch["config"]["gpu_product"],
                probe=probes.get(step),
            ),
        )


def _merge_key(
    context: RequestContext, training_task: str, checkpoint: str, attempt: int
) -> str:
    if attempt < 1:
        raise ValueError("LoRA merge attempt must be positive")
    identity = f"{context.x_cluster}:{training_task}:{checkpoint}"
    if attempt > 1:
        identity += f":attempt:{attempt}"
    return digest(identity)


def _merge_status(state: dict, task_id: str, task: TrainingTaskResponse) -> dict:
    # Separate platform timestamps from the host's observation window.
    if getattr(task, "task_id", task_id) != task_id:
        return {**state, "status": "unknown"}
    current = {
        **state,
        "task_id": task_id,
        "status": workflow_execution_state(task.status),
    }
    current.pop("creating", None)
    for field in ("created_at", "started_at", "completed_at", "finished_at"):
        value = getattr(task, field, None)
        if isinstance(value, datetime):
            current[field] = value.isoformat()
        elif isinstance(value, str) and value:
            current[field] = value
    return current


def checkpoint_merge_pending(
    context: RequestContext,
    receipt_directory: Path,
    training_task: str,
    checkpoint: str,
    lookup: Callable[[str], TrainingTaskResponse],
) -> bool:
    """Skip remote file probes only while the recorded first merge is active."""
    key = _merge_key(context, training_task, checkpoint, 1)
    poll = _poll_merge(receipt_directory / f"{key}.json", lookup)
    return poll.get("status") in {"pending", "running"}


def _poll_merge(receipt: Path, lookup: Callable[[str], TrainingTaskResponse]) -> dict:
    if not receipt.is_file():
        return {}
    with FileLock(str(receipt) + ".lock"):
        state = json.loads(receipt.read_bytes())
        task_id = state.get("task_id")
        if not task_id or state.get("ready") or state.get("failed"):
            return {
                k: state[k]
                for k in ("retry_at", "recovered_attempt", "failed")
                if k in state
            }
        current = _merge_status(state, task_id, lookup(task_id))
        if current["status"] == "succeeded" and "succeeded_observed_at" not in current:
            current["succeeded_observed_at"] = datetime.now(UTC).isoformat()
        if (
            current["status"] in {"pending", "running", "succeeded"}
            and current != state
        ):
            write_receipt(receipt, current)
        return current


def _model_path(checkpoint: str, key: str) -> str:
    return f"{checkpoint}/merged-model-{key[:12]}"


def reopen_rejected_merge(
    client: PyroMindAPIClient,
    context: RequestContext,
    receipt_directory: Path,
    training_task: str,
    row: dict,
) -> bool:
    """Explicitly requeue one legacy rejection after checking Studio by out_id."""
    if (
        row["kind"] != "checkpoint"
        or row["attempt"] != 1
        or row["status"] != "failed"
        or has_submission_evidence(row["receipt"])
        or row["receipt"].get("failure_category") != "model_preparation"
        or row["receipt"].get("error") != "Studio rejected LoRA merge (HTTP 400)"
        or row["config"]["model_path"] != row["checkpoint"]
    ):
        return False
    key = _merge_key(context, training_task, row["checkpoint"], 1)
    receipt = receipt_directory / f"{key}.json"
    with FileLock(str(receipt) + ".lock"):
        if not receipt.exists() or json.loads(receipt.read_bytes()) != {
            "failed": True,
            "status_code": 400,
        }:
            return False
        page = client.studio.list_tasks_by_out_id(f"echomind-lora-merge-{key[:24]}")
        if page.items or page.next_cursor:
            return False
        write_receipt(receipt, {"recovered_attempt": row["attempt"] + 1})
        return True


def prepare_checkpoint_adapter(
    client: PyroMindAPIClient,
    context: RequestContext,
    storage: EvaluationStorage,
    receipt_directory: Path,
    producer: CheckpointProducer,
    *,
    training_task: str,
    checkpoint: str,
    gpu_product: str,
    attempt: int = 1,
    lookup: Callable[[str], TrainingTaskResponse] | None = None,
    probe: _MergeProbe | None = None,
) -> str | None:
    key = _merge_key(context, training_task, checkpoint, attempt)
    name = f"echomind-lora-merge-{key[:24]}"
    model = _model_path(checkpoint, key)
    receipt_directory.mkdir(parents=True, exist_ok=True)
    receipt = receipt_directory / f"{key}.json"
    with FileLock(str(receipt) + ".lock"):
        state = json.loads(receipt.read_text()) if receipt.exists() else {}
        if probe is not None and (
            probe.key != key or probe.task_id != state.get("task_id")
        ):
            # A changed receipt invalidates all speculative reads, and must
            # never turn a verification pass into another GPU submission.
            return None
        if state.get("ready"):
            return model
        task_id = state.get("task_id")
        if state.get("failed"):
            raise CheckpointMergeFailed("LoRA model preparation failed in Studio")
        if not task_id and state.get("retry_at", 0) > time():
            return None
        if not task_id and state.get("creating"):
            matches = [task for task in client.studio.list() if task.name == name]
            if len(matches) != 1:
                return None
            task_id = matches[0].task_id
            state.pop("creating", None)
            write_receipt(receipt, {**state, "task_id": task_id})
        if not task_id:
            if producer.base_model is None:
                raise ValueError("LoRA merge requires the verified training base model")
            if (
                producer.model_type is None
                and getattr(storage, "parallel_evaluation_io", False) is True
            ):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    loader = pool.submit(
                        lora_merge_model_type,
                        _BaseModelFiles(storage),
                        producer.base_model,
                    )
                    node_info = client.studio.get_node_info(names="ModelMergeLoraNode")
                    model_type = loader.result()
            else:
                model_type = lora_merge_model_type(
                    _BaseModelFiles(storage),
                    producer.base_model,
                    model_type=producer.model_type,
                )
                node_info = client.studio.get_node_info(names="ModelMergeLoraNode")
            if "ModelMergeLoraNode" not in node_info:
                raise CheckpointMergeFailed("LoRA merge node schema is unavailable")
            dsl = (
                f"merge = ModelMergeLoraNode(id=1, lora_path={checkpoint!r}, "
                f"model_path={producer.base_model!r}, output_path={model!r}, "
                f"gpu_count=1, gpu_product={gpu_product!r}, "
                f"model_type={model_type!r})\n"
            )
            workflow = DslConverter(node_info).from_python(dsl, name=name)
            workflow["id"] = str(uuid5(NAMESPACE_URL, f"pyromind:merge:{key}"))
            valid, _ = validate_workflow(workflow, node_info=node_info)
            if not valid:
                raise CheckpointMergeFailed("LoRA merge workflow schema is invalid")
            history = {
                k: state[k]
                for k in ("retries", "recovered_attempt", "reason")
                if k in state
            }
            write_receipt(receipt, {**history, "creating": True})
            try:
                with sdk_request_logging():
                    request = studio_task_request(
                        name=name, workflow=workflow, out_id=name
                    )
                    task = create_studio_task(
                        client, request, deferred_retries=state.get("retries", 0)
                    )
            except PyroMindAPIError as error:
                if isinstance(error, SubmissionCapacityError) and error.retry:
                    write_receipt(receipt, {**history, **error.retry})
                    return None
                if error.status_code is not None and 400 <= error.status_code < 500:
                    write_receipt(
                        receipt,
                        {**history, "failed": True, "status_code": error.status_code},
                    )
                    raise CheckpointMergeFailed(
                        f"Studio rejected LoRA merge (HTTP {error.status_code})"
                    ) from None
                return None
            write_receipt(receipt, {**history, "task_id": task.task_id})
            return None

        task = (lookup or client.studio.get_task)(task_id)
        current = _merge_status(state, task_id, task)
        status = current["status"]
        if status in {"failed", "cancelled"}:
            write_receipt(receipt, {**current, "failed": True})
            raise CheckpointMergeFailed(f"Studio LoRA merge {task_id} {status}")
        if current != state:
            write_receipt(receipt, current)
        if status != "succeeded":
            return None
        # The expected destination comes from this checkpoint and the merge
        # key. Never start a storage read at an unverified node-supplied path.
        expected = to_storage_api_path(model)
        model_ready = None
        if probe is not None:
            if isinstance(probe.output, Exception):
                raise probe.output
            output = probe.output
        elif getattr(storage, "parallel_evaluation_io", False) is True:
            with ThreadPoolExecutor(max_workers=1) as pool:
                model_ready = pool.submit(complete_model, storage, expected)
                output = client.studio.get_node_output(task_id, "1")
        else:
            output = client.studio.get_node_output(task_id, "1")
        if not output or str(output.get("exit_code", 0)) != "0":
            return None
        outputs = [
            p["value"]
            for p in output.get("parameters", [])
            if p.get("name") == "merged_model_path" and isinstance(p.get("value"), str)
        ]
        if len(outputs) != 1:
            return None
        if to_storage_api_path(outputs[0]) != expected:
            return None
        if probe is not None:
            if probe.inputs.destination != expected or not probe.inputs.model.result():
                return None
            ready_at = datetime.now(UTC)
            current.update(
                merge_timings_ms=probe.timings(current, ready_at),
                ready_at=ready_at.isoformat(),
            )
        elif not (
            model_ready.result()
            if model_ready is not None
            else complete_model(storage, expected)
        ):
            return None
        write_receipt(receipt, {**current, "ready": True})
        return model
