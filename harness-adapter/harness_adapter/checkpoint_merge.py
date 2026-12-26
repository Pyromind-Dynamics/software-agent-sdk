"""Prepare a deployable checkpoint with Studio's existing LoRA merge node."""

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from filelock import FileLock
from pyromind_sdk import PyroMindAPIClient
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.models import TrainingTaskResponse
from pyromind_sdk.client.workflow import DslConverter, validate_workflow

from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_common.platform.evaluation_core import lora_merge_model_type
from pyromind_common.platform.evaluation_jobs import digest, write_receipt
from pyromind_common.platform.inspection import workflow_execution_state
from pyromind_common.platform.paths import to_storage_api_path
from pyromind_common.platform.workflows import (
    create_studio_task,
    sdk_request_logging,
    studio_task_request,
)
from pyromind_runtime.application.checkpoint_ready import (
    CheckpointMergeFailed,
    complete_model,
)
from pyromind_runtime.domain.context import RequestContext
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
    receipt = receipt_directory / f"{key}.json"
    if not receipt.is_file():
        return False
    with FileLock(str(receipt) + ".lock"):
        state = json.loads(receipt.read_bytes())
        task_id = state.get("task_id")
        if not task_id or state.get("ready") or state.get("failed"):
            return False
        current = _merge_status(state, task_id, lookup(task_id))
        if current["status"] not in {"pending", "running"}:
            # Terminal and unknown states always take the full validation path.
            return False
        if current != state:
            write_receipt(receipt, current)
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
) -> str | None:
    key = _merge_key(context, training_task, checkpoint, attempt)
    name = f"echomind-lora-merge-{key[:24]}"
    model = f"{checkpoint}/merged-model-{key[:12]}"
    receipt_directory.mkdir(parents=True, exist_ok=True)
    receipt = receipt_directory / f"{key}.json"
    with FileLock(str(receipt) + ".lock"):
        state = json.loads(receipt.read_text()) if receipt.exists() else {}
        if state.get("ready"):
            return model
        task_id = state.get("task_id")
        if state.get("failed"):
            raise CheckpointMergeFailed("LoRA model preparation failed in Studio")
        if not task_id and state.get("creating"):
            matches = [task for task in client.studio.list() if task.name == name]
            if len(matches) != 1:
                return None
            task_id = matches[0].task_id
            write_receipt(receipt, {"task_id": task_id})
        if not task_id:
            if producer.base_model is None:
                raise ValueError("LoRA merge requires the verified training base model")
            model_type = lora_merge_model_type(
                _BaseModelFiles(storage),
                producer.base_model,
                model_type=producer.model_type,
            )
            dsl = (
                f"merge = ModelMergeLoraNode(id=1, lora_path={checkpoint!r}, "
                f"model_path={producer.base_model!r}, output_path={model!r}, "
                f"gpu_count=1, gpu_product={gpu_product!r}, "
                f"model_type={model_type!r})\n"
            )
            node_info = client.studio.get_node_info(names="ModelMergeLoraNode")
            if "ModelMergeLoraNode" not in node_info:
                raise CheckpointMergeFailed("LoRA merge node schema is unavailable")
            workflow = DslConverter(node_info).from_python(dsl, name=name)
            workflow["id"] = str(uuid5(NAMESPACE_URL, f"pyromind:merge:{key}"))
            valid, _ = validate_workflow(workflow, node_info=node_info)
            if not valid:
                raise CheckpointMergeFailed("LoRA merge workflow schema is invalid")
            write_receipt(receipt, {"creating": True})
            try:
                with sdk_request_logging():
                    request = studio_task_request(
                        name=name, workflow=workflow, out_id=name
                    )
                    task = create_studio_task(client, request)
            except PyroMindAPIError as error:
                if error.status_code is not None and 400 <= error.status_code < 500:
                    write_receipt(
                        receipt, {"failed": True, "status_code": error.status_code}
                    )
                    raise CheckpointMergeFailed(
                        f"Studio rejected LoRA merge (HTTP {error.status_code})"
                    ) from None
                return None
            write_receipt(receipt, {"task_id": task.task_id})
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
        if getattr(storage, "parallel_evaluation_io", False) is True:
            with ThreadPoolExecutor(max_workers=1) as pool:
                model_ready = pool.submit(complete_model, storage, expected)
                output = client.studio.get_node_output(task_id, "1")
        else:
            model_ready = None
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
        if not (
            model_ready.result()
            if model_ready is not None
            else complete_model(storage, expected)
        ):
            return None
        write_receipt(receipt, {**current, "ready": True})
        return model
