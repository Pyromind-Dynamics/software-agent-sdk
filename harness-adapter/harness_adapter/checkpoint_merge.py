"""Prepare a deployable checkpoint with Studio's existing LoRA merge node."""

import json
from pathlib import Path

from filelock import FileLock
from pyromind_sdk import PyroMindAPIClient
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.models import TrainingTaskCreateRequest

from harness_adapter.workflow_validation import (
    ResourceValidatedWorkflowDslExecutor,
    WorkflowResourceValidationObservation,
)
from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_common.platform.evaluation_core import lora_merge_model_type
from pyromind_common.platform.evaluation_jobs import digest, write_receipt
from pyromind_common.platform.inspection import workflow_execution_state
from pyromind_common.platform.paths import to_storage_api_path
from pyromind_common.platform.workflows import sdk_request_logging
from pyromind_common.tools.workflow.validate_workflow_dsl import (
    ValidateWorkflowDslAction,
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
) -> str | None:
    key = digest(f"{context.x_cluster}:{training_task}:{checkpoint}")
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
            headers = {
                k: v
                for k, v in {
                    "cookie": context.cookie,
                    "authorization": context.authorization,
                    "x-cluster": context.x_cluster,
                }.items()
                if v
            }
            dsl = (
                f"merge = ModelMergeLoraNode(id=1, lora_path={checkpoint!r}, "
                f"model_path={producer.base_model!r}, output_path={model!r}, "
                f"gpu_count=1, gpu_product={gpu_product!r}, "
                f"model_type={model_type!r})\n"
            )
            validation = ResourceValidatedWorkflowDslExecutor(headers=headers)(
                ValidateWorkflowDslAction(dsl=dsl, name=name)
            )
            if (
                not isinstance(validation, WorkflowResourceValidationObservation)
                or validation.is_error
                or validation.valid is not True
                or not (workflow := validation.validated_workflow)
            ):
                return None
            write_receipt(receipt, {"creating": True})
            try:
                with sdk_request_logging():
                    task = client.studio.create(
                        TrainingTaskCreateRequest(
                            name=name, workflow=workflow, out_id=name
                        )
                    )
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

        task = client.studio.get_task(task_id)
        status = workflow_execution_state(task.status)
        if status in {"failed", "cancelled"}:
            write_receipt(receipt, {"task_id": task_id, "failed": True})
            raise CheckpointMergeFailed(f"Studio LoRA merge {task_id} {status}")
        if status != "succeeded":
            return None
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
        output_path = to_storage_api_path(outputs[0])
        if output_path != to_storage_api_path(model) or not complete_model(
            storage, output_path
        ):
            return None
        write_receipt(receipt, {"task_id": task_id, "ready": True})
        return model
