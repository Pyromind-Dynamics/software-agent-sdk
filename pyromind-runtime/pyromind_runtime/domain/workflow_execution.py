from __future__ import annotations

from typing import Literal

from pydantic import Field

from pyromind_common.platform.checkpoint_graph import CHECKPOINT_TRAINER_TYPES
from pyromind_common.platform.recipe import DATASET_COMMAND_TEMPLATE_MAX_LENGTH
from pyromind_common.platform.workflow_replay import ReplayBinding
from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.task_correlation import TaskCorrelation


type BatchLabelSource = Literal["dataset", "collection"]

TRAINING_NODE_TYPES = CHECKPOINT_TRAINER_TYPES | {
    "ModelTrainOPDNode",
    "ModelTrainYoloNode",
}


def workflow_contains_training_node(workflow: JsonObject) -> bool:
    nodes = workflow.get("nodes")
    return isinstance(nodes, list) and any(
        isinstance(node, dict)
        and isinstance(data := node.get("data"), dict)
        and isinstance(kind := data.get("nodeType"), str)
        and kind in TRAINING_NODE_TYPES
        for node in nodes
    )


class DatasetRecipeAsset(ContractModel):
    role: Literal["prepare", "pipeline", "export", "support_file", "verifier"]
    path: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class DatasetRecipeReceipt(ContractModel):
    schema_version: Literal[1] = 1
    source_path: str
    output_directory: str
    command_template: str = Field(
        min_length=1, max_length=DATASET_COMMAND_TEMPLATE_MAX_LENGTH
    )
    assets: tuple[DatasetRecipeAsset, ...]
    batch_label_source: BatchLabelSource | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    fixed_validation_path: str | None = None
    replay_of_task_id: str | None = Field(default=None, pattern=r"^[0-9]{1,64}$")
    uses_labeling_gateway: bool
    train_uses_validation: bool = Field(default=True, exclude_if=lambda value: value)
    allow_train_oversampling: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    message_media: Literal["inline", "top_level"] = Field(
        default="inline", exclude_if=lambda value: value == "inline"
    )
    source_fields: dict[str, str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    train_fields: dict[str, str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    runtime_setup: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class EvaluationNodeRegistration(ContractModel):
    task_id: str
    node_code: str
    result_dir: str
    cluster: str | None = None


class WorkflowExecutionRequest(ContractModel):
    request_id: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1)
    workflow_path: str = Field(min_length=1)
    fingerprint: str = Field(min_length=1)
    workflow: JsonObject
    dataset_recipe: DatasetRecipeReceipt | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    replay_binding: ReplayBinding | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    evaluation_node_code: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    evaluation_output_dir: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    input_versions: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    summary: JsonObject
    status: Literal["submitting", "submitted", "uncertain"] = "submitting"
    correlation: TaskCorrelation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    continue_after_completion: bool = False
    task_id: str | None = None
    error: str | None = None
    revision: int = Field(default=1, ge=1)
