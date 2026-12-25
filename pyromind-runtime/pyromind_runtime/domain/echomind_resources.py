from __future__ import annotations

import math
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.storage_paths import normalize_workspace_path
from pyromind_runtime.domain.training_strategy import TrainingRecipe
from pyromind_runtime.domain.versions import fingerprint


RuntimeResourceId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,128}$")]
MIN_TRACER_BATCH_SIZE = 3
MAX_TRACER_BATCH_SIZE = 10_000
DEFAULT_TRACER_BATCH_SIZE = 20


class TracerBatchRecommendation(BaseModel):
    batch_size: int = Field(ge=MIN_TRACER_BATCH_SIZE, le=MAX_TRACER_BATCH_SIZE)
    reason: str


def recommended_tracer_size(recipe: TrainingRecipe) -> int | None:
    epochs = recipe.training.get("num_epochs", 1)
    save_steps = recipe.training.get("save_steps")
    if (
        recipe.algorithm != "SFT"
        or not isinstance(epochs, int | float)
        or isinstance(epochs, bool)
        or not math.isfinite(epochs)
        or epochs <= 0
        or type(save_steps) is not int
        or save_steps <= 0
    ):
        return None
    # The trainer rounds each epoch to full optimizer steps before applying epochs.
    steps_per_epoch = max(1, math.floor(save_steps / epochs))
    if math.ceil(steps_per_epoch * epochs) < save_steps:
        steps_per_epoch += 1
    target = steps_per_epoch * recipe.samples_per_step
    limit = min(recipe.sample_limit or MAX_TRACER_BATCH_SIZE, MAX_TRACER_BATCH_SIZE)
    return max(MIN_TRACER_BATCH_SIZE, min(target, limit))


def recommend_tracer_batch(
    recipe: TrainingRecipe | None, *, filtered: bool
) -> TracerBatchRecommendation:
    size = recommended_tracer_size(recipe) if recipe else None
    if recipe is None or size is None:
        return TracerBatchRecommendation(
            batch_size=DEFAULT_TRACER_BATCH_SIZE,
            reason=(
                "无法按发布配置从一个保存间隔反推采集条数，"
                f"暂建议每批 {DEFAULT_TRACER_BATCH_SIZE} 条用于小批量验收。"
            ),
        )
    epochs = recipe.training.get("num_epochs", 1)
    save_steps = recipe.training["save_steps"]
    plan = recipe.plan(size, "published", filtered=filtered)
    reason = (
        f"发布版 SFT 每步 {recipe.samples_per_step} 条，训练 {epochs:g} 个 epoch，"
        f"每 {save_steps} 步保存。以首个保存点为目标，建议每批 {size} 条，"
    )
    if plan.steps is not None and plan.steps < save_steps:
        reason += (
            f"受样本或封批上限限制，预计训练 {plan.steps} 步，"
            "未达到首个保存点，不能保证产出 checkpoint。"
        )
    else:
        reason += f"预计训练 {plan.steps} 步，评测 {plan.checkpoints} 个 checkpoint。"
        if plan.steps != save_steps:
            reason += "无法恰好对齐保存间隔，实际数量取决于训练结束时是否另存。"
    if filtered:
        reason += "以上按有效训练条数估算，Dataset 过滤后可能达不到首个保存点。"
    return TracerBatchRecommendation(batch_size=size, reason=reason)


class RuntimeModelPreparationArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    workflow_path: str = Field(
        pattern=r"^public_data/workflow-validation/[a-f0-9]{64}\.json$",
        description="validated_workflow_path returned by validate_workflow_dsl.",
    )
    output_model_path: str = Field(min_length=1, max_length=2000)

    @field_validator("output_model_path")
    @classmethod
    def validate_output_path(cls, value: str) -> str:
        return normalize_workspace_path(value, field="output_model_path")


class RuntimeModelPreparationPlan(RuntimeModelPreparationArguments):
    workflow_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    workflow: JsonObject

    @model_validator(mode="after")
    def validate_frozen_graph(self) -> Self:
        expected = f"public_data/workflow-validation/{self.workflow_sha256}.json"
        if (
            self.workflow_path != expected
            or fingerprint(self.workflow) != self.workflow_sha256
        ):
            raise ValueError("Model preparation must match the validated graph digest.")
        return self


class RuntimeResourceProposalArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: Literal["inspect", "propose"] = "propose"
    model_preparation: RuntimeModelPreparationArguments | None = None
    model_path: str | None = Field(
        default=None,
        min_length=1,
        max_length=2000,
        description=(
            "Storage path of a model explicitly selected by the user for Inference. "
            "Omit to use the approved Project base model."
        ),
    )
    model_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Model identifier clients will use; required when proposing.",
    )
    gpu_card: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Requested GPU type for new Inference.",
    )
    inference_id: RuntimeResourceId | None = Field(
        default=None, description="Existing Serving Inference ID to bind."
    )
    tracer_id: RuntimeResourceId | None = Field(
        default=None, description="Existing Tracer ID to bind."
    )
    batch_size: int | None = Field(
        default=None,
        ge=MIN_TRACER_BATCH_SIZE,
        le=MAX_TRACER_BATCH_SIZE,
        description=(
            "Samples per sealed Tracer batch. Omit to use the recommendation "
            "for a new Tracer. Supply the actual size for an existing Tracer."
        ),
    )

    @model_validator(mode="after")
    def validate_proposal(self) -> Self:
        if self.action == "propose" and self.model_name is None:
            raise ValueError("model_name is required when proposing runtime resources.")
        if self.model_preparation is not None and (
            self.inference_id is not None or self.model_path is None
        ):
            raise ValueError(
                "Model preparation requires an explicitly selected model_path "
                "and a new Inference."
            )
        return self
