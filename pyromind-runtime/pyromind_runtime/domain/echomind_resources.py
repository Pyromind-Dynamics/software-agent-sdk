from __future__ import annotations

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
from pyromind_runtime.domain.versions import fingerprint


RuntimeResourceId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,128}$")]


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
    batch_size: int = Field(
        default=20, ge=3, le=10000, description="Samples per training batch."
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
