from __future__ import annotations

from typing import Self

from pydantic import Field, field_validator, model_validator

from pyromind_common.platform.evaluation_jobs import CheckpointEvalRequest
from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.storage_paths import normalize_workspace_path


class FrozenNativeEvaluation(ContractModel):
    owner_user_id: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    cluster: str = Field(min_length=1)
    plan_sequence: int = Field(ge=1)
    task_id: str = Field(min_length=1)
    training_task_id: str = Field(min_length=1)
    training_attempt: int = Field(ge=1)
    config: CheckpointEvalRequest
    script_uri: str
    script_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    job_id: int = Field(ge=1)
    run_id: int = Field(ge=1)
    report_uri: str
    metrics_uri: str
    model_uri: str
    dataset_sha256: str | None = Field(
        default=None, pattern=r"^[a-f0-9]{64}$", exclude_if=lambda value: value is None
    )
    ranking_order: tuple[str, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    @field_validator("script_uri", "report_uri", "metrics_uri", "model_uri")
    @classmethod
    def canonical_storage_path(cls, value: str) -> str:
        if normalize_workspace_path(value) != value:
            raise ValueError("Native evaluation assets require canonical Storage paths")
        return value

    @model_validator(mode="after")
    def matching_execution(self) -> Self:
        if self.config.training_run != (
            f"{self.project_id}:{self.training_task_id}:{self.training_attempt}"
        ):
            raise ValueError("Native evaluation belongs to a different Train attempt")
        if self.config.expected_cluster not in (None, self.cluster):
            raise ValueError("Native evaluation belongs to a different cluster")
        if self.config.frozen_reward is not None and (
            self.config.kind != "checkpoint"
            or not self.dataset_sha256
            or not self.ranking_order
        ):
            raise ValueError(
                "Frozen Reward requires checkpoint validation evidence and ranking"
            )
        if self.config.inference_mode == "local" and (
            self.config.model_path != self.model_uri
        ):
            raise ValueError("Native evaluation model differs from the successful run")
        validate_persisted_payload(self.model_dump(mode="json"))
        return self
