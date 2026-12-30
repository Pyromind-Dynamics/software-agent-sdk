from __future__ import annotations

from typing import Literal

from pydantic import Field

from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.execution_policy import CheckpointView
from pyromind_runtime.domain.storage_paths import (
    StoragePathError,
    normalize_workspace_path,
)


TrainBlockStatus = Literal[
    "check_failed",
    "platform_error",
    "submission_uncertain",
    "user_decision",
    "required_check",
]


class TrainBlock(ContractModel):
    status: TrainBlockStatus
    reason: str = Field(pattern=r"\S")
    evidence: str = Field(pattern=r"\S")


class DelegatedTask(ContractModel):
    name: str = Field(min_length=1, max_length=255)
    instruction: str = Field(min_length=1, max_length=32000)
    inputs: JsonObject = Field(default_factory=dict)
    constraints: tuple[str, ...] = ()
    expected_outputs: tuple[str, ...] = ()


class DelegateExperimentTask(ContractModel):
    """Prepared entry task passed to the Manager at Project creation."""

    role_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1, max_length=128)
    task: DelegatedTask
    intent: Literal["execute", "prepare"] = "execute"
    stage_id: str | None = None


class ExecutionBinding(ContractModel):
    project_id: str
    task_run_id: str
    stage_id: str
    plan_sequence: int


class ExperimentExecutionView(ContractModel):
    run_id: str
    project_id: str
    plan_revision: int | None = None
    plan_sequence: int | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    stage_snapshot: JsonObject | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    plan_attempt: int | None = Field(
        default=None, ge=1, exclude_if=lambda value: value is None
    )
    task_id: str
    stage_id: str | None = None
    task_name: str
    role_id: str
    state: str
    report_state: str
    report_required: bool = Field(default=False, exclude_if=lambda value: not value)
    report_input_paths: tuple[str, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    report_evidence_key: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    report_delivery_attempt: int | None = Field(
        default=None, ge=1, exclude_if=lambda value: value is None
    )
    report_delivery_attempt_evidence_key: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    report_delivery_failed_at_ms: int | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    report_ready_at_ms: int | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    delivery_command_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    delivery_requests: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    execution_outputs: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    delivery_outputs: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    delivery_error: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    delivery_error_field: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    dataset_report_format_version: int | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    fingerprint: str | None = None
    proposal: JsonObject | None = None
    metrics: JsonObject | None = None
    platform_task_id: str | None = None
    platform_task_ids: tuple[str, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    recovered_training_task_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    preparation_run_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    artifacts: tuple[JsonObject, ...] = ()
    intent: str = "prepare"
    summary: str | None = None
    report_uri: str | None = None
    blockers: tuple[str, ...] = ()
    waiting_reason: str | None = None
    train_block: TrainBlock | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    checkpoint: CheckpointView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def awaiting_resolution(self) -> bool:
        return self.state == "needs_input" or (
            self.train_block is not None
            and self.state in {"preparing", "submission_uncertain"}
        )

    @property
    def can_resume_after_repair(self) -> bool:
        return self.awaiting_resolution and (
            self.train_block is None
            or self.train_block.status not in {"user_decision", "submission_uncertain"}
        )

    def with_platform_binding(
        self, platform_task_id: str | None, platform_task_ids: tuple[str, ...]
    ) -> ExperimentExecutionView:
        primary = self.platform_task_id or platform_task_id
        known = (self.platform_task_id,) if self.platform_task_id else ()
        identities = tuple(
            dict.fromkeys((*known, *self.platform_task_ids, *platform_task_ids))
        )
        update = {"platform_task_id": primary, "platform_task_ids": identities}
        if (
            primary
            and self.role_id == "main"
            and self.awaiting_resolution
            and self.report_state == "not_started"
            and not self.delivery_error
            and not known
            and not self.platform_task_ids
        ):
            update.update(
                state="waiting_platform", waiting_reason=None, train_block=None
            )
        return self.model_copy(update=update)

    @property
    def training_artifacts_verified(self) -> bool:
        return bool(
            self.recovered_training_task_id
            and self.platform_task_id == self.recovered_training_task_id
            and self.platform_task_ids in ((), (self.platform_task_id,))
            and (self.stage_snapshot or {}).get("kind") == "train"
            and self.execution_outputs
        )

    @property
    def registered_checkpoint_model(self) -> tuple[int, str] | None:
        """Expose only the model delivered with a verified checkpoint comparison."""
        comparison = (self.metrics or {}).get("checkpoint_comparison")
        if (
            self.role_id != "main"
            or (self.stage_snapshot or {}).get("kind") != "eval"
            or self.state != "succeeded"
            or not self.registered_report_ids
            or not self.report_evidence_key
            or not isinstance(comparison, dict)
        ):
            return None
        step = comparison.get("selected_step")
        model = comparison.get("selected_model")
        if (
            type(step) is not int
            or step <= 0
            or not isinstance(model, str)
            or model not in self.delivery_outputs.values()
            or not model.isprintable()
        ):
            return None
        try:
            if normalize_workspace_path(model) != model:
                return None
        except StoragePathError:
            return None
        return step, model

    @property
    def registered_report_ids(self) -> tuple[str, ...]:
        if self.report_state != "ready":
            return ()
        return tuple(
            identity
            for artifact in self.artifacts
            if isinstance(identity := artifact.get("artifact_id"), str) and identity
        )
