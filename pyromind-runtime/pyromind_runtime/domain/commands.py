from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, model_validator

from pyromind_runtime.domain.base import ContractModel, utc_now
from pyromind_runtime.domain.content import ContentBlock, JsonObject
from pyromind_runtime.domain.user_input import (
    MAX_USER_INPUT_BYTES,
    UserInputAnswer,
)


class UserMessageCommand(ContractModel):
    command_id: str = Field(min_length=1)
    type: Literal["user_message"] = "user_message"
    content: tuple[ContentBlock, ...] = Field(min_length=1)
    workflow_xyflow: JsonObject | None = None
    # Preserve fingerprints of previously recorded ordinary messages.
    immediate: bool = Field(default=False, exclude_if=lambda value: not value)
    train_recheck_run_id: str | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None
    )


class EnqueueTaskCommand(ContractModel):
    type: Literal["enqueue_task"] = "enqueue_task"
    command_id: str = Field(min_length=1, max_length=128)
    instruction: str = Field(min_length=1, max_length=32000)


class CancelCommand(ContractModel):
    command_id: str = Field(min_length=1)
    type: Literal["cancel"] = "cancel"


class PermissionResponseCommand(ContractModel):
    command_id: str = Field(min_length=1)
    type: Literal["permission_response"] = "permission_response"
    permission_id: str = Field(min_length=1)
    decision: Literal["allow_once", "deny"]
    reason: str | None = None


class RollbackWorkflowCommand(ContractModel):
    command_id: str = Field(min_length=1)
    type: Literal["rollback_workflow"] = "rollback_workflow"
    event_id: str = Field(min_length=1)


class InputResponseCommand(ContractModel):
    """Answer or cancel one pending user-input request.

    ``interrupted`` is a server-side outcome only; clients submit ``answered``
    (with the complete answer set) or ``cancelled`` (without answers).
    """

    command_id: str = Field(min_length=1)
    type: Literal["input_response"] = "input_response"
    request_id: str = Field(min_length=1)
    status: Literal["answered", "cancelled"]
    answers: tuple[UserInputAnswer, ...] = ()

    @model_validator(mode="after")
    def _validate_payload(self) -> InputResponseCommand:
        if self.status == "cancelled" and self.answers:
            raise ValueError("cancelled input response must not carry answers")
        if self.status == "answered" and not self.answers:
            raise ValueError("answered input response requires answers")
        question_ids = [answer.question_id for answer in self.answers]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("answers must address each question at most once")
        if len(self.model_dump_json().encode("utf-8")) > MAX_USER_INPUT_BYTES:
            raise ValueError("input response exceeds the size limit")
        return self


class CreateProjectCommand(ContractModel):
    expected_extension_version: int | None = Field(default=None, ge=1)
    type: Literal["create_project"] = "create_project"
    command_id: str = Field(min_length=1, max_length=128)
    expected_preparation_revision: int = Field(ge=0)


class ReviewPreparationCommand(ContractModel):
    type: Literal["review_preparation"] = "review_preparation"
    command_id: str = Field(min_length=1, max_length=128)
    expected_preparation_revision: int = Field(ge=0)


class RestartPreparationCommand(ContractModel):
    type: Literal["restart_preparation"] = "restart_preparation"
    command_id: str = Field(min_length=1, max_length=128)
    expected_preparation_revision: int = Field(ge=0)
    reuse_baseline: bool


type ProductCommand = Annotated[
    UserMessageCommand
    | EnqueueTaskCommand
    | CancelCommand
    | PermissionResponseCommand
    | RollbackWorkflowCommand
    | InputResponseCommand
    | CreateProjectCommand
    | ReviewPreparationCommand
    | RestartPreparationCommand,
    Field(discriminator="type"),
]


class CommandReceipt(ContractModel):
    command_id: str = Field(min_length=1)
    status: Literal["accepted", "completed", "failed"]
    response: JsonObject = Field(default_factory=dict)
    recorded_at: datetime = Field(default_factory=utc_now)
