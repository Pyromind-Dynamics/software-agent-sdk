"""Harness-neutral return address carried unchanged by Studio."""

from __future__ import annotations

import hashlib
import re
from typing import Literal, Self
from uuid import UUID

from pydantic import (
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from pyromind_runtime.domain.base import ContractModel


WORKFLOW_FAILURE_DIAGNOSIS_ROLE = "workflow_failure_diagnosis"
STUDIO_OUT_ID_MAX_LENGTH = 255
TASK_CORRELATION_REFERENCE_PREFIX = "echomind:v1:"


class WorkflowCallbackReceipt(ContractModel):
    message_id: str
    topic: str | None = None
    received_at_ms: int


class TaskOrigin(ContractModel):
    type: Literal["main", "subagent"] = "main"
    subagent_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_recipient(self) -> Self:
        if (self.type == "subagent") != (self.subagent_id is not None):
            raise ValueError("only subagent origins require subagent_id")
        return self


PLATFORM_TASK_KINDS = (
    "workflow_run",
    "workflow_debug",
    "data_preparation",
    "evaluation",
    "data_cleaning",
    "environment_processing_render",
    "environment_processing",
    "environment_processing_aggregate",
)


class ProjectTaskReference(ContractModel):
    project_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    plan_sequence: int = Field(ge=1)


class SignedTaskReference(ContractModel):
    conversation_id: str = Field(min_length=1, pattern=r"^[^/\\\x00]+$")
    task_kind: str = Field(min_length=1)
    ref: str = Field(pattern=r"^[0-9a-f]{32}$")
    signature: str = Field(pattern=r"^[0-9a-f]{64}$")


class TaskCorrelation(TaskOrigin):
    version: Literal[1] = 1
    source: Literal["agent"] = "agent"
    conversation_id: str = Field(min_length=1)
    task_kind: str = Field(min_length=1)
    cluster: str | None = Field(default=None, exclude_if=lambda value: value is None)
    execution: ProjectTaskReference | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    origin_run_id: str | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None
    )
    signature: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
    )

    @field_validator("conversation_id")
    @classmethod
    def canonicalize_conversation(cls, value: str) -> str:
        try:
            return UUID(value).hex
        except ValueError:
            return value

    @property
    def origin(self) -> TaskOrigin:
        return TaskOrigin(type=self.type, subagent_id=self.subagent_id)

    @property
    def external_task_kind(self) -> str:
        return "data_preparation" if self.task_kind == "evaluation" else self.task_kind

    def context_json(self) -> str:
        return self.model_dump_json(exclude={"task_kind", "signature"})

    def context_id(self) -> str:
        return hashlib.blake2s(self.context_json().encode(), digest_size=16).hexdigest()

    def to_out_id(self) -> str:
        if self.signature:
            address = SignedTaskReference(
                conversation_id=self.conversation_id,
                task_kind=self.task_kind,
                ref=self.context_id(),
                signature=self.signature,
            ).model_dump_json()
        else:
            address = self.model_dump_json(exclude_none=True)
        if len(address) > STUDIO_OUT_ID_MAX_LENGTH:
            raise ValueError("Studio out_id exceeds 255 characters")
        return address


_RETURN_ADDRESS = TypeAdapter(SignedTaskReference | TaskCorrelation)


def parse_task_correlation(
    out_id: object,
) -> TaskCorrelation | SignedTaskReference | None:
    if not isinstance(out_id, str):
        return None
    try:
        correlation = _RETURN_ADDRESS.validate_json(out_id)
        scope = correlation.conversation_id
        if scope in {".", ".."} or any(char in scope for char in "/\\\0"):
            return None
        # Historical signed JSON can exceed the current Studio submission limit.
        if len(out_id) > STUDIO_OUT_ID_MAX_LENGTH and (
            isinstance(correlation, SignedTaskReference)
            or correlation.signature is None
        ):
            return None
        if isinstance(correlation, SignedTaskReference):
            return correlation
        required = {"version", "source", "conversation_id", "type", "task_kind"}
        return correlation if required <= correlation.model_fields_set else None
    except ValidationError:
        return None


def task_correlation_reference_signature(out_id: object) -> str | None:
    if not isinstance(out_id, str) or not out_id.startswith(
        TASK_CORRELATION_REFERENCE_PREFIX
    ):
        return None
    signature = out_id.removeprefix(TASK_CORRELATION_REFERENCE_PREFIX)
    return signature if re.fullmatch(r"[0-9a-f]{64}", signature) else None
