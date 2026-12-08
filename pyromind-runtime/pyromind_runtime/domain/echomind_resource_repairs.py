from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pyromind_runtime.domain.content import JsonObject


class ResourceSetupFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    failure_id: str
    proposal_digest: str
    phase: Literal[
        "planning",
        "validation",
        "submission",
        "execution",
        "artifact_verification",
        "inference",
        "tracer",
    ]
    code: str
    message: str
    retryable: bool = False
    details: JsonObject = Field(default_factory=dict)


class ResourceRepairStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    failure_id: str
    command_id: str | None = None
    status: Literal["pending", "working", "awaiting_review", "blocked"]
    message: str
