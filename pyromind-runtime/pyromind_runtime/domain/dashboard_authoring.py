"""Persistent identities for independent dashboard presentation work."""

from typing import Literal

from pydantic import Field, field_validator, model_validator

from pyromind_runtime.domain.base import AwareDatetime, ContractModel, utc_now
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.dashboards import DashboardContext, DashboardQuery
from pyromind_runtime.domain.observations import MetricConfig
from pyromind_runtime.domain.versions import check_persistable, fingerprint


type DashboardAuthoringStatus = Literal[
    "queued", "running", "succeeded", "failed", "superseded"
]


def dashboard_authoring_scope(scope: DashboardContext) -> str:
    return fingerprint(
        [
            scope.project_id,
            scope.conversation_id,
            scope.project_node_id,
            scope.phase,
            scope.plan_sequence,
            scope.run_id,
            scope.report_version_id,
            scope.analysis_job_id,
            scope.graph_run_id,
            scope.stage_run_id,
            scope.candidate_id,
            scope.release_id,
        ]
    )


class DashboardPresentationOrigin(ContractModel):
    config_version: str
    template_id: str | None


class DashboardPresentationDraft(ContractModel):
    html: str = Field(min_length=1, max_length=262144)
    sdk_version: Literal["rsi-html-v1"] = "rsi-html-v1"
    metrics: tuple[MetricConfig, ...] = Field(default=(), max_length=20)

    @model_validator(mode="after")
    def validate_persistence(self):
        if len(self.html.encode()) > 256 * 1024:
            raise ValueError("Dashboard HTML exceeds 256 KiB")
        check_persistable(self.model_dump(mode="json"))
        return self


class DashboardAuthoringJob(ContractModel):
    job_id: str
    conversation_id: str
    project_id: str
    query: DashboardQuery
    direction: str = Field(default="", max_length=4000)
    trigger: Literal["automatic", "user"]
    request_id: str | None = Field(default=None, max_length=128)
    identity: str
    request_fingerprint: str
    expected_scope: DashboardContext
    expected_config_version: str
    expected_template_id: str | None = None
    data_contract_fingerprint: str
    report_schema_fingerprint: str | None = None
    candidate: JsonObject | None = None
    status: DashboardAuthoringStatus = "queued"
    attempts: int = Field(default=0, ge=0, le=3)
    template_id: str | None = None
    error_code: str | None = Field(default=None, max_length=128)
    presentation_issues: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)
    created_at: AwareDatetime = Field(default_factory=utc_now)
    updated_at: AwareDatetime = Field(default_factory=utc_now)

    @field_validator("candidate")
    @classmethod
    def validate_candidate(cls, value: JsonObject | None) -> JsonObject | None:
        if value is None:
            return None
        return DashboardPresentationDraft.model_validate(value).model_dump(mode="json")
