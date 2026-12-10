"""Versioned stage presentation contracts, independent of execution reports."""

from typing import Literal

from pydantic import Field

from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.observations import MetricConfig


class DashboardQuery(ContractModel):
    project_node_id: str = Field(min_length=1, max_length=128)
    run_id: str | None = Field(default=None, max_length=512)
    report_version_id: str | None = Field(default=None, max_length=128)
    analysis_job_id: str | None = Field(default=None, max_length=128)
    graph_run_id: str | None = Field(default=None, max_length=128)
    stage_run_id: str | None = Field(default=None, max_length=128)
    candidate_id: str | None = Field(default=None, max_length=128)


class DashboardRegistration(DashboardQuery):
    html: str = Field(min_length=1, max_length=262144)
    sdk_version: Literal["rsi-html-v1"] = "rsi-html-v1"
    metrics: tuple[MetricConfig, ...] = Field(default=(), max_length=20)


class DashboardContext(DashboardQuery):
    project_id: str
    conversation_id: str
    phase: Literal["research", "flywheel"] = "research"
    stage_type: str
    config_version: str
    metrics: tuple[MetricConfig, ...] = ()
    capabilities: tuple[str, ...] = ()
    execution_status: str
    delivery_status: str | None = None
    report_ready: bool = False
    task_id: str | None = None
    evaluation_run_id: str | None = None
    release_id: str | None = None
    plan_sequence: int | None = None


class DashboardTemplate(ContractModel):
    id: str
    project_id: str
    project_node_id: str
    sdk_version: Literal["rsi-html-v1"] = "rsi-html-v1"
    html: str
    sha256: str
    metrics: tuple[MetricConfig, ...] = ()
    created_at: str


class DashboardValidation(ContractModel):
    status: Literal["static_passed"] = "static_passed"
    checks: tuple[str, ...] = ("self_contained_html", "sdk_reference")
    metric_status: Literal["not_requested", "declared", "observed"] = "not_requested"
    message: str = "Browser rendering must be verified in the host."
    presentation_issues: tuple[str, ...] = ()


class DashboardRegistrationResult(ContractModel):
    template: DashboardTemplate
    validation: DashboardValidation


class DashboardView(ContractModel):
    schema_version: Literal[1] = 1
    context: DashboardContext
    template: DashboardTemplate | None = None
    catalog: JsonObject
    unavailable_reason: str | None = None


class DashboardReport(ContractModel):
    kind: Literal["observation", "evaluation"]
    data: JsonObject
