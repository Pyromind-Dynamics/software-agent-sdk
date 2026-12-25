from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.domain.base import AwareDatetime, ContractModel, utc_now
from pyromind_runtime.domain.storage_paths import (
    from_storage_api_path,
    normalize_workspace_path,
)
from pyromind_runtime.domain.versions import ArtifactKind


PLAN_DOCUMENT_MAX_MIB = 10
PLAN_DOCUMENT_MAX_BYTES = PLAN_DOCUMENT_MAX_MIB * 1024 * 1024


class PlanResource(ContractModel):
    id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1)
    storage_path: str | None = Field(
        default=None,
        description=(
            "User Storage file path such as '/workspace/datasets/train.jsonl'; "
            "if unknown, use null and note it in unresolved."
        ),
    )
    model_registry_id: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Registry model ID (org/model), exclusive with storage_path.",
    )
    description: str = ""

    @model_validator(mode="before")
    @classmethod
    def convert_legacy_uri(cls, value: object) -> object:
        if isinstance(value, dict) and "uri" in value and "storage_path" not in value:
            data = dict(value)
            uri = data.pop("uri")
            data["storage_path"] = (
                from_storage_api_path(uri, field="resource.uri")
                if isinstance(uri, str)
                else uri
            )
            return data
        return value

    @field_validator("storage_path")
    @classmethod
    def validate_storage_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_workspace_path(value, field="resource.storage_path")

    @model_validator(mode="after")
    def validate_reference(self) -> PlanResource:
        if self.model_registry_id is not None and (
            self.storage_path is not None
            or not re.fullmatch(
                r"[\w-][\w.-]*(?:/[\w-][\w.-]*)*", self.model_registry_id
            )
        ):
            raise ValueError("Use one Storage path or a valid model_registry_id")
        return self

    @property
    def reference(self) -> str | None:
        return self.storage_path or self.model_registry_id


class ExperimentStage(ContractModel):
    kind: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Node type selected from the session preparation policy catalog.",
    )
    id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1)
    description: str = ""
    enabled: bool = Field(
        default=True, description="Must be false when placeholder is true."
    )
    placeholder: bool = Field(
        default=False, description="An unimplemented stage; also set enabled=false."
    )

    @model_validator(mode="after")
    def validate_placeholder(self) -> ExperimentStage:
        if self.placeholder and self.enabled:
            raise ValueError("placeholder stages must be disabled")
        return self


class PlanInput(ContractModel):
    training_split: Literal["train", "val", "test"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Purpose of a Dataset output consumed by Train. Input names are free. "
            "Specify the split when multiple files could supply training data."
        ),
    )
    evaluation_role: Literal["model", "dataset"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Inference binding for a custom input name.",
    )
    name: str = Field(min_length=1)
    resource_id: str | None = Field(
        default=None,
        description=(
            "Reference an entry in plan.resources. Required for external inputs; "
            "use either resource_id or task_id, never both or neither. "
            "For unknown resources, leave both references null "
            "and record missing details in unresolved; a name alone is not valid."
        ),
    )
    task_id: str | None = Field(
        default=None,
        description=(
            "Upstream task ID. Required with output_name for task outputs; "
            "leave resource_id null."
        ),
    )
    output_name: str | None = Field(
        default=None,
        description="Name in the upstream task's outputs; set only with task_id.",
    )

    @model_validator(mode="after")
    def validate_reference(self) -> PlanInput:
        if bool(self.resource_id) == bool(self.task_id):
            raise ValueError("input must reference one resource or upstream task")
        if bool(self.task_id) != bool(self.output_name):
            raise ValueError("task inputs require an output_name")
        return self


class PlanOutput(ContractModel):
    training_split: Literal["train", "val", "test"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Reader split supplied by this Dataset output to downstream "
            "Train tasks. Omit for raw inputs and reports."
        ),
    )
    name: str = Field(min_length=1)
    description: str = ""
    kind: ArtifactKind | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Use report for the task's primary report.",
    )


class CompletionCondition(ContractModel):
    kind: str = Field(min_length=1)
    description: str = Field(min_length=1)


class ExperimentTask(ContractModel):
    validated_workflow_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
        description="For an already validated frozen GRPO graph, pin the digest "
        "from validate_workflow_dsl for user confirmation.",
    )
    grpo_zero_signal_steps: int | None = Field(
        default=None,
        ge=1,
        le=100,
        strict=True,
        exclude_if=lambda value: value is None,
        description=(
            "Opt in only with user approval for frozen GRPO. Require step logs "
            "and trainer state. Abort on missing evidence, non-finite metrics "
            "or an all-zero reward, reward_std and grad_norm during this window."
        ),
    )
    training_data: TrainingDataSpec | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="SFT or GRPO files and reader fields. "
        "Duplicates are checked by model input. "
        "Required for SFT and same-round frozen GRPO revisions. "
        "Runtime verifies existing inputs before review.",
    )
    requires_dataset_studio: bool = Field(
        default=False,
        exclude_if=lambda value: not value,
        description="Set by the workflow catalog for Dataset Studio tasks.",
    )
    kind: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Task type declared by the selected workflow node catalog entry.",
    )
    id: str = Field(min_length=1, max_length=128)
    stage_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = ""
    inputs: tuple[PlanInput, ...] = ()
    outputs: tuple[PlanOutput, ...] = ()
    completion_conditions: tuple[CompletionCondition, ...] = ()

    @model_validator(mode="after")
    def validate_primary_report(self) -> ExperimentTask:
        if sum(output.kind == "report" for output in self.outputs) > 1:
            raise ValueError("a task can declare only one primary report")
        return self

    @property
    def report_output(self) -> PlanOutput | None:
        return next(
            (output for output in self.outputs if output.kind == "report"), None
        )


class PlanEdge(ContractModel):
    source: str = Field(
        min_length=1, description="Source stage ID from plan.stages[].id"
    )
    target: str = Field(
        min_length=1, description="Target stage ID from plan.stages[].id"
    )


def _unique(values: list[str], label: str) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {label}")


def _acyclic(ids: set[str], edges: list[tuple[str, str]]) -> None:
    incoming = dict.fromkeys(ids, 0)
    outgoing: dict[str, set[str]] = {key: set() for key in ids}
    for source, target in edges:
        if source not in ids or target not in ids:
            raise ValueError("edge references an unknown node")
        if target not in outgoing[source]:
            outgoing[source].add(target)
            incoming[target] += 1
    ready = [key for key, count in incoming.items() if count == 0]
    visited = 0
    while ready:
        visited += 1
        for target in outgoing[ready.pop()]:
            incoming[target] -= 1
            if incoming[target] == 0:
                ready.append(target)
    if visited != len(ids):
        raise ValueError("plan contains a cycle")


def _validate_task_references(
    stages: tuple[ExperimentStage, ...],
    tasks: tuple[ExperimentTask, ...],
    resources: tuple[PlanResource, ...],
) -> list[tuple[str, str]]:
    _unique([stage.id for stage in stages], "stage id")
    _unique([task.id for task in tasks], "task id")
    _unique([resource.id for resource in resources], "resource id")
    stage_ids = {stage.id for stage in stages}
    resource_ids = {resource.id for resource in resources}
    by_id = {task.id: task for task in tasks}
    dependencies: list[tuple[str, str]] = []
    for task in tasks:
        if task.stage_id not in stage_ids:
            raise ValueError("task references an unknown stage")
        _unique([item.name for item in task.inputs], "input name")
        _unique([item.name for item in task.outputs], "output name")
        for item in task.inputs:
            if item.resource_id and item.resource_id not in resource_ids:
                raise ValueError("input references an unknown resource")
            if item.task_id:
                upstream = by_id.get(item.task_id)
                if upstream is None or item.output_name not in {
                    output.name for output in upstream.outputs
                }:
                    raise ValueError("input references an unknown task output")
                dependencies.append((item.task_id, task.id))
    return dependencies


class WorkflowPlan(ContractModel):
    schema_version: Literal[1] = 1
    skill: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description=(
            "Planning Skill that produced this plan. Scenario topology comes from "
            "stages, tasks, and edges rather than the Skill name."
        ),
    )
    name: str = Field(min_length=1, max_length=255)
    goal: str = Field(min_length=1)
    resources: tuple[PlanResource, ...] = ()
    unresolved: tuple[str, ...] = ()
    stages: tuple[ExperimentStage, ...] = Field(min_length=1)
    tasks: tuple[ExperimentTask, ...] = ()
    edges: tuple[PlanEdge, ...] = ()

    @model_validator(mode="after")
    def validate_graph(self) -> WorkflowPlan:
        dependencies = _validate_task_references(
            self.stages, self.tasks, self.resources
        )
        stage_ids = {stage.id for stage in self.stages}
        stage_edges = [(edge.source, edge.target) for edge in self.edges]
        _unique([f"{a}\0{b}" for a, b in stage_edges], "edge")
        tasks = {task.id: task for task in self.tasks}
        stage_edges.extend(
            (tasks[source].stage_id, tasks[target].stage_id)
            for source, target in dependencies
            if tasks[source].stage_id != tasks[target].stage_id
        )
        _acyclic(stage_ids, stage_edges)
        _acyclic(set(tasks), dependencies)
        return self


class PlanOwner(ContractModel):
    user_id: str
    conversation_id: str
    profile_id: str | None = None


class PlanProposal(ContractModel):
    proposal_id: str
    base_revision: int = Field(ge=0)
    plan: WorkflowPlan
    summary: str
    changes: tuple[str, ...] = ()
    status: Literal["pending", "superseded", "rejected", "confirmed"] = "pending"
    created_at: AwareDatetime = Field(default_factory=utc_now)


class PlanRevision(ContractModel):
    project_id: str
    revision: int = Field(ge=1)
    plan: WorkflowPlan
    confirmed_by: str
    confirmed_at: AwareDatetime = Field(default_factory=utc_now)


class PlanRevisionSummary(ContractModel):
    revision: int
    name: str
    confirmed_at: AwareDatetime


class ExperimentPlanView(ContractModel):
    project_id: str | None = None
    current_revision: int = 0
    current: PlanRevision | None = None
    pending_proposal: PlanProposal | None = None
    history: tuple[PlanRevisionSummary, ...] = ()


class ResearchHypothesis(ContractModel):
    """Researcher's interpretation only. A newer plan can supersede this claim."""

    claim: str = Field(min_length=1, max_length=400)
    status: Literal["untested", "supported", "refuted"] = "untested"
    evidence: tuple[Annotated[str, Field(min_length=1, max_length=240)], ...] = Field(
        default=(),
        max_length=6,
        description="Run, report, artifact or sample references",
    )

    @model_validator(mode="after")
    def require_evidence(self):
        if self.status != "untested" and not any(ref.strip() for ref in self.evidence):
            raise ValueError("A supported or refuted hypothesis needs evidence")
        return self


class ExperimentContext(ContractModel):
    """Optional advice, not an executable plan or an authorization boundary."""

    goal: str = ""
    constraints: tuple[str, ...] = ()
    resources: tuple[PlanResource, ...] = ()
    stages: tuple[ExperimentStage, ...] = ()
    stage_executions: dict[
        str, tuple[Annotated[str, Field(min_length=1, max_length=128)], ...]
    ] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
        description="Optional display associations: stage ID to existing TaskRun IDs. "
        "Does not schedule execution or change a task's frozen specification.",
    )
    tasks: tuple[ExperimentTask, ...] = ()
    edges: tuple[PlanEdge, ...] = ()
    hypotheses: tuple[ResearchHypothesis, ...] = Field(
        default=(), max_length=12, exclude_if=lambda value: not value
    )
    open_questions: tuple[Annotated[str, Field(min_length=1, max_length=400)], ...] = (
        Field(default=(), max_length=12, exclude_if=lambda value: not value)
    )
    conclusions: tuple[str, ...] = ()
    next_steps: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()
    status: Literal["active", "completed"] = "active"

    @model_validator(mode="after")
    def validate_references(self):
        ids = [stage.id for stage in self.stages]
        if any(stage_id not in ids for stage_id in self.stage_executions):
            raise ValueError("execution association references an unknown stage")
        for run_ids in self.stage_executions.values():
            _unique(list(run_ids), "execution association")
        _validate_task_references(self.stages, self.tasks, self.resources)
        for edge in self.edges:
            if edge.source not in ids or edge.target not in ids:
                raise ValueError(
                    f"guide edge references an unknown stage: {edge.source!r} -> "
                    f"{edge.target!r}; edges must use plan.stages[].id from {ids!r}. "
                    "Task dependencies belong in plan.tasks[].inputs."
                )
        # Advice may return to a previous stage. It is not a scheduling DAG.
        return self


class ExperimentContextView(ContractModel):
    project_id: str | None = None
    sequence: int = 0
    context: ExperimentContext = Field(default_factory=ExperimentContext)


class PlanConflictError(ValueError):
    pass
