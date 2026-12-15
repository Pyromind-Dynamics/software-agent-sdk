from __future__ import annotations

from typing import Literal

from pydantic import Field, GetJsonSchemaHandler, field_validator, model_validator
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from pyromind_runtime.domain.base import AwareDatetime, ContractModel, utc_now
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.experiment_execution import DelegateExperimentTask
from pyromind_runtime.domain.experiment_plans import ExperimentContext, ExperimentTask
from pyromind_runtime.domain.reward_bundle import (
    RewardBundle,
    RewardReview,
    TrainingMethod,
)
from pyromind_runtime.domain.storage_paths import to_storage_api_path


class BaselineInputs(ContractModel):
    """Generate predictions for a reviewed representative JSONL in Storage."""

    source_path: str = Field(description="Original data supplied by the user")
    dataset_path: str = Field(
        description="Representative JSONL, with stable per-row IDs"
    )
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_path: str = Field(
        min_length=1,
        description="Absolute Storage model path or a model registry identifier",
    )
    task_prompt: str = Field(min_length=1, max_length=32768)
    dataset_mapping: JsonObject
    max_tokens: int = Field(default=2048, ge=1, le=16384)
    gpu_product: str | None = Field(
        default=None,
        min_length=1,
        description="Use the cluster default or specify an available GPU type.",
    )

    @field_validator("dataset_path", "source_path")
    @classmethod
    def storage_reference(cls, value: str) -> str:
        return to_storage_api_path(value)


class BaselineJob(ContractModel):
    run_id: str
    output_dir: str
    status: Literal["preparing", "submitted", "completed", "failed"] = "preparing"
    task_id: str | None = None
    error: str | None = None


class CalibrationDifference(ContractModel):
    case_id: str
    reviewed: float
    observed: float


class BaselineScore(BaselineJob):
    differences: tuple[CalibrationDifference, ...] = Field(
        default=(), exclude_if=lambda rows: not rows
    )
    reward_directory: str
    reward_manifest_sha256: str


class PreparationBaseline(BaselineJob):
    purpose: Literal["training_plan", "evaluation_only"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    cluster: str
    request: BaselineInputs
    scoring: BaselineScore | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    predictions_sha256: str | None = None
    sample_ids: tuple[str, ...] = ()
    failed_samples: int = 0


class WorkflowTaskDefinition(ContractModel):
    id: str = Field(min_length=1)
    description: str = ""
    display_name: str | None = None
    evaluation_target: Literal["model", "model_or_predictions"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    requires_report: bool = Field(default=False, exclude_if=lambda value: not value)
    requires_dataset_studio: bool = Field(
        default=False, exclude_if=lambda value: not value
    )


class WorkflowNodeDefinition(ContractModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = ""
    roles: tuple[str, ...] = ()
    max_instances: int | None = Field(default=None, ge=1)
    tasks: tuple[WorkflowTaskDefinition, ...] = ()


class PreparationPolicy(ContractModel):
    allowed_roles: tuple[str, ...] = ()
    workflow_nodes: tuple[WorkflowNodeDefinition, ...] = Field(min_length=1)
    baseline_required_for: tuple[str, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    baseline_provides: tuple[str, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    training_constraints: dict[TrainingMethod, tuple[str, ...]] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def validate_catalog(self):
        ids = [node.id for node in self.workflow_nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate workflow node type")
        for node in self.workflow_nodes:
            if not set(node.roles) <= set(self.allowed_roles):
                raise ValueError("workflow node role is not enabled by this policy")
            tasks = [task.id for task in node.tasks]
            if len(tasks) != len(set(tasks)):
                raise ValueError("duplicate workflow task type")
        return self


class CaseReviewReceipt(ContractModel):
    request_id: str
    baseline_run_id: str
    batch_digest: str
    candidate_digest: str | None = None
    case_ids: tuple[str, ...]
    previous_request_ids: tuple[str, ...] = ()


class PlanExtensionRecord(ContractModel):
    approved: bool = True
    request_id: str = Field(min_length=1, max_length=128)
    extension_version: int = Field(ge=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    added_stage_ids: tuple[str, ...] = ()
    added_task_ids: tuple[str, ...] = ()
    updated_task_ids: tuple[str, ...] = ()
    previous_tasks: tuple[ExperimentTask, ...] = ()
    added_resource_ids: tuple[str, ...] = ()
    source_task_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    supersedes_task_ids: tuple[str, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    reason: str = Field(min_length=1)
    created_at: AwareDatetime = Field(default_factory=utc_now)


class ProjectPlanRevision(ContractModel):
    plan_sequence: int
    plan: ExperimentContext
    entry_task: DelegateExperimentTask


class PreparationState(ContractModel):
    """Durable plan and review state."""

    training_data_checks: dict[str, JsonObject] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    plan_extension_version: int = Field(
        default=0, ge=0, exclude_if=lambda value: value == 0
    )
    plan_extensions: tuple[PlanExtensionRecord, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    revision: int = 0
    phase: Literal["collecting", "planning", "ready", "active"] = "collecting"
    plan: ExperimentContext | None = None
    entry_task: DelegateExperimentTask | None = None
    case_review: CaseReviewReceipt | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    review_pending: bool = False
    project_id: str | None = None
    plan_history: tuple[ProjectPlanRevision, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    training_method: TrainingMethod | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    reward_review: RewardReview | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    baseline: PreparationBaseline | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    route_evidence: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    approved_reward: RewardBundle | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    reward_approval_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def planning_evidence(self) -> BaselineJob | None:
        baseline = self.baseline
        if (
            self.plan
            or self.project_id
            or not baseline
            or baseline.status != "completed"
            or baseline.purpose == "evaluation_only"
        ):
            return None
        if self.approved_reward:
            score = baseline.scoring
            if (
                score
                and score.status == "completed"
                and score.reward_manifest_sha256 == self.approved_reward.manifest_digest
            ):
                return score
            return None
        if self.reward_review or baseline.purpose != "training_plan":
            return None
        return baseline

    def reward_for_plan(self) -> RewardBundle | None:
        if self.training_method != "rubric_rl":
            return None
        if (
            self.approved_reward is None
            or self.approved_reward.approval_id != self.reward_approval_id
        ):
            raise ValueError("rubric_rl requires a user-approved Reward bundle")
        return self.approved_reward


class PreparationView(PreparationState):
    """Review state and workflow catalog exposed to the frontend."""

    policy: PreparationPolicy

    @classmethod
    def from_state(
        cls, state: PreparationState, policy: PreparationPolicy
    ) -> PreparationView:
        return cls(
            **state.model_dump(exclude={"reward_review", "approved_reward"}),
            policy=policy,
        )


class SetPreparationPlan(ContractModel):
    plan: ExperimentContext
    start_execution: bool = Field(
        default=False,
        description=(
            "Start this plan when the user has already authorized its execution "
            "scope. Otherwise save it for review."
        ),
    )
    entry_task_id: str = Field(
        min_length=1, description="ID from plan.tasks of the task to run first"
    )

    training_method: TrainingMethod | None = None
    baseline_run_id: str | None = Field(
        default=None, description="Defaults to the conversation's completed baseline."
    )
    route_evidence: str | None = Field(
        default=None,
        min_length=1,
        description="Observed metrics or case IDs supporting the selected route",
    )
    reward_approval_id: str | None = Field(
        default=None,
        description="Defaults to this conversation's approved Reward for rubric_rl.",
    )

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        schema = handler(core_schema)
        plan = handler.resolve_ref_schema(schema["properties"]["plan"])
        for name in ("goal", "stages", "tasks"):
            plan.setdefault("required", []).append(name)
            plan["properties"][name].pop("default", None)
        for name in ("stages", "tasks"):
            collection = plan["properties"][name]
            collection["minItems"] = 1
            item = handler.resolve_ref_schema(collection["items"])
            item.setdefault("required", []).append("kind")
            item["properties"]["kind"].pop("default", None)
        return schema


class ProjectIdentity(ContractModel):
    project_id: str
    name: str | None = None
    cluster: str | None = None


class ProjectView(ContractModel):
    name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    plan_extension_version: int = Field(
        default=0, ge=0, exclude_if=lambda value: value == 0
    )
    plan_extensions: tuple[PlanExtensionRecord, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    superseded_task_ids: tuple[str, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    project_id: str
    conversation_id: str
    plan_sequence: int
    plan: ExperimentContext
    creation_command_id: str
    cluster: str | None = None
    baseline: PreparationBaseline | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    route_evidence: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    reward_bundle: RewardBundle | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def pending_task_ids(self) -> frozenset[str]:
        return frozenset(
            task
            for record in self.plan_extensions
            if not record.approved
            for task in (*record.added_task_ids, *record.updated_task_ids)
        )


class SetIterationPlan(SetPreparationPlan):
    """Prepare the next plan for user confirmation after current work settles.

    Use new stage and task IDs. Previous plans, executions and artifacts remain
    available; this changes neither their definitions nor their task attempts.
    """

    start_execution: bool = Field(
        default=False,
        description="Save the next plan for user confirmation before execution.",
    )


PREPARATION_TOOLS = {
    "set_preparation_plan": SetPreparationPlan,
    "set_iteration_plan": SetIterationPlan,
}


class ReviewRewardCases(ContractModel):
    """Show each scored prediction with its HTML evidence and collect per-case feedback.

    Send batch_path and batch_sha256 for calibration. Include candidate_directory
    only when the complete freeze candidate is ready. If the card cannot open,
    repair the evidence and retry this tool before asking for a verdict.
    """

    requirements: str = Field(default="Python", min_length=1, max_length=2000)

    candidate_directory: str | None = Field(
        default=None,
        description="Final candidate directory relative to public_data/rubric_work.",
    )
    judge_kind: Literal["code", "llm", "hybrid"] = "code"
    batch_path: str = Field(pattern=r"^public_data/rubric_work/[a-zA-Z0-9_/-]+[.]json$")
    batch_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


PREPARATION_REVIEW_TOOLS = {
    "review_reward_cases": ReviewRewardCases,
}
