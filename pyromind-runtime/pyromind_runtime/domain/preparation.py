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
    mean_overall_score: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda value: value is None
    )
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
    metrics_sha256: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    differences: tuple[CalibrationDifference, ...] = Field(
        default=(), exclude_if=lambda rows: not rows
    )
    reward_directory: str
    reward_manifest_sha256: str


class BaselineReportReceipt(ContractModel):
    binding: str
    sha256: str
    scored: bool
    revision: int = Field(ge=0)


class ProjectReportLayouts(ContractModel):
    revisions: tuple[str, ...] = ()
    reports: dict[str, BaselineReportReceipt] = Field(default_factory=dict)


class PreparationBaseline(BaselineJob):
    measured_input_tokens: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    measured_thinking: bool | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    evaluation_config_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None
    )
    report_reference_field: str | None = Field(
        default=None, max_length=256, exclude_if=lambda value: value is None
    )
    report_html: str | None = Field(
        default=None, max_length=12288, exclude_if=lambda value: value is None
    )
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
    sample_count: int | None = Field(
        default=None, ge=1, exclude_if=lambda value: value is None
    )
    sample_ids_sha256: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def total_samples(self) -> int:
        return self.sample_count or len(self.sample_ids)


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


class IterationReward(ContractModel):
    """Review for a future plan, isolated from the executing Project."""

    case_review: CaseReviewReceipt
    reward_review: RewardReview | None = None
    approved: bool = False

    def approved_bundle(self) -> RewardBundle | None:
        if self.approved and self.reward_review:
            return self.reward_review.bundle
        return None


def training_check_digests(check: JsonObject) -> dict[str, str]:
    splits = check.get("splits")
    digests: dict[str, str] = {}
    if isinstance(splits, dict):
        for name, row in splits.items():
            if isinstance(row, dict) and isinstance(digest := row.get("sha256"), str):
                digests[name] = digest
    if isinstance(media := check.get("media_sha256"), str):
        digests["media"] = media
    return digests


class ProjectPlanRevision(ContractModel):
    training_data_checks: dict[str, JsonObject] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )
    # Set only on the archived definition, never on a running plan.
    replaced_in_round: bool = Field(default=False, exclude_if=lambda value: not value)
    replaced_waiting_run_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    plan_sequence: int
    plan: ExperimentContext
    entry_task: DelegateExperimentTask
    reward_approval_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    baseline_score: BaselineScore | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    training_method: TrainingMethod | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    reward_bundle: RewardBundle | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    baseline: PreparationBaseline | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    route_evidence: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    plan_extension_version: int = Field(
        default=0, ge=0, exclude_if=lambda value: value == 0
    )
    plan_extensions: tuple[PlanExtensionRecord, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )


class IterationRewardReview(ContractModel):
    baseline: PreparationBaseline | None = None
    case_review: CaseReviewReceipt | None = None
    reward_review: RewardReview | None = None
    approved_reward: RewardBundle | None = None


class PreparationState(ContractModel):
    """Durable plan and review state."""

    deleted_rounds: tuple[int, ...] = Field(default=(), exclude_if=lambda v: not v)
    restored_sequence: int | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def active_sequence(self) -> int:
        return self.restored_sequence or self.active_plan_sequence or self.revision

    iteration_reward_review: IterationRewardReview | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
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
    # Reviewing a candidate advances the storage revision, not the executing plan.
    active_plan_sequence: int | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    next_reward_approval_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    phase: Literal["collecting", "planning", "ready", "active"] = "collecting"
    plan: ExperimentContext | None = None
    entry_task: DelegateExperimentTask | None = None
    case_review: CaseReviewReceipt | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    iteration_reward: IterationReward | None = Field(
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

    def check_reader_inputs(self, task_id: str, approved: dict[str, str]) -> None:
        actual = training_check_digests(self.training_data_checks.get(task_id, {}))
        for split, digest in approved.items():
            if actual.get(split) != digest:
                raise ValueError(
                    f"Training {split} changed since approval. A reader fix must "
                    "keep the approved data. Restore it or review a new data plan."
                )

    def archive_active_plan(self) -> tuple[ProjectPlanRevision, ...]:
        if not self.project_id or self.plan is None or self.entry_task is None:
            raise ValueError("an activated Project is required")
        if self.phase == "ready" and self.plan_history:
            return self.plan_history
        revision = ProjectPlanRevision(
            plan_sequence=self.active_sequence,
            training_data_checks=self.training_data_checks,
            plan=self.plan,
            entry_task=self.entry_task,
            training_method=self.training_method,
            reward_approval_id=self.reward_approval_id,
            baseline_score=self.baseline.scoring if self.baseline else None,
            reward_bundle=self.reward_for_plan(),
            baseline=self.baseline,
            route_evidence=self.route_evidence,
            plan_extension_version=self.plan_extension_version,
            plan_extensions=self.plan_extensions,
        )
        return (*self.plan_history, revision)

    @property
    def plan_sequence(self) -> int:
        return self.active_sequence

    @property
    def sft_init_task_id(self) -> str | None:
        """An iteration's entry bench needs fresh predictions until it replaces Init."""
        entry = self.entry_task
        plan = self.plan
        if (
            self.phase != "active"
            or self.training_method != "sft"
            or not self.plan_history
            or not self.baseline
            or self.baseline.status != "completed"
            or self.reward_for_plan() is not None
            or not plan
            or not entry
            or entry.intent != "execute"
            or not entry.stage_id
            or plan.stage_executions.get(entry.stage_id)
        ):
            return None
        previous = self.plan_history[-1].baseline
        if (
            not previous
            or previous.run_id != self.baseline.run_id
            or previous.task_id != self.baseline.task_id
        ):
            return None
        if not any(
            stage.id == entry.stage_id
            and stage.kind == "init"
            and stage.enabled
            and not stage.placeholder
            for stage in plan.stages
        ):
            return None
        return next(
            (
                task.id
                for task in plan.tasks
                if task.id == entry.request_id
                and task.stage_id == entry.stage_id
                and task.kind == "bench"
            ),
            None,
        )

    @property
    def next_reward(self) -> RewardBundle | None:
        if self.iteration_reward:
            return self.iteration_reward.approved_bundle()
        if self.reward_review and (
            self.reward_review.bundle.approval_id == self.next_reward_approval_id
        ):
            return self.reward_review.bundle
        return None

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

    def inherited_sft_reward(self) -> RewardBundle | None:
        if not (self.project_id and self.plan_history and self.approved_reward):
            return None
        previous = self.plan_history[-1]
        if (
            previous.baseline == self.baseline
            and previous.reward_bundle == self.approved_reward
        ):
            return self._scored_reward()
        return None

    def _scored_reward(self) -> RewardBundle | None:
        baseline = self.baseline
        if (
            self.approved_reward
            and baseline
            and baseline.status == "completed"
            and baseline.scoring
            and baseline.scoring.status == "completed"
            and baseline.scoring.reward_manifest_sha256
            == self.approved_reward.manifest_digest
        ):
            return self.approved_reward
        return None

    def sft_eval_reward(self, approval_id: str | None) -> RewardBundle | None:
        if approval_id is None:
            return self.inherited_sft_reward()
        if not self.approved_reward or self.approved_reward.approval_id != approval_id:
            raise ValueError("SFT Eval requires this conversation's reward_approval_id")
        if not self._scored_reward():
            raise ValueError("Missing verified baseline scores for the frozen Reward")
        return self.approved_reward

    @property
    def iteration_draft(self) -> IterationReward | None:
        if self.iteration_reward:
            return self.iteration_reward
        # Older active plans stored the pending review on the plan itself.
        if (
            self.project_id
            and self.active_plan_sequence is not None
            and self.case_review
        ):
            return IterationReward(
                case_review=self.case_review,
                reward_review=self.reward_review,
                approved=self.next_reward is not None,
            )
        return None

    def iteration_bundle(self, request: SetIterationPlan) -> RewardBundle | None:
        draft = self.iteration_draft
        if (
            request.training_method or self.training_method
        ) != "rubric_rl" or not draft:
            return None
        if (
            self.approved_reward
            and request.reward_approval_id == self.approved_reward.approval_id
            and not request.new_init
            and not request.baseline_score
        ):
            return None
        bundle = draft.approved_bundle()
        if not bundle or bundle.approval_id != request.reward_approval_id:
            raise ValueError(
                "Complete the iteration review and supply its reward_approval_id"
            )
        return bundle

    def reward_for_plan(self) -> RewardBundle | None:
        if self.training_method == "sft":
            return self.sft_eval_reward(self.reward_approval_id)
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
    restart_available: bool = Field(default=False, exclude_if=lambda value: not value)

    @classmethod
    def from_state(
        cls, state: PreparationState, policy: PreparationPolicy
    ) -> PreparationView:
        data = state.model_dump(
            exclude={
                "reward_review": True,
                "approved_reward": True,
                "iteration_reward": True,
                "iteration_reward_review": True,
                "plan_history": {"__all__": {"reward_bundle"}},
            }
        )
        if state.next_reward is not None:
            data["next_reward_approval_id"] = state.next_reward.approval_id
        return cls(**data, policy=policy)


class PlanCorrectionRequired(ValueError):
    """A rejected draft with actionable field errors and no saved revision."""


class SetPreparationPlan(ContractModel):
    plan: ExperimentContext
    entry_task_id: str = Field(
        min_length=1, description="ID from plan.tasks of the task to run first"
    )

    training_method: TrainingMethod | None = Field(
        default=None,
        description=(
            "Method of the current Train round only. For SFT followed by RL, "
            "set sft now and put future RL in plan.next_steps. Use rubric_rl only "
            "for a current RL round with an approved Reward."
        ),
    )
    baseline_run_id: str | None = Field(
        default=None,
        description=(
            "Omit to use this conversation's completed Init. Only pass the "
            "exact baseline_run_id from the verified receipt or sdk_query(context)."
        ),
    )
    route_evidence: str | None = Field(
        default=None,
        min_length=1,
        description="Observed metrics or case IDs supporting the selected route",
    )
    reward_approval_id: str | None = Field(
        default=None,
        description=(
            "Defaults to this conversation's approved Reward for rubric_rl. "
            "For initial SFT, supply the approval ID explicitly to evaluate "
            "checkpoints with the same frozen Reward as the rescored baseline."
        ),
    )

    @field_validator("plan")
    @classmethod
    def check_training_inputs(cls, plan: ExperimentContext) -> ExperimentContext:
        dataset_stages = {s.id for s in plan.stages if s.kind == "dataset"}
        for task in plan.tasks:
            for output in task.outputs:
                if output.training_split and (
                    task.stage_id not in dataset_stages or output.kind != "dataset"
                ):
                    raise ValueError(
                        "training_split requires a Dataset output of kind dataset"
                    )
            if task.training_data and task.training_data.split_unit != "record":
                raise ValueError(
                    "Omit split_unit. Training data is checked by model input. "
                    "Different questions on a shared image are allowed."
                )
        return plan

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


def deferred_training(previous: ExperimentContext, plan: ExperimentContext) -> bool:
    return (
        any(s.kind == "dataset" and s.enabled for s in previous.stages)
        and any(
            s.kind == "train" and s.placeholder and not s.enabled
            for s in previous.stages
        )
        and not any(s.kind == "train" and s.enabled for s in previous.stages)
        and any(
            s.kind == "train" and s.enabled and not s.placeholder for s in plan.stages
        )
    )


class ProjectView(ContractModel):
    training_method: TrainingMethod | None = Field(
        default=None, exclude=True, repr=False
    )
    sft_init_task_id: str | None = Field(default=None, exclude=True, repr=False)
    # Internal evidence from this exact activated revision. Never include it in
    # the project API or ask an agent to transcribe it into a training script.
    training_data_checks: dict[str, JsonObject] = Field(
        default_factory=dict, exclude=True, repr=False
    )
    deleted_rounds: tuple[int, ...] = Field(default=(), exclude_if=lambda v: not v)
    name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    plan_extension_version: int = Field(
        default=0, ge=0, exclude_if=lambda value: value == 0
    )
    plan_extensions: tuple[PlanExtensionRecord, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    plan_history: tuple[ProjectPlanRevision, ...] = Field(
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

    def training_digests(self, task_id: str) -> dict[str, str]:
        check = self.training_data_checks.get(task_id, {})
        return training_check_digests(check)

    def needs_dataset_studio(self, task: ExperimentTask) -> bool:
        """Keep the approved header intact for legacy preflight-only tasks."""
        if not task.requires_dataset_studio:
            return False
        if (
            not self.plan_history
            or task.kind != "clean_label"
            or task.training_data is not None
            or {output.kind for output in task.outputs} != {"config", "report"}
            or task.stage_id
            not in {stage.id for stage in self.plan.stages if stage.kind == "dataset"}
        ):
            return True
        previous = self.plan_history[-1].plan
        if not deferred_training(previous, self.plan):
            return True
        # Only configuration evidence consumed directly by Train is local.
        # Dataset exports and untyped outputs still need a Studio receipt.
        return not any(
            consumer.kind == "train_run"
            and any(
                item.task_id == task.id
                and any(
                    out.kind == "config" and out.name == item.output_name
                    for out in task.outputs
                )
                for item in consumer.inputs
            )
            for consumer in self.plan.tasks
        )

    @property
    def pending_task_ids(self) -> frozenset[str]:
        return frozenset(
            task
            for record in self.plan_extensions
            if not record.approved
            for task in (*record.added_task_ids, *record.updated_task_ids)
        )


class IterationScoreReceipt(ContractModel):
    """Receipt for a completed Studio evaluation in this conversation."""

    run_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)


class SetIterationPlan(SetPreparationPlan):
    """Prepare the next plan for user confirmation after current work settles.

    Use new stage and task IDs. Previous plans, executions and artifacts remain
    available; this changes neither their definitions nor their task attempts.
    """

    revise_current_round: bool = Field(
        default=False,
        description=(
            "Replace the current round after confirmation, keeping its history. "
            "Supply a complete remaining plan with fresh task IDs, concrete "
            "input resources and only the requested evaluations."
        ),
    )
    baseline_score: IterationScoreReceipt | None = Field(
        default=None,
        description=(
            "For a revised Reward, supply its reward_approval_id and the successful "
            "Studio receipt for rescoring the original Init predictions."
        ),
    )
    new_init: IterationScoreReceipt | None = Field(
        default=None,
        description=(
            "Completed full Studio validation with the approved Reward. "
            "Supply iteration-init.json instead of baseline_score."
        ),
    )

    @model_validator(mode="after")
    def validate_new_init(self):
        if self.new_init and (
            self.baseline_score
            or self.training_method != "rubric_rl"
            or not self.reward_approval_id
            or self.baseline_run_id not in (None, self.new_init.run_id)
        ):
            raise ValueError(
                "new_init requires rubric_rl and reward_approval_id, "
                "without baseline_score or a different baseline_run_id"
            )
        return self


PREPARATION_TOOLS = {
    "set_preparation_plan": SetPreparationPlan,
    "set_iteration_plan": SetIterationPlan,
}


class ReviewRewardCases(ContractModel):
    """Show each scored prediction with its HTML evidence and collect per-case feedback.

    The batch JSON contains baseline_run_id from the verified Init run,
    predictions_sha256 computed over the full predictions.jsonl bytes before
    sampling, and 1–12 cases. Each case contains only case_id, html_artifact,
    overall_score and criteria. Keep extra details in the HTML. Send batch_path
    and the SHA-256 of the final batch file as batch_sha256. Include
    candidate_directory only for a complete candidate.
    If the card cannot open, repair the evidence and retry before asking for a verdict.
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
    "review_iteration_reward": ReviewRewardCases,
}
ITERATION_REVIEW_TOOLS = ("review_iteration_reward", "review_iteration_reward_cases")
REWARD_REVIEW_TOOLS = {
    **PREPARATION_REVIEW_TOOLS,
    "review_iteration_reward_cases": ReviewRewardCases,
}
