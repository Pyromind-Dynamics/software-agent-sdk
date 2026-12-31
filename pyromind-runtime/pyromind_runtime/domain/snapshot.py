from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    Field,
    JsonValue,
    field_validator,
    model_serializer,
    model_validator,
)

from pyromind_runtime.domain.base import AwareDatetime, ContractModel
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.content import ContentBlock, JsonObject, TextContent
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContextView,
    ExperimentPlanView,
)
from pyromind_runtime.domain.preparation import (
    PreparationView,
    ProjectIdentity,
    ProjectView,
)
from pyromind_runtime.domain.recovery import RecoveryView
from pyromind_runtime.domain.stage_analysis import StageAnalysisJob
from pyromind_runtime.domain.task_correlation import (
    TaskCorrelation,
    WorkflowCallbackReceipt,
)
from pyromind_runtime.domain.user_input import PendingUserInput


type ConversationStatus = Literal[
    "idle",
    "running",
    "paused",
    "waiting_for_confirmation",
    "waiting_for_input",
    "waiting_for_external_task",
    "finished",
    "error",
    "stuck",
    "deleting",
    "closed",
]


class TimelineEntry(ContractModel):
    turn_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    task_id: str | None = Field(default=None, exclude_if=lambda value: value is None)


class ExecutionNoticeLink(ContractModel):
    delivery_format: Literal["markdown"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    source_seq: int | None = Field(
        default=None, ge=1, exclude_if=lambda value: value is None
    )
    public_copy: bool | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    history_timestamp: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    source_message_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    has_result: bool | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    origin_turn_id: str | None = None
    action: Literal["plan", "confirmation", "report"] | None = None
    target_id: str | None = None


class TimelineMessage(TimelineEntry):
    agent_role: Literal["main", "platform"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    preparation_reply: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    project_reply: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    kind: Literal["message"] = "message"
    item_id: str = Field(min_length=1)
    started_seq: int = Field(ge=1)
    started_at: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    completed_seq: int | None = Field(default=None, ge=1)
    role: Literal["user", "assistant", "system"]
    reasoning: str | None = Field(default=None, exclude_if=lambda value: value is None)
    content: tuple[ContentBlock, ...] = ()
    status: Literal["streaming", "completed", "failed"] = "streaming"
    run_id: str | None = None
    command_id: str | None = None
    execution_notice: ExecutionNoticeLink | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_reasoning_role(self):
        if self.reasoning is not None and self.role != "assistant":
            raise ValueError("Only assistant messages may include reasoning")
        return self


class TimelineOperation(TimelineEntry):
    agent_role: Literal["main", "platform"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    parent_operation_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    activity: OperationActivity | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    execution: JsonObject | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    kind: Literal["operation"] = "operation"
    item_id: str = Field(min_length=1)
    started_seq: int = Field(ge=1)
    started_at: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    completed_at: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    completed_seq: int | None = Field(default=None, ge=1)
    name: str = Field(min_length=1)
    category: Literal["tool", "subagent", "observation"] = "tool"
    status: Literal["running", "completed", "failed"] = "running"
    thought: tuple[ContentBlock, ...] = ()
    arguments: JsonValue = Field(default_factory=dict)
    output: tuple[ContentBlock, ...] = ()
    output_deferred: bool = Field(default=False, exclude_if=lambda value: not value)
    details: JsonValue = None
    error_code: str | None = None
    run_id: str | None = None


class OperationActivity(ContractModel):
    """Bounded child conversation using the same neutral message/tool models."""

    items: tuple[TimelineMessage | TimelineOperation, ...] = Field(
        default=(), max_length=128
    )
    truncated: bool = False

    @model_validator(mode="after")
    def validate_leaf_items(self):
        for item in self.items:
            if isinstance(item, TimelineMessage) and item.role == "system":
                raise ValueError("system messages are not public operation activity")
            if isinstance(item, TimelineOperation) and (
                item.category != "tool" or item.activity is not None or item.execution
            ):
                raise ValueError("activity contains only leaf messages and tools")
        return self


class WorkflowState(ContractModel):
    resource_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    dsl: str
    canvas: JsonObject | None = None


class TimelineWorkflow(TimelineEntry):
    kind: Literal["workflow"] = "workflow"
    item_id: str = Field(min_length=1)
    started_seq: int = Field(ge=1)
    workflow: WorkflowState


class TimelineCompaction(TimelineEntry):
    kind: Literal["compaction"] = "compaction"
    item_id: str = Field(min_length=1)
    started_seq: int = Field(ge=1)
    status: Literal["started", "completed", "skipped", "failed"]
    summary: str | None = None


class TimelineNotice(TimelineEntry):
    kind: Literal["notice"] = "notice"
    item_id: str = Field(min_length=1)
    started_seq: int = Field(ge=1)
    severity: Literal["info", "warning", "error"]
    code: str = Field(min_length=1)
    message: str


type TimelineItem = Annotated[
    TimelineMessage
    | TimelineOperation
    | TimelineWorkflow
    | TimelineCompaction
    | TimelineNotice,
    Field(discriminator="kind"),
]


class PlanStep(ContractModel):
    step: str
    status: Literal["pending", "in_progress", "completed"]


class PlanState(ContractModel):
    explanation: str | None = None
    steps: tuple[PlanStep, ...]


class PendingPermission(ContractModel):
    permission_id: str = Field(min_length=1)
    operation_ids: tuple[str, ...] = ()
    description: str = ""
    choices: tuple[Literal["allow_once", "deny"], ...] = (
        "allow_once",
        "deny",
    )


class ContextUsage(ContractModel):
    tokens: int | None = Field(default=None, ge=0, strict=True)
    context_window: int = Field(gt=0, strict=True)


CONTEXT_HISTORY_LIMIT = 512


class ContextSample(ContextUsage):
    seq: int = Field(gt=0)
    compacted: bool = False


class RunTiming(ContractModel):
    started_at: AwareDatetime
    completed_at: AwareDatetime | None = None


class UsageState(ContractModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)


class ExternalTaskState(ContractModel):
    workflow_name: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    correlation: TaskCorrelation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    task_id: str = Field(min_length=1)
    x_cluster: str | None = None
    kind: Literal[
        "historical_experience",
        "data_cleaning",
        "data_preparation",
        "workflow_debug",
        "echomind_debug_repair",
        "echomind_resource_repair",
        "environment_processing",
        "environment_processing_render",
        "environment_processing_aggregate",
        "workflow_run",
        "graph_await",
        "archive_extraction",
    ]
    run_id: str | None = None
    # The graph run parked on this task. A terminal callback resumes that run
    # from its checkpoint instead of asking the agent to poll or resubmit.
    graph_run_id: str | None = None
    status: Literal[
        "pending", "running", "waiting", "succeeded", "failed", "terminated", "stopped"
    ]
    output_dir: str | None = None
    attempt: int | None = Field(default=None, ge=0)
    max_attempts: int | None = Field(default=None, ge=1)
    keep_ui_lock: bool = False

    @field_validator("kind", mode="before")
    @classmethod
    def normalize_legacy_data_task_kind(cls, value: object) -> object:
        if value in {"dataset_analysis", "data_synthesis"}:
            return "data_preparation"
        return value

    submitted_at: str
    updated_at: str
    resume_pending: bool = False
    completion_result: JsonObject = Field(default_factory=dict)
    resume_auto_run: bool = True
    error_summary: str | None = None
    callback_receipt: WorkflowCallbackReceipt | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def submission_to_observation_ms(self) -> int | None:
        try:
            start = datetime.fromisoformat(self.submitted_at)
            end = datetime.fromisoformat(self.updated_at)
            if start.tzinfo is None or end.tzinfo is None or end < start:
                return None
        except ValueError:
            return None
        return round((end - start).total_seconds() * 1000)

    def workflow_completion_text(self) -> str | None:
        labels = {
            "succeeded": "已完成",
            "failed": "失败",
            "terminated": "已终止",
            "stopped": "已停止",
        }
        label = labels.get(self.status)
        if self.kind != "workflow_run" or label is None:
            return None
        text = f"工作流任务 {self.task_id} {label}。"
        if self.status != "succeeded" and self.error_summary:
            text += f"\n\n{self.error_summary}"
        return text


class TaskRunProgress(ContractModel):
    task_id: str
    status: ConversationStatus
    seq: int = Field(ge=1)


class SubagentActivity(ContractModel):
    started_at: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    job_id: str
    role: str
    task_name: str
    phase: Literal["delivery", "analysis"]
    tool: str | None = None
    tool_started_at: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ConversationSnapshot(ContractModel):
    recovery: RecoveryView | None = Field(default=None, exclude_if=lambda v: v is None)
    schema_version: int = Field(default=1, ge=1)
    conversation_id: str = Field(min_length=1)
    through_seq: int = Field(default=0, ge=0)
    created_at: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    updated_at: AwareDatetime | None = None
    last_message_at: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    status: ConversationStatus = "idle"
    context_usage: ContextUsage | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    context_history: tuple[ContextSample, ...] = Field(
        default=(), max_length=CONTEXT_HISTORY_LIMIT, exclude_if=lambda v: not v
    )
    run_timings: dict[str, RunTiming] = Field(
        default_factory=dict, exclude_if=lambda v: not v
    )
    active_run_id: str | None = None
    capabilities: HarnessCapabilities
    timeline: tuple[TimelineItem, ...] = ()
    current_workflow: WorkflowState | None = None
    plan: PlanState | None = None
    preparation: PreparationView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    project_identity: ProjectIdentity | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    project: ProjectView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    experiment_plan: ExperimentPlanView | None = None
    experiment_context: ExperimentContextView | None = None
    experiment_executions: tuple[ExperimentExecutionView, ...] | None = None
    active_subagents: tuple[SubagentActivity, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    stage_analyses: tuple[StageAnalysisJob, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    # Computed for the requesting owner. Never inferred from free-form reasons.
    train_recheck_run_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    experiment_queue: tuple[JsonObject, ...] | None = None
    task_origins: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    task_runs: dict[str, TaskRunProgress] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    pending_permissions: tuple[PendingPermission, ...] = ()
    pending_inputs: tuple[PendingUserInput, ...] = ()
    # Automatic-turn suspension is separate from display status and is released by
    # the next successfully accepted user message.
    automatic_turns_suspended: bool = False
    compaction_status: Literal["started", "completed", "skipped", "failed"] | None = (
        None
    )
    usage: UsageState = Field(default_factory=UsageState)
    external_tasks: tuple[ExternalTaskState, ...] = ()

    @property
    def foreground_inputs(self) -> tuple[PendingUserInput, ...]:
        return tuple(item for item in self.pending_inputs if item.task_run_id is None)

    @model_serializer(mode="wrap")
    def _omit_default_input_state(self, handler):
        # Omit empty input state and default policy for disabled sessions so strict
        # older clients remain compatible; old serialized snapshots use the defaults.
        data = handler(self)
        if self.experiment_executions is None:
            data.pop("experiment_executions", None)
        if self.experiment_queue is None:
            data.pop("experiment_queue", None)
        if self.experiment_plan is None:
            data.pop("experiment_plan", None)
        if self.experiment_context is None:
            data.pop("experiment_context", None)
        if not self.pending_inputs:
            data.pop("pending_inputs", None)
        if not self.automatic_turns_suspended:
            data.pop("automatic_turns_suspended", None)
        return data


class ConversationSummary(ContractModel):
    cleanup_pending: bool = Field(default=False, exclude_if=lambda v: not v)
    conversation_id: str = Field(min_length=1)
    status: ConversationStatus
    through_seq: int = Field(ge=0)
    title: str | None = None
    created_at: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    updated_at: AwareDatetime | None = None
    last_message_at: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    project_id: str | None = None
    cluster: str | None = None

    @classmethod
    def from_snapshot(cls, snapshot: ConversationSnapshot) -> ConversationSummary:
        project = snapshot.project
        title = snapshot.project_identity.name if snapshot.project_identity else None
        if not title and project:
            title = project.name or project.plan.goal
        if not title and snapshot.preparation and snapshot.preparation.plan:
            title = snapshot.preparation.plan.goal
        if not title:
            for item in snapshot.timeline:
                if isinstance(item, TimelineMessage) and item.role == "user":
                    title = next(
                        (
                            block.text.strip()[:40]
                            for block in item.content
                            if isinstance(block, TextContent) and block.text.strip()
                        ),
                        None,
                    )
                    break
        return cls(
            conversation_id=snapshot.conversation_id,
            status=snapshot.status,
            through_seq=snapshot.through_seq,
            created_at=snapshot.created_at,
            updated_at=snapshot.updated_at,
            title=title,
            project_id=project.project_id if project else None,
            cluster=project.cluster if project else None,
        )


def latest_conversation_message_at(snapshot: ConversationSnapshot) -> datetime | None:
    """Find the timestamp shown with the latest saved, visible chat message."""
    return max(
        (
            item.started_at
            for item in snapshot.timeline
            if isinstance(item, TimelineMessage)
            and item.started_at is not None
            and item.role in {"user", "assistant"}
            and item.status == "completed"
            and item.execution_notice is None
            and (
                (item.preparation_reply or "").strip()
                or (item.project_reply or "").strip()
                or any(
                    not isinstance(block, TextContent) or block.text.strip()
                    for block in item.content
                )
            )
        ),
        default=None,
    )
