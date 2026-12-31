from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field

from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.capabilities import HarnessCapabilities, ResourceLimits
from pyromind_runtime.domain.commands import ProductCommand
from pyromind_runtime.domain.content import ContentBlock, JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ExecutionResource, HarnessEvent
from pyromind_runtime.domain.preparation import PreparationPolicy
from pyromind_runtime.domain.project_storage import StorageProxyConfig
from pyromind_runtime.domain.session_policy import SessionPolicy, SessionRelay
from pyromind_runtime.domain.snapshot import (
    ContextUsage,
    OperationActivity,
    WorkflowState,
)
from pyromind_runtime.domain.task_correlation import (
    TaskCorrelation,
    WorkflowCallbackReceipt,
)
from pyromind_runtime.ports.storage import DatasetReplayReader, WorkflowStorageReader


type ResourceReporter = Callable[
    [str, str, RequestContext, ExecutionResource], Awaitable[None]
]


class DelegatedRole(ContractModel):
    """Authorize an adapter-provided role and its tools and skills."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    tools: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()


class SessionSpec(ContractModel):
    create_project_on_open: bool = False
    resource_scope: str | None = None
    conversation_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    workspace_root: str = Field(min_length=1)
    initial_message: tuple[ContentBlock, ...] = ()
    workflow_xyflow: JsonObject | None = None
    model_configuration: JsonObject = Field(default_factory=dict)
    resource_limits: ResourceLimits | None = None
    # Explicitly enable user input; disabled by default and immutable at runtime.
    user_input_enabled: bool = False
    extra: JsonObject = Field(default_factory=dict)
    product_instructions: str = ""
    # A complete product prompt replaces default guidance, keeping tool instructions.
    replace_default_prompt: bool = False
    profile_id: str | None = None
    harness_id: str | None = None
    tool_allowlist: tuple[str, ...] | None = None
    skill_allowlist: tuple[str, ...] | None = None
    development_tool_allowlist: tuple[str, ...] | None = None
    development_skill_allowlist: tuple[str, ...] | None = None
    development_product_instructions: str | None = None
    command_allowlist: tuple[str, ...] | None = None
    delegated_roles: tuple[DelegatedRole, ...] | None = None
    preparation_policy: PreparationPolicy | None = None
    session_relay: SessionRelay | None = None


class SessionHandle(ContractModel):
    session_id: str = Field(min_length=1)
    adapter_session_ref: str = Field(min_length=1)
    harness_id: str = Field(default="pi", min_length=1)
    capabilities: HarnessCapabilities
    adapter_delivers_delegated_results: bool = False
    has_dialogue_session: bool = Field(default=False, exclude_if=lambda v: not v)


class ProductCheckpoint(ContractModel):
    event_id: str = Field(min_length=1)
    through_seq: int = Field(ge=1)
    workflow: WorkflowState
    adapter_checkpoint_ref: str | None = None


class ForkSpec(ContractModel):
    source_conversation_id: str = Field(min_length=1)
    target_conversation_id: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    title: str | None = None


class InterruptedInputRecord(ContractModel):
    """A leftover ask_user call whose execution died before a tool result."""

    request_id: str = Field(min_length=1)
    operation_id: str | None = None


class AttachRecovery(ContractModel):
    """Execution policy and input coordination applied before first scheduling.

    Defaults keep the previous attach behaviour, so adapters without user-input
    support accept the parameter unchanged.
    """

    automatic_turns_suspended: bool = False
    interrupted_inputs: tuple[InterruptedInputRecord, ...] = ()
    defer_automatic_turns: bool = False


class RestoreWorkflowSpec(ContractModel):
    command_id: str = Field(min_length=1)
    checkpoint: ProductCheckpoint
    trigger_turn: bool = False


class RestoreWorkflowResult(ContractModel):
    workflow_file_action: str
    adapter_event_ref: str | None = None


class ExternalTaskNotification(ContractModel):
    # Routing a scheduler decision to the dialogue session confers no user authority.
    recipient: Literal["dialogue"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    origin: Literal["user", "scheduler"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    stage_kind: str | None = Field(default=None, exclude_if=lambda value: value is None)
    correlation: TaskCorrelation | None = None
    task_id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    run_id: str | None = None
    status: str = Field(min_length=1)
    output_dir: str | None = None
    error_summary: str | None = None
    diagnosis_role: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    callback_receipt: WorkflowCallbackReceipt | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    callback_recorded_at: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    visible_text: str | None = None
    hidden_text: str
    trigger_turn: bool = True
    blocks_origin_turn: bool = Field(default=True, exclude_if=lambda value: value)
    reset_attempt_budget: bool = False
    resume_interrupted: bool = False


class HarnessAdapter(Protocol):
    async def execute_stage(
        self, handle: SessionHandle, request: JsonObject, context: RequestContext
    ) -> JsonObject:
        """Execute a queued stage and wait for its exact round to finish."""
        ...

    async def finalize_run(
        self,
        handle: SessionHandle,
        completion: HarnessEvent,
        workflow_event_id: str | None,
    ) -> WorkflowState | None: ...

    async def describe(self) -> tuple[str, HarnessCapabilities]: ...

    async def create_session(
        self,
        spec: SessionSpec,
        context: RequestContext,
    ) -> SessionHandle: ...

    async def attach_session(
        self,
        conversation_id: str,
        context: RequestContext,
        recovery: AttachRecovery | None = None,
    ) -> SessionHandle: ...

    async def update_session_policy(
        self,
        handle: SessionHandle,
        policy: SessionPolicy,
        context: RequestContext,
    ) -> None: ...

    async def send(
        self,
        handle: SessionHandle,
        command: ProductCommand,
        context: RequestContext,
    ) -> JsonObject: ...

    async def read_workspace_text(
        self,
        handle: SessionHandle,
        path: str,
        context: RequestContext,
        *,
        max_bytes: int | None = None,
    ) -> str | None:
        """Read a workspace-relative UTF-8 file, or return None if absent."""
        ...

    async def fork(
        self,
        handle: SessionHandle,
        spec: ForkSpec,
        checkpoint: ProductCheckpoint,
        context: RequestContext,
    ) -> SessionHandle: ...

    async def restore_workflow(
        self,
        handle: SessionHandle,
        spec: RestoreWorkflowSpec,
        context: RequestContext,
    ) -> RestoreWorkflowResult: ...

    async def notify_external_task(
        self,
        handle: SessionHandle,
        notification: ExternalTaskNotification,
        context: RequestContext,
    ) -> JsonObject: ...

    def subscribe(self, handle: SessionHandle) -> AsyncIterator[HarnessEvent]: ...

    async def close(self, handle: SessionHandle) -> None: ...

    async def purge(self, handle: SessionHandle, context: RequestContext) -> None:
        """Delete execution resources retained for a released session.

        The runtime releases a session with ``close`` and keeps it releasable;
        once the session has stayed idle past the retention window it calls
        ``purge`` to discard whatever outlives the process, such as a paused
        remote sandbox. Adapters whose resources are local files that must
        survive for the next attach implement this as a no-op.
        """
        ...


@runtime_checkable
class RecoverableSession(Protocol):
    async def resume_turn(
        self,
        handle: SessionHandle,
        request: JsonObject,
        context: RequestContext,
        current: Callable[[], bool],
    ) -> str: ...

    async def stop_recovery(self, handle: SessionHandle) -> None: ...

    async def check_execution(self, handle: SessionHandle, run_id: str) -> bool: ...

    async def resume_scheduling(self, handle: SessionHandle) -> None: ...


@runtime_checkable
class BackgroundExecutionContext(Protocol):
    def can_recover_on_read(self, context: RequestContext) -> bool: ...

    def refresh_execution_context(
        self, handle: SessionHandle, context: RequestContext
    ) -> None: ...


@runtime_checkable
class SessionContextReader(Protocol):
    async def session_context_usage(self, conversation_id: str) -> ContextUsage | None:
        """Read a saved session without starting an agent."""
        ...


class SessionModel(ContractModel):
    model: str
    base_url: str
    managed: bool = False
    key_ref: str | None = None
    key_owner: str | None = None
    model_revision: str | None = Field(default=None, exclude=True)
    api: str | None = None
    thinking_level: str | None = None
    context_window: int | None = None

    def configuration(self) -> JsonObject:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "managed_gateway": self.managed,
            "api": self.api,
            "thinking_level": self.thinking_level,
            "context_window": self.context_window,
            **(
                {"key_ref": self.key_ref, "key_owner": self.key_owner}
                if self.key_ref
                else {}
            ),
        }


@runtime_checkable
class SessionModelSource(Protocol):
    def session_model(self, conversation_id: str) -> SessionModel: ...


@runtime_checkable
class SessionModelReader(Protocol):
    async def session_model_id(self, conversation_id: str) -> str | None:
        """Return the saved model identity without starting a session."""
        ...


@runtime_checkable
class SessionLivenessAdapter(Protocol):
    async def has_pending_session_work(self, handle: SessionHandle) -> bool: ...


@runtime_checkable
class OperationActivityReader(Protocol):
    async def read_operation_activities(
        self,
        handle: SessionHandle,
        operation_ids: tuple[str, ...],
        context: RequestContext,
    ) -> dict[str, OperationActivity]:
        """Read retained activity without creating resources or a model turn."""
        ...


@runtime_checkable
class DevelopmentStorageReader(Protocol):
    async def development_storage_proxy(
        self, conversation_id: str
    ) -> StorageProxyConfig | None:
        """Read registered Storage mount metadata without acquiring a workspace."""
        ...


@runtime_checkable
class WorkflowStorageProvider(Protocol):
    def recorded_workflow_storage(
        self, conversation_id: str, *, context: RequestContext | None = None
    ) -> WorkflowStorageReader | None: ...


@runtime_checkable
class DatasetReplayProvider(Protocol):
    async def dataset_replay_reader(
        self,
        conversation_id: str,
        *,
        context: RequestContext | None = None,
        for_training: bool = False,
    ) -> DatasetReplayReader | None: ...


@runtime_checkable
class WorkspaceTextInitializer(Protocol):
    async def initialize_workspace_text(
        self,
        handle: SessionHandle,
        path: str,
        text: str,
        context: RequestContext,
    ) -> None:
        """Initialize a workspace-relative file, preserving any existing file."""
        ...


@runtime_checkable
class PersistedWorkspaceReader(Protocol):
    async def read_persisted_workspace_text(
        self,
        handle: SessionHandle,
        path: str,
        context: RequestContext,
        *,
        max_bytes: int | None = None,
    ) -> str | None:
        """Read a persisted workspace file without starting execution resources."""
        ...


@runtime_checkable
class SubmissionReceiptReader(Protocol):
    async def read_submission_receipt(
        self,
        handle: SessionHandle,
        tool_name: str,
        operation_id: str,
        context: RequestContext,
    ) -> JsonObject | None: ...


class StageAnalysisModelError(RuntimeError):
    def __init__(
        self,
        reason: Literal[
            "model_deadline",
            "model_idle",
            "provider",
            "invalid_response",
            "output_limit",
            "unknown",
        ],
        *,
        first_response_received: bool,
        deadline_ms: int,
        provider_status: int | None = None,
        retry_after_ms: int | None = None,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.first_response_received = first_response_received
        self.deadline_ms = deadline_ms
        self.provider_status = provider_status
        self.retry_after_ms = retry_after_ms

    @property
    def retryable(self) -> bool:
        return self.provider_status in {408, 429, 500, 502, 503, 504} or (
            self.reason == "model_idle" and not self.first_response_received
        )


@runtime_checkable
class ProjectStageAnalyzer(Protocol):
    async def analyze_project_stage(
        self,
        handle: SessionHandle,
        role: str,
        evidence: JsonObject,
        context: RequestContext,
    ) -> JsonObject: ...


class ProjectReportError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@runtime_checkable
class ProjectReportAgent(Protocol):
    async def prepare_project_report(
        self,
        handle: SessionHandle,
        role: str,
        evidence: JsonObject,
        context: RequestContext,
        tool: Callable[[str, JsonObject], Awaitable[JsonObject]],
    ) -> None:
        """Run the isolated report agent with attempt-scoped tools."""
        ...


class ProjectPresentationError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@runtime_checkable
class ProjectPresentationAgent(Protocol):
    async def prepare_project_presentation(
        self,
        handle: SessionHandle,
        evidence: JsonObject,
        context: RequestContext,
        tool: Callable[[str, JsonObject], Awaitable[JsonObject]],
    ) -> None:
        """Prepare stage HTML using only host-bound presentation tools."""
        ...
