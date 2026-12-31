from __future__ import annotations

import asyncio
import binascii
import hashlib
import json
import logging
import os
import posixpath
import re
import shlex
import shutil
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import (
    AbstractContextManager,
    AsyncExitStack,
    contextmanager,
    nullcontext,
)
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast
from urllib.parse import urlparse
from uuid import uuid4

import httpx
from pydantic import SecretStr, ValidationError
from pyromind_sdk import PyroMindAPIClient

from harness_adapter.checkpoint_merge import refresh_checkpoint_adapters
from harness_adapter.pi_adapter import focused_reads, sdk_reads
from harness_adapter.pi_adapter.actor_replay import RecordedActorReplayReader
from harness_adapter.pi_adapter.actor_workspace import (
    ActorStartupUnconfirmed,
    ActorWorkspace,
)
from harness_adapter.pi_adapter.agent_sandbox import AgentSandboxExecutionManager
from harness_adapter.pi_adapter.agent_sandbox_rpc import AgentSandboxCalls
from harness_adapter.pi_adapter.agent_workspace import (
    AgentCommandRejected,
    AgentConnectionLost,
    AgentWorkspace,
)
from harness_adapter.pi_adapter.business_tool_host import (
    PLATFORM_SDK_TOOL_NAMES,
    PyromindBusinessToolHost,
    RuntimeResourceProposer,
    ToolExecutionContext,
    _auth_token,
    _forward_headers,
    with_sdk_auth_retry,
)
from harness_adapter.pi_adapter.business_tools import ProjectRewardReader
from harness_adapter.pi_adapter.checkpoint_gate import (
    ScriptGate,
    checkpoint_gate,
    checkpoint_poll_interval,
    preparation_failed,
)
from harness_adapter.pi_adapter.checkpoint_observations import (
    checkpoint_observation,
    record_browser_issue,
    record_browser_result,
    record_submission_result,
)
from harness_adapter.pi_adapter.checkpoint_preflight import (
    Submit,
    preflight_key,
    prepare_checkpoint,
    read_preflight,
    reopen_unsubmitted_preflight,
    score_init_predictions,
    validation_failure,
)
from harness_adapter.pi_adapter.event_translator import (
    tool_operation_id,
    translate_runner_event,
)
from harness_adapter.pi_adapter.fixed_actor import FixedActorExecutionManager
from harness_adapter.pi_adapter.permissions import TerminalPermissionPolicy
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.platform_helper_bundle import prepare_host_sdk
from harness_adapter.pi_adapter.protocol import (
    MAX_FRAME_BYTES,
    PLAN_NOTIFICATION_KINDS,
    PROTOCOL_VERSION,
    SandboxAuthorizationRequired,
    SandboxEndpointError,
)
from harness_adapter.pi_adapter.report_browser import (
    copy_report_assets,
    validate_report_in_sandbox,
)
from harness_adapter.pi_adapter.runner import (
    PiRunnerError,
    PiRunnerExit,
    PiRunnerProcess,
)
from harness_adapter.pi_adapter.sandbox_lifecycle import SandboxLifecycle
from harness_adapter.pi_adapter.sandbox_runtime import (
    PYROMIND_AGENT_STORAGE_ROOT,
    SandboxExecutionManager,
    SandboxSettings,
)
from harness_adapter.pi_adapter.sandbox_workspace import RemoteSandboxWorkspace
from harness_adapter.pi_adapter.sdk_environment import (
    PLATFORM_SDK_INSTRUCTIONS,
    SDK_ATOMIC_TOOL_NAMES,
    SDK_REMOTE_STORAGE_TOOL_NAMES,
    PlatformSDKSetupError,
)
from harness_adapter.pi_adapter.stage_report_observations import (
    GroupKey,
    StageReportObservations,
)
from harness_adapter.pi_adapter.system_prompts import system_prompt_for_model
from harness_adapter.pi_adapter.terminal_backend import validate_pi_terminal_backend
from harness_adapter.pi_adapter.tool_output import (
    parse_business_tool_output_filename,
    summarize_evaluation_result,
)
from harness_adapter.version_tools import ExecutionCall, VersionCall
from pyromind_common.platform.checkpoint_graph import (
    TRAIN_SUBMISSION_DIRECTORY,
    TRAIN_SUBMISSION_ENVIRONMENT,
    CheckpointProducer,
)
from pyromind_common.platform.credentials import WORB_API_KEY_ENV, redact_failure_text
from pyromind_common.platform.evaluation_html import (
    EvaluationHtml,
    InvalidEvaluationHtml,
    render_evaluation,
    report_error_kind,
)
from pyromind_common.platform.evaluation_jobs import (
    PREFLIGHT_VERSION_MISMATCH,
    CheckpointEvalInspection,
    CheckpointEvalRequest,
    CheckpointEvalRetry,
    CheckpointEvaluation,
    CheckpointEvalWatch,
    ClusterPreflightRequest,
    InvalidEvaluationScript,
    can_repair_evaluation,
    check_evaluation_routes,
    checkpoint_evaluation_storage_root,
    checkpoint_receipt_key,
    digest,
    evaluation_capacity_rejected,
    evaluation_request_counts,
    evaluation_timings,
    frozen_sample_data,
    has_submission_evidence,
    matches_evaluation_retry,
    source_sample_evidence,
    validate_checkpoint_binding,
    validate_evaluation_sample_data,
    validated_submission_script,
)
from pyromind_common.platform.inspection import (
    WorkflowInspectionError,
    inspect_workflow_task,
    workflow_execution_state,
)
from pyromind_common.platform.llm_gateways import gateway_key
from pyromind_common.sdk.conversation.secret_registry import SecretRegistry
from pyromind_common.sdk.secret import StaticSecret
from pyromind_common.sdk.utils.redact import (
    redact_text_secrets,
    redact_url_credentials_in_text,
    redact_url_params,
)
from pyromind_common.sdk.workspace.base import BaseWorkspace
from pyromind_common.sdk.workspace.local import LocalWorkspace
from pyromind_common.tools.pyromind_dataset.definition import (
    StorageFileNotFoundError,
    StorageReadError,
    _default_storage_base_url,
    download_file_from_pyromind,
)
from pyromind_common.tools.utils.workspace_files import (
    WorkspaceFileNotFoundError,
    read_workspace_text as read_workspace_text_file,
)
from pyromind_common.tools.workflow.dsl_to_xyflow import (
    convert_dsl_to_xyflow,
    convert_xyflow_to_dsl,
)
from pyromind_common.tools.workflow.inspect_workflow_task import (
    InspectWorkflowTaskAction,
)
from pyromind_common.workflow_canvas.models import (
    SaveWorkflowCanvasEventSnapshotRequest,
)
from pyromind_common.workflow_canvas.store import FileWorkflowCanvasStore
from pyromind_runtime.application.checkpoint_ready import (
    checkpoint_steps,
    is_checkpoint_tokenizer_load_error,
    prepare_full_checkpoint_for_inference,
    record_missing_checkpoints,
    refresh_watch,
)
from pyromind_runtime.application.checkpoint_summary import (
    checkpoint_comparison_error,
    checkpoint_selection_ranking,
    checkpoint_submission_blocker,
    comparison_evidence,
    comparison_watch,
    deliver_checkpoint_comparison,
    latest_watch_attempts,
    load_checkpoint_baseline,
    retryable_watch_attempts,
    verified_comparison_inputs,
)
from pyromind_runtime.application.pipeline_runs import PipelineRuns
from pyromind_runtime.application.plan_execution import PLAN_PATH, validate_plan_write
from pyromind_runtime.application.plan_task_update import PlanTaskUpdate
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import (
    CancelCommand,
    InputResponseCommand,
    PermissionResponseCommand,
    ProductCommand,
    RollbackWorkflowCommand,
    UserMessageCommand,
)
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboards import DashboardContext
from pyromind_runtime.domain.echomind_chat import (
    CHAT_TOOLS,
)
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import HarnessEvent
from pyromind_runtime.domain.experiment_plans import PLAN_DOCUMENT_MAX_BYTES
from pyromind_runtime.domain.graph_repair import (
    GRAPH_REPAIR_PROPOSAL,
    GraphRepairRequest,
)
from pyromind_runtime.domain.preparation import (
    PREPARATION_TOOLS,
    REWARD_REVIEW_TOOLS,
    PlanCorrectionRequired,
)
from pyromind_runtime.domain.project_storage import StorageProxyConfig
from pyromind_runtime.domain.reward_bundle import (
    GET_PROJECT_REWARD,
)
from pyromind_runtime.domain.session_policy import SessionPolicy, SessionRelay
from pyromind_runtime.domain.snapshot import (
    ContextUsage,
    ConversationSnapshot,
    ExternalTaskState,
    OperationActivity,
    SubagentActivity,
    WorkflowState,
)
from pyromind_runtime.domain.task_correlation import (
    PLATFORM_TASK_KINDS,
    WORKFLOW_FAILURE_DIAGNOSIS_ROLE,
    TaskOrigin,
)
from pyromind_runtime.domain.user_input import PreparedUserInput, UserInputRequest
from pyromind_runtime.domain.versions import VersionToolRequest
from pyromind_runtime.infrastructure.mounted_lineage import MountedLineageWriter
from pyromind_runtime.ports.checkpoint_evaluations import (
    CheckpointEvaluationStore,
    current_eval_claim,
    legacy_summary_parse_failure,
)
from pyromind_runtime.ports.harness import (
    AttachRecovery,
    ExternalTaskNotification,
    ForkSpec,
    InterruptedInputRecord,
    ProductCheckpoint,
    ProjectPresentationError,
    ProjectReportError,
    ResourceReporter,
    RestoreWorkflowResult,
    RestoreWorkflowSpec,
    SessionHandle,
    SessionModel,
    SessionSpec,
    StageAnalysisModelError,
)
from pyromind_runtime.ports.observability import (
    CheckpointObservation,
    GroupedExecutionObserver,
    ObservationGroup,
    StageReportWork,
    StageTimestamp,
    active_stage_report,
    current_stage_report,
    record_stage_step,
    stage_step,
)
from pyromind_runtime.ports.storage import (
    WORKFLOW_ARTIFACT_MAX_BYTES,
    EvaluationStorage,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)
from pyromind_runtime.ports.workflows import WorkflowCall


logger = logging.getLogger(__name__)

_NULLABLE_EVAL_TOOL_FIELDS = frozenset(
    name
    for name, field in CheckpointEvalRequest.model_fields.items()
    if field.default is None and name != "frozen_reward"
)

type PlanTaskWriter = Callable[
    [str, str | None, PlanTaskUpdate, RequestContext],
    Awaitable[tuple[str, JsonObject]],
]
type ProjectAssetsReader = Callable[[str, RequestContext], Awaitable[JsonObject]]


def _sdk_setup_failure(
    conversation_id: str,
    stage: str,
    error: Exception,
    secrets: SecretRegistry | None = None,
) -> RuntimeError:
    details: dict[str, str | int | bool | None] = {
        "stage": stage,
        "exception": type(error).__name__,
    }
    if isinstance(error, AgentConnectionLost) and error.diagnostic:
        # The same stream diagnostics are exposed on sandbox command failures.
        for field in (
            "connection_reason",
            "channel",
            "elapsed_ms",
            "output_bytes",
            "ws_close_code",
            "transport_error",
            "http_status",
        ):
            if field in error.diagnostic:
                details[field] = error.diagnostic[field]
        if (
            stage == "debug_budget_sync"
            and isinstance(error, AgentCommandRejected)
            and details.get("connection_reason") == "token_exchange"
            and details.get("transport_error")
            in {"ReadTimeout", "ConnectTimeout", "Timeout"}
            and details.get("output_bytes") == 0
        ):
            details["next_action"] = (
                "Timeout before the requested terminal command started. "
                "If this was the first attempt and no earlier write is unresolved, "
                "retry the identical command once. Otherwise reconcile the prior "
                "receipt before proceeding."
            )
    elif isinstance(error, ActorStartupUnconfirmed):
        details.update(
            run_id=error.run_id,
            http_status=error.http_status,
            method=error.method,
            path=error.path,
        )
    elif isinstance(error, (httpx.HTTPStatusError, httpx.RequestError)):
        if isinstance(error, httpx.HTTPStatusError):
            details["http_status"] = error.response.status_code
        try:
            request = error.request
        except RuntimeError:
            request = None
        if request is not None:
            details.update(method=request.method, path=request.url.path)
            if match := re.fullmatch(r"/exec/([A-Za-z0-9_.-]+)", request.url.path):
                details["run_id"] = match[1]
    elif isinstance(error, PlatformSDKSetupError):
        details.update(
            setup_stage=error.stage,
            exit_code=error.exit_code,
            timed_out=error.timed_out,
        )
        details["setup_log_available"] = error.log_tail is not None
        if error.log_tail is not None:
            tail = error.log_tail
            if secrets is not None:
                tail = secrets.mask_secrets_in_output(tail)
            tail = redact_url_credentials_in_text(redact_text_secrets(tail))
            tail = re.sub(
                r"https?://[^\s<>\"']+",
                lambda match: redact_url_params(match.group(0)),
                tail,
            )
            details["setup_log_tail"] = tail[-12000:]

    diagnostic = json.dumps(details, sort_keys=True)
    logger.warning(
        "platform_sdk.prepare_failed conversation_id=%s diagnostic=%s",
        conversation_id,
        diagnostic,
    )
    return RuntimeError(f"Platform SDK setup failed for the terminal: {diagnostic}")


_SandboxManager = (
    AgentSandboxExecutionManager | FixedActorExecutionManager | SandboxExecutionManager
)


PI_CAPABILITIES = HarnessCapabilities(
    resume=True,
    cancel=True,
    permission_reply=True,
    partial_message=True,
    fork=True,
    workflow_rollback=True,
    agent_stages=True,
    external_task_resume=True,
    user_input_reply=True,
    native_workspace_tools=frozenset(
        {"read", "find", "grep", "write", "edit", "terminal"}
    ),
    enforced_limits=frozenset({"memory", "nproc"}),
)

ASK_USER_TOOL_DESCRIPTION = (
    "Ask one to three questions together when the next step needs the user's "
    "decision or information. Check prior answers and available evidence first. "
    "Use a reasonable default for minor, reversible choices. "
    "Use stable question and option IDs. For a choice, offer two to four "
    "mutually exclusive options and explain the tradeoff in each description. "
    "If you recommend one, list it first and mark its label in the user's language. "
    "Omit options for free text. The UI accepts custom text with every choice. "
    "The tool waits for an answer or cancellation."
)
_PLANNED_SUBMISSIONS = {"df_submit_evaluation", "df_submit_pipeline", "submit_workflow"}
_SDK_DIRECT_SUBMISSION_TOOLS = frozenset(
    {
        "df_submit_pipeline",
        "submit_workflow",
        "workflow_debug",
        "run_dataset_cleaning",
        "edp_render",
        "edp_submit",
        "edp_aggregate",
        "df_submit_evaluation",
    }
)
_WORKFLOW_PATH = Path("public_data/workflow_canvas/workflow.py")
_MAX_WORKFLOW_DSL_BYTES = 2 * 1024 * 1024
# Blocking SDK calls can synchronously wait for browser or asset callbacks
# that themselves use asyncio.to_thread. Never occupy that same executor.
_EVAL_SDK_IO = ThreadPoolExecutor(thread_name_prefix="eval-sdk")
# Cold multimodal processor startup on a mounted checkpoint can exceed 17s.
# Keep a single overall deadline including workspace setup and result transfer.
_WATCH_PROBE_TIMEOUT = 30


async def _claim_eval_attempt(
    ledger: CheckpointEvaluationStore, key: str, expected: dict | None
) -> str | None:
    """Release a raced SQLite claim if the async caller is being cancelled."""
    pending = asyncio.create_task(
        asyncio.to_thread(ledger.claim_attempt, key, expected)
    )
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        # Cancelling to_thread cannot roll back an already running transaction.
        # Do not let a restart strand the newly reserved attempt for 15 minutes.
        if generation := await pending:
            await asyncio.to_thread(ledger.release_attempt, key, generation)
        raise


async def _eval_sdk_call[T](
    actor: RequestContext,
    client: PyroMindAPIClient,
    operation: Callable[[PyroMindAPIClient], T],
    *,
    rejected: Callable[[T], bool],
) -> T:
    call = partial(with_sdk_auth_retry, actor, client, operation, rejected=rejected)
    # The ledger validates current_eval_claim on writes from SDK callbacks.
    return await asyncio.get_running_loop().run_in_executor(
        _EVAL_SDK_IO, copy_context().run, call
    )


def _evaluation_arguments(arguments: JsonObject) -> JsonObject:
    operation = arguments.get("operation")
    if operation == "watch":
        schema = CheckpointEvalWatch
    elif operation == "retry_failed":
        schema = CheckpointEvalRetry
    elif operation in {"inspect", "retry"} and (
        arguments.get("run_id") is not None or arguments.get("attempt_id") is not None
    ):
        schema = CheckpointEvalInspection
    else:
        return arguments
    # Some providers fill optional slots of the combined tool with null.
    # Never silently discard a supplied value or a key outside its advertised schema.
    combined = (
        (set(CheckpointEvalRequest.model_fields) - {"frozen_reward"})
        | set(CheckpointEvalWatch.model_fields)
        | {"run_id", "attempt_id"}
    )
    return {
        key: value
        for key, value in arguments.items()
        if value is not None or key in schema.model_fields or key not in combined
    }


# Appended only when the execution plane is the platform Sandbox, where the
# user's Storage is mounted and reading data is a local operation.
_SANDBOX_SYSTEM_PROMPT = """

This session runs its execution plane in a platform Sandbox with the user's
Storage mounted at {root}. Use {root}/<path> for Storage files everywhere:
read, write, edit, terminal commands, platform tools, and workflow nodes. Do not
remove or replace that prefix. Storage is writable: to hand a workspace file to
a platform task, write it under {root}/<dir>/<name> and pass that same path.
Every dataset this session works on is a Storage path you can read directly.

Platform task state comes from platform APIs, never from this workspace.
Use supplied in-app report and preview links directly as Markdown destinations.
For a requested file download, use get_storage_url when available and preserve
the complete signed URL. Otherwise give the verified path."""


_ACTOR_SYSTEM_PROMPT = """

Terminal commands and workspace file tools use the development Actor. Its
writable user disk is mounted at {root}. Scripts run here can call the platform
SDK using the environment supplied to the main terminal. Query platform APIs for
task status and logs. A platform job or download link can use a file on this disk
only if the same data is available in the user's platform Storage. For an
artifact that exists only on the Actor, give the workspace path."""


def _sandbox_system_prompt(
    mount_path: str, conversation_id: str, *, fixed_actor: bool = False
) -> str:
    """Add the sandbox's absolute paths, which survive a ``cd`` in terminal."""
    root = mount_path.rstrip("/")
    workspace = f"{root}{PYROMIND_AGENT_STORAGE_ROOT}/{conversation_id}"
    skills = f"{workspace}/.agents/skills"
    environment = _ACTOR_SYSTEM_PROMPT if fixed_actor else _SANDBOX_SYSTEM_PROMPT
    return (
        f"{environment.replace('{root}', root)}\n\n"
        f"Conversation root: {workspace}\nStorage root: {root}\n"
        f"Every terminal call starts at {workspace}. Relative tool paths, "
        "including public_data/, resolve under this conversation root.\n"
        f"Skills are at {skills}: .agents/skills/<skill>/... works from the "
        f"conversation root, and {skills}/<skill>/... works after a cd. "
        "Never run find / or scan the "
        "Storage mount to locate a skill script or a dataset: the skill "
        "documentation names the path to use."
    )


class _EvaluationBindingError(ValueError):
    """A registered attempt cannot yet be bound to its approved plan inputs."""


@dataclass(slots=True)
class _PendingPermission:
    permission_id: str
    future: asyncio.Future[tuple[bool, str | None]]
    released: asyncio.Future[None]


@dataclass(slots=True)
class _ComparisonDraft:
    key: str
    attempts: frozenset[str]
    task: asyncio.Task[JsonObject | None]
    discarded: bool = False
    pending_retry_at: float | None = None


@dataclass(slots=True)
class _PiSession:
    session_id: str
    workspace_root: Path
    files: PiSessionFiles
    config: dict[str, Any]
    context: RequestContext
    workspace: LocalWorkspace | None = None
    model_configuration: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    queue: asyncio.Queue[HarnessEvent | None] = field(default_factory=asyncio.Queue)
    runner: PiRunnerProcess | None = None
    running: bool = False
    runner_restart_pending: bool = False
    runner_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closing: bool = False
    sandbox_prewarm_started: bool = False
    gpu_probes: dict[tuple[bytes, str], asyncio.Task[JsonObject]] = field(
        default_factory=dict
    )
    sdk_setup_inflight: dict[bytes, asyncio.Task[dict[str, str]]] = field(
        default_factory=dict, repr=False
    )
    sdk_reads_inflight: dict[str, asyncio.Task[tuple[str, dict[str, int]]]] = field(
        default_factory=dict
    )
    eval_monitor: asyncio.Task | None = None
    preflights: dict[str, asyncio.Task[dict]] = field(default_factory=dict, repr=False)
    eval_claims: set[str] = field(default_factory=set)
    eval_progress_seen: set[tuple] = field(default_factory=set)
    eval_wait_reasons: dict[tuple, list[str]] = field(default_factory=dict)
    eval_progress_since: float = field(default_factory=time.time)
    rejected_plan: tuple[str, int, str, JsonObject, bool] | None = field(
        default=None, repr=False
    )
    validation_retry_at: float = 0
    validation_failures: int = 0
    validation_epoch: int = 0
    placeholder_proof: tuple[RemoteSandboxWorkspace, str, JsonObject] | None = None
    template_warmup: asyncio.Task[None] | None = None
    template_merge_steps: dict[str, int] = field(default_factory=dict, repr=False)
    init_replays: dict[tuple[str, str], asyncio.Task[None]] = field(
        default_factory=dict, repr=False
    )
    comparison_candidates: dict[str, dict] = field(default_factory=dict, repr=False)
    comparison_drafts: dict[tuple[str, str], _ComparisonDraft] = field(
        default_factory=dict, repr=False
    )
    validation_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    eval_wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    checkpoint_wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    eval_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending_permission: _PendingPermission | None = None
    permission_calls: dict[str, asyncio.Future[tuple[bool, str | None]]] = field(
        default_factory=dict
    )
    finished_runs: set[str] = field(default_factory=set)
    finishing_runs: set[str] = field(default_factory=set)
    active_external_tasks: dict[str, str] = field(default_factory=dict)
    checkpoint_wait: tuple[str, str] | None = None
    active_subagents: set[str] = field(default_factory=set)
    last_workflow_signature: str | None = None
    # -- user-input execution state (product state stays in the store) --
    user_input_enabled: bool = False
    preparing_input_requests: set[str] = field(default_factory=set)
    pending_user_inputs: dict[str, asyncio.Future[dict[str, Any]]] = field(
        default_factory=dict
    )
    attach_recovery: AttachRecovery | None = None
    input_calls: dict[str, tuple[str | None, str]] = field(default_factory=dict)
    delegated_input_ids: set[str] = field(default_factory=set)
    message_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    submission_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    sandbox_calls: AgentSandboxCalls = field(default_factory=AgentSandboxCalls)
    sdk_secrets: SecretRegistry = field(default_factory=SecretRegistry, repr=False)


def _stage_trace_env_enabled() -> bool:
    if os.getenv("LANGFUSE_TRACING_ENABLED", "").strip().lower() == "false":
        return False
    return (Path.home() / ".pi/agent/langfuse.json").is_file() or (
        bool(os.getenv("LANGFUSE_PUBLIC_KEY", "").strip())
        and bool(os.getenv("LANGFUSE_SECRET_KEY", "").strip())
        and bool(
            os.getenv("LANGFUSE_BASE_URL", "").strip()
            or os.getenv("LANGFUSE_HOST", "").strip()
        )
    )


class PiAdapter:
    def __init__(
        self,
        conversation_root: Path | str,
        *,
        terminal_backend: str,
        platform_sdk_enabled: bool = True,
        skill_root: Path | None = None,
        skill_roots: list[Path] | None = None,
        knowledge_root: Path | None = None,
        apply_workspace_quota: Callable[[Path, str], None] | None = None,
        pipeline_runs: Callable[[str], PipelineRuns] | None = None,
        workflow_call: WorkflowCall | None = None,
        resource_reporter: ResourceReporter | None = None,
    ) -> None:
        self._resource_reporter = resource_reporter
        if workflow_call is not None:
            raise ValueError("Historical experience workflows are unavailable")
        if getattr(sys, "frozen", False):
            # PyInstaller: __file__ lives under the _MEIPASS extraction dir, so
            # parents[3] would escape the bundle; bundled skill datas sit at
            # _MEIPASS/.agents/skills (see agent-server.spec).
            repository = Path(getattr(sys, "_MEIPASS", ""))
        else:
            repository = Path(__file__).parents[3]
        self._plan_submission: Callable[..., Awaitable[str | None]] | None = None
        self._validate_plan: (
            Callable[[str, RequestContext, str], Awaitable[None]] | None
        ) = None
        self._validate_eval: (
            Callable[[str, RequestContext, CheckpointEvalRequest], Awaitable[None]]
            | None
        ) = None
        self._external_wait_provider: (
            Callable[[str, str, RequestContext], Awaitable[tuple[str, ...]]] | None
        ) = None
        self._turn_settlement_provider: (
            Callable[[str, str, RequestContext, str | None], Awaitable[bool]] | None
        ) = None
        self._checkpoint_store: CheckpointEvaluationStore | None = None
        self._eval_storage: Callable[[RequestContext], EvaluationStorage] | None = None
        self._patch_plan: Callable[..., Awaitable[str]] | None = None
        self._validate_plan_content: Callable[..., Awaitable[None]] | None = None
        self._plan_task_update: PlanTaskWriter | None = None
        self._project_assets: ProjectAssetsReader | None = None
        self._validate_checkpoint_submission: Callable[..., Awaitable[None]] | None = (
            None
        )
        self._watch_defaults: (
            Callable[[str, RequestContext, str], Awaitable[JsonObject]] | None
        ) = None
        self._configure_checkpoint_watch: (
            Callable[..., Awaitable[str | None]] | None
        ) = None
        self._checkpoint_watch_from_init: (
            Callable[[str, RequestContext, str], Awaitable[JsonObject]] | None
        ) = None
        self._checkpoint_training_task: (
            Callable[..., Awaitable[tuple[str, str] | None]] | None
        ) = None
        self._checkpoint_training_graph: (
            Callable[..., Awaitable[CheckpointProducer | None]] | None
        ) = None
        self._checkpoint_comparison_criteria: (
            Callable[..., Awaitable[JsonObject | None]] | None
        ) = None
        self._checkpoint_failure: (
            Callable[[str, RequestContext, str], Awaitable[None]] | None
        ) = None
        self._checkpoint_eval_changed: (
            Callable[[str, RequestContext | None], None] | None
        ) = None
        self._checkpoint_activity: (
            Callable[
                [str, SubagentActivity, CheckpointObservation | None],
                AbstractContextManager[Callable[[str | None], None]],
            ]
            | None
        ) = None
        self._sdk_read_scope: (
            Callable[[str, RequestContext, str, str, str | None], Awaitable[JsonObject]]
            | None
        ) = None
        self._sdk_context_provider: (
            Callable[[str, RequestContext], Awaitable[dict[str, str]]] | None
        ) = None
        self._echo_chat_call: (
            Callable[
                [str, str, JsonObject, str, RequestContext, str | None],
                Awaitable[JsonObject],
            ]
            | None
        ) = None
        self._chat_history: (
            Callable[[str, str, RequestContext], Awaitable[list[JsonObject]]] | None
        ) = None
        self._graph_repair_handler: (
            Callable[[str, JsonObject, RequestContext], Awaitable[JsonObject]] | None
        ) = None
        self._preparation_call: Any = None
        self._preparation_revision: Any = None
        self._project_memory: Callable[[str, RequestContext], Awaitable[str]] | None = (
            None
        )
        self._execution_memory: (
            Callable[[str, RequestContext], Awaitable[str]] | None
        ) = None
        self._preparation_review: (
            Callable[
                [str, str, JsonObject, str, RequestContext],
                Awaitable[PreparedUserInput],
            ]
            | None
        ) = None
        self._terminal_backend = validate_pi_terminal_backend(terminal_backend)
        self._platform_sdk_configured = platform_sdk_enabled
        self._conversation_root = Path(conversation_root).resolve()
        self._skills_directory = Path(
            os.getenv("PYROMIND_SKILLS_PATH") or repository / ".agents" / "skills"
        ).resolve()
        configured_roots = list(skill_roots or ())
        if skill_root is not None:
            configured_roots.insert(0, skill_root)
        self._skill_roots = [Path(path).resolve() for path in configured_roots]
        missing = [
            str(path)
            for path in [self._skills_directory, *self._skill_roots]
            if not path.is_dir()
        ]
        if missing:
            raise ValueError(f"Pi skill roots do not exist: {', '.join(missing)}")
        self._business_tools = PyromindBusinessToolHost(
            self._skill_roots,
            skills_directory=self._skills_directory,
            pipeline_runs=pipeline_runs,
        )
        configured_knowledge = knowledge_root or os.getenv(
            "PYROMIND_KNOWLEDGE_BASE_PATH"
        )
        knowledge_candidate = Path(
            configured_knowledge or repository / "knowledge"
        ).resolve()
        self._knowledge_root = (
            knowledge_candidate if knowledge_candidate.is_dir() else None
        )
        self._sessions: dict[str, _PiSession] = {}
        self._stage_report_observations = StageReportObservations()
        self._permissions = TerminalPermissionPolicy()
        self._lock = asyncio.Lock()
        self._apply_workspace_quota = apply_workspace_quota
        resource_roots: list[tuple[str, Path]] = [
            (".agents/skills", self._skills_directory)
        ]
        extra_skill_names: set[str] = set()
        for root in self._skill_roots:
            if root.is_relative_to(self._skills_directory):
                continue
            if root.name in extra_skill_names:
                continue
            extra_skill_names.add(root.name)
            resource_roots.append((f".agents/skills/{root.name}", root))
        if self._knowledge_root is not None:
            resource_roots.append(("knowledge", self._knowledge_root))
        from pyromind_runtime.domain import eval_delivery

        resource_roots.append(
            (
                ".agents/skills/inference-evaluation/scripts/validate_eval_result.py",
                Path(eval_delivery.__file__),
            )
        )
        mode = os.getenv("PYROMIND_SANDBOX_TYPE", "").strip().lower()
        if self._terminal_backend == "sandbox" and mode not in {
            "",
            "agent",
            "auto",  # Accepted as an alias for agent in existing deployments.
            "custom",
            "fixed",
        }:
            raise ValueError("Set PYROMIND_SANDBOX_TYPE to agent, custom or fixed")
        fixed_actor = (
            FixedActorExecutionManager.from_env(resource_roots=resource_roots)
            if self._terminal_backend == "sandbox" and mode in {"", "fixed"}
            else None
        )
        if self._terminal_backend == "sandbox" and mode == "fixed" and not fixed_actor:
            raise ValueError("Fixed sandbox requires an Actor URL and target")
        self._use_custom_sandbox = mode == "custom"
        self._agent_sandbox = AgentSandboxExecutionManager(
            resource_roots=resource_roots
        )
        self._sandbox = fixed_actor or SandboxExecutionManager(
            resource_roots=resource_roots
        )
        self.sandbox_lifecycle = (
            SandboxLifecycle(
                self._conversation_root, self._agent_sandbox, self._sandbox
            )
            if self._terminal_backend == "sandbox"
            and isinstance(self._sandbox, SandboxExecutionManager)
            else None
        )

    def _apply_quota(self, root: Path, conversation_id: str) -> None:
        if self._apply_workspace_quota is not None:
            self._apply_workspace_quota(root, conversation_id)

    def set_version_handler(
        self, callback: VersionCall, execution: ExecutionCall | None = None
    ) -> None:
        self._business_tools.version_call = callback
        self._business_tools.execution_call = execution

    def set_training_artifact_hook(
        self, callback: Callable[..., Awaitable[int]]
    ) -> None:
        self._business_tools.training_artifact_hook = callback

    def set_plan_validation_handler(
        self,
        callback: Callable[..., Awaitable[None]],
        *,
        patch: Callable[..., Awaitable[str]] | None = None,
        task_update: PlanTaskWriter | None = None,
        assets: ProjectAssetsReader | None = None,
    ) -> None:
        self._validate_plan_content = callback
        self._plan_task_update = task_update
        self._project_assets = assets
        self._patch_plan = patch

    def set_project_validators(
        self,
        plan: Callable[[str, RequestContext, str], Awaitable[None]],
        evaluation: Callable[
            [str, RequestContext, CheckpointEvalRequest], Awaitable[None]
        ],
    ) -> None:
        self._validate_plan = plan
        self._validate_eval = evaluation

    def set_plan_submission_handler(
        self, callback: Callable[..., Awaitable[str | None]]
    ) -> None:
        self._plan_submission = callback

    def set_stage_observer(self, observer: GroupedExecutionObserver) -> None:
        self._stage_report_observations.observer = observer

    def set_checkpoint_eval_storage(
        self,
        factory: Callable[[RequestContext], EvaluationStorage],
        store: CheckpointEvaluationStore,
    ) -> None:
        self._eval_storage = factory
        self._checkpoint_store = store

    def set_checkpoint_training_handlers(
        self,
        configure: Callable[..., Awaitable[str | None]],
        task: Callable[..., Awaitable[tuple[str, str] | None]],
        graph: Callable[..., Awaitable[CheckpointProducer | None]],
        changed: Callable[[str, RequestContext | None], None],
        *,
        defaults: Callable[[str, RequestContext, str], Awaitable[JsonObject]]
        | None = None,
        init_defaults: Callable[[str, RequestContext, str], Awaitable[JsonObject]]
        | None = None,
        failed: Callable[[str, RequestContext, str], Awaitable[None]] | None = None,
        criteria: Callable[..., Awaitable[JsonObject | None]] | None = None,
        activity: Callable[
            [str, SubagentActivity, CheckpointObservation | None],
            AbstractContextManager[Callable[[str | None], None]],
        ]
        | None = None,
        validate: Callable[..., Awaitable[None]] | None = None,
    ) -> None:
        self._validate_checkpoint_submission = validate
        self._watch_defaults = defaults
        self._configure_checkpoint_watch = configure
        self._checkpoint_watch_from_init = init_defaults
        self._checkpoint_training_task = task
        self._checkpoint_training_graph = graph
        self._checkpoint_eval_changed = changed
        self._checkpoint_failure = failed
        self._checkpoint_comparison_criteria = criteria
        self._checkpoint_activity = activity

    def set_sdk_read_scope(
        self,
        callback: Callable[
            [str, RequestContext, str, str, str | None], Awaitable[JsonObject]
        ],
    ) -> None:
        self._sdk_read_scope = callback

    def set_sdk_context_provider(
        self,
        callback: Callable[[str, RequestContext], Awaitable[dict[str, str]]],
    ) -> None:
        self._sdk_context_provider = callback

    def set_external_wait_provider(
        self,
        callback: Callable[[str, str, RequestContext], Awaitable[tuple[str, ...]]],
    ) -> None:
        self._external_wait_provider = callback

    def set_turn_settlement_provider(
        self,
        callback: Callable[[str, str, RequestContext, str | None], Awaitable[bool]],
    ) -> None:
        self._turn_settlement_provider = callback

    @staticmethod
    def _queues_messages(session: _PiSession) -> bool:
        return "enqueue_task" in (
            session.config.get("command_allowlist") or ()
        ) and "set_preparation_plan" not in (session.config.get("tool_allowlist") or ())

    def _tracks_submission(self, session: _PiSession, name: str) -> bool:
        return (
            self._plan_submission is not None
            and name in _PLANNED_SUBMISSIONS
            and "enqueue_task" in (session.config.get("command_allowlist") or ())
        )

    def set_echo_chat_handler(
        self,
        callback: Callable[
            [str, str, JsonObject, str, RequestContext, str | None],
            Awaitable[JsonObject],
        ],
        history: Callable[[str, str, RequestContext], Awaitable[list[JsonObject]]]
        | None = None,
    ) -> None:
        self._chat_history = history
        self._echo_chat_call = callback

    def set_graph_repair_handler(
        self,
        callback: Callable[[str, JsonObject, RequestContext], Awaitable[JsonObject]],
    ) -> None:
        self._graph_repair_handler = callback

    def set_preparation_handler(
        self,
        callback: Any,
        revision: Any,
        review: Callable[
            [str, str, JsonObject, str, RequestContext], Awaitable[PreparedUserInput]
        ]
        | None = None,
        *,
        project_memory: Callable[[str, RequestContext], Awaitable[str]] | None = None,
        execution_memory: Callable[[str, RequestContext], Awaitable[str]] | None = None,
    ) -> None:
        self._preparation_call = callback
        self._preparation_revision = revision
        self._preparation_review = review
        self._project_memory = project_memory
        self._execution_memory = execution_memory

    @contextmanager
    def stage_report_work(
        self,
        conversation_id: str,
        project_id: str,
        plan_sequence: int | None,
        stage_id: str,
        phase: Literal["Delivery", "Analysis"],
        role: str,
        started: StageTimestamp,
        *,
        job_id: str,
        run_id: str | None = None,
        evidence_key: str | None = None,
    ) -> Iterator[StageReportWork | None]:
        if not _stage_trace_env_enabled():
            yield None
            return
        key: GroupKey = (
            (conversation_id, project_id, plan_sequence, stage_id)
            if plan_sequence is not None
            else (conversation_id, project_id, None, stage_id, job_id)
        )
        observations = self._stage_report_observations
        trace = observations.begin(
            key, phase, role, start_ms=started.wall_ms, run_id=run_id
        )
        logger.info(
            "Stage Report job selected trace=%s phase=%s role=%s job=%s",
            trace["traceId"],
            phase,
            role,
            job_id,
        )

        def record(step: JsonObject) -> None:
            observations.record_step(
                key,
                phase,
                {
                    **step,
                    "job_id": job_id,
                    "run_id": run_id,
                    "evidence_key": evidence_key,
                },
            )

        work = StageReportWork(
            record=record, job_id=job_id, run_id=run_id, evidence_key=evidence_key
        )
        token = current_stage_report.set(work)
        try:
            yield work
        except asyncio.CancelledError:
            work.outcome = "cancelled"
            raise
        except Exception:
            work.outcome = "error"
            raise
        finally:
            work.active = False
            current_stage_report.reset(token)
            observations.finish(
                key,
                phase,
                outcome={
                    "job_id": job_id,
                    "run_id": run_id,
                    "evidence_key": evidence_key,
                    "attempt_index": work.attempt_index,
                    "retry_reason": work.retry_reason,
                    "outcome": work.outcome,
                    "error_code": work.error_code,
                },
                end_ms=work.finished.wall_ms if work.finished else None,
            )
            logger.info(
                "Stage Report job terminal trace=%s phase=%s outcome=%s job=%s",
                trace["traceId"],
                phase,
                work.outcome,
                job_id,
            )

    async def analyze_project_stage(
        self,
        handle: SessionHandle,
        role: str,
        evidence: JsonObject,
        context: RequestContext,
    ) -> JsonObject:
        async def deny(_method: str, _params: dict[str, Any]) -> Any:
            raise PermissionError("Stage analysis has no tool access")

        return await self._stage_runner(
            handle.session_id, role, evidence, context, deny, "stage_analysis"
        )

    async def prepare_project_report(
        self,
        handle: SessionHandle,
        role: str,
        evidence: JsonObject,
        context: RequestContext,
        tool: Callable[[str, JsonObject], Awaitable[JsonObject]],
    ) -> None:
        presentation = evidence.get("presentation")
        if isinstance(presentation, dict):
            evidence = dict(evidence)
            try:
                evidence["presentation"] = await self._with_presentation_references(
                    presentation
                )
            except (ValueError, ProjectPresentationError):
                evidence.pop("presentation")
                logger.info("Stage Report presentation guidance unavailable")
        result = await self._stage_runner(
            handle.session_id, role, evidence, context, tool, "stage_delivery"
        )
        if (
            result.get("accepted") is not True
            and result.get("errorCode") == "model_error"
            and "presentation" in evidence
        ):
            logger.info("Retrying Stage Report without optional presentation")
            report_evidence = dict(evidence)
            report_evidence.pop("presentation")
            result = await self._stage_runner(
                handle.session_id,
                role,
                report_evidence,
                context,
                tool,
                "stage_delivery",
            )
        if result.get("accepted") is not True:
            code = result.get("errorCode")
            if not isinstance(code, str) or re.fullmatch(r"[a-z_]{1,60}", code) is None:
                code = "delivery_incomplete"
            raise ProjectReportError(code)

    async def _with_presentation_references(self, evidence: JsonObject) -> JsonObject:
        scope = DashboardContext.model_validate(evidence.get("context"))
        if scope.stage_type not in {"init", "dataset", "train", "eval"}:
            raise ProjectPresentationError("presentation_stage_unsupported")
        reference = "train.html" if scope.stage_type == "train" else "report.html"
        skill_directory = self._skills_directory / "stage-dashboard"
        try:
            guidance, html = await asyncio.gather(
                asyncio.to_thread(
                    (skill_directory / "SKILL.md").read_text, encoding="utf-8"
                ),
                asyncio.to_thread(
                    (skill_directory / "references" / reference).read_text,
                    encoding="utf-8",
                ),
            )
        except (OSError, UnicodeError):
            raise ProjectPresentationError(
                "presentation_reference_unavailable"
            ) from None
        return {
            **evidence,
            "references": {"skill": guidance, "html": html},
        }

    async def prepare_project_presentation(
        self,
        handle: SessionHandle,
        evidence: JsonObject,
        context: RequestContext,
        tool: Callable[[str, JsonObject], Awaitable[JsonObject]],
    ) -> None:
        presentation_evidence = await self._with_presentation_references(evidence)
        result = await self._stage_runner(
            handle.session_id,
            "stage_presentation",
            presentation_evidence,
            context,
            tool,
            "stage_presentation",
        )
        if result.get("accepted") is not True:
            code = result.get("errorCode")
            if not isinstance(code, str) or re.fullmatch(r"[a-z_]{1,60}", code) is None:
                code = "presentation_incomplete"
            raise ProjectPresentationError(code)

    async def _stage_runner(
        self,
        session_id: str,
        role: str,
        evidence: JsonObject,
        context: RequestContext,
        tool: Callable,
        mode: str,
        *,
        observation_key: str | None = None,
        checkpoint_scope: tuple[str, str] | None = None,
        checkpoint_model_deadline_ms: int | None = None,
        observation_group: ObservationGroup | None = None,
    ) -> JsonObject:
        session = self._session(session_id)
        if (session.context.user_id, session.context.profile_id) != (
            context.user_id,
            context.profile_id,
        ):
            raise PermissionError(
                "Stage evidence belongs to another conversation owner"
            )

        async def ignore(_value: Any) -> None:
            pass

        project_id = evidence.get("project_id")
        plan_sequence = evidence.get("plan_sequence")
        stage_id = evidence.get("stage_id")
        attempt_id = uuid4().hex
        activity_role = (
            "checkpoint_preflight"
            if role == "checkpoint_evaluation" and evidence.get("preflight") is True
            else role
        )
        checkpoint_task = {
            "checkpoint_preflight": (
                f"评分脚本自动修复 · 第 {evidence['repair_round']} 次"
                if type(evidence.get("repair_round")) is int
                else "评测脚本预检"
            ),
            "checkpoint_evaluation": "准备评测脚本",
            "checkpoint_report_validation": "校验评测报告",
            "checkpoint_summary": "比较 checkpoint 评测结果",
        }.get(activity_role)
        if (
            activity_role == "checkpoint_preflight"
            and type(evidence.get("generation_retry")) is int
        ):
            checkpoint_task = f"重试生成评分脚本 · 第 {evidence['generation_retry']} 次"
        step = evidence.get("step")
        observation = checkpoint_observation(role, evidence)
        if observation is not None:
            observation.group = observation_group
            if observation_group and observation_group.attempt is not None:
                observation.inputs["attempt"] = observation_group.attempt
        activity = (
            self._checkpoint_activity(
                session_id,
                SubagentActivity(
                    job_id=attempt_id,
                    role=activity_role,
                    task_name=f"Checkpoint step {step}"
                    if type(step) is int
                    else checkpoint_task,
                    phase="delivery"
                    if role == "checkpoint_report_validation"
                    else "analysis",
                ),
                observation,
            )
            if checkpoint_task and self._checkpoint_activity
            else nullcontext(None)
        )
        on_tool: Callable[[str | None], None] | None = None
        work = (
            active_stage_report()
            if mode in {"stage_analysis", "stage_delivery"}
            else None
        )
        group: GroupKey | None = None
        if mode in {"stage_analysis", "stage_delivery"}:
            if role == "checkpoint_summary" and checkpoint_scope is not None:
                project_id, stage_id = checkpoint_scope
                group = (
                    session_id,
                    project_id,
                    None,
                    stage_id,
                    work.job_id if work else attempt_id,
                )
            elif (
                isinstance(project_id, str)
                and type(plan_sequence) is int
                and isinstance(stage_id, str)
            ):
                group = (session_id, project_id, plan_sequence, stage_id)
        phase = "Analysis" if mode == "stage_analysis" else "Delivery"
        parent: JsonObject | None = None
        trace_evidence = dict(evidence)
        delivery_key = trace_evidence.pop("report_evidence_key", None)
        evidence_key = (
            observation_key or delivery_key or (work.evidence_key if work else None)
        )
        started_ms = time.time_ns() // 1_000_000
        monotonic_started = time.monotonic()
        ready_ms: int | None = None
        ready_monotonic: float | None = None
        ready_duration_ms: int | None = None
        observation_done: float | None = None
        observation_done_ms: int | None = None
        attempt_observation: JsonObject = {}
        export_result: str | None = None
        reported_outcome: str | None = None
        reported_error: str | None = None
        host_error: str | None = None
        business_finished = False

        async def request(method: str, params: JsonObject) -> JsonObject:
            nonlocal parent, ready_ms, observation_done, observation_done_ms
            nonlocal reported_outcome, reported_error, export_result
            nonlocal ready_duration_ms, ready_monotonic
            if method == "stage.observation.begin" and group is not None:
                if parent is None:
                    parent = self._stage_report_observations.begin(
                        group, phase, role, start_ms=started_ms
                    )
                    ready_ms = max(started_ms, time.time_ns() // 1_000_000)
                    ready_monotonic = time.monotonic()
                    ready_duration_ms = round(
                        (ready_monotonic - monotonic_started) * 1000
                    )
                return parent
            if method == "stage.observation.end" and group is not None:
                if parent is not None and observation_done is None:
                    observation_done = time.monotonic()
                    observation_done_ms = time.time_ns() // 1_000_000
                    status = params.get("outcome")
                    if status in ("completed", "error", "cancelled", "superseded"):
                        assert isinstance(status, str)
                        reported_outcome = status
                    code = params.get("error_code")
                    if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,60}", code):
                        reported_error = code
                    span_id = params.get("attempt_span_id")
                    if isinstance(span_id, str) and re.fullmatch(
                        r"[0-9a-f]{16}", span_id
                    ):
                        attempt_observation["attempt_span_id"] = span_id
                    for key in ("model_call_count", "tool_call_count"):
                        count = params.get(key)
                        if type(count) is int and 0 <= count <= 2**31 - 1:
                            attempt_observation[key] = count
                return {}
            if method == "stage.observation.export" and group is not None:
                status = params.get("status")
                if status in ("flushed", "failed", "budget_exceeded"):
                    assert isinstance(status, str)
                    export_result = status
                return {}
            if business_finished:
                raise PermissionError(
                    "The Stage Report runner has finished business work"
                )
            if on_tool and method in {"submit_checkpoint", "validate_report"}:
                on_tool(method)
                validating = (
                    activity_role == "checkpoint_preflight"
                    and method == "submit_checkpoint"
                )
                started = time.monotonic()
                if validating and observation is not None:
                    # From starting the runner to receiving the adapter. Includes
                    # startup and model generation, not the remote CPU probe.
                    observation.outputs["adapter_ready_ms"] = round(
                        1_000 * (started - monotonic_started)
                    )
                    if isinstance(source := params.get("script_content"), str):
                        observation.outputs["adapter_chars"] = len(source)
                try:
                    return await tool(method, params)
                finally:
                    if validating and observation is not None:
                        observation.outputs["adapter_validation_ms"] = round(
                            1_000 * (time.monotonic() - started)
                        )
                    on_tool(None)
            return await tool(method, params)

        if mode == role == "checkpoint_report_validation":
            # The Node handler only echoed this single RPC. Keep the scoped
            # activity and browser receipt without starting a second process.
            try:
                with activity as on_tool:
                    try:
                        async with asyncio.timeout(180):
                            receipt = await request("validate_report", {})
                    except Exception as exc:
                        if observation is not None:
                            category = (
                                report_error_kind(str(exc))
                                if isinstance(exc, InvalidEvaluationHtml)
                                else "browser_timeout"
                                if isinstance(exc, TimeoutError)
                                else "browser_validation_error"
                            )
                            observation.outputs.update(
                                passed=False, error_category=category
                            )
                            if category == "report_media":
                                record_browser_issue(observation, str(exc))
                        raise
                    if observation is not None:
                        record_browser_result(observation, receipt)
                    return receipt
            finally:
                logger.info(
                    "checkpoint.browser_ms=%.1f step=%s",
                    1000 * (time.monotonic() - monotonic_started),
                    step,
                )

        runner = PiRunnerProcess(
            request_handler=request, event_handler=ignore, exit_handler=ignore
        )
        timeout = 55 if mode == "stage_analysis" else 600
        if mode == "stage_presentation":
            # Leave the runner time to return its own deadline error.
            timeout = 620
        if role == "checkpoint_summary":
            # Allow the comparison model's deadline plus runner cleanup.
            timeout = (
                checkpoint_model_deadline_ms / 1000 + 20
                if checkpoint_model_deadline_ms is not None
                else 200
            )
        outcome = "error"
        timeout_source = None
        deadline = asyncio.timeout(timeout)
        try:
            async with deadline:
                start_params = {
                    "mode": mode,
                    "role": role,
                    "conversation_id": session_id,
                    "stage_observation_grouped": group is not None,
                    "runner_attempt_id": attempt_id,
                    "observation_attempt_index": work.attempt_index if work else 1,
                    "observation_retry_reason": work.retry_reason if work else None,
                    "observation_job_id": work.job_id if work else None,
                    "observation_run_id": work.run_id if work else None,
                    "stage_deadline_ms": timeout * 1000,
                    **(
                        {"checkpoint_model_deadline_ms": (checkpoint_model_deadline_ms)}
                        if checkpoint_model_deadline_ms is not None
                        else {}
                    ),
                    "report_evidence_key": evidence_key,
                    "observation_project_id": project_id if group else None,
                    "observation_stage_id": stage_id if group else None,
                    "model": {
                        **session.config["model"],
                        "api_key": _api_key(session.model_configuration),
                    },
                    "evidence": trace_evidence,
                }
                with activity as on_tool:
                    result = await runner.start(start_params)
                    if not isinstance(result, dict):
                        raise ValueError("Invalid stage analysis response")
                    if observation is not None and role == "checkpoint_evaluation":
                        record_submission_result(observation, result)
            if mode == "stage_analysis" and isinstance(
                failure := result.get("stage_analysis_failure"), dict
            ):
                reason = failure.get("reason")
                first_response = failure.get("first_response_received")
                model_deadline = failure.get("deadline_ms")
                if (
                    reason
                    not in (
                        "model_deadline",
                        "model_idle",
                        "provider",
                        "invalid_response",
                        "output_limit",
                        "unknown",
                    )
                    or not isinstance(first_response, bool)
                    or type(model_deadline) is not int
                    or not 0 < model_deadline <= timeout * 1000
                ):
                    raise ValueError("Invalid stage analysis failure")
                provider_status = failure.get("provider_status")
                retry_after = failure.get("retry_after_ms")
                timeout_source = (
                    reason
                    if reason not in ("invalid_response", "output_limit")
                    else None
                )
                raise StageAnalysisModelError(
                    reason,
                    first_response_received=first_response,
                    deadline_ms=model_deadline,
                    provider_status=provider_status
                    if type(provider_status) is int and 400 <= provider_status <= 599
                    else None,
                    retry_after_ms=retry_after
                    if type(retry_after) is int and 0 <= retry_after <= 2**53 - 1
                    else None,
                )
            outcome = reported_outcome or (
                "error" if result.get("accepted") is False else "completed"
            )
            return result
        except TimeoutError:
            if deadline.expired():
                timeout_source = "runner_deadline"
                host_error = "runner_deadline"
            raise
        except asyncio.CancelledError:
            outcome = "cancelled"
            timeout_source = "cancelled"
            raise
        except StageAnalysisModelError as exc:
            host_error = exc.reason
            attempt_observation.update(
                first_response_received=exc.first_response_received,
                model_deadline_ms=exc.deadline_ms,
                provider_status=exc.provider_status,
                retry_after_ms=exc.retry_after_ms,
            )
            raise
        except Exception as exc:
            host_error = (
                "runner_error" if isinstance(exc, PiRunnerError) else type(exc).__name__
            )
            raise
        finally:
            business_finished = True
            response_ended = StageTimestamp.now()
            needs_drain = (
                parent is not None
                and export_result == "budget_exceeded"
                and runner.start_response_at is not None
                and outcome != "cancelled"
            )
            deferred = (
                needs_drain
                and self._stage_report_observations.can_drain_runner_export()
            )
            try:
                if not deferred:
                    await runner.close()
            finally:
                if group is not None:
                    if parent is None and _stage_trace_env_enabled():
                        parent = self._stage_report_observations.begin(
                            group, phase, role, start_ms=started_ms
                        )
                    if parent is not None:
                        rpc_finished = runner.start_response_at
                        # Deferred export ends outside this business interval.
                        finished = StageTimestamp.now()
                        response_wall_ms = runner.start_response_wall_ms
                        cleanup_start = (
                            rpc_finished
                            if rpc_finished is not None
                            else response_ended.monotonic_seconds
                        )
                        execute_end = (
                            observation_done
                            if observation_done is not None
                            else cleanup_start
                        )
                        runner_observation: JsonObject = {
                            **attempt_observation,
                            "start_ms": started_ms,
                            "ready_ms": ready_ms,
                            "startup_end_ms": max(started_ms, response_ended.wall_ms),
                            "startup_duration_ms": ready_duration_ms
                            if ready_duration_ms is not None
                            else round(
                                (response_ended.monotonic_seconds - monotonic_started)
                                * 1000
                            ),
                            "observation_done_ms": observation_done_ms,
                            "response_ms": response_wall_ms,
                            "cleanup_start_ms": response_wall_ms
                            if response_wall_ms is not None
                            else response_ended.wall_ms,
                            "execute_duration_ms": max(
                                0, round((execute_end - ready_monotonic) * 1000)
                            )
                            if ready_monotonic is not None
                            else None,
                            "cleanup_duration_ms": max(
                                0,
                                round(
                                    (finished.monotonic_seconds - cleanup_start) * 1000
                                ),
                            ),
                            "end_ms": max(started_ms, finished.wall_ms),
                            "duration_ms": round(
                                (finished.monotonic_seconds - monotonic_started) * 1000
                            ),
                            "export_wait_ms": round(
                                (rpc_finished - observation_done) * 1000
                            )
                            if rpc_finished is not None
                            and observation_done is not None
                            and rpc_finished >= observation_done
                            else None,
                            "runner_attempt_id": attempt_id,
                            "attempt_index": work.attempt_index if work else 1,
                            "retry_reason": work.retry_reason if work else None,
                            "export_result": export_result,
                            "background_export_status": (
                                "capacity_exhausted"
                                if needs_drain and not deferred
                                else None
                            ),
                            "cleanup_deferred": deferred,
                            "evidence_key": evidence_key,
                            "job_id": work.job_id
                            if work
                            else trace_evidence.get("job_id"),
                            "run_id": (work.run_id if work else None)
                            or trace_evidence.get("run_id"),
                            "outcome": outcome,
                            "error_code": reported_error
                            if reported_error
                            and outcome == reported_outcome
                            and timeout_source is None
                            else host_error,
                            "timeout_source": timeout_source,
                            "deadline_ms": timeout * 1000,
                        }
                        if deferred:
                            self._stage_report_observations.drain_runner_export(
                                group, runner, runner_observation
                            )
                        self._stage_report_observations.finish(
                            group, phase, runner=runner_observation
                        )

    async def read_submission_receipt(
        self,
        handle: SessionHandle,
        tool_name: str,
        operation_id: str,
        context: RequestContext,
    ) -> JsonObject | None:
        session = self._session(handle.session_id)
        if (
            session.context.user_id != context.user_id
            or session.context.profile_id != context.profile_id
        ):
            raise PermissionError("receipt belongs to another conversation owner")
        if tool_name != "df_submit_pipeline":
            return None
        from uuid import NAMESPACE_URL, uuid5

        from pyromind_common.tools.data_preparation.platform_submit import (
            TASK_ASSOCIATION_DIRNAME,
            DataPreparationTaskStore,
        )

        store = DataPreparationTaskStore(
            session.workspace_root.parent / TASK_ASSOCIATION_DIRNAME
        )
        run_id = str(uuid5(NAMESPACE_URL, f"{handle.session_id}:{operation_id}"))
        receipt = await asyncio.to_thread(store.get_by_run_id, run_id)
        if receipt is None or receipt.conversation_id != handle.session_id:
            return None
        return {
            "task_id": receipt.task_id,
            "run_id": receipt.run_id,
            "output_dir": receipt.output_dir,
            "status": receipt.status,
        }

    def _delegated_definitions(self, session: _PiSession) -> list[dict[str, Any]]:
        return [
            {
                **role,
                "tools": list(role["tools"])
                + (
                    ["ask_user"]
                    if session.user_input_enabled
                    and role["name"] != WORKFLOW_FAILURE_DIAGNOSIS_ROLE
                    and "ask_user" not in role["tools"]
                    else []
                ),
            }
            for role in session.config.get("delegated_roles") or []
        ]

    def _delegated_tool_specs(self, session: _PiSession) -> dict[str, Any]:
        specs = self._business_tools.specs(sandbox=self._terminal_backend == "sandbox")
        return {
            role["name"]: [spec for spec in specs if spec["name"] in role["tools"]]
            for role in self._delegated_definitions(session)
        }

    def _tool_allowed(self, session: _PiSession, name: str) -> bool:
        allowed = session.config.get("tool_allowlist")
        return allowed is None or name in allowed

    def _memory_enabled(self, session: _PiSession) -> bool:
        return (
            self._project_memory is not None
            and session.config.get("profile_id") == "echomind"
            and any(self._tool_allowed(session, name) for name in PREPARATION_TOOLS)
        )

    def _platform_sdk_enabled(self, session: _PiSession) -> bool:
        origin = session.context.task_origin
        allowed = session.config.get("tool_allowlist")
        profile = session.config.get("profile_id") or "pyromind"
        return (
            self._platform_sdk_configured
            and profile in {"pyromind", "echomind"}
            and (session.context.profile_id or "pyromind") == profile
            and session.context.user_id != "anonymous"
            and all(
                role["name"] == WORKFLOW_FAILURE_DIAGNOSIS_ROLE
                for role in session.config.get("delegated_roles") or ()
            )
            and (origin is None or origin.type == "main")
            and (
                _auth_token(session.context) is not None
                or session.context.platform_access_key is not None
            )
            and self._tool_allowed(session, "terminal")
            and (
                profile == "echomind"
                or (
                    (allowed is None or PLATFORM_SDK_TOOL_NAMES.issubset(allowed))
                    and any(
                        spec["name"] == "sandbox_read_file"
                        for spec in self._business_tools.specs(
                            sandbox=self._terminal_backend == "sandbox"
                        )
                    )
                )
            )
        )

    def _sdk_local(self, session: _PiSession) -> bool:
        return (
            self._platform_sdk_enabled(session)
            and session.context.profile_id == "echomind"
            and sdk_reads.enabled("LOCAL", session.session_id)
        )

    def _sdk_read_enabled(self, session: _PiSession, name: str) -> bool:
        return (
            self._sdk_read_scope is not None
            and self._echomind_sdk_tool_enabled(session, name)
            and sdk_reads.enabled(
                "LOCAL" if name == "sdk_describe" else "QUERY", session.session_id
            )
        )

    def _checkpoint_eval_enabled(self, session: _PiSession) -> bool:
        return self._echomind_sdk_tool_enabled(session, "run_checkpoint_eval")

    def _echomind_sdk_tool_enabled(self, session: _PiSession, name: str) -> bool:
        return (
            self._platform_sdk_enabled(session)
            and session.context.profile_id == "echomind"
            and name in (session.config.get("tool_allowlist") or ())
        )

    def wake_checkpoint_evaluations(self, conversation_id: str) -> None:
        if session := self._sessions.get(conversation_id):
            session.eval_wakeup.set()
            self._schedule_evaluations(session)

    def _schedule_evaluations(self, session: _PiSession) -> None:
        if not self._checkpoint_eval_enabled(session) or not self._checkpoint_store:
            return
        if session.eval_monitor is None or session.eval_monitor.done():
            session.eval_monitor = asyncio.create_task(
                self._monitor_evaluations(session)
            )

    async def _monitor_evaluations(self, session: _PiSession) -> None:
        ledger = self._checkpoint_store
        if ledger is None:
            return
        try:
            async with asyncio.TaskGroup() as workers:
                workers.create_task(self._watch_ready_checkpoints(session, ledger))
                workers.create_task(self._reconcile_eval_attempts(session, ledger))
        finally:
            pending: list[asyncio.Task[Any]] = list(session.preflights.values())
            pending.extend(session.init_replays.values())
            pending.extend(draft.task for draft in session.comparison_drafts.values())
            if session.template_warmup is not None:
                pending.append(session.template_warmup)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            session.template_warmup = None
            session.template_merge_steps.clear()
            session.comparison_candidates.clear()
            session.comparison_drafts.clear()
            session.init_replays.clear()
            session.preflights.clear()

    async def _watch_ready_checkpoints(
        self, session: _PiSession, ledger: CheckpointEvaluationStore
    ) -> None:
        producers: dict[str, CheckpointProducer] = {}
        while True:
            started = time.monotonic()
            deferred = False
            session.checkpoint_wakeup.clear()
            project = str(session.config.get("resource_scope") or session.session_id)
            route = session.context.x_cluster or ""
            watches = []
            if self._eval_storage is not None:
                watches = await asyncio.to_thread(
                    ledger.watches,
                    session.context.user_id,
                    route,
                    conversation=session.session_id,
                )
                for watch in watches:
                    if watch["project"] != project:
                        continue
                    try:
                        invalid = await self._refresh_checkpoint_watch(
                            session,
                            ledger,
                            watch,
                            self._eval_storage(session.context),
                            producers,
                        )
                    except Exception as error:
                        deferred = True
                        logger.warning(
                            "Checkpoint scan deferred: %s", type(error).__name__
                        )
                        continue
                    if invalid:
                        logger.warning(
                            "Ignored %d invalid checkpoint manifests", len(invalid)
                        )
            delay = 60.0
            if watches:
                session.eval_wakeup.set()
                # Count network time toward the scan interval. A slow scan still
                # gets a pause, and failed scans keep the full retry interval.
                delay = 15.0
                if not deferred:
                    progress = await asyncio.to_thread(
                        ledger.progress,
                        session.context.user_id,
                        session.session_id,
                        project,
                        route,
                    )
                    period = checkpoint_poll_interval(progress, "merge", time.time())
                    delay = max(min(5.0, period), period - (time.monotonic() - started))
            try:
                await asyncio.wait_for(session.checkpoint_wakeup.wait(), timeout=delay)
            except TimeoutError:
                pass

    async def _reconcile_eval_attempts(
        self, session: _PiSession, ledger: CheckpointEvaluationStore
    ) -> None:
        async with asyncio.TaskGroup() as workers:
            await self._dispatch_eval_attempts(session, ledger, workers)

    async def _dispatch_eval_attempts(
        self,
        session: _PiSession,
        ledger: CheckpointEvaluationStore,
        workers: asyncio.TaskGroup,
    ) -> None:
        while True:
            session.eval_wakeup.clear()
            project = str(session.config.get("resource_scope") or session.session_id)
            route = session.context.x_cluster or ""
            rows = await asyncio.to_thread(
                ledger.attempts,
                session.context.user_id,
                session.session_id,
                project,
                route,
            )

            def attempt_group(row: dict) -> tuple:
                return tuple(
                    row[key] for key in ("training_run", "node", "kind", "checkpoint")
                )

            latest = {attempt_group(row): row for row in rows}

            async def reconcile(row: dict, dispatched: asyncio.Event) -> None:
                legacy_baseline = row["kind"] == "baseline"
                arguments = (
                    {"operation": "inspect", "attempt_id": row["id"]}
                    if row["receipt"].get("run_id")
                    else {**row["config"], "operation": "submit"}
                )
                claim = None
                token = None
                wake_dispatch = False
                wake_watch = False
                async with session.eval_lock:
                    if row["id"] in session.eval_claims:
                        dispatched.set()
                        return
                    session.eval_claims.add(row["id"])
                try:
                    claim = await _claim_eval_attempt(ledger, row["id"], row["receipt"])
                    if claim is None:
                        return
                    token = current_eval_claim.set((row["id"], claim))
                    dispatched.set()
                    if legacy_baseline:
                        result = await self._checkpoint_eval(
                            session, arguments, resume_legacy_baseline=True
                        )
                    else:
                        result = await self._checkpoint_eval(session, arguments)
                    if (
                        self._checkpoint_failure
                        and not legacy_baseline
                        and result.get("phase") == "failed"
                    ):
                        await self._checkpoint_failure(
                            session.session_id, session.context, row["id"]
                        )
                    if row["kind"] == "checkpoint":
                        wake_watch = result.get("phase") in {
                            "report_ready",
                            "failed",
                        } and result.get("phase") != row["receipt"].get("phase")
                        wake_dispatch = (
                            wake_watch
                            or bool(
                                result.get("scoring_verified")
                                and not row["receipt"].get("scoring_verified")
                            )
                            or any(
                                result.get(field)
                                and result[field] != row["receipt"].get(field)
                                for field in ("report_retry_at", "submission_retry_at")
                            )
                        )
                    if self._checkpoint_eval_changed and any(
                        result.get(key) != row["receipt"].get(key)
                        for key in (
                            "phase",
                            "task_status",
                            "reason",
                            "run_id",
                            "task_id",
                            "error",
                        )
                    ):
                        self._checkpoint_eval_changed(
                            session.session_id,
                            session.context if row["kind"] == "test" else None,
                        )
                except _EvaluationBindingError as error:
                    receipt = {
                        "phase": "waiting_submission",
                        "reason": "evaluation_input_binding_mismatch",
                        "error": str(error),
                    }
                    if (
                        row["kind"] == "checkpoint"
                        and (
                            not row["receipt"]
                            or (
                                row["receipt"].get("phase") == "waiting_submission"
                                and row["receipt"].get("reason")
                                == "evaluation_input_binding_mismatch"
                            )
                        )
                        and row["receipt"] != receipt
                    ):
                        await asyncio.to_thread(
                            ledger.record,
                            row["id"],
                            receipt,
                        )
                        if self._checkpoint_eval_changed:
                            self._checkpoint_eval_changed(session.session_id, None)
                except Exception as error:
                    logger.warning(
                        "Checkpoint reconciliation pending attempt=%s reason=%s",
                        row["id"],
                        type(error).__name__,
                    )
                finally:
                    dispatched.set()
                    if token is not None:
                        current_eval_claim.reset(token)
                    if claim is not None:
                        await asyncio.to_thread(
                            ledger.release_attempt, row["id"], claim
                        )
                    session.eval_claims.discard(row["id"])
                    # The earlier scoring callback may have raced this claim.
                    # Signal again only on a transition and after release.
                    if wake_dispatch:
                        session.eval_wakeup.set()
                    if wake_watch:
                        session.checkpoint_wakeup.set()

            pending: list[dict] = []
            next_retry = None
            # Keep registration order for gate selection, but dispatch newly
            # unblocked submissions before publishing a verified report.
            for row in sorted(
                latest.values(),
                key=lambda item: bool(item["receipt"].get("scoring_verified")),
            ):
                # Reconcile registered work only. A confirmed quota rejection
                # may already have a separately registered, delayed successor.
                if row["status"] in {"completed", "failed"}:
                    continue
                retry_at = max(
                    row["receipt"].get("submission_retry_at", 0),
                    row["receipt"].get("report_retry_at", 0),
                )
                if retry_at > time.time():
                    next_retry = (
                        retry_at if next_retry is None else min(next_retry, retry_at)
                    )
                    continue
                if session.validation_retry_at > time.monotonic() and row[
                    "receipt"
                ].get("reason") in {
                    "Report HTML validation failed",
                    "Platform HTML validation failed",
                }:
                    # Do not redownload metrics and assets before the next probe.
                    continue
                gate = checkpoint_gate(rows, row)
                if gate.waiting_for:
                    self._record_script_wait(ledger, row, gate)
                    continue
                # The gate validates shared scoring evidence. Once open, each
                # eligible attempt has its own lease, independent of other Runs.
                if row["id"] not in session.eval_claims:
                    pending.append(row)
            # Start newly eligible submissions before resuming publishers, but
            # keep listening while I/O is in flight. A checkpoint may arrive
            # *during* another Run's report, after this snapshot was taken.
            for published in (False, True):
                group = [
                    item
                    for item in pending
                    if bool(item["receipt"].get("scoring_verified")) == published
                ]
                started = []
                for item in group:
                    dispatched = asyncio.Event()
                    workers.create_task(reconcile(item, dispatched))
                    started.append(dispatched.wait())
                if started:
                    await asyncio.gather(*started)
            delay = 15.0
            if rows or session.preflights:
                phases = await asyncio.to_thread(
                    ledger.progress,
                    session.context.user_id,
                    session.session_id,
                    project,
                    route,
                )
                if isinstance(phases, list):
                    delay = checkpoint_poll_interval(
                        phases, "execution", time.time(), pending=pending
                    )
                receipts = {
                    (r["training_run"], r["node"], r.get("step"), r["attempt"]): r[
                        "receipt"
                    ]
                    for r in rows
                    if r["kind"] == "checkpoint"
                }
                for entry in phases if isinstance(phases, list) else ():
                    identity = (
                        entry.get("training_run"),
                        entry.get("stage"),
                        entry.get("step"),
                        entry.get("attempt"),
                    )
                    self._observe_checkpoint_progress(
                        session, entry, receipts.get(identity)
                    )
            if next_retry is not None:
                delay = max(0.01, min(delay, next_retry - time.time()))
            try:
                await asyncio.wait_for(session.eval_wakeup.wait(), timeout=delay)
            except TimeoutError:
                pass

    async def _observe_browser_parent(
        self, session: _PiSession, group: ObservationGroup | None, *, placeholder: bool
    ) -> None:
        """A browser can beat the next poll or resume in a different process."""
        if (
            group is None
            or group.step is None
            or not self._checkpoint_store
            or not self._stage_report_observations.observer
        ):
            return
        phase = "submission" if placeholder else "publish"
        identity = (
            group.training_run,
            group.stage_id,
            group.step,
            group.attempt,
            phase,
        )
        if any(key[:5] == identity for key in session.eval_progress_seen):
            return
        try:
            entries = await asyncio.to_thread(
                self._checkpoint_store.progress,
                session.context.user_id,
                session.session_id,
                str(session.config.get("resource_scope") or session.session_id),
                session.context.x_cluster or "",
            )
            for row in entries:
                if not row.get("ended_at") and identity == (
                    row["training_run"],
                    row["stage"],
                    row["step"],
                    row["attempt"],
                    row["phase"],
                ):
                    self._observe_checkpoint_progress(session, row)
                    break
        except Exception:
            # Telemetry must not prevent the owning browser check.
            logger.warning("Could not recover browser observation parent")

    def _observe_checkpoint_progress(
        self, session: _PiSession, item: dict, receipt: dict | None = None
    ) -> None:
        if not self._checkpoint_activity or item["status"] == "skipped":
            return
        key = tuple(
            item.get(field)
            for field in (
                "training_run",
                "stage",
                "step",
                "attempt",
                "phase",
                "status",
                "reason",
            )
        )
        if key in session.eval_progress_seen:
            return
        # Do not export completed work again on process restart.
        if (item.get("ended_at") or item["started_at"]) < session.eval_progress_since:
            if (
                item.get("ended_at")
                or not item.get("training_run")
                or not item.get("stage")
            ):
                return
        role = (
            "checkpoint_preflight_status"
            if item["phase"] == "preflight"
            else "checkpoint_" + item["phase"]
        )
        inputs = {
            k: item[k]
            for k in ("step", "attempt", "pilot_step", "run_id")
            if type(item.get(k)) is int
        }
        outputs: JsonObject = {
            "phase": item["phase"],
            "status": item["status"],
            "state": item["status"],
            "started_at_ms": round(item["started_at"] * 1000),
        }
        if item.get("ended_at"):
            outputs.update(
                ended_at_ms=round(item["ended_at"] * 1000),
                elapsed_ms=max(
                    0, round((item["ended_at"] - item["started_at"]) * 1000)
                ),
            )
        if item.get("reason") in {
            "evaluation_capacity",
            "awaiting_checkpoint_script_verification",
            "checkpoint_script_repair_required",
            "preflight_repair_1",
            "preflight_repair_2",
            "preflight_repair_3",
            "preflight_repaired_1",
            "preflight_repaired_2",
            "preflight_repaired_3",
            "preflight_repair_exhausted",
            "preflight_generation_retry",
            "preflight_generation_retried",
            "preflight_worker_revalidated",
            "preflight_input_invalid",
            "script_validation_failed",
            "preflight_authentication",
            "preflight_model_unavailable",
            "preflight_workspace_unavailable",
            "preflight_storage_unavailable",
            "model_merge",
            "model_ready_check",
            "checkpoint_save",
            "model_preparation",
            "gpu_unavailable",
            "Job submission awaits reconciliation",
            "Run submission awaits reconciliation",
            "Scoring verified; report pending",
            "ATIF not available",
            "Report HTML validation failed",
            "Storage report upload failed",
            "Update the platform login to publish the evaluation report",
            "Storage report ready; platform HTML update pending",
        }:
            outputs["reason"] = item["reason"]
        observation = CheckpointObservation(inputs, outputs)
        if item.get("training_run") and item.get("stage"):
            observation.group = ObservationGroup.checkpoint(
                item["training_run"], item["stage"], item["step"], item["attempt"]
            )
            observation.started_at_ns = int(item["started_at"] * 1_000_000_000)
            observation.closes_group = bool(
                item.get("ended_at")
                and item["step"] is not None
                and (item["phase"] == "publish" or item["status"] == "failed")
            )
            # Coalesce status changes into the one final interval. Preserve
            # bounded causes (especially capacity and retried publication).
            if item.get("ended_at"):
                if reasons := session.eval_wait_reasons.pop(key[:5], []):
                    outputs["wait_reasons"] = [*reasons]
            elif isinstance(reason := outputs.get("reason"), str):
                reasons = session.eval_wait_reasons.setdefault(key[:5], [])
                if reason not in reasons:
                    reasons.append(reason)
            # Receipts are already scoped by training run, stage, step and attempt.
            # Submission starts before the platform assigns a Run ID.
            if receipt and (
                item.get("run_id") == receipt.get("run_id")
                or (item["phase"] == "submission" and item.get("run_id") is None)
            ):
                fields = {
                    "submission": ("submission",),
                    "execution": ("execution",),
                    "verified": ("worker", "envelope", "platform"),
                    "publish": ("report",),
                }.get(item["phase"], ())
                if item["phase"] == "verified" and (
                    counts := evaluation_request_counts(
                        receipt.get("request_counts"),
                        receipt.get("expected_sample_count"),
                    )
                ):
                    outputs["request_counts"] = {**counts}
                for name in fields:
                    field = f"{name}_timings_ms"
                    phase = name if name in ("envelope", "platform") else item["phase"]
                    if times := evaluation_timings(receipt.get(field), phase=phase):
                        outputs[field] = {**times}
        # A terminal row has persisted wall times, including any time across
        # restarts. An open row is a point-in-time status notification only.
        if item.get("ended_at") and item["ended_at"] >= item["started_at"]:
            observation.started_at_ns = int(item["started_at"] * 1_000_000_000)
            observation.ended_at_ns = int(item["ended_at"] * 1_000_000_000)
        session.eval_progress_seen.add(key)
        try:
            with self._checkpoint_activity(
                session.session_id,
                SubagentActivity(
                    job_id=uuid4().hex,
                    role=role,
                    task_name=f"Checkpoint step {item['step']}"
                    if item["step"] is not None
                    else "评测脚本预检",
                    phase="analysis",
                ),
                observation,
            ):
                pass
        except Exception:
            logger.warning("Checkpoint progress observation failed")

    async def _checkpoint_preflight(
        self,
        session: _PiSession,
        ledger: CheckpointEvaluationStore,
        watch: dict,
        criteria: dict | None,
        storage: EvaluationStorage,
        *,
        attempt: int = 1,
        previous_failure: str | None = None,
        allow_worker_reuse: bool = False,
        adapter_source: str | None = None,
    ) -> dict | None:
        config = watch["config"]
        if (
            self._terminal_backend != "sandbox"
            or not config.get("managed")
            or not criteria
            or not isinstance(baseline := criteria.get("baseline"), dict)
            or (
                not config.get("frozen_reward")
                and (
                    not baseline.get("dataset_mapping")
                    or not baseline.get("task_prompt")
                    or not baseline.get("evaluation_config_path")
                )
            )
            or (
                config.get("frozen_reward")
                and not baseline.get("reward_manifest_sha256")
            )
        ):
            return None
        key = preflight_key(watch, attempt)
        current = session.preflights.get(key)
        if current:
            if not current.done():
                return {
                    "phase": "waiting_submission",
                    "reason": "preflight_in_progress",
                }
            result = current.result()
            if result.get("phase") == "unsupported":
                return None
            if (
                result.get("phase") != "waiting_submission"
                or result.get("retry_at", 0) > time.time()
            ):
                return result

        async def get_workspace() -> RemoteSandboxWorkspace:
            workspace = await self._workspace(session)
            if not isinstance(workspace, RemoteSandboxWorkspace):
                raise RuntimeError("The project sandbox is unavailable")
            return workspace

        async def generate(evidence: JsonObject, validate: Submit) -> JsonObject:
            if evidence.get("generation_retry"):
                await mark_running("preflight_generation_retry")
            return await self._stage_runner(
                session.session_id,
                "checkpoint_evaluation",
                evidence,
                session.context,
                validate,
                "checkpoint_evaluation",
                observation_group=ObservationGroup.checkpoint(
                    watch["training_run"], watch["config"]["node_id"]
                ),
            )

        async def repairing(repair_round: int) -> None:
            await mark_running(f"preflight_repair_{repair_round}")

        async def mark_running(reason: str | None = None) -> None:
            await asyncio.to_thread(
                ledger.mark_progress,
                watch,
                "preflight",
                None,
                status="running",
                attempt=attempt,
                reason=reason,
            )
            if self._checkpoint_eval_changed:
                self._checkpoint_eval_changed(session.session_id, None)

        async def prepare() -> dict:
            try:
                await mark_running()
                result = await prepare_checkpoint(
                    self._conversation_root
                    / ".platform-eval"
                    / session.session_id
                    / "preflight",
                    watch,
                    criteria,
                    attempt,
                    storage,
                    get_workspace,
                    generate,
                    previous_failure,
                    on_repair=repairing,
                    ledger=ledger,
                    allow_worker_reuse=allow_worker_reuse,
                    adapter_source=adapter_source,
                )
                status = {
                    "preflight_ready": "completed",
                    "failed": "failed",
                    "unsupported": "skipped",
                }.get(result["phase"], "waiting")
                # Keep the recovery visible after the running reason is
                # replaced. An automatic CPU repair is not a new GPU attempt.
                reason = result.get("reason")
                if repair := result.get("repair_round"):
                    if status == "completed":
                        reason = f"preflight_repaired_{repair}"
                    elif status == "failed" and reason == "script_validation_failed":
                        reason = "preflight_repair_exhausted"
                elif status == "completed" and result.get("selected_script_sha256"):
                    reason = "selected_scorer_revalidated"
                elif status == "completed" and result.get("reused_attempt"):
                    reason = "preflight_worker_revalidated"
                elif status == "completed" and result.get("generation_retries"):
                    reason = "preflight_generation_retried"
                await asyncio.to_thread(
                    ledger.mark_progress,
                    watch,
                    "preflight",
                    None,
                    status=status,
                    attempt=attempt,
                    reason=reason,
                )
                if status == "completed":
                    self._queue_template_warmup(session, watch, key)
                return result
            except Exception as error:
                logger.warning(
                    "Checkpoint preflight deferred: %s", type(error).__name__
                )
                return {
                    "phase": "waiting_submission",
                    "reason": "preflight_workspace_unavailable",
                    "retry_at": time.time() + 30,
                }
            finally:
                session.eval_wakeup.set()
                if self._checkpoint_eval_changed:
                    self._checkpoint_eval_changed(session.session_id, None)

        session.preflights[key] = asyncio.create_task(prepare())
        return {"phase": "waiting_submission", "reason": "preflight_in_progress"}

    async def _warm_checkpoint_preflight(
        self,
        session: _PiSession,
        ledger: CheckpointEvaluationStore,
        watch: dict,
        storage: EvaluationStorage,
    ) -> None:
        if (
            self._terminal_backend != "sandbox"
            or self._checkpoint_comparison_criteria is None
        ):
            return
        key = preflight_key(watch, 1)
        current = session.preflights.get(key)
        if current and (
            not current.done()
            or current.result().get("phase") != "waiting_submission"
            or current.result().get("retry_at", 0) > time.time()
        ):
            return
        rows = await asyncio.to_thread(
            ledger.attempts,
            watch["owner"],
            watch["conversation"],
            watch["project"],
            watch["route"],
        )
        if any(
            row["training_run"] == watch["training_run"]
            and row["node"] == watch["config"]["node_id"]
            and (
                row["receipt"].get("run_id")
                or (row["status"] == "failed" and not preparation_failed(row))
            )
            for row in rows
        ):
            return
        _, criteria = await self._checkpoint_watch_with_criteria(session, watch)
        await self._checkpoint_preflight(session, ledger, watch, criteria, storage)

    async def _refresh_checkpoint_watch(
        self,
        session: _PiSession,
        ledger: CheckpointEvaluationStore,
        watch: dict,
        storage: EvaluationStorage,
        producers: dict[str, CheckpointProducer],
    ) -> list[str]:
        if not watch["config"].get("managed"):
            return await asyncio.to_thread(refresh_watch, ledger, watch, storage)
        if not self._checkpoint_training_task or not self._checkpoint_training_graph:
            return []
        task = await self._checkpoint_training_task(
            session.session_id, session.context, watch
        )
        if task is None:
            return []
        task_id, status = task
        terminal = status in {"succeeded", "failed", "terminated", "stopped"}
        if not terminal and status not in {"pending", "queued", "running"}:
            return []
        producer = producers.get(task_id)
        if producer is None:
            producer = await self._checkpoint_training_graph(task_id, session.context)
            if producer is None:
                return []
            producers[task_id] = producer
        if producer.directory != watch["directory"]:
            raise ValueError(
                "Checkpoint watch does not match the accepted training graph"
            )

        async def warm_preflight() -> None:
            try:
                await self._warm_checkpoint_preflight(session, ledger, watch, storage)
            except Exception as error:
                logger.warning(
                    "Checkpoint preflight inputs deferred: %s", type(error).__name__
                )

        if not terminal:
            await warm_preflight()
        if status in {"pending", "queued"}:
            return []
        steps = await asyncio.to_thread(checkpoint_steps, storage, watch["directory"])
        observed_steps = await asyncio.to_thread(
            ledger.remember_watch_steps, watch, steps
        )
        registered: dict[int, dict] = {}
        if steps and (not terminal or status == "succeeded"):
            rows = await asyncio.to_thread(
                ledger.attempts,
                watch["owner"],
                watch["conversation"],
                watch["project"],
                watch["route"],
            )
            registered = latest_watch_attempts(watch, rows)
            submitted = {
                step: row
                for step, row in registered.items()
                if row["receipt"].get("run_id")
                and row["receipt"].get("phase")
                in {"submitted", "waiting_report", "report_ready"}
            }
            if not terminal:
                steps = steps.difference(submitted)
                if not steps:
                    return []
            elif not submitted and steps.difference(registered):
                # A restarted Watch may first see the training graph after
                # completion. Overlap the CPU probe with remaining merges.
                await warm_preflight()
            elif (
                steps == observed_steps
                and steps <= registered.keys()
                and any(row["status"] != "completed" for row in submitted.values())
                and all(
                    step in submitted
                    or (
                        registered[step]["status"] == "waiting"
                        and registered[step]["receipt"].get("reason")
                        == "awaiting_checkpoint_script_verification"
                        and registered[step]["receipt"].get("pilot_step") in submitted
                    )
                    for step in steps
                )
            ):
                # Each step already has a Run or is waiting for that pilot.
                # A new/missing step or the last report forces a full scan
                # before selection, even if a report arrives during I/O.
                _, criteria = await self._checkpoint_watch_with_criteria(session, watch)
                if criteria and isinstance(reference := criteria.get("baseline"), dict):
                    self._prepare_init_replay(session, watch, reference, rows, steps)
                if (
                    session.comparison_candidates
                    and (watch["training_run"], watch["config"]["node_id"])
                    not in session.comparison_drafts
                    and all(
                        registered[n]["status"] == "completed"
                        or registered[n]["id"] in session.comparison_candidates
                        for n in steps
                    )
                ):
                    await self._summarize_checkpoint_watch(
                        session, ledger, watch, storage, steps, draft_only=True
                    )
                return []
        if steps and producer.kind == "lora" and session.preflights:
            self._queue_template_warmup(
                session, watch, preflight_key(watch, 1), merge_step=max(steps)
            )
        for step in steps:
            await asyncio.to_thread(
                ledger.mark_progress,
                watch,
                "merge",
                step,
                status="running",
                reason="model_merge"
                if producer.kind == "lora"
                else "model_ready_check",
            )
        result: list[str]
        if producer.kind == "full":
            result = await asyncio.to_thread(
                refresh_watch, ledger, watch, storage, producer=producer, steps=steps
            )
        else:
            actor = session.context
            client = await self._cluster_sdk_client(session)
            if client is None:
                return []

            receipts = (
                self._conversation_root
                / ".platform-eval"
                / session.session_id
                / "merges"
            )

            def scan(sdk: PyroMindAPIClient) -> list[str]:
                return refresh_checkpoint_adapters(
                    sdk,
                    actor,
                    storage,
                    receipts,
                    producer,
                    ledger,
                    watch,
                    training_task=task_id,
                    steps=steps,
                )

            with client:
                result = await asyncio.to_thread(
                    with_sdk_auth_retry, actor, client, scan
                )
        # A comparison may take minutes. Let the dispatcher inspect newly
        # registered steps immediately, including on the final training scan.
        if steps:
            session.eval_wakeup.set()
        if terminal:
            await asyncio.to_thread(
                record_missing_checkpoints, ledger, watch, observed_steps - steps
            )
            if result:
                invalid = {step for step in steps if f"checkpoint-{step}" in result}
                await asyncio.to_thread(
                    record_missing_checkpoints,
                    ledger,
                    watch,
                    invalid,
                    error="Saved checkpoint failed validation before platform Eval",
                )
        if status == "succeeded":
            if any(preparation_failed(row) for row in registered.values()):
                progress = await asyncio.to_thread(
                    ledger.progress,
                    watch["owner"],
                    watch["conversation"],
                    watch["project"],
                    watch["route"],
                )
                if any(
                    item["phase"] == "merge"
                    and item["training_run"] == watch["training_run"]
                    and item["stage"] == watch["config"]["node_id"]
                    and item["step"] in observed_steps
                    and item["attempt"] > 1
                    and item["status"] == "running"
                    for item in progress
                ):
                    return result
            await self._summarize_checkpoint_watch(
                session, ledger, watch, storage, observed_steps
            )
        return result

    async def _checkpoint_watch_with_criteria(
        self, session: _PiSession, watch: dict
    ) -> tuple[dict, JsonObject | None]:
        criteria = (
            await self._checkpoint_comparison_criteria(
                session.session_id, session.context, watch
            )
            if watch["config"].get("managed") and self._checkpoint_comparison_criteria
            else None
        )
        if criteria and (task_id := criteria.get("evaluation_task_id")):
            watch = {
                **watch,
                "config": {**watch["config"], "node_aliases": [task_id]},
            }
        return watch, criteria

    def _prepare_init_replay(
        self,
        session: _PiSession,
        watch: dict,
        reference: dict,
        rows: list[dict],
        steps: set[int],
    ) -> None:
        """Warm the content-keyed Init cache while later reports are pending."""
        config = watch["config"]
        if (
            not config.get("managed")
            or config.get("frozen_reward")
            or self._terminal_backend != "sandbox"
            or not reference.get("predictions_sha256")
            or len(steps) < 2
            or session.eval_monitor is None
        ):
            return
        scope = (watch["training_run"], config["node_id"])
        if scope in session.init_replays:
            return
        ready = {
            step
            for step, row in latest_watch_attempts(watch, rows).items()
            if step in steps and row["status"] == "completed"
        }
        if not ready or ready == steps:
            return
        reports = comparison_evidence(watch, rows, ready)
        if not reports or any(not row.get("verified_execution") for row in reports):
            return

        async def prepare() -> None:
            observation = CheckpointObservation(
                {"verified_report_count": len(reports)},
                group=ObservationGroup.checkpoint(*scope),
            )
            try:
                with (
                    self._checkpoint_activity(
                        session.session_id,
                        SubagentActivity(
                            job_id=uuid4().hex,
                            role="checkpoint_init_replay",
                            task_name="Init Prediction Replay",
                            phase="analysis",
                        ),
                        observation,
                    )
                    if self._checkpoint_activity
                    else nullcontext()
                ):
                    baseline = await score_init_predictions(
                        self._conversation_root / ".platform-eval" / session.session_id,
                        watch,
                        reference,
                        reports,
                        rows,
                        lambda: self._workspace(session),
                    )
                    observation.outputs["outcome"] = (
                        "available" if baseline else "not_applicable"
                    )
            except Exception as error:
                logger.warning("Init replay deferred: %s", type(error).__name__)

        session.init_replays[scope] = asyncio.create_task(prepare())

    async def _summarize_checkpoint_watch(
        self,
        session: _PiSession,
        ledger: CheckpointEvaluationStore,
        watch: dict,
        storage: EvaluationStorage,
        steps: set[int],
        *,
        draft_only: bool = False,
    ) -> None:
        observed_at_ns = time.time_ns()
        claim_started = StageTimestamp.now()
        previous = await asyncio.to_thread(ledger.summary, watch)
        rows = await asyncio.to_thread(
            ledger.attempts,
            watch["owner"],
            watch["conversation"],
            watch["project"],
            watch["route"],
        )
        registered_watch = watch
        watch, criteria = await self._checkpoint_watch_with_criteria(session, watch)
        if criteria and isinstance(reference := criteria.get("baseline"), dict):
            # Input adapters only affect inference. Existing completed comparisons
            # keep their pinned criteria digest across this upgrade.
            criteria = {
                **criteria,
                "baseline": {
                    k: v
                    for k, v in reference.items()
                    if k
                    not in {
                        "dataset_mapping",
                        "dataset_path",
                        "task_prompt",
                        "max_tokens",
                    }
                },
            }
        watch = comparison_watch(watch, rows, steps)
        scope = (watch["training_run"], watch["config"]["node_id"])
        pending_inputs: dict[str, dict] = {}
        if draft_only:
            if previous or scope in session.comparison_drafts:
                return
            pending_inputs = {
                row["id"]: session.comparison_candidates[row["id"]]
                for row in rows
                if row["id"] in session.comparison_candidates
                and row["step"] in steps
                and row["training_run"] == scope[0]
            }
            reports = verified_comparison_inputs(watch, rows, steps, pending_inputs)
            if not reports:
                return
        else:
            reports = comparison_evidence(watch, rows, steps) if steps else []
        if reports is None:
            if criteria and isinstance(reference := criteria.get("baseline"), dict):
                self._prepare_init_replay(
                    session, registered_watch, reference, rows, steps
                )
            return
        attempt_ids = [row["attempt_id"] for row in reports]
        criteria_spec = json.dumps(criteria, sort_keys=True) if criteria else None
        criteria_hash = digest(criteria_spec) if criteria_spec else None
        lookup_key = digest(
            json.dumps(
                [watch["route"], watch["training_run"], reports, criteria_hash],
                sort_keys=True,
                ensure_ascii=False,
            )
        )

        def record_reuse() -> None:
            self._stage_report_observations.record_checkpoint_reuse(
                session.session_id,
                watch["project"],
                watch["config"]["node_id"],
                lookup_key,
            )

        fallback_ranking = checkpoint_selection_ranking(watch, reports)
        previous_order = (
            previous.get("ranking_order")
            if previous and criteria_hash and previous.get("selection_criteria_sha256")
            else None
        )
        previous_ranking = checkpoint_selection_ranking(
            watch, reports, approved_order=previous_order
        )
        has_current_comparison = (
            previous is not None
            and not previous.get("error")
            and previous.get("reports") == reports
            and previous.get("attempt_ids") == attempt_ids
            and previous.get("selection_criteria_sha256") == criteria_hash
            and (
                previous_ranking is None
                or previous.get("selected_step") in previous_ranking["eligible_steps"]
            )
        )
        reference = criteria.get("baseline") if criteria else None
        error = checkpoint_comparison_error(watch, reports)
        frozen_reward = watch["config"].get("frozen_reward")
        baseline = None
        if not error and isinstance(reference, dict):
            replay_required = bool(reference.get("evaluation_config_sha256"))
            if not replay_required:
                baseline = await asyncio.to_thread(
                    load_checkpoint_baseline, storage, reference, reports
                )
            if (
                baseline is None
                and not frozen_reward
                and self._terminal_backend == "sandbox"
                and registered_watch["config"].get("managed")
            ):
                # A speculative replay can only populate the cache. Always
                # revalidate the complete cohort and current binding for selection.
                scope = (
                    registered_watch["training_run"],
                    registered_watch["config"]["node_id"],
                )
                if pending := session.init_replays.get(scope):
                    await asyncio.shield(pending)
                baseline = await score_init_predictions(
                    self._conversation_root / ".platform-eval" / session.session_id,
                    registered_watch,
                    reference,
                    reports,
                    rows,
                    lambda: self._workspace(session),
                )
                # Metadata alone must not reopen a previously registered report.
                if (
                    previous
                    and has_current_comparison
                    and baseline
                    and baseline.get("scoring_source") == "checkpoint_replay"
                    and previous.get("baseline")
                    == {
                        k: v
                        for k, v in baseline.items()
                        if k not in {"scoring_status", "scoring_source"}
                    }
                ):
                    baseline = previous["baseline"]
            if frozen_reward and baseline is None:
                error = "基模与 checkpoint 的固定验证集或冻结 Reward 不一致，请复核。"
            if replay_required and baseline is None:
                error = "无法用本轮 checkpoint 评分器复核全量 Init 预测，请检查回执。"
        if draft_only and (error or not fallback_ranking):
            return
        if error:
            # Preserve a published historical comparison until a new attempt exists.
            if (
                previous
                and previous.get("path")
                and previous.get("attempt_ids") == attempt_ids
            ):
                record_reuse()
                return
            if (
                previous is not None
                and previous.get("error") == error
                and previous.get("reports") == reports
                and previous.get("attempt_ids") == attempt_ids
                and previous.get("selection_criteria_sha256") == criteria_hash
            ):
                record_reuse()
                return
            claim = await asyncio.to_thread(
                ledger.claim_summary, watch, lookup_key, observed_at_ns
            )
            if claim is None:
                record_reuse()
                return
            failure = {
                "error": error,
                "reports": reports,
                "attempt_ids": attempt_ids,
                "summary_input_key": lookup_key,
            }
            if criteria_hash is not None:
                failure["selection_criteria_sha256"] = criteria_hash
            with self.stage_report_work(
                session.session_id,
                watch["project"],
                None,
                watch["config"]["node_id"],
                "Analysis",
                "checkpoint_summary",
                claim_started,
                job_id=lookup_key,
                run_id=watch["training_run"],
                evidence_key=lookup_key,
            ) as work:
                record_stage_step(
                    "checkpoint.claim",
                    claim_started,
                    StageTimestamp.now(),
                    {
                        "outcome": "ineligible",
                        "claim_mode": "sqlite_generation",
                        "lookup_key": lookup_key,
                        "reuse_count": 0,
                    },
                )
                with stage_step("checkpoint.publish") as published:
                    committed = await asyncio.to_thread(
                        ledger.finish_summary, watch, claim, failure
                    )
                    published["outcome"] = (
                        "failure_recorded" if committed else "superseded"
                    )
                if work:
                    work.outcome, work.error_code = (
                        ("error", "ineligible_checkpoint_reports")
                        if committed
                        else ("superseded", None)
                    )
            if committed and self._checkpoint_eval_changed:
                self._checkpoint_eval_changed(session.session_id, None)
            return

        async def deny(_method: str, _params: JsonObject) -> JsonObject:
            raise PermissionError("The summary agent can only compare existing reports")

        evidence = cast(
            JsonObject,
            {
                "language": "zh",
                "rubric": watch["config"]["rubric"],
                "reports": reports,
                "ranking": fallback_ranking,
            },
        )
        if criteria:
            evidence["approved_comparison"] = {
                key: value for key, value in criteria.items() if key != "baseline"
            }
            if baseline is not None:
                evidence["baseline"] = baseline
        observation_key = digest(
            json.dumps(evidence, sort_keys=True, ensure_ascii=False)
        )
        lookup_key = observation_key
        if (
            previous
            and has_current_comparison
            and (
                previous.get("summary_input_key") == observation_key
                or (
                    "summary_input_key" not in previous
                    and previous.get("baseline") == baseline
                )
            )
        ):
            record_reuse()
            return
        if draft_only:
            # The model has no write tools. Never acquire a publication
            # lease, materialize a comparison, or notify the main turn here.
            def still_publishing() -> bool:
                return all(
                    session.comparison_candidates.get(key) is value
                    for key, value in pending_inputs.items()
                )

            if not still_publishing() or not await asyncio.to_thread(
                ledger.reserve_summary_draft, watch, observation_key
            ):
                return
            if not still_publishing():
                await asyncio.to_thread(
                    ledger.cancel_unstarted_draft, watch, observation_key
                )
                return

            async def analyze() -> JsonObject | None:
                try:
                    with (
                        self.stage_report_work(
                            session.session_id,
                            watch["project"],
                            None,
                            scope[1],
                            "Analysis",
                            "checkpoint_summary",
                            claim_started,
                            job_id=digest("draft:" + observation_key),
                            run_id=scope[0],
                            evidence_key=observation_key,
                        ),
                        stage_step("checkpoint.draft") as details,
                    ):
                        details["candidate_count"] = len(reports)
                        async with asyncio.timeout(60):
                            result = await self._stage_runner(
                                session.session_id,
                                "checkpoint_summary",
                                evidence,
                                session.context,
                                deny,
                                "stage_analysis",
                                observation_key=observation_key,
                                checkpoint_scope=(watch["project"], scope[1]),
                                checkpoint_model_deadline_ms=55_000,
                            )
                        details["outcome"] = "drafted"
                        return result
                except Exception as exc:
                    if isinstance(exc, StageAnalysisModelError) and exc.retryable:
                        delay = max(30.0, (exc.retry_after_ms or 0) / 1000)
                        retry_at = time.time() + delay
                        try:
                            await asyncio.to_thread(
                                ledger.defer_summary_draft,
                                watch,
                                observation_key,
                                retry_at,
                            )
                        except Exception as error:
                            # Keep the original deadline across a transient store
                            # failure. A failed task.result() would poison every scan.
                            session.comparison_drafts[scope].pending_retry_at = retry_at
                            logger.warning(
                                "Comparison backoff not persisted: %s",
                                type(error).__name__,
                            )
                    logger.warning(
                        "Comparison draft unavailable: %s", type(exc).__name__
                    )
                    return None
                finally:
                    session.checkpoint_wakeup.set()

            session.comparison_drafts[scope] = _ComparisonDraft(
                observation_key, frozenset(attempt_ids), asyncio.create_task(analyze())
            )
            return

        # This invocation follows the full terminal scan. Only the exact
        # published reports, baseline, criteria and ordering can reuse a draft.
        draft = session.comparison_drafts.get(scope)
        if (
            draft
            and draft.key == observation_key
            and draft.pending_retry_at is not None
        ):
            # Retry only persistence, before claiming any more provider work.
            if draft.pending_retry_at > time.time():
                await asyncio.to_thread(
                    ledger.defer_summary_draft, watch, draft.key, draft.pending_retry_at
                )
            draft.pending_retry_at = None
        candidate = None
        if (
            draft
            and not draft.discarded
            and draft.key == observation_key
            and verified_comparison_inputs(watch, rows, steps) == reports
        ):
            if not draft.task.done():
                # The completion callback wakes a fresh scan without keeping
                # a database lease or trusting this snapshot while waiting.
                return
            if not draft.task.cancelled():
                candidate = draft.task.result()
        # Keep evidence identity stable. An old parser failure gets one
        # separately fenced generation with the normal two-attempt budget.
        revision = session.config.get("model_revision")
        claim_key = observation_key
        if (
            previous
            and previous.get("error") == "invalid_response"
            and previous.get("summary_input_key") == observation_key
            and previous.get("attempt_ids") == attempt_ids
        ):
            if not legacy_summary_parse_failure(previous):
                record_reuse()
                return
            claim_key = digest(json.dumps([observation_key, "checkpoint-json-v2"]))
        elif (
            revision
            and previous
            and previous.get("error") == "provider"
            and previous.get("summary_input_key") == observation_key
        ):
            if previous.get("model_revision") == revision:
                record_reuse()
                return
            claim_key = digest(json.dumps([observation_key, revision]))
        claim = await asyncio.to_thread(
            ledger.claim_summary, watch, claim_key, observed_at_ns
        )
        if claim is None:
            record_reuse()
            return
        if (
            previous
            and fallback_ranking
            and not criteria
            and previous.get("selected_step") not in fallback_ranking["eligible_steps"]
        ):
            evidence["supersedes_selection"] = previous.get("selected_step")
        job_id = digest(
            json.dumps([watch["route"], watch["training_run"], observation_key])
        )
        with self.stage_report_work(
            session.session_id,
            watch["project"],
            None,
            watch["config"]["node_id"],
            "Analysis",
            "checkpoint_summary",
            claim_started,
            job_id=job_id,
            run_id=watch["training_run"],
            evidence_key=observation_key,
        ) as work:
            record_stage_step(
                "checkpoint.claim",
                claim_started,
                StageTimestamp.now(),
                {
                    "outcome": "scheduled",
                    "claim_mode": "verified_draft"
                    if claim.draft_reserved and candidate is not None
                    else "sqlite_generation",
                    "lookup_key": lookup_key,
                    "reuse_count": 0,
                },
            )
            retry_reason = None
            failure_code = "checkpoint_summary_budget_exhausted"
            use_draft = False
            receipt: dict | None = None
            while True:
                remaining = claim.budget_until - time.time()
                model_deadline_ms = min(180_000, int((remaining - 20) * 1000))
                if model_deadline_ms <= 0:
                    break
                use_draft = claim.draft_reserved and candidate is not None
                attempt = (
                    1
                    if use_draft
                    else await asyncio.to_thread(
                        ledger.reserve_summary_attempt, watch, claim, model_deadline_ms
                    )
                )
                if attempt is None:
                    break
                if work:
                    work.attempt_index = attempt
                    work.retry_reason = retry_reason
                try:
                    if use_draft and candidate is not None:
                        result, candidate = candidate, None
                    else:
                        result = await self._stage_runner(
                            session.session_id,
                            "checkpoint_summary",
                            evidence,
                            session.context,
                            deny,
                            "stage_analysis",
                            observation_key=observation_key,
                            checkpoint_scope=(
                                watch["project"],
                                watch["config"]["node_id"],
                            ),
                            checkpoint_model_deadline_ms=model_deadline_ms,
                        )
                except StageAnalysisModelError as exc:
                    failure_code = exc.reason
                    if exc.reason == "invalid_response" and attempt < 2:
                        retry_reason = exc.reason
                        evidence["ranking_error"] = (
                            "Return the complete JSON summary with valid findings, "
                            "one eligible selected step and any required ranking order."
                        )
                        if work:
                            work.retry_reason = retry_reason
                        with stage_step("checkpoint.retry_wait") as waited:
                            waited["outcome"] = "correction_requested"
                        continue
                    delay = max(30.0, (exc.retry_after_ms or 0) / 1000)
                    if (
                        attempt >= 2
                        or not exc.retryable
                        or time.time() + delay + 20 >= claim.budget_until
                    ):
                        break
                    if not await asyncio.to_thread(
                        ledger.defer_summary_retry,
                        watch,
                        claim,
                        time.time() + delay,
                    ):
                        break
                    retry_reason = exc.reason
                    if work:
                        work.retry_reason = retry_reason
                    with stage_step("checkpoint.retry_wait"):
                        await asyncio.sleep(delay)
                    continue
                except (PiRunnerError, TimeoutError, ValueError):
                    failure_code = "checkpoint_summary_model_error"
                    break

                validation_started = StageTimestamp.now()
                requested = result.get("ranking_order") if criteria else []
                if frozen_reward and fallback_ranking:
                    requested = fallback_ranking["order"]
                if not isinstance(requested, list) or any(
                    not isinstance(path, str) or not path for path in requested
                ):
                    retry_reason = "invalid_ranking_order"
                    evidence["ranking_error"] = (
                        "Return the ordered list of approved metric paths."
                    )
                else:
                    order = cast(list[str], requested)
                    ranking = checkpoint_selection_ranking(
                        watch, reports, approved_order=order or None
                    )
                    if order and ranking is None:
                        retry_reason = "missing_rank_metric"
                        evidence["ranking_error"] = (
                            "Each approved metric needs a numeric path in every report."
                        )
                    elif (
                        ranking is not None
                        and result.get("selected_step") not in ranking["eligible_steps"]
                    ):
                        retry_reason = "ineligible_checkpoint"
                        evidence["rejected_selection"] = result.get("selected_step")
                        evidence["verified_ranking"] = ranking
                    else:
                        try:
                            with stage_step(
                                "checkpoint.materialize", start=validation_started
                            ):
                                receipt = await asyncio.to_thread(
                                    deliver_checkpoint_comparison,
                                    storage,
                                    watch,
                                    reports,
                                    result,
                                    approved_order=order or None,
                                    selection_criteria=criteria_spec,
                                    baseline=baseline,
                                )
                        except (ValueError, TypeError):
                            retry_reason = "invalid_checkpoint_summary"
                        else:
                            break
                failure_code = retry_reason
                if attempt >= 2:
                    break
                if work:
                    work.retry_reason = retry_reason
                with stage_step("checkpoint.retry_wait") as waited:
                    waited["outcome"] = "correction_requested"
            failed = receipt is None
            if receipt is None:
                receipt = {
                    "error": failure_code,
                    "summary_parser": 2,
                    "model_revision": revision,
                    "reports": reports,
                    "attempt_ids": attempt_ids,
                }
                if criteria_hash is not None:
                    receipt["selection_criteria_sha256"] = criteria_hash
            receipt["summary_input_key"] = observation_key
            with stage_step("checkpoint.publish") as published:
                committed = await asyncio.to_thread(
                    ledger.finish_summary, watch, claim, receipt
                )
                published["outcome"] = (
                    ("failure_recorded" if failed else "completed")
                    if committed
                    else "superseded"
                )
                if committed and not failed:
                    selected = receipt.get("selected_step")
                    if type(selected) is int:
                        published["selected_step"] = selected
                    published["draft_used"] = use_draft
                    published["candidate_count"] = len(reports)
                    published["failed_step_count"] = sum(
                        report.get("status") == "failed" for report in reports
                    )
            if work and (failed or not committed):
                work.outcome, work.error_code = (
                    ("error", failure_code) if committed else ("superseded", None)
                )
        if committed and self._checkpoint_eval_changed:
            self._checkpoint_eval_changed(
                session.session_id, None if failed else session.context
            )

    def _can_retry_evaluation(
        self, session: _PiSession, row: dict, project: str, route: str
    ) -> bool:
        if not can_repair_evaluation(row):
            return False
        receipt = row["receipt"]
        if row["kind"] == "test":
            # Repair only a confirmed failed independent run. Never infer
            # failure from a missing result, canceled run or stale progress.
            return (
                row["config"].get("kind") == "test"
                and not row["config"].get("frozen_reward")
                and receipt.get("phase") == "failed"
                and str(receipt.get("task_status")).lower() == "failed"
                and bool(receipt.get("run_id"))
                and bool(receipt.get("script_sha256"))
                and not receipt.get("live")
                and not receipt.get("canceled")
                and receipt.get("reason") != "superseded"
                and not receipt.get("scoring_proof")
                and not receipt.get("aggregate_metrics")
                and not receipt.get("result_validation_failed")
            )
        if row["kind"] != "checkpoint":
            return False
        if receipt.get("failure_category") not in {
            "script_binding",
            "script_preflight",
        }:
            return True
        return not has_submission_evidence(receipt) and self._local_submission_absent(
            session, row, project, route, require_missing=True
        )

    def _local_submission_absent(
        self,
        session: _PiSession,
        row: dict,
        project: str,
        route: str,
        *,
        require_missing: bool = False,
    ) -> bool:
        """Check both receipt keys using the earlier attempt's exact binding."""
        if not row.get("config"):
            return False
        try:
            request = CheckpointEvalRequest.model_validate(row["config"])
            scope = json.dumps(
                [session.context.user_id, session.session_id, project, route]
            )
            recipe = checkpoint_evaluation_storage_root(
                scope, request, session.session_id
            ).rsplit("/", 1)[-1]
            root = (
                self._conversation_root / ".platform-eval" / session.session_id / recipe
            )
            for cluster in (route, None):
                key = checkpoint_receipt_key(
                    recipe, request.model_copy(update={"expected_cluster": cluster})
                )
                path = root / f"{key}.json"
                try:
                    path.lstat()
                except FileNotFoundError:
                    continue
                # Version mismatches predate any receipt. Other pending attempts
                # can have a local wait recorded before the first platform POST.
                if require_missing or path.is_symlink() or not path.is_file():
                    return False
                local = json.loads(path.read_bytes())
                if not isinstance(local, dict) or has_submission_evidence(local):
                    return False
                if local.get("phase") != "waiting_submission" and not (
                    local.get("status") == "waiting"
                    and local.get("reason") == "gpu_unavailable"
                ):
                    return False
        except (OSError, ValueError):
            return False
        return True

    def _checkpoint_evaluation_work(
        self,
        session: _PiSession,
        request: CheckpointEvalRequest,
        project: str,
        route: str,
    ) -> CheckpointEvaluation:
        assert self._eval_storage is not None
        return CheckpointEvaluation(
            self._conversation_root / ".platform-eval" / session.session_id,
            json.dumps([session.context.user_id, session.session_id, project, route]),
            request,
            storage=self._eval_storage(session.context),
            conversation_id=session.session_id,
        )

    def _queue_template_warmup(
        self,
        session: _PiSession,
        watch: dict,
        key: str,
        *,
        merge_step: int | None = None,
    ) -> None:
        if (
            session.eval_monitor is None
            or (session.template_warmup and not session.template_warmup.done())
            or session.validation_retry_at > time.monotonic()
        ):
            return
        if merge_step is not None:
            # A long gap since preflight can let the sandbox pause. Reattach
            # during LoRA merge once per newly discovered high step, never on
            # every poll. Only the same workspace and exact HTML reuse a proof.
            ready = session.preflights.get(key)
            if (
                merge_step <= session.template_merge_steps.get(key, -1)
                or not ready
                or not ready.done()
                or ready.cancelled()
                or ready.exception() is not None
                or ready.result().get("phase") != "preflight_ready"
            ):
                return
            session.template_merge_steps[key] = merge_step
        session.template_warmup = asyncio.create_task(
            self._warm_report_template(session, watch, key)
        )

    async def _warm_report_template(
        self, session: _PiSession, watch: dict, key: str
    ) -> None:
        """Speculative check only. Submission always calls the real validator."""
        config = watch["config"]
        try:
            html = await asyncio.to_thread(
                render_evaluation,
                config.get("layout", "single-turn"),
                [],
                hosted=True,
                placeholder=True,
            )
            await self._checkpoint_report_validation(
                session,
                key,
                EvaluationHtml(hosted=html),
                step=None,
                observation_group=ObservationGroup.checkpoint(
                    watch["training_run"], config["node_id"]
                ),
            )
        except Exception as error:
            logger.warning(
                "Eval report template check deferred to submission: %s",
                type(error).__name__,
            )

    async def validate_baseline_report(
        self,
        conversation_id: str,
        context: RequestContext,
        candidate: EvaluationHtml,
        allow_restore: bool,
    ) -> dict:
        reader = await self.dataset_replay_reader(
            conversation_id, context=context, for_training=allow_restore
        )
        if not reader:
            raise InvalidEvaluationHtml("Init browser workspace unavailable")
        return await asyncio.to_thread(
            validate_report_in_sandbox, reader.workspace, candidate
        )

    async def _checkpoint_report_validation(
        self,
        session: _PiSession,
        worker: str,
        candidate: EvaluationHtml,
        *,
        step: int | None,
        kind: str = "checkpoint",
        run_id: int | None = None,
        observation_group: ObservationGroup | None = None,
    ) -> JsonObject:
        queued = time.monotonic()
        async with AsyncExitStack() as guard:
            await guard.enter_async_context(session.validation_lock)
            admitted = time.monotonic()
            epoch = session.validation_epoch
            if session.validation_retry_at > admitted:
                raise InvalidEvaluationHtml(
                    "Waiting for the original evaluation workspace"
                )

            def unavailable(*, environment: bool = False) -> None:
                if session.validation_epoch != epoch:
                    return
                session.validation_epoch += 1
                session.validation_failures += 1
                delay = (5, 15, 30, 60)[min(3, session.validation_failures - 1)]
                session.validation_retry_at = time.monotonic() + (
                    max(60, delay) if environment else delay
                )
                session.placeholder_proof = None

            transport = (
                SandboxEndpointError,
                ActorStartupUnconfirmed,
                RuntimeError,
                httpx.HTTPError,
                OSError,
            )
            try:
                workspace = await self._workspace(session)
                if (
                    isinstance(workspace, ActorWorkspace)
                    and session.validation_failures
                ):
                    # A cached handle alone cannot establish transport recovery.
                    await asyncio.to_thread(workspace.transport.ready, timeout=3)
            except transport:
                unavailable()
                raise
            if not isinstance(workspace, RemoteSandboxWorkspace):
                raise InvalidEvaluationHtml(
                    "A project sandbox is required for Eval HTML"
                )

            workspace_ms = round((time.monotonic() - admitted) * 1000)
            # Only the empty, identical viewer may reuse a proof. Finished
            # reports and images always require their own browser validation.
            empty = (
                candidate.local is None
                and not candidate.records
                and not candidate.storage_assets
                and not candidate.hosted_asset_paths
            )
            checksum = digest(candidate.hosted)
            if (
                empty
                and session.placeholder_proof
                and session.placeholder_proof[0] is workspace
                and session.placeholder_proof[1] == checksum
            ):
                return dict(session.placeholder_proof[2])

            # Agent commands each have a private work directory and browser
            # profile. Only attachment, recovery, shared templates and other
            # transports require serialization across checkpoint reports.
            if (
                not empty
                and isinstance(workspace, AgentWorkspace)
                and not session.validation_failures
            ):
                await guard.aclose()

            await self._observe_browser_parent(
                session, observation_group, placeholder=empty
            )

            async def browser_tool(method: str, params: JsonObject) -> JsonObject:
                if method != "validate_report" or params:
                    raise PermissionError(
                        "This Eval child can only validate its bound report"
                    )
                return await asyncio.to_thread(
                    validate_report_in_sandbox, workspace, candidate
                )

            try:
                result = await self._stage_runner(
                    session.session_id,
                    "checkpoint_report_validation",
                    {
                        "worker_session_id": worker,
                        "step": step,
                        "kind": kind,
                        "run_id": run_id,
                        "report_type": "placeholder" if empty else "final",
                        "validation_queue_ms": round((admitted - queued) * 1000),
                        "workspace_ready_ms": workspace_ms,
                        "has_local": candidate.local is not None,
                        "preview_sample_count": len(candidate.records),
                        "scored_sample_count": candidate.scored_sample_count,
                        "storage_asset_count": len(candidate.storage_assets),
                        "hosted_asset_count": len(candidate.hosted_asset_paths),
                    },
                    session.context,
                    browser_tool,
                    "checkpoint_report_validation",
                    observation_group=observation_group,
                )
            except InvalidEvaluationHtml as exc:
                if report_error_kind(str(exc)) == "browser_environment":
                    unavailable(environment=True)
                elif isinstance(exc.__cause__, transport):
                    unavailable()
                raise
            except transport:
                unavailable()
                raise
            # A sibling failure started a new cooldown during this run.
            # Keep this report's proof, without clearing the newer failure.
            if session.validation_epoch != epoch:
                return result
            session.validation_failures = 0
            session.validation_retry_at = 0
            if (
                empty
                and result.get("engine") == "chromium"
                and result.get("sha256") == {"hosted": checksum}
                and result.get("sample_count") == 0
            ):
                session.placeholder_proof = (workspace, checksum, dict(result))
            return result

    async def _cluster_sdk_client(
        self, session: _PiSession
    ) -> PyroMindAPIClient | None:
        env = await self._business_tools.sdk_environment(
            self._control_tool_context(session)
        )
        if (
            not env.get("PYROMIND_API_KEY")
            or env.get("PYROMIND_CLUSTER") != session.context.x_cluster
        ):
            return None
        return PyroMindAPIClient(
            api_key=env["PYROMIND_API_KEY"],
            base_url=env["PYROMIND_BASE_URL"],
            cluster=env["PYROMIND_CLUSTER"],
            max_retries=0,
        )

    def _require_bound_cluster(
        self, session: _PiSession, expected_cluster: str | None
    ) -> str | None:
        route = session.context.x_cluster
        if expected_cluster and expected_cluster != route:
            raise ValueError(
                f"Requested {expected_cluster}, but the project "
                f"is bound to {route or 'no cluster'}"
            )
        return route

    @staticmethod
    def _sdk_binding(context: RequestContext) -> bytes:
        # Refreshing the HTTP context can replace the dataclass during a probe.
        # Use the same credential as sdk_environment, scoped to its caller.
        scope = [
            context.user_id,
            context.profile_id,
            context.x_cluster,
            context.task_origin.model_dump(mode="json")
            if context.task_origin
            else None,
            context.plan_task_id,
            context.preparation_revision,
            _auth_token(context)
            or (
                context.platform_access_key.get_secret_value()
                if context.platform_access_key
                else None
            ),
        ]
        return hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).digest()

    def _check_gpu_binding(self, session: _PiSession, binding: bytes) -> None:
        if self._sdk_binding(
            session.context
        ) != binding or not self._echomind_sdk_tool_enabled(
            session, "get_available_gpu"
        ):
            raise PermissionError("Changed cluster preflight binding")

    async def _cluster_preflight(
        self, session: _PiSession, arguments: JsonObject
    ) -> JsonObject:
        if not self._echomind_sdk_tool_enabled(session, "get_available_gpu"):
            raise PermissionError(
                "Cluster preflight requires an authorized EchoMind SDK session"
            )
        try:
            request = ClusterPreflightRequest.model_validate(arguments)
        except ValidationError:
            raise ValueError(
                "Cluster preflight accepts optional expected_cluster "
                "and wait_for_available with purpose evaluation (eval) or workflow"
            ) from None
        expected = request.expected_cluster
        route = self._require_bound_cluster(
            session, None if expected == "current" else expected
        )
        binding = self._sdk_binding(session.context)
        key = (binding, request.purpose)
        probe = session.gpu_probes.get(key)
        joined = probe is not None
        if probe is None:
            probe = asyncio.create_task(
                self._probe_cluster(
                    session, binding, route, request.purpose == "evaluation"
                )
            )
            session.gpu_probes[key] = probe

            def finished(done: asyncio.Task[JsonObject]) -> None:
                session.gpu_probes.pop(key, None)
                if not done.cancelled():
                    done.exception()

            probe.add_done_callback(finished)
        result = await asyncio.shield(probe)
        self._check_gpu_binding(session, binding)
        return {**result, "joined": True} if joined else dict(result)

    async def _probe_cluster(
        self,
        session: _PiSession,
        binding: bytes,
        route: str | None,
        include_jobs: bool,
    ) -> JsonObject:
        self._check_gpu_binding(session, binding)
        actor = session.context
        try:
            sdk = await self._cluster_sdk_client(session)
            if sdk is None or not route:
                raise PermissionError(
                    "Evaluation credentials are unavailable for this cluster"
                )
        except PermissionError as error:
            return {
                "status": "waiting",
                "stage": "access_key",
                "cluster": route,
                "reason": str(error),
            }
        with sdk as client:
            self._check_gpu_binding(session, binding)
            return await asyncio.to_thread(
                with_sdk_auth_retry,
                actor,
                client,
                lambda sdk: check_evaluation_routes(sdk, include_jobs=include_jobs),
                rejected=lambda probe: any(
                    isinstance(value, dict) and value.get("http_status") == 401
                    for value in probe.values()
                ),
            )

    async def _workflow_gpu_hints(
        self, session: _PiSession, result: JsonObject
    ) -> None:
        details = result.get("details")
        content = result.get("content")
        if not isinstance(details, dict) or not isinstance(content, list):
            return
        options = details.get("available_resources")
        hints: JsonObject = {}
        if isinstance(options, list) and options:
            hints["gpu"] = list(
                dict.fromkeys(
                    row["gpu_type"]
                    for row in options
                    if isinstance(row, dict)
                    and isinstance(row.get("gpu_type"), str)
                    and isinstance(count := row.get("max_gpu_count"), int)
                    and count > 0
                )
            )
            hints["source"] = "workflow_resources"
        elif details.get("valid") is True and not result.get("is_error"):
            started = time.monotonic()
            try:
                probe = await self._cluster_preflight(
                    session, {"purpose": "workflow", "wait_for_available": False}
                )
            except (OSError, ValueError, PermissionError, RuntimeError):
                probe = {}
            hints["source"] = "gpu_inventory"
            hints["gpu"] = (
                probe.get("gpu") if isinstance(probe.get("gpu"), list) else None
            )
            timings = details.get("timings_ms")
            if isinstance(timings, dict):
                timings["gpu_hint"] = round((time.monotonic() - started) * 1000)
        else:
            return
        details["gpu_hints"] = hints
        content.append(
            {"type": "text", "text": "\nGPU hints only: " + json.dumps(hints)}
        )

    async def _retry_failed_checkpoints(
        self, session: _PiSession, watch: dict, step: int | None
    ) -> JsonObject:
        ledger = self._checkpoint_store
        if ledger is None or self._eval_storage is None:
            raise RuntimeError("Evaluation project Storage is unavailable")
        watch, _ = await self._checkpoint_watch_with_criteria(session, watch)
        scope = {k: watch[k] for k in ("owner", "conversation", "project", "route")}
        rows = await asyncio.to_thread(ledger.attempts, **scope)
        latest = latest_watch_attempts(watch, rows)
        retry = [
            row
            for row in retryable_watch_attempts(watch, latest)
            if step is None or row["step"] == step
        ]
        if not retry:
            return {
                "status": "no_retryable_failures",
                "training_run": watch["training_run"],
                "attempts": [],
            }
        reader = self._business_tools.evaluation_reward
        validate = self._validate_checkpoint_submission
        if reader is None or validate is None:
            raise RuntimeError("Managed checkpoint validation is unavailable")
        binding = await reader(session.session_id, session.context)
        if not binding or any(
            binding.get(key) != value
            for key, value in watch["config"]["frozen_reward"].items()
        ):
            raise ValueError("Evaluation does not match the approved Project Reward")

        # Validate the whole batch before waking the normal submission monitor.
        requests = []
        for row in retry:
            request = CheckpointEvalRequest.model_validate(
                {**row["config"], "attempt": row["attempt"] + 1}
            )
            validate_evaluation_sample_data(request.sample_data)
            if self._validate_eval:
                await self._validate_eval(session.session_id, session.context, request)
            await validate(session.session_id, session.context, request)
            requests.append(request)

        attempts = []
        for request in requests:
            identity, _ = await asyncio.to_thread(
                ledger.register,
                **scope,
                training_run=request.training_run,
                node=request.node_id,
                checkpoint=request.checkpoint,
                step=request.step,
                kind=request.kind,
                attempt=request.attempt,
                config=request.model_dump(exclude={"operation", "expected_cluster"}),
            )
            attempts.append(
                {
                    "step": request.step,
                    "attempt": request.attempt,
                    "attempt_id": identity,
                }
            )
        session.eval_wakeup.set()
        return {
            "status": "queued",
            "training_run": watch["training_run"],
            "attempts": attempts,
        }

    @staticmethod
    def _record_script_wait(
        ledger: CheckpointEvaluationStore, row: dict, gate: ScriptGate
    ) -> JsonObject:
        receipt = {
            **row["receipt"],
            "phase": "waiting_submission",
            "reason": gate.reason,
            "pilot_attempt_id": gate.waiting_for,
            "pilot_step": gate.step,
        }
        if receipt != row["receipt"]:
            ledger.record(row["id"], receipt)
        return {**receipt, "attempt_id": row["id"]}

    async def _measure_checkpoint_tokens(
        self, session: _PiSession, options: dict
    ) -> int | str:
        """Return a measured peak or a safe diagnostic, never an estimate."""
        if self._terminal_backend != "sandbox":
            return "no mounted sandbox for offline measurement"
        step = "sandbox connection"
        deadline = asyncio.timeout(_WATCH_PROBE_TIMEOUT)
        try:
            async with deadline:
                workspace = await self._workspace(session)
                if not isinstance(workspace, RemoteSandboxWorkspace):
                    return "sandbox workspace unavailable"
                step = "SDK interpreter"
                python = await self._sandbox_for(session).sdk_python(
                    self._control_tool_context(session), session.files
                )
                step = "input scan and processor"
                remaining = (deadline.when() or 0) - asyncio.get_running_loop().time()
                if remaining < 1:
                    return "probe deadline reached before input scan"
                argv = [
                    python,
                    "-I",
                    "-c",
                    "import json, os, sys\n"
                    # A single offline probe should not fan out over the host's
                    # CPU count. Scope this to the probe, never the training job.
                    "os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', "
                    "OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')\n"
                    "from pyromind_common.platform import token_budget as tb\n"
                    "report = tb.plan_token_budget(**json.loads(sys.argv[1]))\n"
                    "print(json.dumps(report))",
                    json.dumps({**options, "processor_timeout": max(1, remaining - 3)}),
                ]
                result = await asyncio.to_thread(
                    workspace.execute_command, shlex.join(argv), timeout=remaining
                )
                tail = result.stderr.strip().rpartition("\n")[2]
                if result.timeout_occurred or result.exit_code:
                    failure = (
                        "sandbox command timed out"
                        if result.timeout_occurred
                        else f"exit code {result.exit_code}"
                    )
                    tail = tail or result.stdout.strip().rpartition("\n")[2]
                    detail = f"{step}: {failure}: {tail}"
                else:
                    step = "processor result"
                    try:
                        report = json.loads(result.stdout.strip().rpartition("\n")[2])
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"invalid JSON ({exc}): {tail}") from exc
                    peak = report.get("input_tokens")
                    if (
                        report.get("source") == "measured"
                        and type(peak) is int
                        and peak > 0
                    ):
                        return peak
                    detail = str(report.get("warning") or "no measured input count")
        except Exception as exc:
            if deadline.expired():
                return f"{step}: probe timed out after {_WATCH_PROBE_TIMEOUT}s"
            detail = f"{step}: {type(exc).__name__}: {exc}"
            if isinstance(exc, PlatformSDKSetupError) and exc.log_tail:
                detail += " " + exc.log_tail.strip().rpartition("\n")[2]
        safe = session.sdk_secrets.mask_secrets_in_output(
            detail.partition(";base64,")[0]
        )
        return " ".join(redact_failure_text(safe).split())[:512]

    async def _checkpoint_eval(
        self,
        session: _PiSession,
        arguments: JsonObject,
        *,
        resume_legacy_baseline: bool = False,
        test_retry_id: str | None = None,
    ) -> JsonObject:
        if not self._checkpoint_eval_enabled(session):
            raise PermissionError("Eval requires an authorized EchoMind SDK session")
        arguments = _evaluation_arguments(arguments)
        explicit_layout = arguments.get("report_html") is not None
        training_run = arguments.get("training_run")
        if (
            arguments.get("operation") == "watch"
            and self._watch_defaults
            and isinstance(training_run, str)
            and (
                not arguments.get("report_html")
                or any(
                    key not in arguments
                    for key in ("training_node", "node_id", "sample_data")
                )
            )
        ):
            defaults = await self._watch_defaults(
                session.session_id, session.context, training_run
            )
            arguments = {**defaults, **arguments}
            if arguments.get("report_html") is None and "report_html" in defaults:
                arguments["report_html"] = defaults["report_html"]
        operation = arguments.get("operation")
        if operation in ("watch", "inspect", "retry", "retry_failed"):
            # The shared tool schema can supply null submit fields on other operations.
            arguments = {
                key: value
                for key, value in arguments.items()
                if value is not None or key not in _NULLABLE_EVAL_TOOL_FIELDS
            }
        try:
            if operation == "retry_failed":
                request = CheckpointEvalRetry.model_validate(arguments)
            elif operation == "watch":
                training_node = arguments.get("training_node")
                if (
                    self._checkpoint_watch_from_init is not None
                    and isinstance(training_node, str)
                    and arguments.keys()
                    <= {
                        "operation",
                        "training_node",
                        "directory",
                        "report_html",
                        "gpu_product",
                        "gpu_count",
                        "max_model_len",
                        "expected_cluster",
                    }
                ):
                    defaults = await self._checkpoint_watch_from_init(
                        session.session_id, session.context, training_node
                    )
                    arguments = {**defaults, **arguments}
                request = CheckpointEvalWatch.model_validate(arguments)
            elif operation == "retry" or (
                operation == "inspect" and {"run_id", "attempt_id"} & arguments.keys()
            ):
                request = CheckpointEvalInspection.model_validate(arguments)
            else:
                request = CheckpointEvalRequest.model_validate(arguments)
        except ValidationError as exc:
            invalid = "; ".join(
                f"{'.'.join(map(str, item['loc'])) or 'request'}: {item['msg']}"
                for item in exc.errors(include_url=False, include_input=False)
            )
            if operation == "watch":
                if arguments.get("scoring_script_path") is not None:
                    invalid += (
                        ". Watch was not registered by this call. Omit "
                        "scoring_script_path. Preserve the approved label source, "
                        "parsing, matching, aggregation and ranking in rubric. "
                        "Runtime builds and probes the scorer. A replacement "
                        "script is only for retry after confirmed failure"
                    )
                invalid += ". Watch fields: " + ", ".join(
                    sorted(CheckpointEvalWatch.model_fields)
                )
            if operation in {"inspect", "retry"}:
                invalid += (
                    ". Use one Eval run_id or the 32-character attempt_id "
                    "from sdk_query checkpoint_status (attempts[].id). "
                    "Omit training_run, step and submission fields."
                )
            raise ValueError(f"Invalid Eval request ({invalid})") from None
        if (
            isinstance(request, CheckpointEvalRequest)
            and request.kind == "baseline"
            and request.operation == "submit"
            and not resume_legacy_baseline
        ):
            raise ValueError("Submit new Prepare baselines through Studio Init")
        route = self._require_bound_cluster(session, request.expected_cluster)
        project = str(session.config.get("resource_scope") or session.session_id)
        scoring_watch = None
        managed = []
        if isinstance(request, (CheckpointEvalRetry, CheckpointEvalWatch)) or (
            isinstance(request, CheckpointEvalRequest)
            and request.operation == "submit"
            and request.kind == "checkpoint"
        ):
            watches = (
                await asyncio.to_thread(
                    self._checkpoint_store.watches,
                    session.context.user_id,
                    route,
                    conversation=session.session_id,
                )
                if route and self._checkpoint_store is not None
                else []
            )
            managed = [
                watch
                for watch in watches
                if watch["project"] == project
                and watch["training_run"] == request.training_run
                and watch["config"].get("managed")
            ]
            if isinstance(request, CheckpointEvalRetry):
                if len(managed) != 1 or not managed[0]["config"].get("frozen_reward"):
                    raise ValueError(
                        "Expected one managed frozen Watch for this training_run. "
                        "For a standard GT checkpoint inspect the failed attempt, "
                        "then use operation='retry' with its attempt_id or run_id."
                    )
                return await self._retry_failed_checkpoints(
                    session, managed[0], request.step
                )
            for watch in managed:
                config = watch["config"]
                if isinstance(request, CheckpointEvalWatch):
                    if watch["training_node"] != request.training_node:
                        continue
                elif config["node_id"] != request.node_id:
                    continue
                else:
                    scoring_watch = watch
                if request.report_html != config.get("report_html"):
                    if explicit_layout:
                        raise ValueError("report_html differs from the frozen Watch")
                    request = type(request).model_validate(
                        {**arguments, "report_html": config.get("report_html")}
                    )
                if config.get("frozen_reward") and (
                    isinstance(request, CheckpointEvalWatch) or request.attempt > 1
                ):
                    request = request.model_copy(
                        update={
                            "sample_data": frozen_sample_data(
                                config["sample_data"], request.sample_data
                            )
                        }
                    )
                break
        if isinstance(request, CheckpointEvalWatch) or (
            isinstance(request, CheckpointEvalRequest) and request.operation == "submit"
        ):
            validate_evaluation_sample_data(request.sample_data)
            if (
                self._validate_eval
                and isinstance(request, CheckpointEvalRequest)
                and request.kind != "baseline"
            ):
                await self._validate_eval(session.session_id, session.context, request)
        reward = None
        if self._business_tools.evaluation_reward is not None and (
            isinstance(request, CheckpointEvalWatch)
            or (
                isinstance(request, CheckpointEvalRequest)
                and request.operation == "submit"
                and request.kind != "baseline"
                and request.frozen_reward is None
            )
        ):
            binding = await self._business_tools.evaluation_reward(
                session.session_id, session.context
            )
            if binding is not None:
                reward = {
                    "directory": binding["directory"],
                    "manifest_sha256": binding["manifest_sha256"],
                }
                if isinstance(request, CheckpointEvalRequest):
                    if request.scoring_script_path is not None:
                        raise ValueError(
                            "Frozen Reward evaluation does not accept custom scripts"
                        )
                    request = CheckpointEvalRequest.model_validate(
                        {**request.model_dump(), "frozen_reward": reward}
                    )
        saved = None
        defer_report = False
        if (
            isinstance(request, CheckpointEvalInspection)
            or request.operation == "inspect"
        ):
            if not route or self._checkpoint_store is None:
                raise RuntimeError("Evaluation attempt storage is unavailable")
            rows = await asyncio.to_thread(
                self._inspection_attempts,
                self._checkpoint_store,
                session.context.user_id,
                session.session_id,
                project,
                route,
            )
            if isinstance(request, CheckpointEvalInspection):
                saved = self._find_attempt(rows, request)
            else:
                config = request.model_dump(exclude={"operation", "expected_cluster"})
                matches = [row for row in rows if row["config"] == config]
                if len(matches) != 1:
                    raise ValueError(
                        "Eval Run or attempt does not belong to this session "
                        "and cluster"
                    )
                [saved] = matches
            repairable = self._can_retry_evaluation(session, saved, project, route)
            superseded = repairable and self._superseded_attempt(saved, rows)
            if request.operation == "retry":
                if not repairable:
                    raise ValueError(
                        "Retry requires a failed checkpoint or test Eval Run"
                    )
                if superseded:
                    raise ValueError("Inspect the newer checkpoint attempt first")
                retry = dict(saved["config"])
                if request.scoring_script_path is not None:
                    if retry.get("frozen_reward"):
                        raise ValueError(
                            "Frozen Reward evaluation does not accept custom scripts"
                        )
                    retry["scoring_script_path"] = request.scoring_script_path
                retry.pop("frozen_reward", None)
                retry.update(
                    operation="submit",
                    expected_cluster=route,
                    attempt=saved["attempt"] + 1,
                )
                return await self._checkpoint_eval(
                    session,
                    retry,
                    test_retry_id=saved["id"] if saved["kind"] == "test" else None,
                )
            # The monitor persists scoring evidence and wakes followers directly
            # from the SDK callback. Keep its verified data for publication in
            # this same inspection. Manual calls may still return proof early.
            claim = current_eval_claim.get()
            defer_report = (
                saved["kind"] == "checkpoint"
                and not (claim and claim[0] == saved["id"])
                and any(
                    row["status"] == "waiting"
                    and row["receipt"].get("pilot_attempt_id") == saved["id"]
                    for row in rows
                )
            )
            # Legacy receipts without a saved request remain readable.
            if (
                saved["status"] == "failed"
                or not saved["config"]
                or not saved["receipt"].get("run_id")
            ):
                receipt = saved["receipt"] or {"phase": "waiting_submission"}
                if saved["kind"] == "checkpoint" and saved["config"].get(
                    "frozen_reward"
                ):
                    return {
                        **receipt,
                        "attempt_id": saved["id"],
                        "training_run": saved["training_run"],
                        "step": saved["step"],
                        "attempt": saved["attempt"],
                    }
                if repairable and not superseded and saved["config"]:
                    return {
                        **receipt,
                        "attempt_id": saved["id"],
                        "retry_request": {
                            "operation": "retry",
                            "attempt_id": saved["id"],
                        },
                    }
                return {**receipt, "attempt_id": saved["id"]}
            request = CheckpointEvalRequest.model_validate(
                {**saved["config"], "operation": "inspect"}
            )
        if isinstance(request, CheckpointEvalWatch):
            if (
                self._eval_storage is None
                or self._checkpoint_store is None
                or not route
            ):
                raise RuntimeError("Evaluation project Storage is unavailable")
            token_warnings: list[str] = []
            stage = (
                await self._configure_checkpoint_watch(
                    session.session_id,
                    session.context,
                    request,
                    measure_tokens=None
                    if managed
                    else partial(self._measure_checkpoint_tokens, session),
                    on_token_warning=token_warnings.append,
                )
                if self._configure_checkpoint_watch is not None
                else None
            )
            config = request.model_dump(
                exclude={"operation", "expected_cluster", "directory", "training_node"}
            )
            if stage is not None:
                config.update(node_id=stage, managed=True)
            if reward is not None:
                if stage is None:
                    raise ValueError("Frozen Reward requires an approved managed Watch")
                config["frozen_reward"] = reward
            scope = {
                "owner": session.context.user_id,
                "conversation": session.session_id,
                "project": project,
                "route": route,
            }
            watch: dict = {
                **scope,
                "training_run": request.training_run,
                "training_node": request.training_node,
                "directory": request.directory,
                "config": config,
            }
            await asyncio.to_thread(self._checkpoint_store.watch, **watch)
            session.eval_wakeup.set()
            session.checkpoint_wakeup.set()
            rows = await asyncio.to_thread(self._checkpoint_store.attempts, **scope)
            if rows:
                watch, _ = await self._checkpoint_watch_with_criteria(session, watch)
            observed = (
                await asyncio.to_thread(
                    self._checkpoint_store.remember_watch_steps, watch, set()
                )
                if stage is not None
                else set()
            )
            return {
                **_checkpoint_watch_progress(watch, rows, observed),
                "training_run": request.training_run,
                "checkpoint_directory": request.directory,
                "managed": stage is not None,
                **({"stage_id": stage} if stage else {}),
                **({"token_warning": token_warnings[0]} if token_warnings else {}),
            }
        if (
            request.kind == "test"
            and request.scoring_script_path is not None
            and test_retry_id is None
        ):
            raise ValueError("Use operation='retry' with the failed test attempt_id")
        if (
            request.operation == "submit"
            and self._validate_checkpoint_submission is not None
        ):
            try:
                await self._validate_checkpoint_submission(
                    session.session_id, session.context, request
                )
            except ValueError as error:
                raise _EvaluationBindingError(str(error)) from error
        actor = session.context
        try:
            sdk = await self._cluster_sdk_client(session)
        except PermissionError as error:
            return {
                "status": "waiting",
                "stage": "access_key",
                "cluster": route,
                "reason": str(error),
            }
        if sdk is None or not route:
            return {
                "status": "waiting",
                "stage": "access_key",
                "cluster": route,
                "reason": "Evaluation credentials are unavailable for this cluster",
            }
        with sdk as client:
            if self._eval_storage is None or self._checkpoint_store is None:
                raise RuntimeError("Evaluation project Storage is unavailable")
            ledger = self._checkpoint_store
            work = self._checkpoint_evaluation_work(
                session,
                request.model_copy(update={"expected_cluster": route}),
                project,
                route,
            )
            # Older monitor retries omitted expected_cluster from their receipt key.
            # Prefer an already submitted Run over starting another platform write.
            legacy = self._checkpoint_evaluation_work(
                session,
                request.model_copy(update={"expected_cluster": None}),
                project,
                route,
            )
            copies = [(work, work.read()), (legacy, legacy.read())]
            copies.sort(
                key=lambda pair: (
                    bool(pair[1].get("run_id")),
                    bool(pair[1].get("job_id")),
                    pair[1].get("phase") == "creating_run",
                    pair[1].get("phase") == "creating_job",
                    bool(pair[1].get("phase")),
                ),
                reverse=True,
            )
            work, recorded = copies[0]
            managed_watch = (
                scoring_watch if request.model_path == request.checkpoint else None
            )
            repair_from = None
            allow_worker_reuse = False
            if request.operation == "submit" and request.attempt > 1:
                excluded = {"operation", "expected_cluster"}
                if request.inference_mode == "local":
                    # Local Eval resolves the model from the served model path.
                    excluded.update(("model", "openai_endpoint"))
                previous_config = request.model_dump(exclude=excluded)
                previous_config["attempt"] = request.attempt - 1
                for earlier in ledger.attempts(
                    session.context.user_id, session.session_id, project, route
                ):
                    if (
                        earlier["training_run"] != request.training_run
                        or earlier["node"] != request.node_id
                        or earlier["kind"] != request.kind
                        or earlier["checkpoint"] != request.checkpoint
                        or earlier["attempt"] >= request.attempt
                    ):
                        continue
                    # The local write-ahead receipt may outlive a crashed
                    # submitter's lease before SQLite learns about its Job/Run.
                    if (
                        request.kind == "checkpoint"
                        and earlier["status"] not in {"completed", "failed"}
                        and not self._local_submission_absent(
                            session, earlier, project, route
                        )
                    ):
                        raise ValueError(
                            "Reconcile prior submission before retrying this checkpoint"
                        )
                    if test_retry_id is not None and earlier["id"] != test_retry_id:
                        continue
                    if recorded.get("script_sha256") or repair_from is not None:
                        continue
                    preflight_failure = (
                        earlier["receipt"].get("failure_category") == "script_binding"
                        and earlier["receipt"].get("error")
                        == PREFLIGHT_VERSION_MISMATCH
                    ) or (
                        earlier["receipt"].get("failure_category") == "script_preflight"
                        and earlier["receipt"].get("reason")
                        == "script_validation_failed"
                        and not request.frozen_reward
                    )
                    if (
                        preflight_failure
                        and not recorded
                        and not self._can_retry_evaluation(
                            session, earlier, project, route
                        )
                    ):
                        raise ValueError(
                            "Reconcile prior submission before retrying this checkpoint"
                        )
                    if can_repair_evaluation(
                        earlier, model_preparation=bool(managed_watch)
                    ) and (
                        {
                            key: value
                            for key, value in earlier["config"].items()
                            if key not in excluded
                        }
                        == previous_config
                        or matches_evaluation_retry(
                            earlier,
                            request.model_dump(
                                exclude={"operation", "expected_cluster"}
                            ),
                        )
                    ):
                        repair_from = earlier["receipt"]
                        allow_worker_reuse = preflight_failure and not recorded

            failed_script_sha256 = (
                str(repair_from.get("script_sha256") or "")
                if repair_from
                and not request.frozen_reward
                and not evaluation_capacity_rejected(repair_from)
                and not (
                    managed_watch
                    and is_checkpoint_tokenizer_load_error(
                        str(repair_from.get("error", ""))
                    )
                )
                else None
            )

            submission_phases = {
                "creating_job",
                "job_created",
                "creating_run",
                "submitted",
            }
            resume_submission = recorded.get("phase") in submission_phases
            repair_script = None
            adapter_source = None
            # Reconciliation can submit any registered attempt without its transient
            # file path. Reject an invalid repair before it enters the ledger.
            if (
                request.scoring_script_path is not None
                and not resume_submission
                and not recorded.get("run_id")
            ):
                preflight_repair = (
                    scoring_watch is not None
                    and repair_from is not None
                    and repair_from.get("failure_category") == "script_preflight"
                )
                if not failed_script_sha256 and not preflight_repair:
                    raise ValueError(
                        "A scoring script file requires a matching failed checkpoint "
                        "attempt with a recorded script checksum"
                    )
                source = await self._read_session_workspace_text(
                    session, request.scoring_script_path, max_bytes=1024 * 1024
                )
                if not source:
                    raise ValueError(
                        "The checkpoint scoring script file is missing or empty"
                    )
                if preflight_repair:
                    adapter_source = source
                else:
                    repair_script = source
            if repair_script is not None:
                try:
                    validated = await asyncio.to_thread(
                        validated_submission_script,
                        repair_script,
                        failed_script_sha256=failed_script_sha256,
                        require_sample_loader=True,
                        use_repair_script=True,
                        require_checkpoint_options=bool(scoring_watch),
                    )
                    validate_checkpoint_binding(validated, request)
                except InvalidEvaluationScript as error:
                    return {"phase": "script_validation_failed", "error": str(error)}

            if saved is not None:
                attempt_id, worker = saved["id"], saved["worker"]
            else:
                attempt_id, worker = ledger.register(
                    owner=session.context.user_id,
                    conversation=session.session_id,
                    project=project,
                    route=route,
                    training_run=request.training_run,
                    node=request.node_id,
                    checkpoint=request.checkpoint,
                    step=request.step,
                    kind=request.kind,
                    attempt=request.attempt,
                    config=request.model_dump(
                        exclude={"operation", "expected_cluster"}
                    ),
                )
            if (terminal := ledger.terminal_receipt(attempt_id)) is not None and (
                saved is None or terminal.get("phase") == "failed"
            ):
                return terminal
            attempts: list[dict] = []
            if saved is None:
                attempts = await asyncio.to_thread(
                    ledger.attempts,
                    session.context.user_id,
                    session.session_id,
                    project,
                    route,
                )
                current = next(row for row in attempts if row["id"] == attempt_id)
            else:
                current = saved

            # A stale job_created file would POST a second Run after the ledger
            # already entered creating_run. Only resume from matching evidence
            # at or beyond the last possible platform write.
            proof = current["receipt"]
            phase = proof.get("phase")
            if phase in submission_phases or proof.get("job_id") or proof.get("run_id"):

                def matches_submission(local: dict) -> bool:
                    return all(
                        not proof.get(k) or proof[k] == local.get(k)
                        for k in ("run_id", "job_id", "out_id")
                    )

                # Check both keys before resuming a Job. Without a ledger Run
                # ID, a conflicting Run in either cache may already own a GPU.
                run_phases = {
                    "creating_run",
                    "submitted",
                    "waiting_report",
                    "report_ready",
                }
                conflicting_run = (
                    request.operation == "submit"
                    and not proof.get("run_id")
                    and any(
                        not matches_submission(local)
                        and (local.get("run_id") or local.get("phase") in run_phases)
                        for _, local in copies
                    )
                )
                for work, recorded in copies:
                    if conflicting_run or not matches_submission(recorded):
                        continue
                    if recorded.get("run_id"):
                        if proof.get("run_id") and request.operation == "submit":
                            return {**proof, "attempt_id": attempt_id}
                        break
                    if phase == "submitted":
                        continue
                    if phase == "creating_run" and recorded.get("phase") != phase:
                        continue
                    # A crash can leave a newer retry on disk. Trace IDs change
                    # on every rejection. Compare delivery proof and counters,
                    # never allowing stale caches to authorize another POST.
                    if recorded.get("phase") == phase:
                        if proof.get("job_retried") and not recorded.get("job_retried"):
                            continue
                        local_failure = recorded.get("submission_failure", {})
                        delivery = local_failure.get("delivery")
                        if delivery in {"not_sent", "capacity_rejected"}:
                            prior = proof.get("submission_failure", {})
                            if (
                                delivery != prior.get("delivery")
                                or local_failure.get("stage") != prior.get("stage")
                                or recorded.get("capacity_retries", 0)
                                < proof.get("capacity_retries", 0)
                                or recorded.get("connect_failures", 0)
                                < proof.get("connect_failures", 0)
                            ):
                                continue
                    if recorded.get("job_id"):
                        break
                    if phase == recorded.get("phase") == "creating_job":
                        break
                else:
                    flag = (
                        "local_receipt_conflict"
                        if any(receipt for _, receipt in copies)
                        else "local_receipt_missing"
                    )
                    return {
                        **proof,
                        "attempt_id": attempt_id,
                        "receipt_source": "database_fallback",
                        flag: True,
                    }
                resume_submission = True

            gate = ScriptGate()
            if (
                request.kind == "checkpoint"
                and request.operation == "submit"
                and not resume_submission
                and not recorded.get("run_id")
            ):
                gate = checkpoint_gate(
                    attempts, current, repair=bool(repair_script or adapter_source)
                )
                if gate.waiting_for:
                    return self._record_script_wait(ledger, current, gate)
            event_loop = asyncio.get_running_loop()

            observation_group = (
                ObservationGroup.checkpoint(
                    request.training_run, request.node_id, request.step, request.attempt
                )
                if request.kind == "checkpoint"
                else None
            )

            def validate_html(candidate: EvaluationHtml) -> dict:
                future = asyncio.run_coroutine_threadsafe(
                    self._checkpoint_report_validation(
                        session,
                        worker,
                        candidate,
                        step=request.step,
                        kind=request.kind,
                        run_id=recorded.get("run_id"),
                        observation_group=observation_group,
                    ),
                    event_loop,
                )
                try:
                    return future.result(timeout=180)
                except TimeoutError as error:
                    future.cancel()
                    raise InvalidEvaluationHtml(
                        "Eval sandbox browser validation timed out"
                    ) from error
                except Exception as error:
                    raise InvalidEvaluationHtml(str(error)[:300]) from error

            if request.operation == "inspect":

                async def copy_mounted(files: dict[str, str]) -> set[str]:
                    workspace = await self._workspace(session)
                    if isinstance(workspace, RemoteSandboxWorkspace):
                        return await asyncio.to_thread(
                            copy_report_assets, workspace, files
                        )
                    return set()

                def copy_assets(files: dict[str, str]) -> set[str]:
                    future = asyncio.run_coroutine_threadsafe(
                        copy_mounted(files), event_loop
                    )
                    try:
                        return future.result(timeout=65)
                    except Exception:
                        future.cancel()
                        return set()

                def offer_scores(metrics: dict) -> None:
                    session.comparison_candidates[attempt_id] = metrics
                    session.checkpoint_wakeup.set()

                def update_progress(receipt: dict) -> None:
                    candidate = receipt.pop("comparison_candidate", None)
                    ledger.record(attempt_id, receipt)
                    if candidate:
                        event_loop.call_soon_threadsafe(offer_scores, candidate)
                    if receipt.get("phase") == "waiting_report":
                        # A verified scorer releases every matching checkpoint
                        # before report generation finishes.
                        event_loop.call_soon_threadsafe(session.eval_wakeup.set)
                    if self._checkpoint_eval_changed:
                        event_loop.call_soon_threadsafe(
                            self._checkpoint_eval_changed, session.session_id, None
                        )

                claim = current_eval_claim.get()
                completion_notified = (
                    request.kind == "checkpoint"
                    and claim is not None
                    and claim[0] == attempt_id
                    and recorded.get("phase") == "submitted"
                    and await asyncio.to_thread(
                        ledger.has_managed_success_event, attempt_id
                    )
                )
                published = False
                try:
                    result = await _eval_sdk_call(
                        actor,
                        client,
                        lambda sdk: work.inspect(
                            sdk,
                            completion_notified=completion_notified,
                            status_changed=update_progress,
                            validate_html=validate_html,
                            copy_assets=copy_assets,
                            defer_report=defer_report,
                        ),
                        rejected=lambda receipt: (
                            receipt.get("http_status") == 401
                            or (receipt.get("platform_html_update_error") or {}).get(
                                "http_status"
                            )
                            == 401
                        ),
                    )
                    published = bool(result and result.get("phase") == "report_ready")
                finally:
                    if (
                        session.comparison_candidates.pop(attempt_id, None)
                        and not published
                    ):
                        for draft in session.comparison_drafts.values():
                            if attempt_id in draft.attempts:
                                draft.discarded = True
                if result:
                    ledger.record(attempt_id, result)
                if (
                    self._checkpoint_eval_changed
                    and request.kind in {"baseline", "test"}
                    and result.get("phase") in {"report_ready", "failed"}
                ):
                    self._checkpoint_eval_changed(session.session_id, session.context)
                return {**result, "attempt_id": attempt_id}

            if (
                managed_watch
                and not recorded.get("job_id")
                and not recorded.get("run_id")
            ):
                await asyncio.to_thread(
                    prepare_full_checkpoint_for_inference,
                    work.storage,
                    managed_watch,
                    request,
                )

            # A resumed Job can be posted again after reconciliation. Keep
            # the approved Init parameters and validate the original preflight.
            resuming_job = recorded.get("phase") == "creating_job"
            criteria = None
            if scoring_watch and (
                not resume_submission
                or (
                    resuming_job
                    and (
                        recorded.get("preflight")
                        or recorded.get("job_missing_since") is not None
                        or recorded.get("submission_failure", {}).get("delivery")
                        in {"not_sent", "capacity_rejected"}
                    )
                )
            ):
                _, criteria = await self._checkpoint_watch_with_criteria(
                    session, scoring_watch
                )
            baseline = criteria.get("baseline") if criteria else None
            preflight = recorded.get("preflight") if resuming_job else gate.preflight
            candidate = None
            if (
                scoring_watch
                and not gate.script
                and not resume_submission
                and repair_script is None
                and request.inference_mode == "local"
                and request.sample_data == scoring_watch["config"].get("sample_data")
                and request.rubric == scoring_watch["config"].get("rubric")
            ):
                candidate = await self._checkpoint_preflight(
                    session,
                    ledger,
                    scoring_watch,
                    criteria,
                    work.storage,
                    attempt=request.attempt,
                    previous_failure=str(repair_from["error"]) if repair_from else None,
                    allow_worker_reuse=allow_worker_reuse,
                    adapter_source=adapter_source,
                )
                if candidate and candidate["phase"] != "preflight_ready":
                    pending = {
                        k: candidate[k]
                        for k in (
                            "phase",
                            "reason",
                            "error",
                            "failure_category",
                            "validation_failures",
                            "generation_stops",
                            "repair_round",
                        )
                        if k in candidate
                    }
                    if isinstance(error := pending.get("error"), str):
                        pending["error"] = redact_failure_text(
                            session.sdk_secrets.mask_secrets_in_output(error)
                        )
                    pending["attempt_id"] = attempt_id
                    ledger.record(attempt_id, pending)
                    return pending
                if candidate and candidate.get("frozen"):
                    preflight = {
                        k: candidate[k]
                        for k in (
                            "frozen",
                            "script_sha256",
                            "ready_at",
                            "sample_count",
                            "sample_ids_sha256",
                            "dataset_sha256",
                            "probe_count",
                            "mock_scored",
                            "validation_failures",
                        )
                    }
                elif candidate:
                    binding = candidate["binding"]
                    preflight = {
                        **{
                            k: candidate[k]
                            for k in (
                                "script_sha256",
                                "ready_at",
                                "sample_count",
                                "probe_count",
                                "cli_count",
                                "validation_failures",
                            )
                        },
                        **{
                            k: binding[k]
                            for k in (
                                "generation",
                                "references_sha256",
                                "ranking_order",
                                "dataset_sha256",
                            )
                        },
                        "sample_ids_sha256": binding["expected_sample_ids_sha256"],
                        "prompt_sha256": digest(
                            json.dumps(
                                [binding["task_prompt"], binding["dataset_mapping"]],
                                sort_keys=True,
                            )
                        ),
                    }
                    if preview := candidate.get("preview_references_sha256"):
                        preflight["preview_references_sha256"] = preview
            rejected_scripts: dict[str, str] = {}

            async def submit(
                name: str, params: JsonObject, *, use_repair_script: bool = False
            ) -> JsonObject:
                claim = current_eval_claim.get()
                if claim and claim[0] == attempt_id:
                    return await dispatch(name, params, use_repair_script)
                generation = await _claim_eval_attempt(ledger, attempt_id, proof)
                if not generation:
                    session.eval_wakeup.set()
                    existing = ledger.terminal_receipt(attempt_id) or work.read()
                    return {
                        **(
                            existing
                            or {
                                "phase": "waiting_submission",
                                "reason": "evaluation_attempt_in_progress",
                                "next_action": (
                                    "Wait for Runtime. No confirmed Studio ID yet. "
                                    "Use sdk_query checkpoint_status for receipts. "
                                    "Do not scan shared storage or resubmit."
                                ),
                            }
                        ),
                        "attempt_id": attempt_id,
                    }
                token = current_eval_claim.set((attempt_id, generation))
                try:
                    return await dispatch(name, params, use_repair_script)
                finally:
                    current_eval_claim.reset(token)
                    await asyncio.to_thread(
                        ledger.release_attempt, attempt_id, generation
                    )

            async def dispatch(
                name: str, params: JsonObject, use_repair_script: bool
            ) -> JsonObject:
                if name != "submit_checkpoint":
                    raise PermissionError("Unexpected checkpoint agent operation")
                script = params.get("script_content")
                if script is not None and not isinstance(script, str):
                    raise ValueError("Invalid checkpoint evaluation script")
                if scoring_watch and await asyncio.to_thread(
                    ledger.mark_progress,
                    scoring_watch,
                    "submission",
                    request.step,
                    status="running",
                    attempt=request.attempt,
                ):
                    session.eval_wakeup.set()
                    if self._checkpoint_eval_changed:
                        self._checkpoint_eval_changed(session.session_id, None)
                try:
                    result = await _eval_sdk_call(
                        actor,
                        client,
                        lambda sdk: work.submit(
                            sdk,
                            script,
                            failed_script_sha256=failed_script_sha256,
                            use_repair_script=use_repair_script,
                            validate_html=validate_html,
                            require_sample_loader=True,
                            verified_script_sha256=gate.script,
                            verified_dataset_sha256=gate.dataset,
                            preflight=preflight,
                            init_baseline=baseline
                            if isinstance(baseline, dict)
                            else None,
                        ),
                        rejected=lambda receipt: (
                            not receipt.get("run_id")
                            and receipt.get("http_status") == 401
                            and receipt.get("stage") in {"token_exchange", "gpu_check"}
                        ),
                    )
                except InvalidEvaluationScript as error:
                    if (
                        str(error) == PREFLIGHT_VERSION_MISMATCH
                        and candidate
                        and scoring_watch
                        and criteria
                        and not request.frozen_reward
                        and not gate.script
                        and not recorded
                        and not resume_submission
                        and not has_submission_evidence(proof)
                        and await asyncio.to_thread(
                            reopen_unsubmitted_preflight,
                            self._conversation_root
                            / ".platform-eval"
                            / session.session_id
                            / "preflight",
                            scoring_watch,
                            criteria,
                            request.attempt,
                            candidate["script_sha256"],
                        )
                    ):
                        # The worker rejected its binding before any platform
                        # write. Keep the pilot and its lease identity in place.
                        session.preflights.pop(
                            preflight_key(scoring_watch, request.attempt), None
                        )
                        retrying = {
                            "preflight_reopened": True,
                            "phase": "waiting_submission",
                            "reason": "preflight_in_progress",
                            "attempt_id": attempt_id,
                        }
                        ledger.record(attempt_id, retrying)
                        session.eval_wakeup.set()
                        return retrying
                    if request.frozen_reward or gate.script or preflight:
                        failure: JsonObject = {
                            "phase": "failed",
                            "failure_category": "frozen_reward"
                            if request.frozen_reward
                            else "script_binding",
                            "error": str(error),
                        }
                        ledger.record(attempt_id, failure)
                        return failure
                    failure = validation_failure(
                        script or "", str(error), attempt_id, rejected_scripts
                    )
                    rejected_scripts[str(failure["failure_fingerprint"])] = str(error)
                    return failure
                result.update(attempt_id=attempt_id, worker_session_id=worker)
                ledger.record(attempt_id, result)
                return result

            if request.frozen_reward or resume_submission or gate.script:
                return await submit("submit_checkpoint", {})
            if candidate:
                return await submit(
                    "submit_checkpoint",
                    {"script_content": candidate["script"]},
                    use_repair_script=True,
                )

            if request.kind == "baseline":
                return {**recorded, "attempt_id": attempt_id}

            if repair_script is not None:
                return await submit(
                    "submit_checkpoint",
                    {"script_content": repair_script},
                    use_repair_script=True,
                )

            evidence = {
                **request.model_dump(exclude={"report_html"}),
                "worker_session_id": worker,
                "script_exists": await asyncio.to_thread(
                    work.restore_script, exclude_sha256=failed_script_sha256
                ),
            }
            if (
                repair_from is not None
                and evaluation_capacity_rejected(repair_from)
                and evidence["script_exists"]
            ):
                return await submit("submit_checkpoint", {})
            if repair_from is not None and not evidence["script_exists"]:
                evidence["previous_failure"] = str(repair_from["error"])[-4000:]
                evidence["previous_script"] = await asyncio.to_thread(
                    work.repair_source, str(repair_from.get("script_sha256") or "")
                )
            if not evidence["script_exists"]:
                identity, examples = await asyncio.to_thread(
                    source_sample_evidence,
                    work.storage,
                    request.sample_data,
                    init_baseline=baseline if isinstance(baseline, dict) else None,
                )
                evidence["dataset_identity"] = {
                    **identity,
                    "sample_ids_digest_algorithm": (
                        "SHA256(json.dumps(sorted(original_sample_ids), "
                        "ensure_ascii=False).encode('utf-8')), default JSON "
                        "separators. This identifies the ID set, not its order. "
                        "Sorting a copy for this check must not change sample "
                        "IDs or evaluation order."
                    ),
                }
                if criteria:
                    evidence["approved_comparison"] = criteria
                if examples:
                    evidence["dataset_examples"] = examples
            result = await self._stage_runner(
                session.session_id,
                "checkpoint_evaluation",
                evidence,
                session.context,
                submit,
                "checkpoint_evaluation",
                observation_group=observation_group,
            )
            if not result.get("attempt_id"):
                result = {**recorded, **result, "attempt_id": attempt_id}
                ledger.record(attempt_id, result)
            return result

    def _tool_specs(self, session: _PiSession) -> list[dict[str, Any]]:
        specs = self._business_tools.specs(sandbox=self._terminal_backend == "sandbox")
        if self._platform_sdk_enabled(session):
            migrated_tools = SDK_ATOMIC_TOOL_NAMES
            if self._terminal_backend == "os-sandbox":
                migrated_tools = migrated_tools - {"sandbox_terminal"}
            else:
                migrated_tools = migrated_tools | SDK_REMOTE_STORAGE_TOOL_NAMES
            if self._sdk_context_provider is not None:
                migrated_tools = migrated_tools | _SDK_DIRECT_SUBMISSION_TOOLS
            specs = [spec for spec in specs if spec["name"] not in migrated_tools]
        for name, (schema, description) in sdk_reads.TOOLS.items():
            if self._sdk_read_enabled(session, name):
                specs.append(
                    {
                        "name": name,
                        "description": description,
                        "input_schema": schema.model_json_schema(),
                    }
                )
        if self._echomind_sdk_tool_enabled(session, "get_available_gpu"):
            for spec in specs:
                if spec["name"] == "validate_workflow_dsl":
                    spec["input_schema"]["properties"]["include_gpu_products"] = {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Optional product hints alongside full validation. "
                            "Use only to compare alternatives, never to authorize "
                            "submission. Omit for CPU or a fixed GPU."
                        ),
                    }
            gpu_schema = ClusterPreflightRequest.model_json_schema()
            preparing = "set_preparation_plan" in (
                session.config.get("tool_allowlist") or ()
            )
            gpu_schema["properties"]["wait_for_available"]["default"] = not preparing
            behavior = (
                "Planning defaults to a snapshot. Continue planning even if empty. "
                if preparing
                else "Wait for capacity by default. "
            )
            specs.append(
                {
                    "name": "get_available_gpu",
                    "description": (
                        "Check available GPU products and Eval Jobs access on the "
                        "bound EchoMind cluster without submitting work. "
                        + behavior
                        + "Use purpose=workflow for Studio to skip Eval Jobs. "
                        "Skip this query for CPU or fixed GPU workflows. "
                        "Validate the DSL directly. For Eval Jobs omit purpose and "
                        "pass wait_for_available=true and use "
                        "the returned gpu list to choose gpu_product. Pass "
                        "wait_for_available=false for a snapshot only. Include the "
                        "full expected_cluster if known, otherwise omit it."
                    ),
                    "input_schema": gpu_schema,
                }
            )
        if self._checkpoint_eval_enabled(session):
            focused = self._read_cohort(session) == "focused"
            inspection = CheckpointEvalInspection.model_json_schema()["properties"]
            submit_fields = CheckpointEvalRequest.model_json_schema()["properties"]
            submit_fields.pop("frozen_reward", None)
            # In the combined tool, optional arguments may be omitted. A null
            # placeholder can be an extra field for a different operation.
            for field in submit_fields.values():
                match field.get("anyOf"):
                    case [schema, {"type": "null"}]:
                        field.pop("anyOf")
                        field.pop("default", None)
                        field.update(schema)
            watch_fields = CheckpointEvalWatch.model_json_schema()["properties"]
            for name in submit_fields.keys() - watch_fields.keys():
                submit_fields[name]["description"] = "Submit only. Omit for watch."
            submit_fields["recipe"]["description"] = (
                "Stable comparison ID (1-128 characters), e.g. pcb-val-iou50-v1. "
                "Put scoring instructions in rubric, not in recipe."
            )
            submit_fields["report_html"]["description"] = (
                "Omit for watch to reuse the project layout or built-in viewer. "
                "For a custom watch or submit, use verified evidence with "
                "static headings and empty data-eval slots such as "
                '<h2>Comparison</h2><div data-eval="comparison"></div>'
                '<div data-eval="scores"></div>. Use data-eval="metrics" '
                'for sample metrics, data-eval="aggregate.FIELD" once per '
                "verified total. Only class and data-eval are allowed, plus "
                "data-scale and data-lines on comparison. Never data-metrics. "
                "For numbered xyxy pixel boxes on a square image, set "
                'data-scale to the verified side length (e.g. data-scale="640"). '
                "No JavaScript, external links, "
                "sample values or scoring code. Frozen on the Watch and reused "
                "for every checkpoint, retry and published flywheel round."
            )
            submit_fields["checkpoint"]["description"] = (
                "Required for submit including kind=test. Use the selected "
                "checkpoint path. For LoRA keep the adapter in checkpoint and "
                "the verified merged weights in model_path."
            )
            submit_fields["gpu_product"]["description"] = (
                "Required for explicit Watch and local submit. Choose an Eval "
                "product from get_available_gpu before calling. Omit for retry."
            )
            submit_fields["step"]["description"] = (
                "Required for checkpoint submit. Limits retry_failed to one step."
            )
            submit_fields["scoring_script_path"]["description"] = (
                "Optional public_data/*.py repair for a failed checkpoint. "
                "For script_preflight supply load_references(samples) and "
                "score_predictions(samples, references, predictions). "
                "Use retry with its attempt_id or run_id. Omit for inspect, "
                "watch, new evaluations and frozen Reward."
            )
            specs.append(
                {
                    "name": "run_checkpoint_eval",
                    "description": (
                        (
                            "Evaluate a model. For saved evidence use "
                            "eval_inspect when available. "
                            if focused
                            else "Evaluate a model or inspect an existing attempt. "
                            "Supply the full expected_cluster if known. "
                            "inspect: give exactly one run_id or attempt_id. Omit "
                            "training_run and submit fields. "
                        )
                        + "For status only, read "
                        "sdk_query checkpoint_status. Do not retry an uncertain "
                        "submission. "
                        "retry: for a confirmed standard GT checkpoint failure give "
                        "its attempt_id or run_id and optionally scoring_script_path. "
                        "The host reuses saved inputs for the next attempt. "
                        "No separate script download is needed. "
                        "retry_failed: when asked to resubmit managed frozen Reward "
                        "evaluations, provide only training_run and optionally step. "
                        "Queues the next attempt for each latest confirmed failed run "
                        "with its original inputs. Never re-register watch or rebuild "
                        "sample_data for retries. Queued does not mean submitted. "
                        "submit: use node_id, training_run, checkpoint, recipe, "
                        "rubric and sample_data (approved file path, JSON/JSONL "
                        "samples or JSON with dataset_path). Put scorer invocation "
                        "and label source in rubric. For independent model_eval "
                        "use kind=test with its <project_id>:<Eval task ID>:<attempt>. "
                        "Verify the approved eval_data binding before test submission. "
                        "Never replace held-out test data with validation data. "
                        "For kind=checkpoint include the saved step. Local inference "
                        "requires model_path and gpu_product from get_available_gpu. "
                        "watch: before each managed Train attempt "
                        "(requires_checkpoint_watch=true). "
                        "Check sdk_query(context).executions[].checkpoint_watch. "
                        "For explicit mode (including standard GT) use the returned "
                        "training_run, directory, gpu_product, recipe and rubric "
                        "including label source and matching rules. "
                        "Standard GT Watch builds and probes its scoring adapter "
                        "at runtime. Reuse the verified rule. Do not write a "
                        "second adapter for Watch. scoring_script_path is for "
                        "confirmed retries only. "
                        "For scored Init with frozen Reward only, supply "
                        "training_node and directory (optional GPU override "
                        "and report_html for a task-specific display). "
                        "Runtime inherits the verified baseline and Eval binding. "
                        "For an explicit watch use "
                        "training_run=<project_id>:<Train task ID>:<attempt>. "
                        "For a single bound Eval with the approved file and no "
                        "custom mapping, omit training_node, node_id and sample_data. "
                        "Explicit watch fields include "
                        "training_node, node_id (Eval stage or bound task), directory, "
                        "recipe, rubric, sample_data and required gpu_product "
                        "from get_available_gpu. Runtime tracks "
                        "saved models and binds the Project's frozen Reward. "
                        "New Prepare baselines use Studio Init."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            **submit_fields,
                            "training_node": {
                                "type": "string",
                                "description": "Watch only. Approved Train task ID.",
                            },
                            "directory": {
                                "type": "string",
                                "description": "Watch only. Training output directory.",
                            },
                            "run_id": {
                                **inspection["run_id"]["anyOf"][0],
                                "description": "Eval run number for inspect or retry. "
                                "Omit attempt_id. Never use a Studio task ID.",
                            },
                            "attempt_id": {
                                **inspection["attempt_id"]["anyOf"][0],
                                "description": "For inspect or retry, copy id from "
                                "sdk_query checkpoint_status attempts. Omit run_id.",
                            },
                            "operation": {
                                "type": "string",
                                "description": (
                                    "For watch describe scoring in rubric. "
                                    "scoring_script_path is retry-only."
                                ),
                                "enum": [
                                    "submit",
                                    "inspect",
                                    "watch",
                                    "retry",
                                    "retry_failed",
                                ],
                            },
                        },
                        "additionalProperties": False,
                    },
                }
            )
        enabled = session.config.get("tool_allowlist") or ()
        if self._project_assets is not None and "get_project_assets" in enabled:
            specs.append(
                {
                    "name": "get_project_assets",
                    "description": (
                        "Read the active Project goal, approved input bindings, "
                        "verified baseline, frozen Reward and recent workflow results. "
                        "Refresh decision context to reconsider a hypothesis or plan."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                }
            )
        if self._plan_task_update is not None and "record_plan_task" in enabled:
            specs.append(
                {
                    "name": "record_plan_task",
                    "description": PlanTaskUpdate.__doc__,
                    "input_schema": PlanTaskUpdate.model_json_schema(),
                }
            )
        if self._graph_repair_handler is not None and GRAPH_REPAIR_PROPOSAL in (
            session.config.get("tool_allowlist") or ()
        ):
            specs.append(
                {
                    "name": GRAPH_REPAIR_PROPOSAL,
                    "description": GraphRepairRequest.__doc__,
                    "input_schema": GraphRepairRequest.model_json_schema(),
                }
            )
        if self._echo_chat_call is not None:
            specs += [
                {
                    "name": name,
                    "description": description,
                    "input_schema": model.model_json_schema(),
                }
                for name, (model, description) in CHAT_TOOLS.items()
                if name in (session.config.get("tool_allowlist") or ())
            ]
        if self._preparation_review is not None and session.user_input_enabled:
            specs += [
                {
                    "name": name,
                    "description": (model.__doc__ or "").strip(),
                    "input_schema": model.model_json_schema(),
                    "interactive": True,
                }
                for name, model in REWARD_REVIEW_TOOLS.items()
                if name in (session.config.get("tool_allowlist") or ())
            ]
        if self._preparation_call is not None:
            descriptions = {
                "set_preparation_plan": (
                    "Save a requested project plan for review. Execution requires "
                    "separate confirmation in the UI. Skip for data inspection, "
                    "feasibility advice or examples alone. Training plans require "
                    "a completed Studio Init in this conversation. Supply "
                    "training_method and observed route_evidence. Omit "
                    "baseline_run_id to use the verified Init by default. If "
                    "explicit, copy baseline_run_id from sdk_query(context), "
                    "never a placeholder or Studio task ID. "
                    "Nest goal, resources, stages, tasks, edges and constraints "
                    "under plan. "
                    "Keep entry_task_id at the top level. "
                    "Check row count, media layout and actual Init system message. "
                    "For baseline_predictions, bind the same system prompt in "
                    "SFT inputs before saving (system_prompt_field or messages). "
                    "Bind training_validation to the baseline_dataset_path "
                    "returned by sdk_query(context). "
                    "Select kinds from the Skill's workflow catalog. "
                    "Only for an explicit SFT then RL request, include the disabled "
                    "stage {id:rl_after_sft,kind:train,name:RL,enabled:false,"
                    "placeholder:true} with no tasks, plus plan.next_steps. "
                    "The first round only executes SFT and checkpoint selection. "
                    "Tasks use stage_id; edges connect stage IDs. entry_task_id "
                    "selects the first task with concrete resource inputs. "
                    "Runtime manages review versions."
                ),
                "set_iteration_plan": (
                    "Save the next plan in the same Project for user confirmation "
                    "after current work settles. For Train explicitly set top-level "
                    "training_method alongside plan and entry_task_id. After SFT "
                    "use rule_rl for a confirmed deterministic rule or rubric_rl "
                    "for an approved Reward. GRPO is the optimizer, never a "
                    "training_method value. Supply new task IDs and concrete "
                    "inputs. Prior plans, task receipts and artifacts are preserved. "
                    "For revised scope or data within this round, set "
                    "revise_current_round=true and replace all remaining work. "
                    "For a reviewed Reward fix before training submission, reuse "
                    "the original Init predictions and baseline_score receipt. "
                    "Keep the same Project, use revise_current_round=true and "
                    "fresh task IDs for remaining training and selection only. "
                    "A waiting, unsubmitted Train can be replaced after verification. "
                    "For Watch-only validation keep training_validation in inputs; "
                    "First check sdk_query(context).iteration and its next_action. "
                    "For verify_training_data_revision, replace the SFT train file "
                    "with a verified resource and keep validation fixed. "
                    "Do not rewrite a plan to retry an existing Studio task. "
                    "Use Dataset outputs of kind dataset with training_split=train "
                    "or val and link by task_id and output_name. Omit split_unit. "
                    "training_data.splits must match actual reader paths. "
                    "Only use group_fields for requested grouping, with "
                    "scalar business IDs, never image lists. "
                    "Use existing verified results as inputs where appropriate. "
                    "End the turn after presenting the saved plan; Runtime starts "
                    "its tasks only after the user confirms it in the UI."
                ),
            }
            specs += [
                {
                    "name": name,
                    "description": descriptions.get(
                        name,
                        "Update the Project preparation checklist.",
                    ),
                    "input_schema": model.model_json_schema(),
                }
                for name, model in PREPARATION_TOOLS.items()
                if session.config.get("tool_allowlist") is not None
                and self._tool_allowed(session, name)
            ]
        for spec in specs:
            if self._tracks_submission(session, spec["name"]):
                schema = spec["input_schema"]
                schema["properties"] = {
                    **schema["properties"],
                    "plan_task_id": {
                        "type": "string",
                        "description": "Approved Project task ID for planned work.",
                    },
                    "plan_attempt": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Authorized attempt (default 1).",
                    },
                }
        visible = [
            spec
            for spec in specs
            if self._tool_allowed(session, spec["name"])
            and (
                spec["name"] != GET_PROJECT_REWARD
                or GET_PROJECT_REWARD in (session.config.get("tool_allowlist") or ())
            )
        ]

        return (
            focused_reads.catalog(visible)
            if self._read_cohort(session) == "focused"
            else visible
        )

    def set_project_reward_reader(self, reader: ProjectRewardReader) -> None:
        self._business_tools.project_reward = reader

    def set_evaluation_reward_reader(
        self, reader: Callable[[str, RequestContext], Awaitable[JsonObject | None]]
    ) -> None:
        self._business_tools.evaluation_reward = reader

    def set_workflow_preparer(self, callback: Any) -> None:
        self._business_tools.set_workflow_preparer(callback)

    def set_runtime_resource_proposer(self, callback: RuntimeResourceProposer) -> None:
        self._business_tools.set_runtime_resource_proposer(callback)

    def _prepare_session_workspace(self, root: Path, *, create: bool) -> None:
        return _prepare_workspace(
            root,
            create=create,
            prepare_public_data=self._terminal_backend == "os-sandbox",
        )

    def _sandbox_for(self, session: _PiSession) -> _SandboxManager:
        return self._sandbox_manager(session.files)

    def _sandbox_manager(self, files: PiSessionFiles) -> _SandboxManager:
        if self._terminal_backend != "sandbox":
            return self._sandbox
        record = files.load_sandbox()
        if record:
            if record.get("sandbox_type") == "agent":
                return self._agent_sandbox
            return self._sandbox
        if self._use_custom_sandbox or isinstance(
            self._sandbox, FixedActorExecutionManager
        ):
            return self._sandbox
        return self._agent_sandbox

    async def _workspace(self, session: _PiSession) -> BaseWorkspace:
        if self._terminal_backend == "sandbox":
            return await self._sandbox_for(session).workspace(
                self._control_tool_context(session), session.files
            )
        if session.workspace is None:
            session.workspace = LocalWorkspace(working_dir=session.workspace_root)
        return session.workspace

    def _has_execution_workspace(self, session: _PiSession) -> bool:
        """False when a sandbox session never materialized its execution workspace."""
        if self._terminal_backend == "os-sandbox":
            return True
        manager = self._sandbox_for(session)
        if isinstance(manager, FixedActorExecutionManager):
            return (
                manager.recorded_workspace(session.session_id, session.files)
                is not None
            )
        record = session.files.load_sandbox()
        if isinstance(manager, AgentSandboxExecutionManager):
            return bool(record and record.get("workspace_ready"))
        return record is not None

    def _execution_workspace_root(self, session: _PiSession) -> str | None:
        if self._terminal_backend != "sandbox":
            return None
        manager = self._sandbox_for(session)
        live = manager.execution_workspace_path(session.session_id)
        if live is not None:
            return live
        if isinstance(manager, FixedActorExecutionManager):
            actor = manager.recorded_workspace(session.session_id, session.files)
            return actor.working_dir if actor is not None else None
        record = session.files.load_sandbox() or {}
        recorded = record.get("workspace_path")
        return recorded if isinstance(recorded, str) and recorded else None

    async def _pause_sandbox(self, session: _PiSession) -> None:
        if self._terminal_backend != "sandbox" or (
            self.sandbox_lifecycle and self.sandbox_lifecycle.closing
        ):
            return
        try:
            await self._sandbox_for(session).pause(
                self._control_tool_context(session), session.files
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Pi sandbox pause on close failed conversation_id=%s error=%s",
                session.session_id,
                type(exc).__name__,
            )

    def _prewarm_sandbox(self, session: _PiSession) -> None:
        """Prepare the execution plane while the model reads the first message."""
        if self._terminal_backend != "sandbox" or session.sandbox_prewarm_started:
            return
        manager = self._sandbox_for(session)
        context = self._control_tool_context(session)
        if isinstance(manager, AgentSandboxExecutionManager):
            manager.prewarm(
                context, session.files, prepare_sdk=self._platform_sdk_enabled(session)
            )
        else:
            manager.prewarm(context, session.files)
        session.sandbox_prewarm_started = True

    async def _discard_sandbox(self, session: _PiSession) -> None:
        """Delete a sandbox that failed before it became usable."""
        if self._terminal_backend != "sandbox":
            return
        try:
            await self._sandbox_for(session).delete(
                self._control_tool_context(session), session.files
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Pi sandbox cleanup on failure failed conversation_id=%s error=%s",
                session.session_id,
                type(exc).__name__,
            )

    async def _read_workflow(self, session: _PiSession) -> str | None:
        if not self._has_execution_workspace(session):
            # The sandbox execution plane holds the authoritative workflow file,
            # so until the container exists the staged DSL is what the control
            # plane has.
            staging = session.files.load_pending_sandbox_staging()
            dsl = staging.get("workflow_dsl") if staging is not None else None
            return dsl if isinstance(dsl, str) else None
        workspace = await self._workspace(session)
        try:
            return await asyncio.to_thread(
                read_workspace_text_file, workspace, _WORKFLOW_PATH.as_posix()
            )
        except WorkspaceFileNotFoundError:
            return None
        except ValueError as exc:
            raise OSError(str(exc)) from exc

    async def read_operation_activities(
        self,
        handle: SessionHandle,
        operation_ids: tuple[str, ...],
        context: RequestContext,
    ) -> dict[str, OperationActivity]:
        root = self._safe_conversation_dir(handle.session_id)
        files = PiSessionFiles(root)
        config = files.load_session()
        if (
            config.get("profile_id") is not None
            and config["profile_id"] != context.profile_id
        ):
            raise PermissionError("session belongs to another profile")
        ids = [
            value.removeprefix("subagent:")
            for value in operation_ids[:32]
            if value.startswith("subagent:")
        ]
        runtime = Path(
            os.getenv("PYROMIND_PI_RUNTIME")
            or Path(__file__).parents[2] / "pi-runtime" / "dist" / "index.js"
        )
        reader = runtime.with_name("read-operation-activity.js")
        if not ids or not reader.is_file():
            return {}
        process = await asyncio.create_subprocess_exec(
            "node",
            str(reader),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(
                    json.dumps({"workspace": str(root), "ids": ids}).encode()
                ),
                10,
            )
        except BaseException:
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        if process.returncode or len(stdout) > 3 * 1024 * 1024:
            return {}
        values = json.loads(stdout)
        return {
            "subagent:" + key: OperationActivity.model_validate(value)
            for key, value in values.items()
            if key in ids
        }

    async def read_workspace_text(
        self,
        handle: SessionHandle,
        path: str,
        context: RequestContext,
        *,
        max_bytes: int | None = None,
    ) -> str | None:
        session = self._sessions.get(handle.session_id)
        if session is None:
            session = self._restored_session(
                handle.session_id,
                context,
                None,
                require_api_key=False,
            )
        else:
            session = replace(session, context=context)
        return await self._read_session_workspace_text(
            session,
            path,
            max_bytes=max_bytes,
        )

    async def initialize_workspace_text(
        self,
        handle: SessionHandle,
        path: str,
        text: str,
        context: RequestContext,
    ) -> None:
        relative = Path(path)
        if (
            not relative.is_relative_to("public_data")
            or relative == Path("public_data")
            or ".." in relative.parts
            or "\\" in path
        ):
            raise ValueError("Workspace initialization requires a public_data file")
        session = replace(self._sessions[handle.session_id], context=context)
        workspace = await self._workspace(session)
        existing = await self._read_session_workspace_text(
            session,
            path,
            max_bytes=PLAN_DOCUMENT_MAX_BYTES
            if relative == Path(PLAN_PATH)
            else 1024 * 1024,
        )
        if existing is None:
            await asyncio.to_thread(_write_workspace_text, workspace, relative, text)

    def _recorded_workspace(
        self, conversation_id: str, context: RequestContext | None
    ) -> ActorWorkspace | AgentWorkspace | None:
        if self._terminal_backend != "sandbox":
            return None
        root = self._safe_conversation_dir(conversation_id)
        files = PiSessionFiles(root)
        if (files.load_sandbox() or {}).get("sandbox_type") == "agent":
            if context is None:
                return None
            tool = ToolExecutionContext(
                conversation_id=conversation_id,
                workspace_root=root,
                request_context=context,
                model_configuration={},
            )
            return self._agent_sandbox.recorded_workspace(tool, files)
        if isinstance(self._sandbox, FixedActorExecutionManager):
            return self._sandbox.recorded_workspace(conversation_id, files)
        return None

    def recorded_workflow_storage(
        self, conversation_id: str, *, context: RequestContext | None = None
    ) -> RecordedActorReplayReader | None:
        workspace = self._recorded_workspace(conversation_id, context)
        if workspace is None:
            return None
        return RecordedActorReplayReader(
            workspace, max_read_bytes=WORKFLOW_ARTIFACT_MAX_BYTES
        )

    def recorded_lineage_writer(
        self,
        conversation_id: str,
        project_id: str,
        *,
        context: RequestContext | None = None,
    ) -> MountedLineageWriter | None:
        workspace = self._recorded_workspace(conversation_id, context)
        if workspace is None:
            return None

        def execute(argv: list[str]) -> str:
            return workspace.checked_command(shlex.join(argv), timeout=120)

        return MountedLineageWriter(
            execute, workspace.storage_path, project_id, conversation_id
        )

    async def dataset_replay_reader(
        self,
        conversation_id: str,
        *,
        context: RequestContext | None = None,
        for_training: bool = False,
    ) -> RecordedActorReplayReader | None:
        session = self._sessions.get(conversation_id)
        if (
            session is not None
            and self._terminal_backend == "sandbox"
            and isinstance(self._sandbox_for(session), AgentSandboxExecutionManager)
            and (session.running or self._has_execution_workspace(session))
        ):
            agent = await self._agent_sandbox.workspace(
                self._control_tool_context(session), session.files
            )
            return RecordedActorReplayReader(agent)
        workspace = await asyncio.to_thread(
            self._recorded_workspace, conversation_id, context
        )
        if workspace is not None:
            if for_training and isinstance(workspace, AgentWorkspace):
                workspace.activity.touch()
            return RecordedActorReplayReader(workspace)
        if not for_training or context is None or self._terminal_backend != "sandbox":
            return None
        # An authorized training plan can restore a paused or recycled
        # execution workspace. History reads must remain passive.
        root = self._safe_conversation_dir(conversation_id)
        files = PiSessionFiles(root)
        manager = self._sandbox_manager(files)
        if isinstance(manager, FixedActorExecutionManager):
            return None
        if not (_auth_token(context) or context.platform_access_key):
            raise ValueError(
                "Sign in to verify training files in the conversation sandbox"
            )
        if isinstance(manager, SandboxExecutionManager) and not files.load_sandbox():
            return None
        config = await asyncio.to_thread(files.load_session)
        tool = ToolExecutionContext(
            conversation_id=conversation_id,
            workspace_root=root,
            request_context=context,
            model_configuration={},
            extra=dict(config.get("extra") or {}),
            resource_scope=config.get("resource_scope"),
            resource_reporter=self._resource_reporter,
        )
        mounted = await manager.workspace(tool, files)
        return RecordedActorReplayReader(mounted)

    async def development_storage_proxy(
        self, conversation_id: str
    ) -> StorageProxyConfig | None:
        if self._terminal_backend != "sandbox" or isinstance(
            self._sandbox, FixedActorExecutionManager
        ):
            return None
        root = self._safe_conversation_dir(conversation_id)
        record = await asyncio.to_thread(PiSessionFiles(root).load_sandbox)
        if (
            not record
            or record.get("sandbox_type") == "agent"
            or record.get("storage_host_path") != "/workspace"
        ):
            return None
        sandbox_id, mount = record.get("sandbox_id"), record.get("mount_path")
        if not isinstance(sandbox_id, str) or not isinstance(mount, str):
            return None
        try:
            return StorageProxyConfig(sandbox_id=sandbox_id, mount_root=mount)
        except ValueError:
            return None

    async def read_persisted_workspace_text(
        self,
        handle: SessionHandle,
        path: str,
        context: RequestContext,
        *,
        max_bytes: int | None = None,
    ) -> str | None:
        if self._terminal_backend != "sandbox":
            return await self.read_workspace_text(
                handle, path, context, max_bytes=max_bytes
            )
        root = self._safe_conversation_dir(handle.session_id)
        config = PiSessionFiles(root).load_session()
        extra = config.get("extra")
        return await self._read_stored_workspace_text(
            handle.session_id,
            extra if isinstance(extra, dict) else {},
            context,
            path,
            max_bytes,
            timeout=3,
        )

    async def _read_plan_mount(
        self,
        session: _PiSession,
        workspace: AgentWorkspace,
        *,
        max_bytes: int,
        timeout: float,
    ) -> str | None:
        reader = RecordedActorReplayReader(
            workspace, max_read_bytes=max_bytes, timeout=timeout
        )
        started = time.monotonic()
        try:
            data = await asyncio.to_thread(
                reader.read_mounted_file,
                str(PurePosixPath(workspace.working_dir) / PLAN_PATH),
            )
        except EvaluationStorageMissingError:
            data = None
        tool = self._control_tool_context(session)
        if self._agent_sandbox.recorded_workspace(tool, session.files) is not workspace:
            raise EvaluationStorageUnavailableError("Workflow plan mount changed.")
        logger.info(
            "plan.read source=mount elapsed_ms=%.1f",
            (time.monotonic() - started) * 1000,
        )
        return data.decode("utf-8") if data is not None else None

    async def _read_session_workspace_text(
        self,
        session: _PiSession,
        path: str,
        *,
        max_bytes: int | None = None,
    ) -> str | None:
        if (
            self._terminal_backend == "sandbox"
            and path == PLAN_PATH
            and isinstance(self._sandbox_for(session), AgentSandboxExecutionManager)
        ):
            # Read the writer's mount without starting a sandbox or caching a
            # ledger across calls. A detached or re-keyed session uses Storage.
            tool = self._control_tool_context(session)
            workspace = self._agent_sandbox.recorded_workspace(tool, session.files)
            if workspace is not None:
                try:
                    value = await self._read_plan_mount(
                        session,
                        workspace,
                        max_bytes=max_bytes if max_bytes is not None else 1024 * 1024,
                        timeout=3,
                    )
                    if value is not None:
                        return value
                except (
                    EvaluationStorageUnavailableError,
                    binascii.Error,
                    UnicodeDecodeError,
                ):
                    logger.info("plan.read source=mount fallback=storage")
        if self._terminal_backend == "sandbox" and (
            isinstance(self._sandbox_for(session), FixedActorExecutionManager)
            or not self._has_execution_workspace(session)
            or (
                PurePosixPath(path) == PurePosixPath(PLAN_PATH)
                and (session.context.cookie or session.context.authorization)
            )
        ):
            return await self._read_stored_workspace_text(
                session.session_id, session.extra, session.context, path, max_bytes
            )
        workspace = await self._workspace(session)
        try:
            return await asyncio.to_thread(
                read_workspace_text_file,
                workspace,
                path,
                max_bytes=max_bytes,
            )
        except WorkspaceFileNotFoundError:
            if self._terminal_backend == "sandbox":
                return await self._read_stored_workspace_text(
                    session.session_id, session.extra, session.context, path, max_bytes
                )
            return None
        except ValueError as exc:
            raise OSError(str(exc)) from exc

    async def _resolve_validation_arguments(
        self,
        session: _PiSession,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        if self._terminal_backend != "sandbox" or tool_name != "validate_workflow_dsl":
            return arguments
        if arguments.get("dsl") is not None:
            return arguments
        dsl_path = arguments.get("dsl_path")
        if dsl_path is not None and not isinstance(dsl_path, str):
            return arguments
        path = dsl_path or _WORKFLOW_PATH.as_posix()
        try:
            dsl = await self._read_session_workspace_text(
                session,
                path,
                max_bytes=_MAX_WORKFLOW_DSL_BYTES,
            )
        except (OSError, ProductRuntimeError, ValueError):
            return arguments
        if dsl is None:
            return arguments
        resolved = arguments.copy()
        resolved.pop("dsl_path", None)
        resolved["dsl"] = dsl
        return resolved

    async def _read_stored_workspace_text(
        self,
        session_id: str,
        extra: dict[str, Any],
        context: RequestContext,
        path: str,
        max_bytes: int | None,
        *,
        timeout: float = 30,
    ) -> str | None:
        """Mounted workspace files survive the container's lifecycle in Storage."""
        relative = PurePosixPath(path)
        if relative.is_absolute() or ".." in relative.parts or "\\" in path:
            raise ValueError("Path must stay inside the conversation workspace")
        files = PiSessionFiles(self._safe_conversation_dir(session_id))
        manager = self._sandbox_manager(files)
        if isinstance(manager, FixedActorExecutionManager):
            workspace = manager.recorded_workspace(session_id, files)
            if workspace is None:
                return None
            reader = RecordedActorReplayReader(
                workspace,
                max_read_bytes=max_bytes if max_bytes is not None else 2 * 1024 * 1024,
                timeout=timeout,
            )
            try:
                body = await asyncio.to_thread(
                    reader.read_mounted_file,
                    str(PurePosixPath(workspace.working_dir) / relative),
                )
                return body.decode("utf-8")
            except EvaluationStorageMissingError:
                return None
            except EvaluationStorageUnavailableError as exc:
                raise ProductRuntimeError("harness_operation_failed", str(exc)) from exc
        if not context.cookie and not context.authorization:
            return None
        base_url = (
            extra.get("storage_base_url")
            or extra.get("storage_api_base_url")
            or _default_storage_base_url()
        )
        try:
            body = await asyncio.to_thread(
                download_file_from_pyromind,
                storage_path=f"{PYROMIND_AGENT_STORAGE_ROOT}/{session_id}/{relative.as_posix()}",
                storage_base_url=base_url,
                headers=_forward_headers(context, include_cookie=True),
                timeout=timeout,
                max_bytes=max_bytes if max_bytes is not None else 2 * 1024 * 1024,
            )
            return body.decode("utf-8")
        except StorageFileNotFoundError:
            return None
        except StorageReadError as exc:
            raise ProductRuntimeError(
                "harness_operation_failed",
                f"Stored workspace file is unavailable: {exc}; check access and retry.",
            ) from exc
        except Exception as exc:
            raise ProductRuntimeError(
                "harness_operation_failed",
                "Stored workspace file is unavailable; check access and retry.",
            ) from exc

    async def _write_workflow(self, session: _PiSession, dsl: str) -> None:
        if self._stage_pending_workflow(session, dsl):
            return
        workspace = await self._workspace(session)
        await asyncio.to_thread(_write_workspace_text, workspace, _WORKFLOW_PATH, dsl)

    async def _delete_workflow(self, session: _PiSession) -> None:
        if self._stage_pending_workflow(session, ""):
            return
        workspace = await self._workspace(session)
        await asyncio.to_thread(_delete_workspace_file, workspace, _WORKFLOW_PATH)

    def _stage_pending_workflow(self, session: _PiSession, dsl: str) -> bool:
        """Park a workflow file change until the sandbox container exists.

        The container is created on the first tool that touches the execution
        workspace, so staging a canvas must not materialize one; the sandbox
        runtime replays the staged DSL once the container is created.
        """
        if self._terminal_backend != "sandbox" or self._has_execution_workspace(
            session
        ):
            return False
        staging = session.files.load_pending_sandbox_staging() or {}
        source_id = staging.get("source_conversation_id")
        session.files.save_pending_sandbox_staging(
            source_conversation_id=source_id if isinstance(source_id, str) else None,
            workflow_dsl=dsl,
        )
        return True

    async def describe(self) -> tuple[str, HarnessCapabilities]:
        return "pi", PI_CAPABILITIES

    async def create_session(
        self, spec: SessionSpec, context: RequestContext
    ) -> SessionHandle:
        root = Path(os.path.abspath(spec.workspace_root))
        expected = self._conversation_root / spec.conversation_id
        if root != expected:
            raise ValueError(
                "Pi SessionSpec.workspace_root must be the conversation directory"
            )
        session: _PiSession | None = None
        try:
            self._prepare_session_workspace(root, create=True)
            if self._terminal_backend == "os-sandbox":
                self._apply_quota(root, spec.conversation_id)
            _prepare_pi_runtime_directories(root)
            files = PiSessionFiles(root)
            config = _session_config(spec)
            api_key = _api_key(spec.model_configuration)
            files.initialize(config)
            session = _PiSession(
                spec.conversation_id,
                root,
                files,
                config,
                context,
                model_configuration={
                    **spec.model_configuration,
                    "base_url": config["model"].get("base_url"),
                    "api_key": api_key,
                },
                extra=dict(spec.extra),
                user_input_enabled=spec.user_input_enabled,
            )
            await self._register(session)
            workflow_event_id = None
            if spec.workflow_xyflow is not None:
                workflow_event_id = await self._stage_xyflow(
                    session, dict(spec.workflow_xyflow)
                )
            await self._start_runner(session, api_key)
            if workflow_event_id is not None:
                await self._append_workflow_context(session, workflow_event_id)
            session.queue.put_nowait(_history_synced(session.session_id))
            if spec.initial_message:
                await self._prompt(
                    session, uuid4().hex, _runner_content(spec.initial_message)
                )
            return self._handle(session)
        except Exception:
            if session is not None:
                await self._remove(session.session_id)
                try:
                    if session.runner is not None:
                        await session.runner.close()
                finally:
                    await self._discard_sandbox(session)
                    _remove_created_workspace(root, self._conversation_root)
            else:
                _remove_created_workspace(root, self._conversation_root)
            raise

    def can_recover_on_read(self, context: RequestContext) -> bool:
        return self._terminal_backend != "sandbox" or bool(
            _auth_token(context) or context.platform_access_key
        )

    def refresh_execution_context(
        self, handle: SessionHandle, context: RequestContext
    ) -> None:
        session = self._sessions.get(handle.session_id)
        if (
            session
            and session.context.user_id == context.user_id
            and session.context.profile_id == context.profile_id
            and _auth_token(context)
        ):
            session.context = replace(
                session.context,
                authorization=context.authorization,
                cookie=context.cookie,
                platform_access_key=None,
                x_cluster=context.x_cluster or session.context.x_cluster,
            )

    async def attach_session(
        self,
        conversation_id: str,
        context: RequestContext,
        recovery: AttachRecovery | None = None,
    ) -> SessionHandle:
        existing = self._sessions.get(conversation_id)
        if existing is not None:
            existing.context = context
            return self._handle(existing)
        session = self._restored_session(conversation_id, context, recovery)
        await self._register(session)
        try:
            await self._recover_inflight(session)
            await self._start_runner(
                session,
                session.model_configuration["api_key"],
                defer_automatic_turns=bool(recovery and recovery.defer_automatic_turns),
            )
            if self._has_execution_workspace(session):
                self._prewarm_sandbox(session)
            session.queue.put_nowait(_history_synced(conversation_id))
            return self._handle(session)
        except Exception:
            await self._remove(conversation_id)
            try:
                if session.runner is not None:
                    await session.runner.close()
            finally:
                if isinstance(self._sandbox_for(session), AgentSandboxExecutionManager):
                    await self._pause_sandbox(session)
                else:
                    await self._discard_sandbox(session)
            raise

    async def session_context_usage(self, conversation_id: str) -> ContextUsage | None:
        # Older logs predate live context measurements. Never use cumulative cost
        # counters or a pre-compaction assistant message as the current context.
        def read() -> ContextUsage | None:
            files = PiSessionFiles(self._safe_conversation_dir(conversation_id))
            if files.directory.is_symlink() or files.session_path.is_symlink():
                return None
            saved = files.load_session()
            config = saved.get("model")
            window = config.get("context_window") if isinstance(config, dict) else None
            if type(window) is not int or window < 1:
                return None
            tokens = None
            log = (
                files.directory / "main-session.jsonl"
                if saved.get("session_relay")
                else files.session_log_path
            )
            if log.is_file() and not log.is_symlink():
                with log.open("rb") as stream:
                    offset = max(0, stream.seek(0, 2) - 262144)
                    stream.seek(offset)
                    lines = stream.read(262144).splitlines()
                for line in reversed(lines[1 if offset else 0 :]):
                    entry = json.loads(line)
                    if entry.get("type") == "compaction":
                        break
                    msg = entry.get("message") or {}
                    if msg.get("role") != "assistant" or msg.get("stopReason") in {
                        "error",
                        "aborted",
                    }:
                        continue
                    value = (msg.get("usage") or {}).get("totalTokens")
                    if type(value) is int and value > 0:
                        tokens = value
                    break
            return ContextUsage(context_window=window, tokens=tokens)

        try:
            return await asyncio.to_thread(read)
        except (OSError, ValueError, AttributeError, RuntimeError):
            return None

    def session_model(self, conversation_id: str) -> SessionModel:
        files = PiSessionFiles(self._safe_conversation_dir(conversation_id))
        config = files.load_session()
        model = config["model"]
        return SessionModel(
            model=(
                model["id"]
                if model.get("base_url") or model.get("provider") in (None, "openai")
                else f"{model['provider']}/{model['id']}"
            ),
            base_url=model.get("base_url") or "",
            managed=_uses_gateway_keys(config),
            key_ref=config.get("key_ref"),
            key_owner=config.get("key_owner"),
            model_revision=config.get("model_revision"),
            api=model.get("api"),
            thinking_level=model.get("thinking_level"),
            context_window=model.get("context_window"),
        )

    async def session_model_id(self, conversation_id: str) -> str | None:
        session = self._sessions.get(conversation_id)
        if session is None:
            files = PiSessionFiles(self._safe_conversation_dir(conversation_id))
            config = await asyncio.to_thread(files.load_session)
        else:
            config = session.config
        model = config.get("model")
        if not isinstance(model, dict) or not isinstance(model.get("id"), str):
            return None
        provider = model.get("provider")
        return f"{provider}/{model['id']}" if provider else model["id"]

    async def update_session_policy(
        self,
        handle: SessionHandle,
        policy: SessionPolicy,
        context: RequestContext,
    ) -> None:
        conversation_id = handle.session_id
        session = self._sessions.get(conversation_id)
        if session is None:
            root = self._safe_conversation_dir(conversation_id)
            files = PiSessionFiles(root)
            config = files.load_session()
        else:
            if session.context.user_id != context.user_id:
                raise PermissionError("conversation does not belong to current user")
            files = session.files
            config = dict(session.config)
        updated = {
            **config,
            "tool_allowlist": policy.tool_allowlist,
            "skill_allowlist": policy.skill_allowlist,
        }
        # Refresh existing paired sessions only. A single history has no
        # corresponding dialogue transcript to resume after a policy update.
        if config.get("session_relay") is not None and policy.session_relay:
            updated["session_relay"] = policy.session_relay.model_dump(mode="json")
        for name in (
            "resource_scope",
            "product_instructions",
            "replace_default_prompt",
            "command_allowlist",
            "delegated_roles",
        ):
            value = getattr(policy, name)
            if value is not None:
                updated[name] = value
        if updated == config:
            return
        files.save_session(updated)
        if session is not None:
            session.config = updated
            session.runner_restart_pending = session.runner is not None

    def _restored_session(
        self,
        conversation_id: str,
        context: RequestContext,
        recovery: AttachRecovery | None,
        *,
        require_api_key: bool = True,
    ) -> _PiSession:
        root = self._safe_conversation_dir(conversation_id)
        self._prepare_session_workspace(root, create=False)
        _prepare_pi_runtime_directories(root)
        files = PiSessionFiles(root)
        config = files.load_session()
        if (
            require_api_key
            and not config.get("managed_gateway")
            and config.get("profile_id") not in {"echomind", "echomind-chat"}
            and (base_url := os.getenv("LLM_BASE_URL"))
        ):
            model = config["model"]
            model["base_url"] = base_url
            model["provider"], model["id"] = _resolve_model(model["id"], base_url)
        files.ensure_session_log()
        return _PiSession(
            conversation_id,
            root,
            files,
            config,
            context,
            model_configuration=_restored_model_configuration(
                config,
                require_api_key=require_api_key,
            ),
            extra=dict(config.get("extra") or {}),
            active_external_tasks=_restore_active_external_tasks(root),
            user_input_enabled=bool(config.get("user_input_enabled")),
            attach_recovery=recovery,
        )

    async def send(
        self, handle: SessionHandle, command: ProductCommand, context: RequestContext
    ) -> JsonObject:
        session = self._session(handle.session_id)
        session.context = context
        if isinstance(command, UserMessageCommand):
            try:
                return await self._send_user_message(session, command)
            except PiRunnerError as exc:
                if exc.code == "input_pending":
                    raise ProductRuntimeError("input_pending", str(exc)) from exc
                if exc.code == "conversation_busy" or (
                    exc.code == "request_failed"
                    and str(exc) == "request_failed: Pi agent is already running"
                ):
                    raise ProductRuntimeError(
                        "conversation_busy",
                        "Conversation is busy. Retry after the current turn.",
                    ) from exc
                raise
        if isinstance(command, CancelCommand):
            if handle.adapter_delivers_delegated_results or self._queues_messages(
                session
            ):
                self._suspend_inputs(session)
            self._business_tools.cancel(session.session_id)
            self._cancel_permissions(session, "Cancelled by user")
            runner_cancel_error = None
            if session.runner is not None and session.runner.running:
                try:
                    await session.runner.request("cancel", {})
                except Exception as exc:
                    runner_cancel_error = type(exc).__name__
            self._interrupt_session_inputs(session)
            stop_results = []
            session.active_external_tasks.update(
                _restore_active_external_tasks(session.workspace_root)
            )
            for task_id in tuple(session.active_external_tasks):
                stop_result = await self._business_tools.stop_platform_task(
                    task_id, await self._tool_context(session)
                )
                stop_results.append(stop_result)
                details = stop_result.get("details")
                status = (
                    _confirmed_stop_status(details)
                    if not stop_result.get("is_error") and isinstance(details, dict)
                    else None
                )
                if status is not None:
                    self._emit_external_task_stopped(session, task_id, status=status)
                    session.active_external_tasks.pop(task_id, None)
            return {
                "cancelled": runner_cancel_error is None,
                "runner_error": runner_cancel_error,
                "external_tasks": stop_results,
            }
        if isinstance(command, PermissionResponseCommand):
            pending = session.pending_permission
            if pending is None or pending.permission_id != command.permission_id:
                raise ValueError(f"permission is not pending: {command.permission_id}")
            if not pending.future.done():
                pending.future.set_result(
                    (command.decision == "allow_once", command.reason)
                )
            return {"resolved": True}
        if isinstance(command, InputResponseCommand):
            return await self._respond_to_input(session, command)
        if isinstance(command, RollbackWorkflowCommand):
            raise TypeError("workflow rollback is orchestrated by ConversationRuntime")
        raise TypeError(f"unsupported command: {type(command).__name__}")

    async def _send_user_message(
        self, session: _PiSession, command: UserMessageCommand
    ) -> JsonObject:
        if not session.user_input_enabled:
            if command.workflow_xyflow is not None:
                await self._sync_xyflow(session, dict(command.workflow_xyflow))
            await self._ensure_runner(session)
            return await self._prompt(
                session,
                command.command_id,
                _runner_content(command.content),
                immediate=command.immediate,
            )
        async with session.message_lock:
            if session.pending_user_inputs.keys() - session.delegated_input_ids:
                raise ProductRuntimeError(
                    "input_pending", "Answer or cancel the pending question first."
                )
            await self._ensure_runner(session)
            assert session.runner is not None
            runner = session.runner
            prepared = False
            accepted = False
            content = _runner_content(command.content)
            try:
                if session.user_input_enabled:
                    prepared = True
                    await runner.request(
                        "prompt.prepare",
                        {"run_id": command.command_id, "content": content},
                    )
                if command.workflow_xyflow is not None:
                    await self._sync_xyflow(session, dict(command.workflow_xyflow))
                result = await self._prompt(
                    session, command.command_id, content, immediate=command.immediate
                )
                accepted = True
                if session.attach_recovery is not None:
                    session.attach_recovery = session.attach_recovery.model_copy(
                        update={"automatic_turns_suspended": False}
                    )
                return result
            finally:
                if prepared and not accepted and runner.running:
                    await runner.request(
                        "prompt.cancel", {"run_id": command.command_id}
                    )

    async def _respond_to_input(
        self, session: _PiSession, command: InputResponseCommand
    ) -> JsonObject:
        future = session.pending_user_inputs.get(command.request_id)
        if future is None or future.done():
            raise ValueError(f"input request is not waiting: {command.request_id}")
        if (
            command.status == "cancelled"
            and command.request_id in session.delegated_input_ids
        ):
            self._resolve_input_wait(
                session, command.request_id, {"status": "cancelled"}
            )
            return {"resolved": True}
        if command.status == "cancelled":
            self._suspend_inputs(session)
            await self._ensure_runner(session)
            assert session.runner is not None
            # Runtime persists the resolution and suspension policy first. Prevent
            # new scheduling and abort this Agent run; submitted platform tasks remain.
            result = await session.runner.request("run.suspend", {})
            self._resolve_input_wait(
                session, command.request_id, {"status": "cancelled"}
            )
            return result if isinstance(result, dict) else {"suspended": True}
        future.set_result(
            {
                "status": "answered",
                "answers": [
                    answer.model_dump(mode="json") for answer in command.answers
                ],
            }
        )
        return {"resolved": True}

    def _resolve_input_wait(
        self, session: _PiSession, request_id: str, outcome: dict[str, Any]
    ) -> None:
        future = session.pending_user_inputs.pop(request_id, None)
        if future is not None and not future.done():
            future.set_result(outcome)

    @staticmethod
    def _suspend_inputs(session: _PiSession) -> None:
        previous = session.attach_recovery or AttachRecovery()
        session.attach_recovery = previous.model_copy(
            update={"automatic_turns_suspended": True}
        )

    def _end_input_wait(
        self, session: _PiSession, request_id: str, *, cancelled: bool = False
    ) -> None:
        if request_id not in session.pending_user_inputs:
            return
        if request_id not in session.delegated_input_ids:
            self._suspend_inputs(session)
        call = session.input_calls.get(request_id)
        run_id = call[0] if call is not None else None
        outcome = "cancelled" if cancelled else "interrupted"
        self._resolve_input_wait(session, request_id, {"status": outcome})
        session.queue.put_nowait(
            HarnessEvent(
                session_id=session.session_id,
                run_id=run_id,
                type="input.resolved",
                payload={
                    "request_id": request_id,
                    "outcome": outcome,
                    "reason": "The execution ended while waiting for an answer.",
                },
                source_event_id=f"input:{request_id}:resolution",
            )
        )

    def _interrupt_session_inputs(self, session: _PiSession) -> None:
        """Close every live input wait as interrupted and record the outcome.

        The resolutions share the request identity with the product-store
        records, so the event log keeps exactly one durable resolution even
        when the runtime later coordinates the same leftovers.
        """
        session.preparing_input_requests.clear()
        for request_id in tuple(session.pending_user_inputs):
            self._end_input_wait(session, request_id)

    async def _handle_prepared_input(
        self, session: _PiSession, params: dict[str, Any]
    ) -> dict[str, Any]:
        tool_name, arguments = params.get("preparation_tool"), params.get("arguments")
        request_id, call_id = params.get("request_id"), params.get("tool_call_id")
        if (
            not session.user_input_enabled
            or self._preparation_review is None
            or not isinstance(tool_name, str)
            or tool_name not in REWARD_REVIEW_TOOLS
            or not self._tool_allowed(session, tool_name)
        ):
            raise PermissionError("preparation review tool is not enabled")
        if (
            not isinstance(arguments, dict)
            or not isinstance(request_id, str)
            or not request_id
            or not isinstance(call_id, str)
            or not call_id
            or request_id in session.preparing_input_requests
            or request_id in session.pending_user_inputs
        ):
            raise ValueError("invalid preparation review request")
        session.preparing_input_requests.add(request_id)
        try:
            result = await self._preparation_review(
                session.session_id, tool_name, arguments, request_id, session.context
            )
            if request_id not in session.preparing_input_requests:
                return {"status": "cancelled"}
        finally:
            session.preparing_input_requests.discard(request_id)
        if result.request is None:
            return {"status": "approved", **result.accepted_result}
        outcome = await self._handle_input_request(
            session,
            {
                "request_id": request_id,
                "tool_call_id": call_id,
                **result.request.model_dump(mode="json"),
            },
            host_prepared=True,
        )
        if result.accept_option_id and any(
            answer.get("option_id") == result.accept_option_id
            for answer in outcome.get("answers", [])
        ):
            return {"status": "approved", **result.accepted_result}
        return outcome

    async def _handle_input_request(
        self,
        session: _PiSession,
        params: dict[str, Any],
        *,
        host_prepared: bool = False,
    ) -> dict[str, Any]:
        request_id = params.get("request_id")
        tool_call_id = params.get("tool_call_id")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("input request_id must be a non-empty string")
        if not isinstance(tool_call_id, str) or not tool_call_id:
            raise ValueError("input tool_call_id must be a non-empty string")
        if not session.user_input_enabled:
            raise ValueError("user input is not enabled for this session")
        task_run_id = None
        if "delegated" in params:
            origin = params["delegated"]
            role = origin.get("role") if isinstance(origin, dict) else None
            if not isinstance(origin, dict):
                raise PermissionError("invalid child question origin")
            definition = next(
                (
                    item
                    for item in self._delegated_definitions(session)
                    if item["name"] == role
                ),
                None,
            )
            address = TaskOrigin.model_validate(origin.get("origin", {}))
            if (
                not definition
                or "ask_user" not in definition["tools"]
                or address.type != "subagent"
                or not self._tool_allowed(session, "subagent")
            ):
                raise PermissionError("child question is not authorized")
            task_run_id = address.subagent_id
        request = UserInputRequest.model_validate(
            {
                key: params[key]
                for key in ("questions", "checkpoint", "presentation")
                if key in params and (key != "checkpoint" or task_run_id is None)
            }
        )
        if not host_prepared and (
            len(request.questions) > 3
            or any(
                q.review_fields
                or q.evidence
                or q.submit_if_all
                or q.review_revision
                or q.overall_score is not None
                for q in request.questions
            )
        ):
            raise ValueError("Use ordinary questions for ask_user")

        if request_id in session.pending_user_inputs:
            raise ValueError(f"input request already waiting: {request_id}")
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        session.pending_user_inputs[request_id] = future
        inflight = session.files.load_inflight() or {}
        run_id = inflight.get("run_id") if task_run_id is None else None
        if task_run_id is not None:
            session.delegated_input_ids.add(request_id)
        session.input_calls[request_id] = (
            run_id if isinstance(run_id, str) else None,
            tool_call_id,
        )
        session.queue.put_nowait(
            HarnessEvent(
                event_id=f"input:{request_id}:requested",
                session_id=session.session_id,
                type="input.requested",
                run_id=run_id if isinstance(run_id, str) and run_id else None,
                payload={
                    "request_id": request_id,
                    "operation_id": tool_call_id,
                    **request.model_dump(mode="json"),
                    **({"task_run_id": task_run_id} if task_run_id is not None else {}),
                },
            )
        )
        try:
            return await future
        finally:
            session.pending_user_inputs.pop(request_id, None)
            session.input_calls.pop(request_id, None)
            session.delegated_input_ids.discard(request_id)

    async def fork(
        self,
        handle: SessionHandle,
        spec: ForkSpec,
        checkpoint: ProductCheckpoint,
        context: RequestContext,
    ) -> SessionHandle:
        source = self._session(handle.session_id)
        if source.running or source.pending_permission is not None:
            raise ValueError("Pi source conversation is busy")
        leaf_id = source.files.load_checkpoint_index().get(checkpoint.event_id)
        if not leaf_id:
            raise ValueError("Pi checkpoint entry is unavailable")
        target_root = (self._conversation_root / spec.target_conversation_id).resolve()
        if target_root.parent != self._conversation_root:
            raise ValueError("unsafe Pi fork target")
        sandbox_fork = self._terminal_backend == "sandbox"
        if sandbox_fork:
            self._prepare_session_workspace(target_root, create=True)
        else:
            _copy_public_data_for_fork(source.workspace_root, target_root)
        target: _PiSession | None = None
        try:
            checkpoint_dsl = checkpoint.workflow.dsl
            if not sandbox_fork:
                target_workflow = target_root / _WORKFLOW_PATH
                if checkpoint_dsl.strip():
                    _atomic_text(target_workflow, checkpoint_dsl)
                else:
                    target_workflow.unlink(missing_ok=True)
            _prepare_pi_runtime_directories(target_root)
            if not sandbox_fork:
                self._apply_quota(target_root, spec.target_conversation_id)
            target_files = PiSessionFiles(target_root)
            target_config = {
                **source.config,
                "session_id": spec.target_conversation_id,
            }
            target_config.pop("resource_scope", None)
            target_files.initialize(target_config)
            if sandbox_fork:
                target_files.save_pending_sandbox_staging(
                    source_conversation_id=(
                        source.session_id
                        if self._has_execution_workspace(source)
                        else None
                    ),
                    workflow_dsl=checkpoint_dsl,
                )
            _copy_business_tool_outputs_for_fork(source.files, target_files)
            await self._ensure_runner(source)
            assert source.runner is not None
            branch = await source.runner.request(
                "fork",
                {
                    "leaf_id": leaf_id,
                    "target_session_dir": str(target_files.directory),
                    "target_cwd": str(target_root),
                },
            )
            if not isinstance(branch, dict) or not isinstance(
                branch.get("session_path"), str
            ):
                raise RuntimeError("Pi runner did not return a branched session")
            generated = Path(branch["session_path"]).resolve()
            if generated.parent != target_files.directory.resolve():
                raise ValueError("Pi runner returned an unsafe session path")
            os.replace(generated, target_files.session_log_path)
            target = _PiSession(
                spec.target_conversation_id,
                target_root,
                target_files,
                target_config,
                context,
                model_configuration=dict(source.model_configuration),
                extra=dict(source.extra),
                # Fork inherits the enabled setting, but not pending requests or
                # waiters.
                user_input_enabled=source.user_input_enabled,
            )
            await self._register(target)
            await self._start_runner(target, _api_key(source.model_configuration))
            target.queue.put_nowait(_history_synced(target.session_id))
            return self._handle(target)
        except Exception:
            if target is not None:
                await self._remove(target.session_id)
                try:
                    if target.runner is not None:
                        await target.runner.close()
                finally:
                    await self._discard_sandbox(target)
                    _remove_created_workspace(target_root, self._conversation_root)
            else:
                _remove_created_workspace(target_root, self._conversation_root)
            raise

    async def restore_workflow(
        self,
        handle: SessionHandle,
        spec: RestoreWorkflowSpec,
        context: RequestContext,
    ) -> RestoreWorkflowResult:
        session = self._session(handle.session_id)
        session.context = context
        dsl = spec.checkpoint.workflow.dsl
        if dsl.strip():
            await self._write_workflow(session, dsl)
            action = "updated"
            # Restore bypasses input synchronization; seed the dedupe signature with
            # the restored state so an unchanged next sync stays silent.
            session.last_workflow_signature = _workflow_signature(
                dsl, spec.checkpoint.workflow.canvas
            )
        else:
            await self._delete_workflow(session)
            action = "removed"
            session.last_workflow_signature = None
        await self._ensure_runner(session)
        assert session.runner is not None
        append_result = await session.runner.request(
            "context.append",
            {
                "content": (
                    "<system_reminder>The workflow was restored to Product "
                    f"checkpoint {spec.checkpoint.event_id}. Treat the workspace "
                    "workflow file as authoritative.</system_reminder>"
                ),
                "details": {
                    "checkpoint_event_id": spec.checkpoint.event_id,
                    "workflow_file_action": action,
                },
                "trigger_turn": spec.trigger_turn,
            },
        )
        if isinstance(append_result, dict) and isinstance(
            append_result.get("checkpoint_entry_id"), str
        ):
            index = session.files.load_checkpoint_index()
            index[f"rollback:{spec.command_id}:workflow"] = append_result[
                "checkpoint_entry_id"
            ]
            session.files.save_checkpoint_index(index)
        return RestoreWorkflowResult(workflow_file_action=action)

    async def execute_stage(
        self, handle: SessionHandle, request: JsonObject, context: RequestContext
    ) -> JsonObject:
        session = self._session(handle.session_id)
        session.context = context
        await self._ensure_runner(session)
        assert session.runner is not None
        try:
            return await session.runner.request("stage.execute", request)
        except asyncio.CancelledError:
            await session.runner.request(
                "stage.cancel", {"request_id": request["request_id"]}
            )
            raise

    async def compose_execution_notice(
        self, handle: SessionHandle, facts: JsonObject
    ) -> str:
        session = self._session(handle.session_id)
        await self._ensure_runner(session)
        assert session.runner is not None
        result = await session.runner.request("chat.compose_execution_notice", facts)
        if not isinstance(result, str):
            raise ValueError("execution notice model did not return text")
        return result

    async def notify_external_task(
        self,
        handle: SessionHandle,
        notification: ExternalTaskNotification,
        context: RequestContext,
    ) -> JsonObject:
        session = self._session(handle.session_id)
        trace = context.execution_trace
        session.context = replace(context, execution_trace=None)
        status = _external_task_status(notification.status)
        if status in {"succeeded", "failed", "terminated", "stopped"}:
            session.active_external_tasks.pop(notification.task_id, None)
        if (
            not notification.trigger_turn
            and self._queues_messages(session)
            and (
                notification.correlation is None
                or notification.correlation.type == "main"
            )
        ):
            return {"accepted": True}
        await self._ensure_runner(session)
        assert session.runner is not None
        task_id = notification.task_id
        if notification.reset_attempt_budget:
            self._business_tools.reset_attempt_budget(session.workspace_root)
            if self._terminal_backend == "sandbox" and self._has_execution_workspace(
                session
            ):
                await self._sandbox_for(session).push_debug_budget(
                    self._control_tool_context(session), session.files
                )
        details = notification.model_dump(mode="json")
        if notification.kind in PLAN_NOTIFICATION_KINDS:
            details.pop("hidden_text")
        if (
            notification.trigger_turn
            and session.config.get("profile_id") == "echomind"
            and "enqueue_task" in (session.config.get("command_allowlist") or ())
            and notification.kind in PLATFORM_TASK_KINDS
            and (
                notification.correlation is None
                or notification.correlation.type == "main"
            )
        ):
            details["public_project_reply"] = True
        result = await session.runner.request(
            "recipient.notify"
            if notification.correlation is not None
            and notification.correlation.type == "subagent"
            else "notify"
            if notification.trigger_turn
            else "context.append",
            {
                "run_id": f"callback:{task_id}:{status}",
                "content": notification.hidden_text,
                "details": details,
                "trigger_turn": notification.trigger_turn,
                "resume_interrupted": notification.resume_interrupted,
                **(
                    {
                        "trace_context": {
                            "trace_id": trace.trace_id,
                            "parent_span_id": trace.parent_span_id,
                            "stage_kind": trace.stage_kind,
                            "trace_name": trace.trace_name,
                        }
                    }
                    if trace and trace.trace_name and notification.trigger_turn
                    else {}
                ),
            },
        )
        return result if isinstance(result, dict) else {"accepted": True}

    def subscribe(self, handle: SessionHandle) -> AsyncIterator[HarnessEvent]:
        queue = self._session(handle.session_id).queue

        async def stream() -> AsyncIterator[HarnessEvent]:
            while True:
                event = await queue.get()
                if event is None:
                    return
                yield event

        return stream()

    async def has_pending_session_work(self, handle: SessionHandle) -> bool:
        session = self._sessions.get(handle.session_id)
        if not handle.adapter_delivers_delegated_results and not (
            session
            and (self._queues_messages(session) or session.config.get("session_relay"))
        ):
            return False
        runner = session.runner if session else None
        if runner is None or not runner.running:
            return False
        return await runner.request("session.has_pending_work", {}) is not False

    async def close(self, handle: SessionHandle) -> None:
        session = await self._remove(handle.session_id)
        if session is None:
            return
        try:
            if session.eval_monitor is not None:
                session.eval_monitor.cancel()
                await asyncio.gather(session.eval_monitor, return_exceptions=True)
            session.closing = True
            self._cancel_permissions(session, "Session closed")
            if session.runner is not None:
                await session.runner.close()
            await self._stage_report_observations.close(handle.session_id)
            await self._pause_sandbox(session)
        finally:
            self._interrupt_session_inputs(session)
            session.queue.put_nowait(None)

    async def purge(self, handle: SessionHandle, context: RequestContext) -> None:
        """Delete the paused sandbox a released conversation left behind.

        ``close`` only pauses the container so the next attach can resume it;
        once the runtime decides the conversation has idled past its retention
        window, the sandbox is deleted and its persisted record cleared so a
        later attach rebuilds a fresh container.
        """
        if self._terminal_backend != "sandbox":
            return
        conversation_id = handle.session_id
        try:
            root = self._safe_conversation_dir(conversation_id)
        except (FileNotFoundError, RuntimeError):
            return
        files = PiSessionFiles(root)
        config = files.load_session()
        tool_context = ToolExecutionContext(
            conversation_id=conversation_id,
            workspace_root=root,
            request_context=context,
            model_configuration=_restored_model_configuration(
                config,
                require_api_key=False,
            ),
            extra=dict(config.get("extra") or {}),
        )
        try:
            await self._sandbox_manager(files).delete(tool_context, files)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Pi sandbox purge failed conversation_id=%s error=%s",
                conversation_id,
                type(exc).__name__,
            )

    async def _register(self, session: _PiSession) -> None:
        async with self._lock:
            if session.session_id in self._sessions:
                raise ValueError(f"Pi session is already active: {session.session_id}")
            self._sessions[session.session_id] = session
            self._schedule_evaluations(session)

    async def _remove(self, session_id: str) -> _PiSession | None:
        async with self._lock:
            return self._sessions.pop(session_id, None)

    def _session(self, session_id: str) -> _PiSession:
        try:
            return self._sessions[session_id]
        except KeyError as exc:
            raise ValueError(f"Pi session is not active: {session_id}") from exc

    def _safe_conversation_dir(self, conversation_id: str) -> Path:
        if not conversation_id or "/" in conversation_id or "\\" in conversation_id:
            raise ValueError("unsafe conversation id")
        root = self._conversation_root / conversation_id
        if root.is_symlink():
            raise RuntimeError(
                "PI_WORKSPACE_INVALID: conversation root must not be a symbolic link"
            )
        if not root.is_dir():
            raise FileNotFoundError(f"Pi conversation not found: {conversation_id}")
        return root

    async def _start_runner(
        self, session: _PiSession, api_key: str, *, defer_automatic_turns: bool = False
    ) -> None:
        if session.config.get("managed_gateway"):
            session.model_configuration["api_key"] = api_key
        runner: PiRunnerProcess

        async def on_request(method: str, params: dict[str, Any]) -> Any:
            if session.runner is not runner:
                raise PiRunnerError("Request from a replaced Pi runner")
            return await self._runner_request(session, method, params)

        async def on_event(frame: dict[str, Any]) -> None:
            if session.runner is runner:
                await self._runner_event(session, frame)

        async def on_exit(exit_result: PiRunnerExit) -> None:
            inflight = session.files.load_inflight()
            stale_callback = session.runner is not runner
            logger.info(
                "pi.runner_exit conversation_id=%s pid=%s returncode=%s "
                "exit_reason=%s has_inflight=%s stale_callback=%s",
                session.session_id,
                runner.pid,
                exit_result.returncode,
                exit_result.reason,
                inflight is not None,
                stale_callback,
            )
            if stale_callback:
                return
            self._cancel_permissions(session, "Pi runner exited")
            session.runner = None
            if session.pending_user_inputs:
                records = tuple(
                    InterruptedInputRecord(
                        request_id=request_id,
                        operation_id=session.input_calls.get(request_id, (None, None))[
                            1
                        ],
                    )
                    for request_id in session.pending_user_inputs
                )
                self._suspend_inputs(session)
                assert session.attach_recovery is not None
                session.attach_recovery = session.attach_recovery.model_copy(
                    update={"interrupted_inputs": records}
                )
            self._interrupt_session_inputs(session)
            if exit_result.reason == "unexpected":
                for child_id in tuple(session.active_subagents):
                    await self._runner_event(
                        session,
                        {
                            "protocolVersion": PROTOCOL_VERSION,
                            "type": "pi.event",
                            "eventId": f"{child_id}:subagent.finished:interrupted",
                            "sessionId": session.session_id,
                            "runId": child_id,
                            "occurredAt": datetime.now().astimezone().isoformat(),
                            "kind": "subagent.finished",
                            "payload": {"status": "interrupted"},
                        },
                    )
            if exit_result.reason != "unexpected" or inflight is None:
                return
            run_id_value = inflight.get("run_id")
            if not isinstance(run_id_value, str) or not run_id_value:
                logger.error(
                    "Ignoring unexpected Pi runner exit with invalid inflight state "
                    "conversation_id=%s pid=%s",
                    session.session_id,
                    runner.pid,
                )
                return
            self._finish_inflight_items(session, inflight, "runner_exited")
            await self._runner_event(
                session,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "type": "pi.event",
                    "eventId": uuid4().hex,
                    "sessionId": session.session_id,
                    "runId": run_id_value,
                    "turnId": inflight.get("turn_id"),
                    "taskId": inflight.get("task_id"),
                    "occurredAt": datetime.now().astimezone().isoformat(),
                    "kind": "run.finished",
                    "payload": {
                        "outcome": {
                            "status": "failed",
                            "error_code": "pi_runner_exited",
                            "message": (
                                "Pi runner exited unexpectedly "
                                f"(code {exit_result.returncode})"
                            ),
                        }
                    },
                },
            )

        runner = PiRunnerProcess(
            request_handler=on_request, event_handler=on_event, exit_handler=on_exit
        )
        session.runner = runner
        started_at = time.perf_counter()
        tools = self._tool_specs(session)
        model = session.config["model"]
        system_prompt = system_prompt_for_model(
            f"{model['provider']}/{model['id']}",
            product_instructions=str(session.config.get("product_instructions", "")),
            replace_default_prompt=session.config.get("replace_default_prompt") is True,
            include_plan=any(tool["name"] == "update_plan" for tool in tools),
        )
        if self._platform_sdk_enabled(session):
            system_prompt += "\n" + PLATFORM_SDK_INSTRUCTIONS
            if self._sdk_local(session):
                system_prompt += (
                    "\nUse local for file checks and sdk_local for offline helpers. "
                    "Only platform provides credentials and signed out_id values. "
                    "Use sdk_query(context) for task bindings. Never infer no "
                    "submission from a failed query."
                )
        if self._terminal_backend == "sandbox":
            system_prompt += _sandbox_system_prompt(
                SandboxSettings.from_extra(session.extra).mount_path,
                session.session_id,
                fixed_actor=isinstance(
                    self._sandbox_for(session), FixedActorExecutionManager
                ),
            )
        recovery = session.attach_recovery
        tool_allowlist = session.config.get("tool_allowlist")
        if self._read_cohort(session) == "focused":
            tool_allowlist = [
                *(tool_allowlist or []),
                *(
                    tool["name"]
                    for tool in tools
                    if tool["name"] in focused_reads.PARENTS
                ),
            ]
        preparation = session.config.get("profile_id") == "echomind" and (
            "set_preparation_plan" in (tool_allowlist or ())
        )
        queue_messages = self._queues_messages(session)
        relay_config = None
        if session.config.get("session_relay") is not None:
            relay = SessionRelay.model_validate(session.config["session_relay"])
            system_prompt += "\n\n" + relay.execution_instructions
            dialogue = [
                relay.system_prompt,
                relay.development_instructions
                if queue_messages
                else relay.preparation_instructions,
            ]
            if self._terminal_backend == "sandbox":
                root = SandboxSettings.from_extra(session.extra).mount_path.rstrip("/")
                dialogue.append(
                    f"Storage root: {root}\nConversation root: "
                    f"{root}{PYROMIND_AGENT_STORAGE_ROOT}/{session.session_id}\n"
                    "Relative paths including public_data/ resolve under this "
                    "conversation root. Use absolute paths for mounted data."
                )
            relay_config = {
                "system_prompt": "\n\n".join(dialogue),
                "tool_allowlist": list(relay.tool_allowlist),
                "skill_allowlist": list(relay.skill_allowlist),
                "compaction_instructions": relay.compaction_instructions,
                "execution_compaction_instructions": (
                    relay.execution_compaction_instructions
                ),
            }
        await runner.start(
            {
                "session_id": session.session_id,
                **({"session_relay": relay_config} if relay_config else {}),
                "preparation_dialogue": preparation,
                "project_dialogue": session.config.get("profile_id") == "echomind"
                and queue_messages,
                "chat_turn_history": self._chat_history is not None
                and session.config.get("profile_id") == "echomind-chat",
                "project_memory": self._memory_enabled(session),
                "queue_user_messages": queue_messages,
                "await_external_tasks": self._external_wait_provider is not None
                and (preparation or queue_messages),
                "turn_settlement_enabled": self._turn_settlement_provider is not None
                and queue_messages,
                "supervise_retries": session.config.get("profile_id")
                in {"echomind", "echomind-chat"}
                and os.getenv("ECHOMIND_TURN_RECOVERY", "1") != "0",
                "defer_automatic_turns": defer_automatic_turns,
                "execution_policy": {
                    "automatic_turns_suspended": bool(
                        recovery and recovery.automatic_turns_suspended
                    ),
                },
                "pending_input_records": [
                    record.model_dump(mode="json")
                    for record in (recovery.interrupted_inputs if recovery else ())
                ],
                **(
                    {
                        "user_input": {
                            "enabled": True,
                            "tool": {
                                "name": "ask_user",
                                "description": ASK_USER_TOOL_DESCRIPTION,
                                "input_schema": UserInputRequest.tool_json_schema(),
                            },
                        }
                    }
                    if session.user_input_enabled
                    else {}
                ),
                "workspace_root": str(session.workspace_root),
                "terminal_backend": self._terminal_backend,
                "platform_sdk_enabled": self._platform_sdk_enabled(session),
                "sdk_local": self._sdk_local(session),
                "session_path": str(session.files.session_log_path),
                "skills_directory": str(self._skills_directory),
                "skill_roots": [
                    {"name": path.name, "path": str(path)} for path in self._skill_roots
                ],
                **(
                    {"knowledge_root": str(self._knowledge_root)}
                    if self._knowledge_root is not None
                    else {}
                ),
                "system_prompt": system_prompt,
                "model": {**session.config["model"], "api_key": api_key},
                "tools": tools,
                "tool_allowlist": tool_allowlist,
                "tool_catalog": self._read_cohort(session),
                "skill_allowlist": session.config.get("skill_allowlist"),
                "delegated_roles": self._delegated_definitions(session)
                if session.config.get("delegated_roles") is not None
                else None,
                "delegated_tool_specs": self._delegated_tool_specs(session),
                "terminal_environment": (
                    self._business_tools.terminal_environment(
                        replace(
                            self._control_tool_context(session),
                            model_configuration={
                                **session.model_configuration,
                                "api_key": api_key,
                            },
                        )
                    )
                    if hasattr(self._business_tools, "terminal_environment")
                    else {}
                ),
                **(
                    {"resource_limits": session.config["resource_limits"]}
                    if "resource_limits" in session.config
                    else {}
                ),
            }
        )
        logger.info(
            "pi.runner_start_ms=%.3f conversation_id=%s",
            (time.perf_counter() - started_at) * 1000,
            session.session_id,
        )

    async def _ensure_runner(
        self, session: _PiSession, *, defer_automatic_turns: bool = False
    ) -> None:
        async with session.runner_lock:
            if (
                session.runner is not None
                and session.runner.running
                and not session.runner_restart_pending
            ):
                return
            if session.runner is not None:
                runner = session.runner
                session.runner = None
                await runner.close()
            session.runner_restart_pending = False
            await self._start_runner(
                session,
                _api_key(session.model_configuration),
                defer_automatic_turns=defer_automatic_turns,
            )

    async def stop_recovery(self, handle: SessionHandle) -> None:
        session = self._session(handle.session_id)
        self._suspend_inputs(session)
        if session.runner and session.runner.running:
            await session.runner.request("run.suspend", {})

    async def check_execution(self, handle: SessionHandle, run_id: str) -> bool:
        session = self._session(handle.session_id)
        # Pi clears activeRunId before emitting run.finished. A queued completion
        # still belongs to the event pump until it finalizes that exact run.
        if run_id in session.finishing_runs:
            return True
        runner = session.runner
        if not runner or not runner.running:
            return False
        try:
            async with asyncio.timeout(45):
                current = await runner.request("turn.probe", {})
            return current == run_id or run_id in session.finishing_runs
        except TimeoutError:
            if run_id in session.finishing_runs:
                return True
            if session.runner is runner:
                await runner.terminate(reason="unexpected")
            return runner.running

    async def resume_scheduling(self, handle: SessionHandle) -> None:
        session = self._session(handle.session_id)
        if session.runner and session.runner.running:
            await session.runner.request("turn.release", {})

    async def resume_turn(
        self,
        handle: SessionHandle,
        request: JsonObject,
        context: RequestContext,
        current: Callable[[], bool],
    ) -> str:
        session = self._session(handle.session_id)
        async with session.message_lock:
            if session.pending_user_inputs or session.pending_permission:
                return "suspended"
            session.context = context
            if self._terminal_backend == "sandbox" and self._has_execution_workspace(
                session
            ):
                old = session.files.load_sandbox() or {}
                try:
                    await self._workspace(session)
                except (SandboxAuthorizationRequired, PermissionError):
                    return "authorization"
                except Exception:
                    return "environment"
                workspace = session.files.load_sandbox() or {}
                if old.get("sandbox_id") != workspace.get("sandbox_id") and not (
                    old.get("storage_path")
                    and old.get("storage_path") == workspace.get("storage_path")
                ):
                    return "workspace_changed"
            # A replacement runner must wait for turn.recover before draining
            # persisted handoffs and notifications.
            await self._ensure_runner(session, defer_automatic_turns=True)
            assert session.runner
            if not current():
                return "suspended"
            result = await session.runner.request("turn.recover", request)
            return result if isinstance(result, str) else "unsupported"

    async def _prompt(
        self,
        session: _PiSession,
        run_id: str,
        content: list[dict[str, Any]],
        *,
        immediate: bool = False,
    ) -> JsonObject:
        assert session.runner is not None
        self._prewarm_sandbox(session)
        result = await session.runner.request(
            "prompt",
            {
                "run_id": run_id,
                "content": content,
                **({"immediate": True} if immediate else {}),
                **(
                    {
                        "trace_context": {
                            "trace_id": session.context.execution_trace.trace_id,
                            "stage_kind": session.context.execution_trace.stage_kind,
                            "parent_span_id": (
                                session.context.execution_trace.parent_span_id
                            ),
                        }
                    }
                    if session.context.execution_trace
                    else {}
                ),
            },
        )
        return result if isinstance(result, dict) else {"accepted": True}

    def _inspection_attempts(
        self,
        ledger: CheckpointEvaluationStore,
        owner: str,
        conversation: str,
        project: str,
        route: str,
    ) -> list[dict]:
        """Recover validation errors hidden by STOP in older receipts."""
        rows = ledger.attempts(owner, conversation, project, route)
        root = self._conversation_root / ".platform-eval" / conversation / "preflight"
        watches = None
        for row in rows:
            receipt = row["receipt"]
            if receipt.get("failure_category") != "script_preflight" or not str(
                receipt.get("error")
            ).startswith("No complete adapter returned"):
                continue
            if watches is None:
                watches = {
                    (w["training_run"], w["config"]["node_id"]): w
                    for w in ledger.watches(owner, route, conversation=conversation)
                    if w["project"] == project
                }
            if watch := watches.get((row["training_run"], row["node"])):
                state = read_preflight(root, watch, row["attempt"])
                if errors := state.get("failures"):
                    row["receipt"] = {**receipt, "error": next(iter(errors.values()))}
        return rows

    async def _recorded_checkpoints(
        self, session: _PiSession, actor: RequestContext, *, overview: bool
    ) -> tuple[int, list[dict], list[dict]]:
        ledger = self._checkpoint_store
        if (
            not ledger
            or not actor.x_cluster
            or not self._checkpoint_eval_enabled(session)
        ):
            raise PermissionError("Checkpoint inspection disabled")
        scope = (
            actor.user_id,
            session.session_id,
            str(session.config.get("resource_scope") or session.session_id),
            actor.x_cluster,
        )
        if overview:
            count, rows = await asyncio.to_thread(ledger.checkpoint_overview, *scope)
        else:
            rows = await asyncio.to_thread(self._inspection_attempts, ledger, *scope)
            count = sum(row["kind"] == "checkpoint" for row in rows)
        # Independent tests are not selection candidates. Expose only their
        # submission state to explicit readers, never predictions or metrics.
        tests = [
            {
                **{
                    key: row.get(key)
                    for key in ("id", "node", "step", "attempt", "status")
                },
                **{
                    key: receipt[key]
                    for key in ("phase", "job_id", "run_id", "task_id", "task_status")
                    if key in receipt
                },
            }
            for row in rows
            if not overview and row["kind"] == "test"
            for receipt in [row.get("receipt") or {}]
        ]
        # Do not export configs, raw logs or untrusted free-form failure text.
        checkpoints = [
            {
                **focused_reads.failure_summary(row),
                **({} if overview else focused_reads.score_summary(row)),
                **{
                    key: row.get(key)
                    for key in (
                        "id",
                        "step",
                        "attempt",
                        "status",
                        "training_run",
                        "updated_at",
                    )
                },
                **{
                    key: receipt[key]
                    for key in (
                        "phase",
                        "job_id",
                        "run_id",
                        "task_id",
                        "task_status",
                        "scoring_verified",
                        "pilot_step",
                    )
                    if key in receipt
                },
            }
            for row in rows
            if row["kind"] == "checkpoint"
            for receipt in [row.get("receipt") or {}]
        ]
        return count, checkpoints, tests

    @staticmethod
    def _read_cohort(session: _PiSession) -> str:
        if (
            session.context.profile_id == "echomind"
            and session.config.get("profile_id") == "echomind"
            and session.config.get("tool_allowlist")
            and (
                not session.context.task_origin
                or session.context.task_origin.type == "main"
            )
        ):
            return focused_reads.cohort(session.session_id)
        return "legacy"

    async def _focused_read(
        self, session: _PiSession, name: str, params: JsonObject
    ) -> JsonObject:
        actor = session.context
        parents = focused_reads.PARENTS[name]
        grants = session.config.get("tool_allowlist") or ()
        if (
            self._read_cohort(session) != "focused"
            or not any(parent in grants for parent in parents)
            or "origin" in params
            or (actor.task_origin and actor.task_origin.type != "main")
        ):
            raise PermissionError("Read requires the corresponding Main capability")
        args = params.get("arguments")
        if not isinstance(args, dict):
            raise ValueError("tool arguments must be an object")
        field, hint = {
            "studio_task_status": (
                "plan_task_id|studio_task_id",
                "Supply exactly one bound plan_task_id or studio_task_id. Never "
                "resubmit.",
            ),
            "eval_inspect": (
                "run_id|attempt_id",
                "Use one registered Eval run_id or 32-character attempt_id from "
                "checkpoint_status.",
            ),
            "artifact_read": (
                "artifact_id",
                "Check the frozen artifact ID and cursor in this conversation.",
            ),
            "plan_validate": (
                "plan",
                "Check the latest plan revision and entry_task_id.",
            ),
        }[name]
        try:
            if name == "studio_task_status":
                ref = focused_reads.TaskReference.model_validate(args)
                if not self._sdk_read_enabled(session, "sdk_query"):
                    raise PermissionError
                return await self._sdk_read(
                    session,
                    "sdk_query",
                    {"operation": "get_task", "task_id": ref.studio_task_id},
                    reference=ref,
                )
            if name == "eval_inspect":
                if "operation" in args:
                    raise ValueError
                request = CheckpointEvalInspection.model_validate(
                    {**args, "operation": "inspect"}, strict=True
                )
                # A scoped SQLite snapshot needs neither a submission slot nor
                # the writer lock held while a scorer is preparing an attempt.
                result = await self._eval_receipt(session, request)
            elif name == "artifact_read":
                page = focused_reads.ArtifactPage.model_validate(args)
                version = self._business_tools.version_call
                call_id = params.get("tool_call_id")
                if version is None or not isinstance(call_id, str):
                    raise PermissionError
                snapshot = await version(
                    session.session_id,
                    VersionToolRequest(
                        action="read", arguments={"artifact_id": page.artifact_id}
                    ),
                    call_id,
                    actor,
                )
                if snapshot["artifact_id"] != page.artifact_id:
                    raise PermissionError
                result = focused_reads.artifact(page, snapshot["text"])
            else:
                revision = params.get("preparation_revision")
                if (
                    self._preparation_call is None
                    or type(revision) is not int
                    or revision < 0
                ):
                    raise ValueError
                checks = await self._preparation_call(
                    session.session_id,
                    name,
                    args,
                    replace(actor, preparation_revision=revision),
                )
                issues = checks["issues"]
                result = focused_reads.result(
                    "plan",
                    "invalid" if issues else "valid_static",
                    checks,
                    "Correct all reported fields before saving."
                    if issues
                    else "Static checks only. Saving requires live verification.",
                    code=issues[0]["code"] if issues else None,
                    field=issues[0]["field"] if issues else "",
                )
            if actor != session.context:
                raise PermissionError
            return result
        except (ValueError, PermissionError, FileNotFoundError, ProductRuntimeError):
            return focused_reads.result(
                name, "invalid", {}, hint, code="invalid_reference", field=field
            )
        except (OSError, RuntimeError):
            return focused_reads.result(
                name,
                "unknown",
                {},
                "Retry this read after backoff. Do not resubmit.",
                code="read_unavailable",
                field=field,
                retryable=True,
            )

    async def _eval_receipt(
        self, session: _PiSession, request: CheckpointEvalInspection
    ) -> JsonObject:
        # Unlike the historical inspect operation, never reconcile or submit here.
        if not self._checkpoint_eval_enabled(session):
            raise PermissionError
        route = self._require_bound_cluster(session, request.expected_cluster)
        ledger = self._checkpoint_store
        if not route or ledger is None:
            raise RuntimeError
        project = str(session.config.get("resource_scope") or session.session_id)
        rows = await asyncio.to_thread(
            self._inspection_attempts,
            ledger,
            session.context.user_id,
            session.session_id,
            project,
            route,
        )
        saved = self._find_attempt(rows, request)
        receipt = saved["receipt"]
        data = {
            k: receipt[k]
            for k in (
                "run_id",
                "task_id",
                "task_status",
                "phase",
                "result_validation_failed",
            )
            if k in receipt
            and isinstance(receipt[k], (int, str, bool))
            and len(str(receipt[k])) <= 256
        }
        data.update(
            attempt_id=saved["id"], step=saved["step"], attempt=saved["attempt"]
        )
        data.update(focused_reads.failure_summary(saved))
        data.update(focused_reads.score_summary(saved))
        if (
            saved["kind"] in {"checkpoint", "test"}
            and saved["config"]
            and saved["status"] == "failed"
            and not receipt.get("live")
            and not receipt.get("canceled")
            and receipt.get("reason") != "superseded"
        ):
            if saved["kind"] == "checkpoint" and saved["config"].get("frozen_reward"):
                watches = await asyncio.to_thread(
                    ledger.watches,
                    session.context.user_id,
                    route,
                    conversation=session.session_id,
                )
                managed = [
                    w
                    for w in watches
                    if w["project"] == project
                    and w["training_run"] == saved["training_run"]
                    and w["config"].get("managed")
                ]
                if (
                    len(managed) == 1
                    and saved["step"] is not None
                    and saved
                    in retryable_watch_attempts(
                        managed[0], latest_watch_attempts(managed[0], rows)
                    )
                ):
                    data["retry_request"] = {
                        "operation": "retry_failed",
                        "training_run": saved["training_run"],
                        "step": saved["step"],
                    }
            elif self._can_retry_evaluation(
                session, saved, project, route
            ) and not self._superseded_attempt(saved, rows):
                data["retry_request"] = {
                    "operation": "retry",
                    "attempt_id": saved["id"],
                }
        action = "Use the recorded evidence or await the scheduler. Do not resubmit."
        if "retry_request" in data:
            action = (
                "If authorized, pass retry_request to run_checkpoint_eval. The host "
                "checks the latest attempt. Do not query list_jobs with training_run."
            )
        elif (
            saved["kind"] == "checkpoint"
            and saved["status"] in {"completed", "running", "waiting"}
            and isinstance(proof := receipt.get("preflight"), dict)
            and proof.get("references_sha256")
        ):
            peers = focused_reads.related_checkpoint_steps(saved, rows)
            if (
                peers
                and len(focused_reads.render({**data, "related_steps": peers}))
                < focused_reads.BUDGET - 768
            ):
                data["related_steps"] = peers
            action = (
                "Use related_steps at observed_at when present. Missing steps are "
                "unknown. Use checkpoint_status for all steps. Eval run_id differs "
                "from Studio task_id. Replay of saved Init predictions can overlap "
                "later reports. Wait for the final comparison before claiming a "
                "baseline. Do not run another scorer or resubmit."
            )
        return focused_reads.result(
            "checkpoint_ledger", saved["status"] or "unknown", data, action
        )

    @staticmethod
    def _find_attempt(rows: list[dict], request: CheckpointEvalInspection) -> dict:
        matches = [
            row
            for row in rows
            if (
                request.attempt_id == row["id"]
                if request.attempt_id
                else str(request.run_id) == str(row["receipt"].get("run_id"))
            )
        ]
        if len(matches) != 1:
            raise ValueError(
                "Eval Run or attempt does not belong to this session and cluster"
            )
        return matches[0]

    @staticmethod
    def _superseded_attempt(saved: dict, rows: list[dict]) -> bool:
        return any(
            row["training_run"] == saved["training_run"]
            and row["node"] == saved["node"]
            and row["checkpoint"] == saved["checkpoint"]
            and row["attempt"] > saved["attempt"]
            for row in rows
        )

    async def _sdk_read(
        self,
        session: _PiSession,
        name: str,
        arguments: dict[str, Any],
        *,
        reference: focused_reads.TaskReference | None = None,
    ) -> JsonObject:
        binding = (
            "plan_task_id" if reference and reference.plan_task_id else "studio_task_id"
        )
        provider = self._sdk_read_scope
        if provider is None:
            raise PermissionError("No SDK scope provider")
        actor = session.context
        started = time.monotonic()
        phase = "arguments"
        query: sdk_reads.Query | None = None
        operation = "unknown"
        recovery = ""
        timings: JsonObject = {}
        try:
            if reference and reference.plan_task_id:
                operation = "get_task"
                phase = "scope"
                scope = await provider(session.session_id, actor, name, operation, None)
                if (
                    actor != session.context
                    or not self._sdk_read_enabled(session, name)
                    or not actor.x_cluster
                    or scope.get("cluster") != actor.x_cluster
                ):
                    raise PermissionError("SDK identity changed")
                ids = focused_reads.candidates(scope, reference.plan_task_id)
                if not ids:
                    local = focused_reads.pending_binding(scope, reference.plan_task_id)
                    if local is not None:
                        return local
                if len(ids) != 1:
                    return focused_reads.result(
                        "studio",
                        "ambiguous" if ids else "unbound",
                        {"candidates": ids[:8], "count": len(ids)},
                        (
                            "Use one bound studio_task_id from the receipt. Never "
                            "resubmit."
                            if ids
                            else "No bound execution for this plan_task_id. For "
                            "managed Eval or selection use sdk_query(operation="
                            "'checkpoint_status') alone. Otherwise check the "
                            "execution receipt. Never resubmit."
                        ),
                        code="ambiguous_task" if ids else "unbound_task",
                        field="plan_task_id",
                    )
                arguments["task_id"] = ids[0]
            else:
                scope = None
            request = sdk_reads.TOOLS[name][0].model_validate(arguments)
            query = request if isinstance(request, sdk_reads.Query) else None
            operation = query.operation if query else "describe"
            phase = "scope"
            scope = (
                scope
                if scope is not None
                else await provider(
                    session.session_id,
                    actor,
                    name,
                    operation,
                    query.out_id if query else None,
                )
            )
            if actor != session.context or not self._sdk_read_enabled(session, name):
                raise PermissionError("SDK identity changed")
            timings["scope"] = round((time.monotonic() - started) * 1000)
            phase = "binding"
            joined = False
            index_hit = False
            if isinstance(request, sdk_reads.Describe):
                data = await asyncio.to_thread(sdk_reads.describe, request)
                index_hit = data.pop("index_hit")
                if (
                    data.get("total") == 0
                    and not data.get("plan_hint")
                    and request.query
                    and re.fullmatch(sdk_reads.NAME_PATTERN, request.query)
                    and self._sdk_read_enabled(session, "sdk_query")
                ):
                    data["related_lookup"] = {
                        "tool": "sdk_query",
                        "arguments": {
                            "operation": "get_node_info",
                            "query": request.query,
                        },
                    }
                text = json.dumps(data, ensure_ascii=False)
            elif operation == "iteration_baseline":
                text = json.dumps(scope, ensure_ascii=False)
            elif operation in {"context", "checkpoint_status"}:
                include = operation == "checkpoint_status" or (
                    self._checkpoint_store is not None
                    and self._checkpoint_eval_enabled(session)
                    and scope.get("checkpoint_read_allowed") is True
                    and scope.get("project_id")
                    and scope.get("project_id") == session.config.get("resource_scope")
                )
                payload: dict[str, Any] = dict(scope)
                payload.pop("checkpoint_read_allowed", None)
                if include:
                    if not actor.x_cluster or scope.get("cluster") != actor.x_cluster:
                        raise PermissionError("Unbound cluster")
                    phase = "ledger"
                    try:
                        count, checkpoints, tests = await self._recorded_checkpoints(
                            session, actor, overview=operation == "context"
                        )
                    except PermissionError:
                        raise
                    except Exception:
                        if operation != "context":
                            raise
                        # A supplementary read must not hide valid task bindings.
                        count, checkpoints, tests = 0, [], []
                        payload["checkpoint_source"] = "unavailable"
                        payload["checkpoint_next_action"] = (
                            "Retry checkpoint_status after backoff. Do not resubmit."
                        )
                    if not self._checkpoint_eval_enabled(session):
                        raise PermissionError("Checkpoint inspection disabled")
                    if operation == "checkpoint_status":
                        payload = {"source": "recorded", "attempts": checkpoints}
                        if tests:
                            payload["test_attempts"] = tests
                    elif checkpoints:
                        payload["recorded_checkpoints"] = checkpoints
                        payload["checkpoint_source"] = "recorded"
                        payload["checkpoint_attempt_count"] = count
                text = json.dumps(payload, ensure_ascii=False)
            else:
                if not actor.x_cluster or scope.get("cluster") != actor.x_cluster:
                    raise PermissionError("Unbound cluster")
                standalone = scope.get("workflow_callback")
                callback = standalone or scope.get("evaluation_callback")
                in_callback = (
                    isinstance(callback, dict)
                    and bool(request.task_id)
                    and callback.get("task_id") == request.task_id
                    and isinstance(callback.get("status"), str)
                    and callback["status"]
                    in ("succeeded", "failed", "terminated", "stopped")
                )
                if (
                    reference
                    and reference.studio_task_id
                    and operation == "get_task"
                    and in_callback
                    and isinstance(callback, dict)
                ):
                    return focused_reads.result(
                        "studio_callback",
                        str(callback["status"]),
                        {
                            "task_id": reference.studio_task_id,
                            "status": callback["status"],
                        },
                        "Use this callback. Verify outputs separately. "
                        "Do not poll or resubmit.",
                    )
                if request.task_id:
                    executions = scope.get("executions")
                    bound = isinstance(executions, list) and any(
                        isinstance(row, dict)
                        and isinstance(ids := row.get("platform_task_ids"), list)
                        and request.task_id in ids
                        for row in executions
                    )
                    if not bound and not (
                        (
                            operation == "get_task"
                            and request.task_id == scope.get("baseline_task_id")
                        )
                        or (
                            operation == "inspect_workflow_task"
                            and standalone
                            and in_callback
                        )
                    ):
                        phase = "task"
                        # Return only IDs already authorized for this specific
                        # read. Never echo caller-supplied IDs or arbitrary errors.
                        permitted = [
                            value
                            for row in (
                                executions if isinstance(executions, list) else []
                            )
                            if isinstance(row, dict)
                            and isinstance(ids := row.get("platform_task_ids"), list)
                            for value in ids
                            if isinstance(value, str)
                        ]
                        baseline = scope.get("baseline_task_id")
                        if operation == "get_task" and isinstance(baseline, str):
                            permitted.append(baseline)
                        safe_ids = [
                            ref
                            for ref in dict.fromkeys(permitted)
                            if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,255}", ref)
                        ]
                        if safe_ids:
                            recovery = _mask_sdk_output(
                                session.sdk_secrets,
                                " Bound IDs for this operation (up to 8): "
                                + json.dumps(safe_ids[:8])
                                + ".",
                            )
                        raise PermissionError("Unbound task")
                phase = "platform"
                key = hashlib.sha256(
                    json.dumps(
                        [
                            actor.user_id,
                            actor.x_cluster,
                            actor.cookie,
                            actor.authorization,
                            request.model_dump(),
                            scope,
                        ],
                        sort_keys=True,
                    ).encode()
                ).hexdigest()
                inflight = session.sdk_reads_inflight
                pending = inflight.get(key)
                if pending is None or pending.done():
                    pending = asyncio.create_task(
                        asyncio.to_thread(
                            self._business_tools.sdk_read,
                            self._control_tool_context(session),
                            request,
                        )
                    )
                    inflight[key] = pending

                    def finish(done: asyncio.Task) -> None:
                        if inflight.get(key) is done:
                            inflight.pop(key, None)
                        if not done.cancelled():
                            done.exception()

                    pending.add_done_callback(finish)
                else:
                    joined = True
                text, details = await asyncio.shield(pending)
                timings.update(details)
            if actor != session.context or not self._sdk_read_enabled(session, name):
                raise PermissionError("SDK identity changed")
        except Exception as exc:
            elapsed = round((time.monotonic() - started) * 1000)
            category, hint = sdk_reads.read_failure(
                phase,
                operation,
                exc,
                managed_eval=bool(
                    query and query.out_id and query.out_id.startswith("echomind-eval-")
                ),
            )
            if category == "invalid_arguments":
                if name == "sdk_describe":
                    hint = (
                        "Provide query for search, symbols for exact lookups, or both. "
                        "For source=true use symbols alone or a single exact query."
                    )
                elif arguments.get("operation") == "get_node_info":
                    hint = "Use query for discovery or names for schemas. Choose one."
                elif arguments.get("operation") in ("context", "checkpoint_status"):
                    hint = "Pass only operation. Omit names, task_id and out_id."
            elif self._read_cohort(session) == "focused":
                if category == "managed_eval_reference":
                    hint = "Use checkpoint_status and eval_inspect for Eval."
                elif category == "invalid_receipt":
                    hint = (
                        "Never pass project_id or training_run as out_id. Use "
                        "studio_task_status for a bound Studio ID when available "
                        "and checkpoint_status for Eval. Do not resubmit."
                    )
            logger.info(
                "SDK read rejected tool=%s phase=%s error=%s",
                name,
                phase,
                type(exc).__name__,
            )
            failure: dict[str, Any] = {
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"SDK read failed ({category}). {hint}{recovery} "
                            "Never resubmit on a failed lookup."
                        ),
                    }
                ],
                "details": {
                    "operation": operation,
                    "error_code": type(exc).__name__,
                    "failure_stage": category,
                    "timings_ms": {**timings, "total": elapsed},
                },
                "is_error": True,
            }
            if reference:
                return focused_reads.task_status(failure, arguments["task_id"], binding)
            return failure
        timings["total"] = round((time.monotonic() - started) * 1000)
        response: dict[str, Any] = {
            "content": [
                {"type": "text", "text": _mask_sdk_output(session.sdk_secrets, text)}
            ],
            "details": {
                "operation": operation,
                "timings_ms": timings,
                "joined": joined,
                "index_hit": index_hit,
            },
            "is_error": False,
        }

        if reference:
            return focused_reads.task_status(response, arguments["task_id"], binding)
        if operation == "get_task" and self._read_cohort(session) == "shadow":
            # Compare using the same snapshot and platform result. Never poll twice.
            try:
                match = focused_reads.compare_task(
                    scope, response, arguments["task_id"]
                )
            except (KeyError, ValueError, TypeError, AttributeError):
                match = False
            logger.info("EchoMind shadow studio_task_status match=%s", match)
        return response

    async def _update_plan_task(
        self, session: _PiSession, update: PlanTaskUpdate
    ) -> JsonObject:
        handler = self._plan_task_update
        if handler is None:
            raise PermissionError("Task updates require an active Project")

        rebound = False

        async def read(deadline: asyncio.Timeout | None = None) -> str | None:
            nonlocal workspace, rebound
            if not isinstance(workspace, AgentWorkspace):
                return await self._read_session_workspace_text(
                    session, PLAN_PATH, max_bytes=PLAN_DOCUMENT_MAX_BYTES
                )
            # A stale Storage revision (including a 404) is unsafe for either
            # the read/modify/write check or acknowledgement of a successful upload.
            while True:
                tool = self._control_tool_context(session)
                bound = self._agent_sandbox.recorded_workspace(tool, session.files)
                if bound is workspace:
                    try:
                        return await self._read_plan_mount(
                            session,
                            workspace,
                            max_bytes=PLAN_DOCUMENT_MAX_BYTES,
                            timeout=8,
                        )
                    except (EvaluationStorageUnavailableError, TimeoutError):
                        if workspace.connected:
                            raise
                elif workspace.connected:
                    raise ValueError("Workflow plan mount changed.")
                if rebound:
                    raise EvaluationStorageUnavailableError("Plan mount disconnected.")
                record = session.files.load_sandbox() or {}
                if (
                    record.get("sandbox_type") != "agent"
                    or not record.get("workspace_ready")
                    or record.get("sandbox_id") != workspace.sandbox_id
                    or record.get("workspace_path") != workspace.working_dir
                    or "pending_create" in record
                    or session.files.load_pending_sandbox_staging() is not None
                ):
                    raise ValueError("Workflow plan mount changed.")
                rebound = True
                logger.info(
                    "plan.read reconnect conversation_id=%s after_upload=%s",
                    session.session_id,
                    deadline is not None,
                )
                if deadline is not None and (end := deadline.when()) is not None:
                    deadline.reschedule(end + 8)
                replacement = await self._workspace(session)
                if (
                    not isinstance(replacement, AgentWorkspace)
                    or replacement.sandbox_id != workspace.sandbox_id
                    or replacement.working_dir != workspace.working_dir
                ):
                    raise ValueError("Workflow plan mount changed.")
                workspace = replacement

        async with session.submission_lock:
            workspace = await self._workspace(session)
            original = await read()
            content, result = await handler(
                session.session_id, original, update, session.context
            )
            if original != await read():
                raise ValueError("Workflow plan changed. Retry the task update.")
            if original != content:
                await asyncio.to_thread(
                    _write_workspace_text, workspace, Path(PLAN_PATH), content
                )
                # Retry reads only, never replay a successful upload. Bound
                # Agent verification including I/O, allowing one reconnect.
                agent = isinstance(workspace, AgentWorkspace)
                until = time.monotonic() + 12
                try:
                    async with asyncio.timeout(12 if agent else None) as deadline:
                        for delay in (0, 0.25, 1, 2, 4):
                            if delay:
                                if not agent and time.monotonic() + delay >= until:
                                    break
                                await asyncio.sleep(delay)
                            observed = await read(deadline)
                            if observed == content:
                                return result
                            if observed is not None and observed != original:
                                raise ValueError(
                                    "Workflow plan changed after the update. "
                                    "Read the latest plan before continuing."
                                )
                except (EvaluationStorageUnavailableError, TimeoutError):
                    if not agent:
                        raise
                raise ValueError(
                    "Task write returned success but the new revision is not "
                    "visible yet. Read the plan before any further update."
                )
            return result

    async def _prepare_sdk_workspace(
        self, session: _PiSession, context: ToolExecutionContext
    ) -> dict[str, str]:
        environment: dict[str, str] = {}
        stage = "sdk_interpreter"
        try:
            if self._terminal_backend == "sandbox":
                manager = self._sandbox_for(session)
                if isinstance(manager, FixedActorExecutionManager):
                    (
                        python,
                        processor,
                    ) = await manager.terminal_interpreters(context, session.files)
                    environment.update(manager.sdk_trust_environment())
                    if processor:
                        environment["PYROMIND_TRAIN_PROCESSOR_PYTHON"] = processor
                else:
                    python = await manager.sdk_python(context, session.files)
                environment["PYROMIND_SDK_PYTHON"] = python
                workspace_path = manager.execution_workspace_path(session.session_id)
                stage = "debug_budget_sync"
                environment[
                    "PYROMIND_DEBUG_STATE_PATH"
                ] = await manager.debug_state_path(
                    context, session.files, initialize_only=True
                )
            else:
                workspace_path = str(session.workspace_root)
                environment["PYROMIND_SDK_PYTHON"] = await asyncio.to_thread(
                    prepare_host_sdk
                )
                stage = "debug_budget_sync"
                environment["PYROMIND_DEBUG_STATE_PATH"] = str(
                    await asyncio.to_thread(
                        self._business_tools.prepare_debug_budget,
                        session.workspace_root,
                    )
                )
            if workspace_path:
                environment[TRAIN_SUBMISSION_ENVIRONMENT] = (
                    workspace_path + "/" + TRAIN_SUBMISSION_DIRECTORY
                )
        except Exception as exc:
            raise _sdk_setup_failure(
                session.session_id, stage, exc, session.sdk_secrets
            ) from None
        return environment

    async def _join_sdk_setup(
        self, session: _PiSession, context: ToolExecutionContext, binding: bytes
    ) -> dict[str, str]:
        # Never reuse a completed probe: a restarted sandbox can lose its venv.
        pending = session.sdk_setup_inflight.get(binding)
        if pending is None or pending.done():
            pending = asyncio.create_task(self._prepare_sdk_workspace(session, context))
            session.sdk_setup_inflight[binding] = pending

            def finish(task: asyncio.Task) -> None:
                if session.sdk_setup_inflight.get(binding) is task:
                    session.sdk_setup_inflight.pop(binding, None)
                if not task.cancelled():
                    task.exception()

            pending.add_done_callback(finish)
        return await asyncio.shield(pending)

    async def _runner_request(
        self, session: _PiSession, method: str, params: dict[str, Any]
    ) -> Any:
        if method == "workflow.plan_write.validate":
            content = params.get("content")
            if not isinstance(content, str):
                raise ValueError("workflow plan write requires text")
            patch = params.get("task_update")
            if "task_update" in params:
                if (
                    not isinstance(patch, dict)
                    or not self._patch_plan
                    or not self._validate_plan
                    or not self._validate_plan_content
                    or session.context.profile_id != "echomind"
                    or (
                        session.context.task_origin
                        and session.context.task_origin.type != "main"
                    )
                ):
                    raise ValueError("Task updates require an active EchoMind Project")
                content = await self._patch_plan(
                    session.session_id, session.context, content, patch
                )
            if self._validate_plan:
                await self._validate_plan(session.session_id, session.context, content)
            else:
                validate_plan_write(content)
            if self._validate_plan_content is not None:
                await self._validate_plan_content(
                    session.session_id, content, session.context
                )
            return {"content": content} if patch is not None else {}
        if method == "execution.can_settle_turn":
            run_id = params.get("run_id")
            task_id = params.get("task_id")
            if not isinstance(run_id, str) or not run_id:
                raise ValueError("turn settlement requires a run_id")
            if task_id is not None and not isinstance(task_id, str):
                raise ValueError("turn settlement task_id must be text")
            if self._turn_settlement_provider is None:
                return {"can_settle": False}
            return {
                "can_settle": await self._turn_settlement_provider(
                    session.session_id, run_id, session.context, task_id
                )
            }
        if method == "external_task.waiting":
            run_id = params.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                raise ValueError("external task wait requires a run_id")
            if self._external_wait_provider is None:
                return {"task_ids": []}
            if session.checkpoint_wait and session.checkpoint_wait[0] == run_id:
                return {"task_ids": [session.checkpoint_wait[1]]}
            tasks = await self._external_wait_provider(
                session.session_id, run_id, session.context
            )
            return {"task_ids": list(tasks)}
        if method == "platform.sdk_interpreter":
            if params or not self._sdk_local(session):
                raise PermissionError("Local SDK access is not enabled")
            if self._terminal_backend == "sandbox":
                manager = self._sandbox_for(session)
                context = self._control_tool_context(session)
                if isinstance(manager, FixedActorExecutionManager):
                    python, _ = await manager.terminal_interpreters(
                        context, session.files
                    )
                else:
                    python = await manager.sdk_python(context, session.files)
            else:
                python = await asyncio.to_thread(prepare_host_sdk)
            return {"path": python}
        if method == "platform.sdk_environment":
            if params:
                raise PermissionError("Platform SDK access is not enabled")
            if not self._platform_sdk_enabled(session):
                return {}
            context = self._control_tool_context(session)
            sdk_started = time.monotonic()
            try:
                environment = await self._business_tools.sdk_environment(context)
            except PermissionError:
                manager = self._sandbox_for(session)
                if isinstance(manager, FixedActorExecutionManager):
                    try:
                        python, _ = await manager.terminal_interpreters(
                            context, session.files
                        )
                    except Exception as exc:
                        raise _sdk_setup_failure(
                            session.session_id,
                            "sdk_interpreter",
                            exc,
                            session.sdk_secrets,
                        ) from None
                    return {"PYROMIND_SDK_PYTHON": python}
                return {}
            api_key = environment.get("PYROMIND_API_KEY")
            if api_key:
                credentials = {
                    value
                    for key in ("PYROMIND_API_KEY", "LLM_AUTH_TOKEN", "DF_API_KEY")
                    if (value := environment.get(key))
                }
                model_environment = self._business_tools.terminal_environment(context)
                profiles = json.loads(
                    model_environment.get("PYROMIND_DATAFLOW_PROFILES", "{}")
                )
                credentials.update(
                    profile["DF_API_KEY"]
                    for profile in profiles.values()
                    if profile.get("DF_API_KEY")
                )
                for credential in credentials:
                    name = (
                        "PLATFORM_SDK_SECRET_"
                        + hashlib.sha256(credential.encode()).hexdigest()
                    )
                    session.sdk_secrets.update_secrets(
                        {name: StaticSecret(value=SecretStr(credential))}
                    )
                    session.sdk_secrets.get_secret_value(name)
                credentials_done = time.monotonic()
                # Only share interpreter/workspace initialization. Credentials,
                # permissions and current task bindings remain per call.
                binding = self._sdk_binding(context.request_context)
                if self._sdk_binding(
                    session.context
                ) != binding or not self._platform_sdk_enabled(session):
                    raise PermissionError("SDK identity changed")
                environment.update(
                    await self._join_sdk_setup(session, context, binding)
                )
                if self._sdk_binding(
                    session.context
                ) != binding or not self._platform_sdk_enabled(session):
                    raise PermissionError("SDK identity changed")
                prepared = time.monotonic()
                if self._sdk_context_provider is not None:
                    sdk_context = await self._sdk_context_provider(
                        session.session_id, context.request_context
                    )
                    associations = json.loads(
                        sdk_context.get("PYROMIND_TASK_ASSOCIATIONS", "[]")
                    ) + json.loads(environment.get("PYROMIND_TASK_ASSOCIATIONS", "[]"))
                    environment.update(sdk_context)
                    if key := sdk_context.get(WORB_API_KEY_ENV):
                        name = (
                            "PLATFORM_SDK_SECRET_"
                            + hashlib.sha256(key.encode()).hexdigest()
                        )
                        secret = StaticSecret(value=SecretStr(key))
                        session.sdk_secrets.update_secrets(
                            {name: secret, WORB_API_KEY_ENV: secret}
                        )
                        session.sdk_secrets.get_secret_value(name)
                    environment["PYROMIND_TASK_ASSOCIATIONS"] = json.dumps(associations)
                logger.info(
                    "sdk.prepare conversation=%s credentials_ms=%.1f "
                    "interpreter_debug_ms=%.1f context_ms=%.1f",
                    session.session_id,
                    (credentials_done - sdk_started) * 1000,
                    (prepared - credentials_done) * 1000,
                    (time.monotonic() - prepared) * 1000,
                )
                if self._sdk_binding(
                    session.context
                ) != binding or not self._platform_sdk_enabled(session):
                    raise PermissionError("SDK identity changed")
            return environment
        if method == "role.tool.execute":
            role, name = params.get("role"), params.get("tool_name")
            configured = next(
                (
                    item
                    for item in self._delegated_definitions(session)
                    if item["name"] == role
                ),
                None,
            )
            if (
                not configured
                or not isinstance(name, str)
                or name not in configured["tools"]
                or not self._tool_allowed(session, "subagent")
            ):
                raise PermissionError("native role tool is not authorized")
            origin = TaskOrigin.model_validate(params.get("origin", {}))
            if origin.type != "subagent":
                raise PermissionError("native role tool requires a child origin")
            arguments = params.get("arguments")
            if not isinstance(arguments, dict):
                raise ValueError("role tool arguments must be an object")
            if (
                role == WORKFLOW_FAILURE_DIAGNOSIS_ROLE
                and name == "inspect_workflow_task"
            ):
                if self._platform_sdk_enabled(session):
                    try:
                        client = await self._cluster_sdk_client(session)
                    except PermissionError:
                        client = None
                    if client is not None:
                        return await asyncio.to_thread(
                            _inspect_workflow_failure,
                            client,
                            InspectWorkflowTaskAction.model_validate(arguments),
                        )
            tool_context = replace(
                await self._tool_context(session),
                request_context=replace(session.context, task_origin=origin),
            )
            arguments = await self._resolve_validation_arguments(
                session,
                name,
                arguments,
            )
            result = await self._execute_business_tool(
                session,
                name,
                arguments,
                tool_context,
                tool_call_id=params.get("tool_call_id"),
            )
            self._emit_tool_signals(session, name, result)
            return result
        if method == "chat.turn_history":
            command_id = params.get("command_id")
            if (
                self._chat_history is None
                or session.config.get("profile_id") != "echomind-chat"
                or not isinstance(command_id, str)
                or not command_id
            ):
                raise PermissionError("Chat history requires an active chat turn")
            return await self._chat_history(
                session.session_id, command_id, session.context
            )
        if method == "project.memory":
            if self._project_memory is None or not self._memory_enabled(session):
                raise PermissionError("Project memory requires an EchoMind manager")
            view = params.get("view", "decision")
            if view not in ("decision", "execution"):
                raise ValueError("Unknown project context view")
            if view == "execution" and self._execution_memory is not None:
                return await self._execution_memory(session.session_id, session.context)
            return await self._project_memory(session.session_id, session.context)
        if method == "preparation.version":
            if (
                not any(self._tool_allowed(session, name) for name in PREPARATION_TOOLS)
                or self._preparation_revision is None
            ):
                raise PermissionError("plan submission is not enabled")
            result = await self._preparation_revision(
                session.session_id, session.context
            )
            # Older runners and iteration plans expect the bare revision.
            if (
                isinstance(result, dict)
                and params.get("include_training_init") is not True
            ):
                return result["revision"]
            return result
        if method == "tool.execute":
            tool_name = params.get("tool_name")
            if not isinstance(tool_name, str):
                raise ValueError("tool_name must be a string")
            if tool_name == "subagent":
                raise PermissionError("subagent is a native runner tool")
            if tool_name in focused_reads.PARENTS:
                return await self._focused_read(session, tool_name, params)
            if not self._tool_allowed(session, tool_name) or (
                tool_name == GET_PROJECT_REWARD
                and GET_PROJECT_REWARD
                not in (session.config.get("tool_allowlist") or ())
            ):
                raise PermissionError("tool is not enabled for this conversation")
            tool_arguments = params.get("arguments")
            if not isinstance(tool_arguments, dict):
                raise ValueError("tool arguments must be an object")
            arguments = dict(tool_arguments)
            if tool_name in sdk_reads.TOOLS:
                if "origin" in params or not self._sdk_read_enabled(session, tool_name):
                    raise PermissionError(
                        "SDK reads require an authorized main session"
                    )
                return await self._sdk_read(session, tool_name, arguments)
            if tool_name in {"get_available_gpu", "run_checkpoint_eval"}:
                telemetry = {}
                if tool_name == "get_available_gpu":
                    result = await self._cluster_preflight(session, arguments)
                else:
                    if "frozen_reward" in arguments:
                        raise ValueError("The Project controls the frozen Reward")
                    origin = None
                    if (
                        "origin" not in params
                        and arguments.get("operation", "submit") in {"submit", "retry"}
                        and arguments.get("kind") in {None, "checkpoint"}
                    ):
                        origin = (session.files.load_inflight() or {}).get("run_id")
                    started = time.monotonic()
                    result = await self._checkpoint_eval(session, arguments)
                    telemetry = {
                        "timings_ms": {
                            "queue": 0,
                            "execute": round((time.monotonic() - started) * 1000),
                        },
                        "operation": arguments.get("operation", "submit"),
                    }
                    # Managed Eval has its own monitor. Only end the Main turn
                    # that submitted the run, never later user or callback turns.
                    if (
                        origin
                        and result.get("phase") == "submitted"
                        and result.get("run_id")
                        and workflow_execution_state(str(result.get("task_status")))
                        in {"pending", "running", "unknown"}
                    ):
                        session.checkpoint_wait = (origin, str(result["run_id"]))
                    if (
                        self._checkpoint_eval_changed
                        and arguments.get("operation") != "inspect"
                        and arguments.get("kind") == "test"
                        and result.get("phase") == "submitted"
                    ):
                        self._checkpoint_eval_changed(
                            session.session_id, session.context
                        )
                    if arguments.get("operation") != "inspect":
                        self._schedule_evaluations(session)
                return {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(summarize_evaluation_result(result)),
                        }
                    ],
                    "details": result,
                    **({"telemetry": telemetry} if telemetry else {}),
                    "is_error": False,
                }
            if tool_name in {"record_plan_task", "get_project_assets"}:
                if params.get("origin") is not None or tool_name not in (
                    session.config.get("tool_allowlist") or ()
                ):
                    raise PermissionError("Project tools require Main")
                if tool_name == "get_project_assets":
                    if self._project_assets is None:
                        raise PermissionError("Project assets are not enabled")
                    if arguments:
                        raise ValueError("get_project_assets takes no arguments")
                    result = await self._project_assets(
                        session.session_id, session.context
                    )
                else:
                    result = await self._update_plan_task(
                        session, PlanTaskUpdate.model_validate(arguments)
                    )
                return _plan_tool_result(result)
            if tool_name == GRAPH_REPAIR_PROPOSAL:
                if self._graph_repair_handler is None or tool_name not in (
                    session.config.get("tool_allowlist") or ()
                ):
                    raise PermissionError("Graph repair is not enabled")
                result = await self._graph_repair_handler(
                    session.session_id, arguments, session.context
                )
                return {
                    "content": [
                        {"type": "text", "text": json.dumps(result, ensure_ascii=False)}
                    ],
                    "details": result,
                    "is_error": result.get("status") == "invalid",
                }
            if tool_name in CHAT_TOOLS:
                tool_call_id = params.get("tool_call_id")
                if self._echo_chat_call is None or not isinstance(tool_call_id, str):
                    raise ValueError("EchoMind Chat Agent tool is unavailable")
                origin = params.get("origin_command_id")
                result = await self._echo_chat_call(
                    session.session_id,
                    tool_name,
                    arguments,
                    tool_call_id,
                    session.context,
                    origin if isinstance(origin, str) else None,
                )
                return {
                    "content": [
                        {"type": "text", "text": json.dumps(result, ensure_ascii=False)}
                    ],
                    "is_error": False,
                }
            if tool_name in PREPARATION_TOOLS:
                if self._preparation_call is None:
                    raise ValueError("plan tools are not configured")
                revision = params.get("preparation_revision")
                if type(revision) is not int or revision < 0:
                    raise ValueError(
                        "plan submission requires its model context revision"
                    )
                plan_started = time.monotonic()
                command = params.get("origin_command_id")
                # Autonomous evidence callbacks can lack a user command. Bind
                # their drafts to this server-side run only.
                if command is None:
                    active = session.files.load_inflight() or {}
                    run = active.get("run_id")
                    command = f"run:{run}" if isinstance(run, str) and run else None
                elif isinstance(command, str) and command:
                    command = f"command:{command}"
                can_repair = (
                    tool_name == "set_preparation_plan"
                    and isinstance(command, str)
                    and bool(command)
                    and self._read_cohort(session) == "focused"
                )
                draft = session.rejected_plan
                session.rejected_plan = None
                if "repair_id" in arguments:
                    key = arguments.pop("repair_id")
                    changes = arguments.get("plan")
                    if (
                        not can_repair
                        or not draft
                        or draft[:3] != (command, revision, key)
                        or not isinstance(changes, dict)
                    ):
                        raise ValueError(
                            "Draft expired or mismatched. Send the full plan."
                        )
                    # A no-op patch cannot resolve a missing method. Keep the
                    # same single-use key until an actual correction arrives.
                    # Changed plans still go through full policy validation.
                    if (
                        draft[4]
                        and not changes
                        and not arguments.get("training_method")
                    ):
                        session.rejected_plan = draft
                        raise ValueError(
                            f"repair_id={key}. No correction supplied. Stop repeating "
                            "this call. Set top-level training_method before plan "
                            '(SFT: "training_method":"sft"), resend entry_task_id, '
                            "route_evidence and plan={}. If unknown, ask the caller."
                        )
                    # Only plan sections carry forward. Never inherit permission,
                    # entry, approvals, training method or the baseline binding.
                    arguments["plan"] = {**draft[3], **changes}
                try:
                    result = await self._preparation_call(
                        session.session_id,
                        tool_name,
                        arguments,
                        replace(session.context, preparation_revision=revision),
                    )
                except PlanCorrectionRequired as exc:
                    plan = arguments.get("plan")
                    if (
                        not can_repair
                        or not isinstance(command, str)
                        or not isinstance(plan, dict)
                    ):
                        raise
                    key = uuid4().hex[:16]
                    session.rejected_plan = (
                        command,
                        revision,
                        key,
                        plan,
                        exc.missing_method,
                    )
                    raise ValueError(
                        f"repair_id={key}. Resend top-level fields including "
                        "entry_task_id and, for Train, training_method and "
                        "route_evidence. Include only "
                        "changed plan sections (whole lists), or plan={} if unchanged. "
                        + str(exc)
                    ) from exc
                response = _plan_tool_result(result)
                if tool_name in {"set_preparation_plan", "set_iteration_plan"}:
                    response["telemetry"] = {
                        "timings_ms": {
                            "host_total": round(
                                (time.monotonic() - plan_started) * 1000
                            )
                        }
                    }
                return response
            context_start = time.monotonic()
            tool_context = await self._tool_context(session)
            context_end = time.monotonic()
            if params.get("origin") is not None:
                origin = TaskOrigin.model_validate(params["origin"])
                if origin.type != "subagent" or not self._tool_allowed(
                    session, "subagent"
                ):
                    raise PermissionError(
                        "only authorized child calls can carry an origin"
                    )
                tool_context = replace(
                    tool_context,
                    request_context=replace(session.context, task_origin=origin),
                )
            gpu_hints = False
            if (
                tool_name == "validate_workflow_dsl"
                and "include_gpu_products" in arguments
            ):
                arguments = dict(arguments)
                requested = arguments.pop("include_gpu_products")
                if not isinstance(requested, bool):
                    raise ValueError("include_gpu_products must be boolean")
                gpu_hints = requested
                if gpu_hints and (
                    "origin" in params
                    or not self._echomind_sdk_tool_enabled(session, "get_available_gpu")
                ):
                    raise PermissionError("GPU discovery is unavailable")
            arguments = await self._resolve_validation_arguments(
                session,
                tool_name,
                arguments,
            )

            arguments_end = time.monotonic()
            if tool_name == "df_submit_pipeline" and arguments.get("replay_of_task_id"):
                # A consolidation replay has its own receipt outside the planned run.
                arguments = dict(arguments)
                arguments.pop("plan_task_id", None)
                arguments.pop("plan_attempt", None)

            async def execute(tool_arguments: JsonObject) -> JsonObject:
                return await self._execute_business_tool(
                    session,
                    tool_name,
                    tool_arguments,
                    tool_context,
                    tool_call_id=(
                        params.get("tool_call_id")
                        if isinstance(params.get("tool_call_id"), str)
                        else None
                    ),
                    origin_run_id=(
                        params.get("origin_run_id")
                        if isinstance(params.get("origin_run_id"), str)
                        else None
                    ),
                )

            if (
                not self._tracks_submission(session, tool_name)
                or "plan_task_id" not in arguments
            ):
                result = await execute(arguments)
                details = result.get("details")
                if tool_name == "validate_workflow_dsl" and isinstance(details, dict):
                    timings = details.setdefault("timings_ms", {})
                    if isinstance(timings, dict):
                        timings.update(
                            workspace_context=round(
                                (context_end - context_start) * 1000
                            ),
                            resolve_dsl=round((arguments_end - context_end) * 1000),
                            host_execute=round(
                                (time.monotonic() - arguments_end) * 1000
                            ),
                        )
                if (
                    gpu_hints
                    and self._sdk_binding(session.context)
                    == self._sdk_binding(tool_context.request_context)
                    and self._echomind_sdk_tool_enabled(session, "get_available_gpu")
                ):
                    await self._workflow_gpu_hints(session, result)
                self._emit_tool_signals(session, tool_name, result)
                return result

            binding = (arguments.pop("plan_task_id"), arguments.pop("plan_attempt", 1))
            assert self._plan_submission is not None
            async with session.submission_lock:
                previous = await self._plan_submission(
                    session.session_id,
                    *binding,
                    session.context,
                    tool_name=tool_name,
                    arguments=arguments,
                )
                if previous:
                    receipt = {"task_id": previous, "already_submitted": True}
                    return {
                        "details": receipt,
                        "is_error": False,
                        "content": [{"type": "text", "text": json.dumps(receipt)}],
                    }
                tool_context = replace(
                    tool_context,
                    request_context=replace(
                        tool_context.request_context, plan_task_id=binding[0]
                    ),
                )
                result = await execute(arguments)
                self._emit_tool_signals(session, tool_name, result)
                details = result.get("details")
                platform_id = (
                    details.get("task_id") if isinstance(details, dict) else None
                )
                assert self._plan_submission is not None
                await self._plan_submission(
                    session.session_id,
                    *binding,
                    session.context,
                    tool_name=tool_name,
                    arguments=arguments,
                    platform_task_id=platform_id
                    if isinstance(platform_id, str)
                    else None,
                    failed=bool(result.get("is_error")),
                )
            return result
        if method == "tool.cancel":
            tool_call_id = params.get("tool_call_id")
            if not isinstance(tool_call_id, str) or not tool_call_id.strip():
                raise ValueError("tool_call_id must be a non-empty string")
            return self._business_tools.cancel_call(
                session.session_id,
                tool_call_id,
            )
        if method == "input.request":
            if "preparation_tool" in params:
                return await self._handle_prepared_input(session, params)
            return await self._handle_input_request(session, params)
        if method == "input.cancel":
            request_id = params.get("request_id")
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("input cancel request_id must be a non-empty string")
            session.preparing_input_requests.discard(request_id)
            self._end_input_wait(session, request_id, cancelled=True)
            return {"cancelled": True}
        if method == "permission.cancel":
            call_id = params.get("tool_call_id")
            pending = (
                session.permission_calls.get(call_id)
                if isinstance(call_id, str)
                else None
            )
            if pending is not None and not pending.done():
                pending.set_result((False, "Terminal request cancelled"))
            return {"cancelled": True}
        if method == "permission.check":
            role = params.get("delegated_role")
            if not role and not self._tool_allowed(session, "terminal"):
                raise PermissionError("terminal execution is not enabled")
            arguments = params.get("arguments")
            tool_call_id = params.get("tool_call_id")
            if not isinstance(arguments, dict) or not isinstance(tool_call_id, str):
                raise ValueError("invalid terminal permission request")
            return await self._check_permission(
                session,
                tool_call_id,
                arguments,
                role=role,
            )
        if method == "delegation.authorize_tool":
            await self._authorize_native_role_tool(
                session,
                params.get("role"),
                params.get("tool_name"),
            )
            return {"authorized": True}
        if method == "sandbox.cancel":
            return session.sandbox_calls.cancel(params)
        if method in {"sandbox.ensure", "sandbox.exec"}:
            manager = self._sandbox_for(session)
            context = self._control_tool_context(session)
            if method == "sandbox.exec":
                if (
                    self._terminal_backend != "sandbox"
                    or not isinstance(manager, AgentSandboxExecutionManager)
                    or session.runner is None
                ):
                    raise PermissionError("Agent sandbox execution is disabled")
                return await session.sandbox_calls.execute(
                    manager, context, session.files, session.runner, params
                )
            if isinstance(manager, AgentSandboxExecutionManager):
                return await manager.ensure(
                    context,
                    session.files,
                    refresh=params.get("refresh") is True,
                    replace=params.get("replace") is True,
                    replace_id=params.get("replace_sandbox_id"),
                )
            return await manager.ensure(
                context,
                session.files,
                refresh=params.get("refresh") is True,
                replace=params.get("replace") is True,
            )
        raise ValueError(f"unsupported runner request: {method}")

    async def _authorize_native_role_tool(
        self,
        session: _PiSession,
        role: Any,
        tool: Any,
    ) -> None:
        definition = next(
            (
                item
                for item in self._delegated_definitions(session)
                if item["name"] == role
            ),
            None,
        )
        if (
            not definition
            or tool not in definition["tools"]
            or not self._tool_allowed(session, "subagent")
        ):
            raise PermissionError("delegated native tool is not authorized")

    def _emit_tool_signals(
        self, session: _PiSession, tool_name: str, result: dict[str, Any]
    ) -> None:
        signals = result.get("signals")
        details = result.get("details")
        if not isinstance(signals, list) or not isinstance(details, dict):
            return
        stop_status = _confirmed_stop_status(details)
        if (
            tool_name == "df_stop_task"
            and not result.get("is_error")
            and stop_status is not None
            and isinstance(details.get("task_id"), str)
        ):
            task_id = details["task_id"]
            self._emit_external_task_stopped(session, task_id, status=stop_status)
            session.active_external_tasks.pop(task_id, None)
        for signal in signals:
            if not isinstance(signal, dict):
                continue
            if signal.get("type") == "external_task.submitted":
                task = signal.get("task")
                if not isinstance(task, dict):
                    continue
                task_id = task.get("task_id") or details.get("task_id")
                run_id = details.get("run_id") or task_id
                output_dir = details.get("output_dir")
                kind = task.get("kind")
                if not isinstance(task_id, str) or not task_id:
                    continue
                if not isinstance(kind, str) or not kind:
                    continue
                now = datetime.now().astimezone().isoformat()
                session.active_external_tasks[task_id] = kind
                session.queue.put_nowait(
                    HarnessEvent(
                        event_id=f"external-task:{task_id}:submitted",
                        session_id=session.session_id,
                        type="external_task.submitted",
                        payload={
                            "task_id": task_id,
                            "correlation": task.get("correlation"),
                            "kind": kind,
                            "run_id": run_id if isinstance(run_id, str) else task_id,
                            "status": _external_task_status(
                                task.get("status") or details.get("status")
                            ),
                            "output_dir": (
                                output_dir if isinstance(output_dir, str) else None
                            ),
                            "attempt": details.get("attempt"),
                            "max_attempts": details.get("max_attempts"),
                            "keep_ui_lock": bool(details.get("keep_ui_lock", False)),
                            "submitted_at": now,
                            "updated_at": now,
                            "resume_pending": False,
                        },
                    )
                )
            elif signal.get("type") == "agent.message":
                content = signal.get("content")
                if isinstance(content, str) and content:
                    session.queue.put_nowait(
                        HarnessEvent(
                            session_id=session.session_id,
                            type="notice.raised",
                            payload={
                                "severity": "info",
                                "code": "business_tool_message",
                                "message": content,
                            },
                        )
                    )

    @staticmethod
    def _emit_external_task_stopped(
        session: _PiSession,
        task_id: str,
        *,
        status: Literal["stopped", "terminated"] = "stopped",
    ) -> None:
        session.queue.put_nowait(
            HarnessEvent(
                event_id=f"external-task:{task_id}:{status}",
                session_id=session.session_id,
                type="external_task.completed",
                payload={
                    "task_id": task_id,
                    "status": status,
                    "updated_at": datetime.now().astimezone().isoformat(),
                    "resume_pending": False,
                },
            )
        )

    def _control_tool_context(self, session: _PiSession) -> ToolExecutionContext:
        return ToolExecutionContext(
            conversation_id=session.session_id,
            workspace_root=session.workspace_root,
            request_context=session.context,
            model_configuration=session.model_configuration,
            extra=session.extra,
            sdk_secrets=session.sdk_secrets,
            resource_scope=session.config.get("resource_scope"),
            resource_reporter=self._resource_reporter,
        )

    async def _execute_business_tool(
        self,
        session: _PiSession,
        name: str,
        arguments: JsonObject,
        context: ToolExecutionContext,
        *,
        tool_call_id: str | None = None,
        origin_run_id: str | None = None,
    ) -> JsonObject:
        remote_debug = name == "workflow_debug" and self._terminal_backend == "sandbox"
        if remote_debug:
            await self._sandbox_for(session).debug_state_path(context, session.files)
        try:
            return await self._business_tools.execute(
                name,
                arguments,
                context,
                tool_call_id=tool_call_id,
                origin_run_id=origin_run_id,
            )
        finally:
            if remote_debug:
                await self._sandbox_for(session).push_debug_budget(
                    context, session.files
                )

    async def _tool_context(self, session: _PiSession) -> ToolExecutionContext:
        return replace(
            self._control_tool_context(session),
            workspace=await self._workspace(session),
            sdk_submissions_enabled=(
                self._platform_sdk_enabled(session)
                and self._sdk_context_provider is not None
            ),
        )

    @staticmethod
    def _cancel_permissions(session: _PiSession, reason: str) -> None:
        for future in session.permission_calls.values():
            if not future.done():
                future.set_result((False, reason))

    async def _check_permission(
        self,
        session: _PiSession,
        tool_call_id: str,
        arguments: dict[str, Any],
        *,
        role: Any = None,
    ) -> dict[str, Any]:
        if tool_call_id in session.permission_calls:
            raise ValueError("terminal permission call is already pending")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[tuple[bool, str | None]] = loop.create_future()
        session.permission_calls[tool_call_id] = future
        try:
            if role:
                await self._authorize_native_role_tool(session, role, "terminal")
            if future.done():
                allow, reason = future.result()
                return {"allow": allow, "reason": reason}
            if not self._permissions.requires_confirmation(tool_call_id, arguments):
                return {"allow": True}
            while session.pending_permission is not None:
                await asyncio.wait(
                    (session.pending_permission.released, future),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if future.done():
                    allow, reason = future.result()
                    return {"allow": allow, "reason": reason}

            permission_id = uuid4().hex
            pending = _PendingPermission(permission_id, future, loop.create_future())
            run_id = str((session.files.load_inflight() or {}).get("run_id") or "")
            session.files.save_pending_permission(
                {
                    "permission_id": permission_id,
                    "operation_id": tool_call_id,
                    "run_id": run_id,
                }
            )
            session.pending_permission = pending
            allow = False
            try:
                session.queue.put_nowait(
                    HarnessEvent(
                        session_id=session.session_id,
                        type="permission.requested",
                        run_id=run_id,
                        payload={
                            "permission_id": permission_id,
                            "operation_ids": [tool_call_id],
                            "description": (
                                "Allow risky terminal command: "
                                f"{arguments.get('command')}"
                            ),
                            "choices": ["allow_once", "deny"],
                        },
                    )
                )
                allow, reason = await future
                return {
                    "allow": allow,
                    "reason": reason or "User denied terminal command",
                }
            finally:
                try:
                    self._emit_permission_resolved(
                        session, permission_id, run_id, allow
                    )
                    session.files.clear_pending_permission(permission_id)
                finally:
                    session.pending_permission = None
                    pending.released.set_result(None)
        finally:
            session.permission_calls.pop(tool_call_id, None)

    @staticmethod
    def _emit_permission_resolved(
        session: _PiSession, permission_id: str, run_id: str, allow: bool
    ) -> None:
        session.queue.put_nowait(
            HarnessEvent(
                session_id=session.session_id,
                event_id=f"{session.session_id}:permission:{permission_id}:resolved",
                type="permission.resolved",
                run_id=run_id,
                payload={
                    "permission_id": permission_id,
                    "decision": "allow_once" if allow else "deny",
                },
            )
        )

    async def _runner_event(self, session: _PiSession, frame: dict[str, Any]) -> None:
        frame = {
            name: _mask_sdk_output(session.sdk_secrets, value)
            for name, value in frame.items()
        }
        kind = frame.get("kind")
        payload = frame.get("payload")
        if not isinstance(payload, dict):
            payload = {}
        run_id = str(frame.get("runId") or "")
        if (
            kind == "execution.policy.updated"
            and payload.get("automatic_turns_suspended") is True
        ):
            self._suspend_inputs(session)
        if isinstance(kind, str) and kind.startswith("subagent."):
            if kind == "subagent.started":
                session.active_subagents.add(run_id)
            elif kind == "subagent.finished":
                session.active_subagents.discard(run_id)
            for event in translate_runner_event(frame):
                session.queue.put_nowait(event)
            if kind == "subagent.finished" and payload.get("mutated"):
                # A child's workflow completion must not finish the parent run.
                session.queue.put_nowait(await self._completion_event(session, frame))
            return
        if kind == "agent.started":
            session.running = True
            session.files.save_inflight(
                {
                    "run_id": run_id,
                    "turn_id": frame.get("turnId"),
                    "task_id": frame.get("taskId"),
                }
            )
        elif kind == "run.finished":
            active_run = session.files.load_inflight() or {}
            if session.running and active_run.get("run_id") not in {None, run_id}:
                logger.info("Ignoring stale Pi completion %s", run_id)
                return
            if run_id in session.finished_runs:
                return
            session.finished_runs.add(run_id)
            if session.checkpoint_wait and session.checkpoint_wait[0] == run_id:
                session.checkpoint_wait = None
            session.running = False
            try:
                completion = await self._completion_event(session, frame)
            except asyncio.CancelledError:
                # Control RPC termination can interrupt a remote snapshot read.
                # The exit handler must still be able to settle this run.
                session.finished_runs.discard(run_id)
                raise
            inflight = session.files.load_inflight() or {"run_id": run_id}
            session.files.save_pending_completion(
                run_id,
                {
                    "completion": completion.model_dump(mode="json"),
                    "workflow_modified": bool(inflight.get("workflow_modified")),
                },
            )
            session.files.save_inflight(
                {
                    **inflight,
                    "completion": completion.model_dump(mode="json"),
                }
            )
            session.queue.put_nowait(completion)
            session.finishing_runs.add(run_id)
            logger.info(
                "pi.run_finished conversation_id=%s run_id=%s outcome=%s",
                session.session_id,
                run_id,
                payload.get("outcome"),
            )
            return
        else:
            self._record_inflight(session, kind, payload, frame, run_id)
        for event in translate_runner_event(frame):
            session.queue.put_nowait(event)
            if (
                session.eval_monitor is not None
                and not session.eval_monitor.done()
                and _platform_submission_completed(event)
            ):
                # A hint only. The watcher still verifies the signed receipt
                # and accepted training graph before starting preflight.
                session.checkpoint_wakeup.set()
        if kind == "tool.completed" and _is_workflow_mutation(
            session.workspace_root,
            payload,
            execution_root=self._execution_workspace_root(session),
        ):
            source_event_id = str(frame.get("eventId") or uuid4().hex)
            inflight = session.files.load_inflight() or {"run_id": run_id}
            session.files.save_inflight({**inflight, "workflow_modified": True})
            session.queue.put_nowait(
                HarnessEvent(
                    session_id=session.session_id,
                    run_id=run_id,
                    event_id=f"{source_event_id}:workflow-modified",
                    type="workflow.modified",
                    payload={},
                )
            )

    async def _completion_event(
        self, session: _PiSession, frame: dict[str, Any]
    ) -> HarnessEvent:
        payload = frame.get("payload") or {}
        # New runners freeze the file before starting queued follow-ups. The
        # fallback is for interrupted/recovered runs without a native finish.
        snapshot_error = bool(payload.get("workflow_snapshot_error"))
        dsl = payload.get("workflow_dsl")
        if dsl is not None and not isinstance(dsl, str):
            dsl = None
            snapshot_error = True
        if dsl is None and not snapshot_error:
            try:
                dsl = await self._read_workflow(session)
            except (OSError, UnicodeError, RuntimeError, SandboxAuthorizationRequired):
                dsl = None
                snapshot_error = True
        normalized: JsonObject = {
            "dsl": dsl,
            "snapshot_error": snapshot_error,
            "checkpoint_entry_id": payload.get("checkpoint_entry_id"),
        }
        outcome = payload.get("outcome") or {}
        if (
            (session.closing and outcome.get("status") == "cancelled")
            or frame.get("eventId") == f"{frame.get('runId')}:recovered"
            or outcome.get("error_code") == "pi_runner_exited"
        ):
            normalized["recoverable"] = "runner_exit"
        elif outcome.get("error_code") in {
            "model_error",
            "runner_error",
            "model_empty_response",
        } and re.search(
            r"(?i)\b(429|50[0234])\b|timeout|timed out|rate limit|overloaded"
            r"|connection (reset|closed)|fetch failed|ECONNRESET",
            str(outcome.get("message") or ""),
        ):
            normalized["recoverable"] = "model_transient"

        for event in translate_runner_event(frame):
            if event.type == "status.changed":
                normalized["status"] = event.payload["status"]
            elif event.type == "notice.raised":
                normalized["error"] = dict(event.payload)
        run_id = str(frame["runId"])
        return HarnessEvent(
            session_id=session.session_id,
            run_id=run_id,
            turn_id=frame.get("turnId"),
            task_id=frame.get("taskId"),
            event_id=f"{session.session_id}:{run_id}:finished",
            source_event_id=str(frame.get("eventId") or run_id),
            type="run.finished",
            payload=normalized,
        )

    def _record_inflight(
        self,
        session: _PiSession,
        kind: Any,
        payload: dict[str, Any],
        frame: dict[str, Any],
        run_id: str,
    ) -> None:
        if kind not in (
            "message.started",
            "message.completed",
            "tool.started",
            "tool.completed",
            "tool.failed",
        ):
            return
        inflight = session.files.load_inflight() or {"run_id": run_id}
        if kind == "message.started":
            if isinstance(frame.get("turnId"), str):
                inflight["turn_id"] = frame["turnId"]
            if payload.get("role") == "assistant":
                inflight["message_id"] = payload.get("message_id")
        elif kind == "message.completed":
            inflight.pop("message_id", None)
        elif kind in {"tool.started", "tool.completed", "tool.failed"}:
            operation_id = tool_operation_id(payload, frame.get("turnId"))
            if isinstance(operation_id, str):
                operations = self._inflight_operations(inflight)
                if kind == "tool.started":
                    operations[operation_id] = frame.get("turnId")
                else:
                    operations.pop(operation_id, None)
                inflight.pop("operation_id", None)
                inflight["operations"] = operations
        session.files.save_inflight(inflight)

    @staticmethod
    def _inflight_operations(inflight: dict[str, Any]) -> dict[str, str | None]:
        operations = dict(inflight.get("operations") or {})
        operation_id = inflight.get("operation_id")
        if isinstance(operation_id, str):
            operations.setdefault(operation_id, inflight.get("turn_id"))
        return operations

    def _finish_inflight_items(
        self, session: _PiSession, inflight: dict[str, Any], error_code: str
    ) -> None:
        run_id = str(inflight.get("run_id") or "")
        task_id = inflight.get("task_id")
        message_id = inflight.get("message_id")
        if isinstance(message_id, str):
            session.queue.put_nowait(
                HarnessEvent(
                    event_id=f"{run_id}:interrupted-message:{message_id}",
                    session_id=session.session_id,
                    type="message.completed",
                    run_id=run_id,
                    turn_id=inflight.get("turn_id"),
                    task_id=task_id,
                    payload={"message_id": message_id, "role": "assistant"},
                )
            )
        for operation_id, turn_id in self._inflight_operations(inflight).items():
            session.queue.put_nowait(
                HarnessEvent(
                    event_id=f"{run_id}:interrupted-operation:{operation_id}",
                    session_id=session.session_id,
                    type="operation.failed",
                    run_id=run_id,
                    turn_id=turn_id,
                    task_id=task_id,
                    payload={"operation_id": operation_id, "error_code": error_code},
                )
            )

    async def _recover_inflight(self, session: _PiSession) -> None:
        pending = session.files.load_pending_completions()
        for run_id, record in pending.items():
            if record.get("workflow_modified"):
                session.queue.put_nowait(
                    HarnessEvent(
                        session_id=session.session_id,
                        run_id=run_id,
                        type="workflow.modified",
                        payload={},
                    )
                )
            session.queue.put_nowait(HarnessEvent.model_validate(record["completion"]))
        permission = session.files.load_pending_permission()
        if permission and isinstance(permission.get("permission_id"), str):
            permission_id = permission["permission_id"]
            self._emit_permission_resolved(
                session, permission_id, str(permission.get("run_id") or ""), False
            )
            session.files.clear_pending_permission(permission_id)
        inflight = session.files.load_inflight()
        if inflight is None:
            return
        run_id = str(inflight.get("run_id") or "")
        if run_id.startswith("usage:") and set(inflight) == {"run_id"}:
            session.files.clear_inflight()
            return
        if run_id in pending:
            return
        if inflight.get("workflow_modified"):
            session.queue.put_nowait(
                HarnessEvent(
                    session_id=session.session_id,
                    run_id=run_id,
                    event_id=f"{run_id}:recovered-workflow-modified",
                    type="workflow.modified",
                    payload={},
                )
            )
        saved_completion = inflight.get("completion")
        if isinstance(saved_completion, dict):
            session.queue.put_nowait(HarnessEvent.model_validate(saved_completion))
            return
        self._finish_inflight_items(session, inflight, "runner_restarted")
        permission_id = inflight.get("permission_id")
        if isinstance(permission_id, str):
            session.queue.put_nowait(
                HarnessEvent(
                    session_id=session.session_id,
                    type="permission.resolved",
                    run_id=run_id,
                    turn_id=inflight.get("turn_id"),
                    task_id=inflight.get("task_id"),
                    payload={"permission_id": permission_id, "decision": "deny"},
                )
            )
        completion = await self._completion_event(
            session,
            {
                "runId": run_id,
                "turnId": inflight.get("turn_id"),
                "taskId": inflight.get("task_id"),
                "eventId": f"{run_id}:recovered",
                "kind": "run.finished",
                "sessionId": session.session_id,
                "payload": {"outcome": {"status": "suspended"}},
            },
        )
        session.files.save_inflight(
            {**inflight, "completion": completion.model_dump(mode="json")}
        )
        session.queue.put_nowait(completion)

    async def _sync_xyflow(self, session: _PiSession, xyflow: dict[str, Any]) -> None:
        event_id = await self._stage_xyflow(session, xyflow)
        await self._ensure_runner(session)
        if event_id is None:
            return
        await self._append_workflow_context(session, event_id)

    async def _stage_xyflow(
        self, session: _PiSession, xyflow: dict[str, Any]
    ) -> str | None:
        dsl = await asyncio.to_thread(convert_xyflow_to_dsl, xyflow)
        await self._write_workflow(session, dsl)
        return await self._save_input_workflow(
            session, uuid4().hex, dsl=dsl, canvas=xyflow
        )

    async def _append_workflow_context(
        self, session: _PiSession, event_id: str
    ) -> None:
        assert session.runner is not None
        checkpoint = await session.runner.request(
            "context.append",
            {
                "content": (
                    "<system_reminder>The workflow canvas supplied by the Product "
                    "request was synchronized to the workspace.</system_reminder>"
                ),
                "details": {"workflow_event_id": event_id},
                "trigger_turn": False,
            },
        )
        if isinstance(checkpoint, dict) and isinstance(
            checkpoint.get("checkpoint_entry_id"), str
        ):
            index = session.files.load_checkpoint_index()
            index[event_id] = checkpoint["checkpoint_entry_id"]
            session.files.save_checkpoint_index(index)

    async def _save_input_workflow(
        self,
        session: _PiSession,
        event_id: str,
        *,
        dsl: str,
        canvas: dict[str, Any],
    ) -> str | None:
        signature = _workflow_signature(dsl, canvas)
        if signature == session.last_workflow_signature:
            return None
        # An empty canvas is only a handshake, not workflow content: stay
        # silent until real content exists. Once content has been emitted,
        # clearing back to empty is a real change and is broadcast.
        if session.last_workflow_signature is None and _is_empty_canvas(canvas):
            return None
        request = SaveWorkflowCanvasEventSnapshotRequest(
            sessionId=session.session_id,
            eventId=event_id,
            snapshotRole="in",
            workflowDslData=dsl,
            workflowXyflowData=canvas,
        )
        await asyncio.to_thread(
            FileWorkflowCanvasStore(
                session.workspace_root, session.session_id
            ).save_event_snapshot,
            request,
        )
        session.last_workflow_signature = signature
        return event_id

    async def finalize_run(
        self,
        handle: SessionHandle,
        completion: HarnessEvent,
        workflow_event_id: str | None,
    ) -> WorkflowState | None:
        session = self._session(handle.session_id)
        try:
            return await self._finalize_run(session, completion, workflow_event_id)
        finally:
            if completion.run_id:
                session.finishing_runs.discard(completion.run_id)

    async def _finalize_run(
        self,
        session: _PiSession,
        completion: HarnessEvent,
        workflow_event_id: str | None,
    ) -> WorkflowState | None:
        dsl = completion.payload.get("dsl")
        workflow = None
        if workflow_event_id is not None and completion.payload.get("snapshot_error"):
            raise OSError("The final workflow file could not be read")
        if workflow_event_id is not None and isinstance(dsl, str):
            try:
                canvas = await asyncio.to_thread(convert_dsl_to_xyflow, dsl)
            except Exception:
                canvas = None
            snapshot = await asyncio.to_thread(
                FileWorkflowCanvasStore(
                    session.workspace_root, session.session_id
                ).save_event_snapshot,
                SaveWorkflowCanvasEventSnapshotRequest(
                    sessionId=session.session_id,
                    eventId=workflow_event_id,
                    snapshotRole="out",
                    workflowDslData=dsl,
                    workflowXyflowData=canvas,
                    eventType="pi.workflow.updated",
                ),
            )
            checkpoint = completion.payload.get("checkpoint_entry_id")
            if isinstance(checkpoint, str) and checkpoint:
                index = session.files.load_checkpoint_index()
                index[workflow_event_id] = checkpoint
                session.files.save_checkpoint_index(index)
            workflow = WorkflowState(
                resource_id="pyromind_workflow",
                version=snapshot.version_id,
                dsl=dsl,
                canvas=canvas,
            )
        inflight = session.files.load_inflight()
        if inflight and inflight.get("run_id") == completion.run_id:
            session.files.clear_inflight()
        if completion.run_id:
            session.files.clear_pending_completion(completion.run_id)
        return workflow

    @staticmethod
    def _handle(session: _PiSession) -> SessionHandle:
        return SessionHandle(
            session_id=session.session_id,
            adapter_session_ref=session.session_id,
            harness_id="pi",
            has_dialogue_session=session.config.get("session_relay") is not None,
            adapter_delivers_delegated_results=bool(
                session.config.get("delegated_roles")
            ),
            # The capability is active only when the adapter supports it and the
            # session explicitly enables it.
            capabilities=PI_CAPABILITIES.model_copy(
                update={"user_input_reply": session.user_input_enabled}
            ),
        )


def _inspect_workflow_failure(
    client: PyroMindAPIClient, action: InspectWorkflowTaskAction
) -> JsonObject:
    try:
        with client:
            result = inspect_workflow_task(
                client,
                action.task_id,
                node_id=action.node_id,
                include_log=action.include_log,
                tail_lines=action.tail_lines,
                max_log_chars=action.max_log_chars,
            )
    except (WorkflowInspectionError, ValueError) as exc:
        return {
            "content": [{"type": "text", "text": str(exc)}],
            "details": {},
            "is_error": True,
        }
    if result.log:
        result.log = redact_text_secrets(result.log)
    if result.error:
        result.error = redact_text_secrets(result.error)
    for node in result.nodes:
        if node.error:
            node.error = redact_text_secrets(node.error)
    details = result.model_dump(mode="json", exclude_none=True)
    return {
        "content": [{"type": "text", "text": json.dumps(details, ensure_ascii=False)}],
        "details": details,
        "is_error": False,
    }


def _checkpoint_watch_progress(
    watch: dict, rows: list[dict], observed: set[int]
) -> JsonObject:
    watch = comparison_watch(watch, rows, observed)
    latest = latest_watch_attempts(watch, rows)
    progress: JsonObject = {}
    if failed := retryable_watch_attempts(watch, latest):
        progress["retryable_steps"] = [row["step"] for row in failed]
        progress["retry_request"] = {
            "operation": "retry_failed",
            "training_run": watch["training_run"],
        }
    if missing := sorted(observed.difference(latest)):
        progress["pending_steps"] = [*missing]
    if not latest:
        return {
            **progress,
            "status": "waiting",
            "reason": "checkpoint_manifest_pending",
        }

    attempts = []
    for step, row in sorted(latest.items()):
        receipt = row["receipt"]
        attempt = {"step": step, "attempt_id": row["id"], "status": row["status"]}
        if receipt.get("phase"):
            attempt["phase"] = receipt["phase"]
        elif row["status"] == "waiting" and not receipt.get("run_id"):
            attempt["phase"] = "waiting_submission"
        if receipt.get("run_id"):
            attempt["run_id"] = receipt["run_id"]
        if blocker := checkpoint_submission_blocker(receipt):
            attempt["submission_blocker"] = blocker
        attempts.append(attempt)
    pending = all(
        item["status"] == "waiting" and "run_id" not in item for item in attempts
    )
    return {
        **progress,
        "status": "waiting" if pending else "watching",
        "reason": (
            "checkpoint_submission_pending"
            if pending
            else "checkpoint_attempts_registered"
        ),
        "attempts": attempts,
    }


def _mask_sdk_output(secrets: SecretRegistry, value: Any) -> Any:
    if isinstance(value, str):
        return secrets.mask_secrets_in_output(value)
    if isinstance(value, dict):
        return {name: _mask_sdk_output(secrets, item) for name, item in value.items()}
    if isinstance(value, list):
        return [_mask_sdk_output(secrets, item) for item in value]
    return value


def _model_config(configuration: JsonObject) -> dict[str, Any]:
    model = str(configuration.get("model") or os.getenv("LLM_MODEL") or "gpt-4o")
    base_url = configuration.get("base_url")
    if not configuration.get("managed_gateway"):
        base_url = os.getenv("LLM_BASE_URL") or base_url
    provider, model_id = _resolve_model(
        model, base_url if isinstance(base_url, str) else None
    )
    api = _resolve_api(
        configuration.get("api"),
        base_url if isinstance(base_url, str) else None,
    )
    context_window = _resolve_context_window(
        configuration.get("context_window"),
        model_id,
        base_url if isinstance(base_url, str) else None,
    )
    thinking_level = configuration.get("thinking_level")
    return {
        "provider": provider,
        "id": model_id,
        **({"base_url": base_url} if isinstance(base_url, str) and base_url else {}),
        **({"api": api} if api is not None else {}),
        **(
            {"thinking_level": thinking_level}
            if isinstance(thinking_level, str)
            else {}
        ),
        **({"context_window": context_window} if context_window else {}),
    }


def _session_config(spec: SessionSpec) -> dict[str, Any]:
    return {
        "session_id": spec.conversation_id,
        **(
            {
                "managed_gateway": True,
                "key_ref": spec.model_configuration.get("key_ref"),
                "key_owner": spec.model_configuration.get("key_owner"),
            }
            if spec.model_configuration.get("managed_gateway")
            else {}
        ),
        **({"resource_scope": spec.resource_scope} if spec.resource_scope else {}),
        **(
            {"session_relay": spec.session_relay.model_dump(mode="json")}
            if spec.session_relay
            else {}
        ),
        "product_instructions": spec.product_instructions,
        "replace_default_prompt": spec.replace_default_prompt,
        "profile_id": spec.profile_id,
        "command_allowlist": spec.command_allowlist,
        "tool_allowlist": spec.tool_allowlist,
        "skill_allowlist": spec.skill_allowlist,
        "delegated_roles": [
            role.model_dump(mode="json") for role in spec.delegated_roles
        ]
        if spec.delegated_roles is not None
        else None,
        "protocol_version": PROTOCOL_VERSION,
        "model": _model_config(spec.model_configuration),
        **(
            {"resource_limits": spec.resource_limits.model_dump(mode="json")}
            if spec.resource_limits is not None
            else {}
        ),
        "user_input_enabled": spec.user_input_enabled,
        "extra": _safe_session_extra(spec.extra),
    }


_SANDBOX_EXTRA_KEYS = frozenset(
    {"image", "cpu", "memory", "gpu", "gpu_card", "mount_path"}
)


def _safe_session_extra(extra: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "env",
        "storage_base_url",
        "storage_api_base_url",
        "dataset_cleaning_output_root",
        "training_analysis_api_base",
        "training_analysis_timeout_seconds",
    }
    safe: dict[str, Any] = {
        key: value
        for key, value in extra.items()
        if key in allowed and isinstance(value, (str, int, float, bool))
    }
    sandbox = extra.get("sandbox")
    if isinstance(sandbox, dict):
        configured = {
            key: value
            for key, value in sandbox.items()
            if key in _SANDBOX_EXTRA_KEYS
            and isinstance(value, (str, int))
            and not isinstance(value, bool)
        }
        if configured:
            safe["sandbox"] = configured
    return safe


def _uses_gateway_keys(config: dict[str, Any]) -> bool:
    # Older EchoMind snapshots only know the URL. When a server gateway is
    # configured, never send its current key to a different historical URL.
    return config.get("managed_gateway") is True or (
        config.get("profile_id") in {"echomind", "echomind-chat"}
        and bool(os.getenv("LLM_BASE_URL") or os.getenv("ECHOMIND_LLM_GATEWAYS_FILE"))
    )


def _restored_model_configuration(
    config: dict[str, Any],
    *,
    require_api_key: bool = True,
) -> dict[str, Any]:
    model = config.get("model")
    if not isinstance(model, dict):
        return {}
    configuration = {
        "model": model.get("id"),
        "base_url": model.get("base_url"),
        "api": model.get("api"),
        "context_window": model.get("context_window"),
        "thinking_level": model.get("thinking_level"),
    }
    if _uses_gateway_keys(config):
        configuration.update(
            managed_gateway=True,
            key_ref=config.get("key_ref"),
            key_owner=config.get("key_owner"),
        )
    if require_api_key:
        configuration["api_key"] = _api_key(configuration)
    return configuration


def _resolve_model(model: str, base_url: str | None) -> tuple[str, str]:
    if base_url and "openrouter.ai" in base_url.lower():
        return "openrouter", model.removeprefix("openrouter/")
    if base_url:
        return "openai", model.removeprefix("openai/")
    if "/" in model:
        provider, model_id = model.split("/", 1)
        return provider, model_id
    return "openai", model


def _resolve_api(value: Any, base_url: str | None) -> str | None:
    if value is not None:
        if value not in {"openai-completions", "openai-responses"}:
            raise ValueError(f"unsupported Pi model API: {value}")
        return str(value)
    if not base_url:
        return None
    hostname = (urlparse(base_url).hostname or "").lower()
    if hostname == "api.openai.com":
        return None
    return "openai-completions"


def _resolve_context_window(
    value: Any, model_id: str, base_url: str | None
) -> int | None:
    if value is not None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("context_window must be a positive integer")
        return value
    if re.fullmatch(
        r"(?:deepseek/)?deepseek-(?:flash|v4(?:\.1)?-flash|v4-pro)(?:-\d{4,8})?",
        model_id,
        re.IGNORECASE,
    ):
        return 1_000_000
    if "deepseek-v4" in model_id.lower():
        return 200_000
    if base_url and (urlparse(base_url).hostname or "").lower() != "api.openai.com":
        return 128_000
    return None


def _workflow_signature(dsl: str, canvas: dict[str, Any] | None) -> str:
    payload = json.dumps(
        {"canvas": canvas, "dsl": dsl}, ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_empty_canvas(canvas: dict[str, Any] | None) -> bool:
    return canvas is not None and not canvas.get("nodes") and not canvas.get("edges")


def _platform_submission_completed(event: HarnessEvent) -> bool:
    if event.type != "operation.completed" or event.payload.get("name") != "terminal":
        return False
    details = event.payload.get("details")
    output = event.payload.get("output")
    return (
        isinstance(details, dict)
        and details.get("execution_mode") == "platform"
        and isinstance(output, list)
        and any(
            isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(text := part.get("text"), str)
            and "Workflow submission: platform_create completed" in text
            for part in output
        )
    )


def _is_workflow_mutation(
    workspace_root: Path,
    payload: dict[str, Any],
    *,
    execution_root: str | None = None,
) -> bool:
    """Report whether a write/edit tool call targeted the workflow DSL file.

    ``execution_root`` is the sandbox-side conversation root; when it is None the
    tool paths come from the host filesystem and are resolved against
    ``workspace_root``.
    """
    if payload.get("tool_name") not in {"write", "edit"}:
        return False
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict):
        return False
    value = arguments.get("path")
    if not isinstance(value, str) or not value:
        return False
    if execution_root is not None:
        root = PurePosixPath(execution_root)
        target = PurePosixPath(value)
        if not target.is_absolute():
            target = root / target
        workflow = root / _WORKFLOW_PATH.as_posix()
        return posixpath.normpath(str(target)) == posixpath.normpath(str(workflow))
    path = Path(value)
    target = path.resolve() if path.is_absolute() else (workspace_root / path).resolve()
    return target == (workspace_root / _WORKFLOW_PATH).resolve()


def _api_key(configuration: dict[str, Any]) -> str:
    if configuration.get("managed_gateway") is True:
        return gateway_key(
            str(configuration.get("base_url") or "https://api.openai.com/v1"),
            configuration.get("key_ref"),
            configuration.get("key_owner"),
        )
    env_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    value = configuration.get("api_key") or env_key
    if env_key and os.getenv("LLM_BASE_URL"):
        value = env_key
    if not isinstance(value, str) or not value:
        raise ValueError("Pi requires LLM_API_KEY or OPENAI_API_KEY")
    return value


def _runner_content(content: Any) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, TextContent):
            raise ValueError("Pi version two currently accepts text content only")
        blocks.append({"type": "text", "text": block.text})
    return blocks


def _history_synced(session_id: str) -> HarnessEvent:
    return HarnessEvent(
        event_id=f"{session_id}:history-synced",
        session_id=session_id,
        type="history.synced",
    )


def _confirmed_stop_status(
    details: dict[str, Any],
) -> Literal["stopped", "terminated"] | None:
    if (
        details.get("stopped") is not True
        or details.get("terminal_confirmed") is not True
    ):
        return None
    value = details.get("platform_status")
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if normalized in {"stopped", "cancelled", "canceled"}:
        return "stopped"
    return "terminated" if normalized == "terminated" else None


def _external_task_status(value: Any) -> str:
    normalized = str(value or "pending").strip().lower()
    return {
        "success": "succeeded",
        "succeeded": "succeeded",
        "error": "failed",
        "failed": "failed",
        "terminated": "terminated",
        "stopped": "stopped",
        "waiting": "waiting",
        "running": "running",
        "pending": "pending",
    }.get(normalized, "pending")


def _restore_external_tasks(root: Path) -> tuple[ExternalTaskState, ...]:
    try:
        snapshot = ConversationSnapshot.model_validate_json(
            (root / "product" / "snapshot.json").read_bytes()
        )
    except (OSError, ValueError):
        return ()
    return snapshot.external_tasks


def _restore_active_external_tasks(root: Path) -> dict[str, str]:
    return {
        task.task_id: task.kind
        for task in _restore_external_tasks(root)
        if task.status in {"pending", "running"}
    }


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _prepare_workspace(
    root: Path, *, create: bool, prepare_public_data: bool = True
) -> None:
    """Validate the local conversation directory.

    ``prepare_public_data`` is False for sandbox sessions: their authoritative
    ``public_data`` lives in the execution workspace, so the local directory only
    holds control-plane state.
    """
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError(
            f"PI_WORKSPACE_INVALID: conversation root must be a real directory: {root}"
        )
    canonical_root = root.resolve(strict=True)
    if canonical_root != root:
        raise RuntimeError(
            f"PI_WORKSPACE_INVALID: conversation root resolves outside itself: {root}"
        )
    root.chmod(0o700)
    if not prepare_public_data:
        return

    public_data = root / "public_data"
    if public_data.is_symlink():
        raise RuntimeError(
            "PI_WORKSPACE_INVALID: public_data must not be a symbolic link"
        )
    try:
        public_data.mkdir(mode=0o700, exist_ok=True)
    except FileExistsError as exc:
        raise RuntimeError(
            "PI_WORKSPACE_INVALID: public_data must be a directory"
        ) from exc
    if not public_data.is_dir() or public_data.resolve(strict=True).parent != root:
        raise RuntimeError(
            "PI_WORKSPACE_INVALID: public_data must stay inside the conversation root"
        )
    public_data.chmod(0o700)


def _plan_tool_result(result: JsonObject) -> JsonObject:
    text = json.dumps(result, ensure_ascii=False)
    # The reply carries both the object and its JSON string, escaped a second time.
    size = len(text.encode())
    if size > MAX_FRAME_BYTES // 2 or (
        size + len(json.dumps(text, ensure_ascii=False).encode())
        > MAX_FRAME_BYTES - 256
    ):
        summary: JsonObject = {
            key: result[key]
            for key in (
                "phase",
                "revision",
                "project_id",
                "plan_sequence",
                "approval_required",
                "execution_status",
                "message",
                "task_id",
                "attempt",
                "business_status",
                "platform_task_id",
            )
            if key in result
        }
        summary["truncated"] = True
        if "resources" in result:
            summary["message"] = (
                f"Large asset index. Read the approved plan in {PLAN_PATH}."
            )
        result = summary
        text = json.dumps(result, ensure_ascii=False)
    return {
        "content": [{"type": "text", "text": text}],
        "details": result,
        "is_error": False,
    }


def _write_workspace_text(workspace: BaseWorkspace, relative: Path, value: str) -> None:
    if isinstance(workspace, LocalWorkspace):
        _atomic_text(Path(workspace.working_dir) / relative, value)
        return
    with tempfile.TemporaryDirectory(prefix="pi-workspace-write-") as directory:
        source = Path(directory) / relative.name
        source.write_text(value, encoding="utf-8")
        result = workspace.file_upload(source, relative.as_posix())
        if not result.success:
            raise OSError(
                result.error or f"cannot write workspace file: {relative.as_posix()}"
            )


def _delete_workspace_file(workspace: BaseWorkspace, relative: Path) -> None:
    if isinstance(workspace, LocalWorkspace):
        (Path(workspace.working_dir) / relative).unlink(missing_ok=True)
        return
    result = workspace.execute_command(f"rm -f {shlex.quote(relative.as_posix())}")
    if result.exit_code != 0:
        raise OSError(
            result.stderr or result.stdout or f"cannot delete {relative.as_posix()}"
        )


def _prepare_pi_runtime_directories(root: Path) -> None:
    pi_directory = root / "pi"
    if pi_directory.is_symlink():
        raise RuntimeError("PI_WORKSPACE_INVALID: pi must not be a symbolic link")
    try:
        pi_directory.mkdir(mode=0o700, exist_ok=True)
    except FileExistsError as exc:
        raise RuntimeError("PI_WORKSPACE_INVALID: pi must be a directory") from exc
    if not pi_directory.is_dir() or pi_directory.resolve(strict=True).parent != root:
        raise RuntimeError(
            "PI_WORKSPACE_INVALID: pi must stay inside the conversation root"
        )
    pi_directory.chmod(0o700)

    terminal_output = pi_directory / "terminal-output"
    if terminal_output.is_symlink():
        raise RuntimeError(
            "PI_WORKSPACE_INVALID: terminal-output must not be a symbolic link"
        )
    try:
        terminal_output.mkdir(mode=0o700, exist_ok=True)
    except FileExistsError as exc:
        raise RuntimeError(
            "PI_WORKSPACE_INVALID: terminal-output must be a directory"
        ) from exc
    if (
        not terminal_output.is_dir()
        or terminal_output.resolve(strict=True).parent != pi_directory
    ):
        raise RuntimeError("PI_WORKSPACE_INVALID: terminal-output must stay inside pi")
    terminal_output.chmod(0o700)


def _copy_public_data_for_fork(source: Path, target: Path) -> None:
    if target.exists():
        raise FileExistsError(f"Pi fork target already exists: {target.name}")
    _prepare_workspace(source, create=False)
    try:
        _prepare_workspace(target, create=True)
        shutil.copytree(
            source / "public_data",
            target / "public_data",
            dirs_exist_ok=True,
            symlinks=False,
            ignore=lambda directory, names: [
                name for name in names if (Path(directory) / name).is_symlink()
            ],
        )
    except Exception:
        if target.exists() and not target.is_symlink():
            shutil.rmtree(target)
        raise


def _copy_business_tool_outputs_for_fork(
    source: PiSessionFiles,
    target: PiSessionFiles,
) -> None:
    source_directory = source.terminal_output_directory
    if source_directory.is_symlink():
        raise RuntimeError(
            "PI_WORKSPACE_INVALID: terminal-output must not be a symbolic link"
        )
    if not source_directory.exists():
        return
    if not source_directory.is_dir() or source_directory.resolve(
        strict=True
    ).parent != source.directory.resolve(strict=True):
        raise RuntimeError("PI_WORKSPACE_INVALID: terminal-output must stay inside pi")

    for path in source_directory.iterdir():
        output_id = parse_business_tool_output_filename(path.name)
        if output_id is None:
            continue
        text = source.load_business_tool_output(output_id)
        saved = target.save_business_tool_output(text)
        if saved.sha256 != output_id:
            raise RuntimeError("copied business tool output hash does not match source")


def _remove_created_workspace(root: Path, conversation_root: Path) -> None:
    if root.parent != conversation_root or root.is_symlink() or not root.exists():
        return
    shutil.rmtree(root)
