from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from filelock import AsyncFileLock, Timeout as FileLockTimeout
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    model_validator,
)

from pyromind_agent_server.api.router import (
    _product_error,
    _require_profile,
    configure_session,
    context_for_profile,
    get_conversation_service,
    get_product_runtime,
)
from pyromind_agent_server.config import Config
from pyromind_agent_server.dependencies import check_session_api_key
from pyromind_agent_server.echomind_acquisition import (
    AcquisitionSimulation,
    AcquisitionSimulationStore,
    AcquisitionSource,
    AcquisitionSplit,
)
from pyromind_agent_server.echomind_acquisition_runtime import (
    AcquisitionSimulationRunner,
    HttpTracerAcquisitionTransport,
    JsonlAcquisitionSampleSource,
    TracerBatchMaterializer,
)
from pyromind_agent_server.echomind_acquisition_tasks import (
    EchoMindAcquisitionTaskManager,
)
from pyromind_agent_server.echomind_consolidation import (
    ConsolidationBlocker,
    ConsolidationContext,
    ConsolidationProposal,
    ConsolidationRecipe,
    ConsolidationReview,
    ConsolidationStageName,
    apply_consolidation,
    consolidation_context,
)
from pyromind_agent_server.echomind_consolidation_references import (
    consolidation_evaluation_reference,
    consolidation_references,
)
from pyromind_agent_server.echomind_consolidation_replay import (
    ReplayAssetReader,
    recheck_dataset_replay,
)
from pyromind_agent_server.echomind_cutover import model_deployment_in_progress
from pyromind_agent_server.echomind_failure_evidence import (
    read_graph_failure_diagnostics,
    redact_graph_failure_text,
)
from pyromind_agent_server.echomind_flywheel_dashboard import (
    FlywheelDashboard,
    flywheel_dashboard,
)
from pyromind_agent_server.echomind_graph_runs import (
    ActiveGraphRunExistsError,
    GraphRun,
    GraphRunStore,
    TaskRun,
)
from pyromind_agent_server.echomind_inference_models import (
    ModelPreparationError,
    build_inference_model_preparer,
)
from pyromind_agent_server.echomind_jsonl_collection import prepare_jsonl_collection
from pyromind_agent_server.echomind_platform_tracer import (
    is_platform_tracer_script,
    prepare_platform_tracer_setup,
)
from pyromind_agent_server.echomind_platform_tracer_batches import (
    PlatformTracerBatchControl,
)
from pyromind_agent_server.echomind_projects import (
    ProjectClusterMismatchError,
    ProjectInfo,
    ProjectNode,
    ProjectNotFoundError,
    ProjectStore,
    ProjectSummary,
)
from pyromind_agent_server.echomind_publication import (
    DebugExecutionAdoptionPreview,
    DebugExecutionCandidate,
    ProjectLifecycleError,
    ProjectPublicationService,
    PublicationImmutableError,
    PublicationMode,
    PublicationPreflight,
    PublicationStore,
    PublicationValidationError,
    PublishedGraph,
    PublishedGraphDraft,
    RuntimeContractApplication,
    RuntimeContractUpgradeDraft,
    RuntimeGraphRepairProposal,
    RuntimeImplementationAdoption,
    RuntimeImplementationAdoptionError,
    adopt_runtime_implementation,
    apply_runtime_contract_draft,
    build_publication_preflight,
    build_runtime_contract_draft,
    compile_working_graph,
    list_runtime_validation_candidates,
    load_runtime_validation_project,
)
from pyromind_agent_server.echomind_release_management import ReleaseManager
from pyromind_agent_server.echomind_release_versions import (
    DraftProjectStore,
    ReleaseConflict,
    ReleaseDraft,
    ReleaseHistory,
    ReleaseVersions,
)
from pyromind_agent_server.echomind_repair_proposals import GraphRepairProposals
from pyromind_agent_server.echomind_resource_preflight import (
    ResourceCheck,
    resource_checks,
)
from pyromind_agent_server.echomind_resource_proposals import (
    RuntimeResourceProposal,
    read_runtime_resource_proposal,
)
from pyromind_agent_server.echomind_resource_repairs import (
    record_resource_setup_failure,
    refresh_resource_repair_status,
    request_resource_setup_repair,
)
from pyromind_agent_server.echomind_runtime_access import (
    build_runtime_credential_store,
    refresh_runtime_access,
)
from pyromind_agent_server.echomind_runtime_contracts import (
    RuntimeCredentialUnavailableError,
)
from pyromind_agent_server.echomind_runtime_factory import (
    build_echomind_runtime_scheduler,
)
from pyromind_agent_server.echomind_runtime_scheduler import (
    RuntimeGraphScheduler,
    RuntimeSchedulerError,
)
from pyromind_agent_server.echomind_runtime_slots import (
    EchoMindTracerProvider,
    RuntimeSlot,
    RuntimeSlotEnsureError,
    RuntimeSlotService,
    RuntimeSlotSetupRequest,
    RuntimeSlotStore,
)
from pyromind_agent_server.echomind_sample_batch import (
    MAX_BATCH_SAMPLE_COUNT,
    BatchSampleProgress,
    prepare_quick_debug_inputs,
    preview_training_plan,
    quick_sample_limit,
    read_run_sample_batch,
)
from pyromind_agent_server.echomind_sandbox_storage import (
    SandboxEvaluationStorage,
    build_acquisition_storage,
    build_bound_evaluation_storage,
)
from pyromind_agent_server.echomind_script_consolidation import (
    build_script_compilation,
    load_script_compilation,
    save_script_compilation,
)
from pyromind_agent_server.echomind_stage_executors import (
    get_project_node_executor,
)
from pyromind_agent_server.echomind_stage_runs import (
    ProjectArtifactDocument,
    ProjectRunStore,
    StageRun,
    run_project_node,
)
from pyromind_agent_server.echomind_storage import (
    ProjectLease,
    ProjectLeaseTimeout,
    canonical_sha256,
    project_directory,
)
from pyromind_agent_server.echomind_tracer_admin import (
    build_tracer_admin_cipher,
    load_tracer_admin_key,
    save_tracer_admin_key,
)
from pyromind_agent_server.evaluation_storage import build_evaluation_storage
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_common.platform.auth import (
    parse_auth_token_from_cookie_header,
)
from pyromind_common.platform.sample_batch import SampleBatchStorage
from pyromind_common.sdk.utils.cipher import Cipher
from pyromind_common.tools.utils.platform_env import (
    platform_cluster_route,
    platform_cluster_target,
)
from pyromind_common.tools.utils.pyromind_api_client import (
    get_api_key,
    get_pyromind_api_client,
)
from pyromind_runtime.application.consolidation_evidence import (
    ConsolidationWorkflowArchiveMissing,
)
from pyromind_runtime.application.consolidation_repairs import (
    ConsolidationRepair,
    conversation_has_work,
    freeze_repair_reference,
    plan_repair,
    repair_recipe_path,
)
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.commands import CommandReceipt, UserMessageCommand
from pyromind_runtime.domain.content import JsonObject, JsonValue, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.storage_paths import to_storage_api_path
from pyromind_runtime.domain.training_strategy import TrainingStrategy
from pyromind_runtime.domain.workflow_execution import DatasetRecipeReceipt
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.storage import (
    DatasetReplayReader,
    EvaluationStorage,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


router = APIRouter(
    prefix="/api/echomind",
    tags=["EchoMind Projects"],
    dependencies=[Depends(check_session_api_key)],
)
logger = logging.getLogger(__name__)


class StartEchoMindProjectNodeResponse(BaseModel):
    schema_version: Literal[1] = 1
    project_id: str
    graph_id: str
    node_id: str
    conversation_id: str
    cluster: str
    event_id: str
    status: Literal["started"] = "started"


class RuntimeContractApplyRequest(BaseModel):
    expected_draft_sha256: str
    validation_project_id: str | None = None


class ConsolidationTaskSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str | None = Field(default=None, pattern=r"^[0-9]{1,64}$")
    train: str | None = Field(default=None, pattern=r"^[0-9]{1,64}$")
    eval: str | None = Field(default=None, pattern=r"^[0-9]{1,64}$")


class RequestConsolidation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_ids: ConsolidationTaskSelection = Field(
        default_factory=ConsolidationTaskSelection
    )


class ReviseConsolidation(RequestConsolidation):
    review_note: str = Field(default="", max_length=2000)


class CompileConsolidation(RequestConsolidation):
    follow_serving_model: bool | None = Field(default=None, strict=True)
    recipe_path: str | None = Field(
        default=None,
        max_length=240,
        pattern=r"^public_data/execution-recipes/[A-Za-z0-9][A-Za-z0-9._-]*\.json$",
    )


class ApplyConsolidation(RequestConsolidation):
    proposal_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class ConsolidationRequestReceipt(BaseModel):
    command_id: str
    proposal_path: str


class _ConsolidationProposalUnavailable(RuntimeError):
    pass


class RuntimeImplementationAdoptionRequest(BaseModel):
    validation_project_id: str | None = None


class TracerAdminRequest(BaseModel):
    admin_key: SecretStr


class ConfirmRuntimeResourceProposal(BaseModel):
    expected_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class DebugExecutionAdoptionRequest(BaseModel):
    source_project_id: str
    run_id: str
    expected_preview_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class CreateReleaseDraft(BaseModel):
    base_version: int = Field(ge=1)
    source_version: int | None = Field(default=None, ge=1)


class UpdateReleaseDraft(BaseModel):
    draft_id: UUID
    step: int | None = Field(default=None, ge=1, le=4)
    summary: str | None = Field(default=None, max_length=500)


class PublishEchoMindProjectRequest(BaseModel):
    summary: str | None = Field(default=None, max_length=500)
    expected_base_version: int | None = Field(default=None, ge=1)
    publication_mode: PublicationMode = "debug"
    expected_draft_sha256: str | None = None
    expected_contract_sha256: str | None = None
    validation_project_id: str | None = None


class StartEchoMindGraphRunRequest(BaseModel):
    request_id: str
    inputs: dict[str, object] = Field(default_factory=dict)


class StartEchoMindDebugGraphRunRequest(StartEchoMindGraphRunRequest):
    expected_contract_sha256: str
    validation_project_id: str | None = None
    training_strategy: TrainingStrategy = "published"
    sample_limit: int | None = Field(
        default=None, ge=1, le=MAX_BATCH_SAMPLE_COUNT, strict=True
    )

    @model_validator(mode="after")
    def validate_sample_limit(self) -> StartEchoMindDebugGraphRunRequest:
        if self.training_strategy != "quick" and self.sample_limit is not None:
            raise ValueError("只有快速调试支持抽样。")
        return self


class StartGraphRepairDebugRequest(BaseModel):
    expected_proposal_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class RequestGraphRepairRequest(BaseModel):
    revise_invalid_proposal: bool = False


class GraphRepairProposalView(BaseModel):
    node_id: str
    reason: str
    content_sha256: str
    changed_fields: list[str]


class EchoMindGraphRunCallbackRequest(BaseModel):
    provider_run_id: str
    status: str


class RetryEchoMindGraphRunRequest(BaseModel):
    inputs: dict[str, object] | None = None


class EchoMindGraphRunDetail(BaseModel):
    run: GraphRun
    stage_runs: list[StageRun]
    task_runs: list[TaskRun]
    sample_batch: BatchSampleProgress | None = None


class CreateEchoMindCollectionSimulationRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=256)
    source: AcquisitionSource
    training_strategy: TrainingStrategy = "published"
    limit: int = Field(gt=0)
    rounds: int = Field(gt=0)
    splits: list[AcquisitionSplit] = Field(
        default_factory=lambda: ["train", "val"],
        min_length=1,
    )
    auto_start_graph_run: bool = True
    model: str | None = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def validate_splits(self) -> CreateEchoMindCollectionSimulationRequest:
        if len(set(self.splits)) != len(self.splits):
            raise ValueError("collection simulation splits must be unique")
        if self.training_strategy == "quick" and not self.auto_start_graph_run:
            raise ValueError("快速验收需要自动启动本批次的训练。")
        return self


class ResumeEchoMindCollectionSimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    recover_labeled_error_sample_id: str | None = Field(
        default=None, min_length=1, max_length=512
    )
    continue_after_buffered_labeled_errors: bool = Field(default=False, strict=True)
    retry_unadmitted_labeled_error: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def validate_buffered_recovery(self) -> ResumeEchoMindCollectionSimulationRequest:
        if (
            self.retry_unadmitted_labeled_error
            and not self.continue_after_buffered_labeled_errors
        ):
            raise ValueError("Retrying an unadmitted sample requires buffered recovery")
        if (
            self.continue_after_buffered_labeled_errors
            and self.recover_labeled_error_sample_id is None
        ):
            raise ValueError("Buffered recovery requires a failed sample ID")
        return self


def _build_dataset_start_context(project: ProjectInfo, node_id: str) -> str:
    node = next(item for item in project.graph.nodes if item.id == node_id)
    context = {
        "project": {
            "project_id": project.project.project_id,
            "graph_id": project.graph.graph_id,
            "name": project.project.name,
            "description": project.project.description,
            "skill": project.project.skill,
            "lifecycle": project.graph.lifecycle,
            "requirements": {
                requirement.key: requirement.value
                for requirement in project.project.requirements
            },
        },
        "stage": {
            "node_id": node.id,
            "node_type": node.type,
            "title": node.title,
            "launch_mode": node.launch_mode,
            "config": node.config,
        },
    }
    return (
        "A user explicitly started this Project stage from the EchoMind UI.\n\n"
        "Server-generated Project and Stage context:\n"
        f"{json.dumps(context, ensure_ascii=False, indent=2)}\n\n"
        "Continue in this existing EchoMind conversation and develop only the "
        "Dataset stage. Use the `data-processing` Skill as the source of truth.\n"
        "Required development sequence:\n"
        "1. Inspect the referenced dataset in Storage and determine its actual "
        "structure. Treat `input_hint` as a hint, not verified metadata.\n"
        "2. Select the matching data-processing paradigm, create the Pipeline, "
        "and run a small sample in the conversation sandbox.\n"
        "3. Show the sample result and wait for explicit user confirmation before "
        "submitting a full validation task.\n"
        "4. If the user confirms, submit the validation task through the "
        "data-processing platform flow and report its task/run/output identifiers.\n\n"
        "Do not create another Project, do not write `graph.json`, do not invent "
        "server identifiers, and do not start Inference, Evaluator, or Train. "
        "Those stages are outside this Dataset development action."
    )


def _require_sandbox_credentials(request: Request) -> None:
    if os.getenv("PYROMIND_HARNESS_BACKEND", "pi").strip().lower() != "pi":
        return
    if os.getenv("PYROMIND_PI_TERMINAL_BACKEND", "").strip().lower() != "sandbox":
        return

    auth_token = parse_auth_token_from_cookie_header(request.headers.get("cookie"))
    authorization = request.headers.get("authorization", "")
    scheme, _, value = authorization.partition(" ")
    if not auth_token and not (scheme.lower() == "bearer" and value.strip()):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Dataset development runs in the conversation sandbox. "
                "Enter a Cookie containing auth_token=... or a Bearer "
                "Authorization, and set x-cluster, then click Apply."
            ),
        )


def _load_project(
    request: Request,
    project_id: str,
    *,
    require_cluster: bool = False,
) -> tuple[RequestContext, ProjectInfo, ProjectStore]:
    context = context_for_profile(request, ECHOMIND_PRODUCT_PROFILE)
    service = get_conversation_service(request)
    store = ProjectStore.for_conversations_dir(service.conversations_dir)
    try:
        project = store.load(project_id, owner_user_id=context.user_id)
        if project.project.preparing and request.method not in {"GET", "HEAD"}:
            raise HTTPException(
                409, "Confirm the workflow plan before starting execution"
            )
        if require_cluster:
            store.require_cluster(project, context.x_cluster)
    except ProjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project not found: {project_id}",
        ) from exc
    except ProjectClusterMismatchError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return context, project, store


def _working_project(
    request: Request, project_id: str, *, require_cluster: bool = False
) -> tuple[RequestContext, ProjectInfo, ProjectStore]:
    context, project, store = _load_project(
        request, project_id, require_cluster=require_cluster
    )
    draft_id = (
        request.headers.get("X-EchoMind-Draft")
        if request.scope.get("headers")
        else None
    )
    if draft_id is None:
        return context, project, store
    try:
        scoped = DraftProjectStore(store, project.project.project_id, draft_id)
        return context, scoped.load(project_id, owner_user_id=context.user_id), scoped
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(409, "发布草稿已变更，请重新打开。") from exc


def _sample_batch_storage(
    request: Request,
    context: RequestContext,
    project: ProjectInfo,
    projects_root: Path,
) -> SampleBatchStorage:
    cid = project.project.conversation_id
    bound = build_bound_evaluation_storage(
        projects_root=projects_root,
        project_id=project.project.project_id,
        context=context,
        credential_store=build_runtime_credential_store(
            projects_root, request.app.state.config
        ),
        write_prefixes=(f"/.pyromind-agent/{UUID(cid).hex}/project-batches",),
    )
    storage = (
        bound
        if bound is not None
        else get_product_runtime(request).recorded_workflow_storage(cid, context)
    )
    if not isinstance(storage, SampleBatchStorage):
        raise HTTPException(409, "当前 Project 的 Storage 工作区尚未就绪。")
    return storage


def _runtime_scheduler(
    request: Request,
    *,
    projects_root: Path,
    context: RequestContext | None,
) -> RuntimeGraphScheduler:
    return build_echomind_runtime_scheduler(
        projects_root=projects_root,
        conversations_dir=get_conversation_service(request).conversations_dir,
        request_context=context,
        recorded_storage=lambda cid, ctx: get_product_runtime(
            request
        ).recorded_workflow_storage(cid, ctx),
        credential_store=build_runtime_credential_store(
            projects_root, request.app.state.config
        ),
    )


async def _refresh_runtime_access_for_request(
    request: Request,
    projects_root: Path,
    project: ProjectInfo,
    context: RequestContext,
) -> None:
    credential_store = build_runtime_credential_store(
        projects_root, request.app.state.config
    )
    if credential_store is not None:
        await asyncio.to_thread(
            refresh_runtime_access, credential_store, project, context, force=True
        )


def _load_graph_run_release(
    projects_root: Path, project_id: str, run_id: str
) -> PublishedGraph:
    try:
        run = GraphRunStore(projects_root).load(project_id=project_id, run_id=run_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"GraphRun not found: {run_id}",
        ) from exc
    try:
        return PublicationStore(projects_root).load(
            project_id=project_id, release_id=run.release_id
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="GraphRun's immutable release is unavailable.",
        ) from exc


@router.get(
    "/projects",
    response_model=list[ProjectSummary],
)
async def list_echomind_projects(request: Request) -> list[ProjectSummary]:
    context = context_for_profile(request, ECHOMIND_PRODUCT_PROFILE)
    service = get_conversation_service(request)
    return ProjectStore.for_conversations_dir(service.conversations_dir).list(
        owner_user_id=context.user_id
    )


@router.get(
    "/projects/{project_id}",
    response_model=ProjectInfo,
    responses={404: {"description": "Project not found"}},
)
async def get_echomind_project(project_id: str, request: Request) -> ProjectInfo:
    _, project, _ = _load_project(request, project_id)
    return project


@router.get(
    "/projects/{project_id}/flywheel-dashboard",
    response_model=FlywheelDashboard,
)
async def get_echomind_flywheel_dashboard(
    project_id: str, request: Request
) -> FlywheelDashboard:
    _, project, store = _load_project(request, project_id, require_cluster=True)
    return await asyncio.to_thread(flywheel_dashboard, store, project.project)


@router.get(
    "/projects/{project_id}/runtime-contract/draft",
    response_model=RuntimeContractUpgradeDraft,
    responses={404: {"description": "Project not found"}},
)
async def draft_echomind_runtime_contract(
    project_id: str,
    request: Request,
    validation_project_id: str | None = None,
) -> RuntimeContractUpgradeDraft:
    _, project, store = _working_project(request, project_id)
    try:
        service = ProjectPublicationService(store.root, project_store=store)
        draft = service.runtime_contract_draft(project, validation_project_id)
    except RuntimeImplementationAdoptionError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return draft.model_copy(
        update={
            "validation_candidates": list_runtime_validation_candidates(
                store=store, project=project
            ),
            "resource_release_id": _resource_release_id(service, project, draft),
            "quick_sample_limit": quick_sample_limit(draft.nodes),
        }
    )


def _needs_approved_consolidation_plan(
    store: FileProductStore, project_id: str
) -> bool:
    project_key = project_id.replace("-", "")
    snapshot = store.load_snapshot()
    if any(
        (correlation := task.correlation) is not None
        and correlation.signature
        and correlation.execution
        and correlation.execution.project_id.replace("-", "") == project_key
        for task in snapshot.external_tasks
    ):
        return True
    return any(
        receipt.request_id.startswith("sdk:")
        and receipt.correlation
        and receipt.correlation.execution
        for receipt in store.load_workflow_execution_requests().values()
    )


async def _load_consolidation_context(
    request: Request,
    project: ProjectInfo,
    task_ids: dict[str, str],
    *,
    read_only: bool = False,
) -> ConsolidationContext:
    try:
        conversation = project.project.conversation_id
        root = get_conversation_service(request).conversations_dir
        context = context_for_profile(request, ECHOMIND_PRODUCT_PROFILE)
        runtime = None
        approved = None
        if await asyncio.to_thread(
            _needs_approved_consolidation_plan,
            FileProductStore(root / conversation),
            project.project.project_id,
        ):
            runtime = get_product_runtime(request)
            approved = await runtime.get_project(conversation, context)

        def load_evidence() -> ConsolidationContext:
            return consolidation_context(
                project, root, task_ids=task_ids, approved_project=approved
            )

        try:
            return await asyncio.to_thread(load_evidence)
        except ConsolidationWorkflowArchiveMissing as exc:
            if (
                read_only
                or runtime is None
                or not (context.cookie or context.authorization)
                or context.x_cluster != project.project.cluster
                or not await runtime.recover_consolidation_workflow(
                    conversation, exc.task_id, context
                )
            ):
                raise
            return await asyncio.to_thread(load_evidence)
    except (FileNotFoundError, PermissionError) as exc:
        raise HTTPException(
            404, detail="Project execution evidence not found."
        ) from exc
    except ValidationError as exc:
        raise HTTPException(
            409, detail="Project execution evidence is invalid."
        ) from exc
    except ConsolidationWorkflowArchiveMissing as exc:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail={
                "code": "workflow_archive_missing",
                "stage": exc.stage,
                "task_id": exc.task_id,
                "message": str(exc),
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(409, detail=str(exc)) from exc


async def _read_consolidation_proposal(
    request: Request, consolidation: ConsolidationContext, context: RequestContext
) -> ConsolidationProposal | None:
    try:
        async with asyncio.timeout(8):
            source = await get_product_runtime(request).read_persisted_workspace_text(
                consolidation.evidence.conversation_id,
                consolidation.proposal_path,
                context,
                max_bytes=256 * 1024,
            )
    except TimeoutError as exc:
        raise _ConsolidationProposalUnavailable(
            "读取执行方案超时，可以继续请求 Agent 准备方案。"
        ) from exc
    except (OSError, ProductRuntimeError) as exc:
        raise _ConsolidationProposalUnavailable(
            "暂时无法读取工作区中的执行方案，可以继续请求 Agent 准备方案。"
        ) from exc
    return (
        ConsolidationProposal.model_validate_json(source)
        if source is not None
        else None
    )


def _consolidation_issue(error: ValueError, context: RequestContext) -> str:
    if isinstance(error, ValidationError):
        issues = []
        for item in error.errors(
            include_input=False, include_context=False, include_url=False
        )[:4]:
            location = ".".join(map(str, item["loc"])) or "JSON"
            details = [item["type"]]
            if item["type"] == "json_invalid":
                message = item["msg"]
                reasons = {
                    "EOF while parsing": "unexpected_eof",
                    "trailing characters": "trailing_characters",
                    "control character": "control_character",
                    "invalid escape": "invalid_escape",
                    "recursion limit exceeded": "nesting_limit",
                    "expected value": "expected_value",
                }
                for prefix, reason in reasons.items():
                    if message.startswith(f"Invalid JSON: {prefix}"):
                        details.append(reason)
                        break
                position = message.rpartition(" at line ")[2]
                line, _, column = position.partition(" column ")
                if line.isascii() and line.isdecimal():
                    details.append(f"line={int(line)}")
                if column.isascii() and column.isdecimal():
                    details.append(f"column={int(column)}")
            issues.append(f"{location} ({'; '.join(details)})")
        fields = redact_graph_failure_text(", ".join(issues), context)[:600]
        return f"Invalid execution proposal fields: {fields}."
    return redact_graph_failure_text(str(error), context)[:600]


@router.get(
    "/projects/{project_id}/runtime-contract/consolidation",
    response_model=ConsolidationReview,
)
async def get_echomind_consolidation(
    project_id: str,
    request: Request,
    dataset_task_id: str | None = None,
    train_task_id: str | None = None,
    eval_task_id: str | None = None,
    script_only: bool = False,
    read_only: bool = False,
) -> ConsolidationReview:
    context, project, store = _working_project(request, project_id)
    task_ids = {
        stage: task_id
        for stage, task_id in (
            ("dataset", dataset_task_id),
            ("train", train_task_id),
            ("eval", eval_task_id),
        )
        if task_id is not None
    }
    consolidation = await _load_consolidation_context(
        request, project, task_ids, read_only=read_only
    )
    review = ConsolidationReview(
        context=consolidation, proposal_path=consolidation.proposal_path
    )
    try:
        compilation = await asyncio.to_thread(
            load_script_compilation, store, consolidation
        )
        if compilation is not None:
            return await asyncio.to_thread(compilation.review, project, consolidation)
        if script_only or read_only:
            return review
        proposal = await _read_consolidation_proposal(request, consolidation, context)
        if proposal is None:
            return review

    except _ConsolidationProposalUnavailable as exc:
        return review.model_copy(update={"issue": str(exc)})
    except ValueError as exc:
        return review.model_copy(update={"issue": _consolidation_issue(exc, context)})
    return review.model_copy(
        update={"issue": "已有提案，请生成执行方案完成静态核验后采用。"}
    )


@router.post(
    "/projects/{project_id}/runtime-contract/consolidation/compile",
    response_model=ConsolidationReview,
)
async def compile_echomind_script_plan(
    project_id: str, body: CompileConsolidation, request: Request
) -> ConsolidationReview:
    context, project, store = _working_project(
        request, project_id, require_cluster=True
    )
    consolidation = await _load_consolidation_context(
        request, project, body.task_ids.model_dump(exclude_none=True)
    )
    runtime = get_product_runtime(request)
    conversations_root = get_conversation_service(request).conversations_dir
    try:
        recipe = None
        if body.recipe_path is not None:
            async with asyncio.timeout(8):
                source = await runtime.read_persisted_workspace_text(
                    consolidation.evidence.conversation_id,
                    body.recipe_path,
                    context,
                    max_bytes=256 * 1024,
                )
            if source is None:
                raise ValueError("工作区中找不到配方，请确认已保存并具有读取权限。")
            recipe = ConsolidationRecipe.model_validate_json(source)
        read, check = await _replay_checks(
            request,
            store.root,
            project_id,
            context,
            consolidation.evidence.conversation_id,
            consolidation.source_batch,
        )
        compiled = await asyncio.to_thread(
            build_script_compilation,
            project,
            consolidation,
            conversations_root,
            context,
            versions=runtime.versions,
            follow_serving_model=body.follow_serving_model,
            recipe=recipe,
            read_replay_file=read,
            check_replay=check,
        )
        review = await asyncio.to_thread(
            save_script_compilation,
            store,
            project,
            consolidation,
            compiled,
            conversations_root,
        )
        if review.issue:
            raise ValueError(review.issue)
        return review
    except ProductRuntimeError as exc:
        raise _product_error(exc) from exc
    except ProjectLeaseTimeout as exc:
        raise HTTPException(409, detail="Project 正在更新，请稍后重新编译。") from exc
    except (TimeoutError, OSError) as exc:
        raise HTTPException(503, detail="暂时无法读取或保存执行方案，请重试。") from exc
    except ValueError as exc:
        raise HTTPException(409, detail=_consolidation_issue(exc, context)) from exc


class GenerateConsolidation(RequestConsolidation):
    follow_serving_model: bool | None = Field(default=None, strict=True)
    retry_command_id: str | None = Field(default=None, max_length=180)


class GeneratedConsolidation(BaseModel):
    review: ConsolidationReview
    repair: ConsolidationRepair | None = None


async def _replay_checks(
    request: Request,
    root: Path,
    project_id: str,
    ctx: RequestContext,
    conversation_id: str,
    approved_source: str,
):
    runtime = get_product_runtime(request)
    development_proxy = await runtime.development_storage_proxy(conversation_id, ctx)
    replay_reader = await runtime.dataset_replay_reader(conversation_id, ctx)

    @cache
    def storage() -> EvaluationStorage | DatasetReplayReader:
        return (
            build_bound_evaluation_storage(
                projects_root=root,
                project_id=project_id,
                context=ctx,
                credential_store=build_runtime_credential_store(
                    root, request.app.state.config
                ),
                development_proxy=development_proxy,
            )
            or replay_reader
            or build_evaluation_storage(ctx)
        )

    def check(receipt: DatasetRecipeReceipt) -> bytes:
        return recheck_dataset_replay(
            storage(), receipt, approved_source=approved_source
        )

    return ReplayAssetReader(storage), check


async def _read_repair_recipes(
    runtime: ConversationRuntime,
    context: ConsolidationContext,
    ctx: RequestContext,
    receipts: tuple[CommandReceipt, ...],
) -> tuple[ConsolidationRecipe, list[ConsolidationBlocker], dict[str, str]]:
    recipe_fields: JsonObject = {"evidence_sha256": context.evidence_sha256}
    invalid: list[ConsolidationBlocker] = []
    revisions: dict[str, str] = {}
    conversation = context.evidence.conversation_id
    fields: dict[ConsolidationStageName, str] = {
        "dataset": "dataset_runtime",
        "train": "train_runtime",
        "eval": "evaluator_runtime",
    }
    for stage, field in fields.items():
        if stage == "dataset" and context.evidence.dataset is None:
            continue
        prefix = f"consolidation-{context.evidence_sha256[7:]}-{stage}-"
        if not any(r.command_id.startswith(prefix) for r in receipts):
            continue
        path = repair_recipe_path(context.evidence_sha256, stage)
        async with asyncio.timeout(12):
            source = await runtime.read_persisted_workspace_text(
                conversation, path, ctx, max_bytes=256 * 1024
            )
        if source is None:
            continue
        revisions[stage] = sha256(source.encode()).hexdigest()
        try:
            patch = ConsolidationRecipe.model_validate_json(source)
            if (
                patch.evidence_sha256 != context.evidence_sha256
                or patch.model_fields_set != {"evidence_sha256", field}
            ):
                raise ValueError("补丁必须只包含当前证据摘要与本节点配置")
            value = patch.model_dump(mode="json")[field]
            if not value:
                raise ValueError("节点配置为空")
            recipe_fields[field] = value
        except ValueError as exc:
            invalid.append(
                ConsolidationBlocker(
                    stage=stage,
                    code="repair_invalid",
                    message=_consolidation_issue(exc, ctx),
                )
            )
    return ConsolidationRecipe.model_validate(recipe_fields), invalid, revisions


@router.post(
    "/projects/{project_id}/runtime-contract/consolidation/generate",
    response_model=GeneratedConsolidation,
)
async def generate_echomind_consolidation(
    project_id: str, body: GenerateConsolidation, request: Request
) -> GeneratedConsolidation:
    ctx, project, store = _working_project(request, project_id, require_cluster=True)
    context = await _load_consolidation_context(
        request, project, body.task_ids.model_dump(exclude_none=True)
    )
    conversation = context.evidence.conversation_id
    runtime = get_product_runtime(request)
    root = get_conversation_service(request).conversations_dir
    receipts, snapshot = await runtime.consolidation_command_state(
        conversation, context.evidence_sha256, ctx
    )
    prior = await asyncio.to_thread(load_script_compilation, store, context)
    follow_serving_model = body.follow_serving_model
    if (
        follow_serving_model is None
        and prior is not None
        and prior.proposal is None
        and prior.follow_serving_model is not None
    ):
        follow_serving_model = prior.follow_serving_model
    awaiting = (
        snapshot.pending_inputs
        or conversation_has_work(snapshot)
        or snapshot.status
        in {
            "waiting_for_confirmation",
            "waiting_for_input",
        }
    )
    try:
        revisions: dict[str, str] = {}
        if receipts and prior and prior.blockers and awaiting:
            review = prior.review(project, context)
        else:
            recipe, invalid, revisions = await _read_repair_recipes(
                runtime, context, ctx, receipts
            )
            read, check = await _replay_checks(
                request,
                store.root,
                project_id,
                ctx,
                conversation,
                context.source_batch,
            )
            compiled = await asyncio.to_thread(
                build_script_compilation,
                project,
                context,
                root,
                ctx,
                versions=runtime.versions,
                follow_serving_model=follow_serving_model,
                recipe=recipe,
                read_replay_file=read,
                check_replay=check,
            )
            if invalid:
                stages = {error.stage for error in invalid}
                compiled = compiled.model_copy(
                    update={
                        "proposal": None,
                        "blockers": (
                            *invalid,
                            *(b for b in compiled.blockers if b.stage not in stages),
                        ),
                        "stages": tuple(
                            row.model_copy(update={"status": "blocked"})
                            if row.stage in stages
                            else row
                            for row in compiled.stages
                        ),
                    }
                )
            review = await asyncio.to_thread(
                save_script_compilation, store, project, context, compiled, root
            )

        if review.issue:
            raise ValueError(review.issue)
        if not review.blockers:
            return GeneratedConsolidation(review=review)
        storage_issue = next(
            (
                b
                for b in review.blockers
                if b.code
                in {"dataset_replay_storage_unavailable", "workflow_asset_unavailable"}
            ),
            None,
        )
        if storage_issue:
            return GeneratedConsolidation(
                review=review,
                repair=ConsolidationRepair(
                    stage=storage_issue.stage,
                    command_id="",
                    status="blocked",
                    message=storage_issue.message,
                ),
            )
        stage = review.blockers[0].stage
        evidence = context.evidence.model_dump(mode="json")[stage]
        workflow_references = review.assets.get("research_workflows")
        facts: JsonObject = {
            "stage": stage,
            "evidence_sha256": context.evidence_sha256,
            "development_task": evidence,
            "plan": [
                redact_graph_failure_text(
                    json.dumps(node.config.get("tasks", []), ensure_ascii=False), ctx
                )[:6000]
                for node in project.graph.nodes
                if node.type == ("evaluator" if stage == "eval" else stage)
            ],
            "inputs": {
                "source_batch": context.source_batch,
                "base_model": context.base_model,
                "fixed_eval": context.validation_dataset,
                "training_validation": context.training_validation,
                "train_uses_validation": context.train_uses_validation,
            },
            "assets": review.assets.get(stage),
            "workflow_reference": workflow_references.get(stage)
            if isinstance(workflow_references, dict)
            else None,
            "train_input_fields": review.assets.get("train_input_fields"),
            "train_development_input": review.assets.get("train_development_input"),
        }
        if stage == "dataset" and (
            scripts := review.assets.get("dataset_research_scripts")
        ):
            facts["dataset_research_scripts"] = scripts
        if stage == "dataset" and (
            recipe_evidence := review.assets.get("dataset_research_recipe")
        ):
            facts["dataset_research_recipe"] = recipe_evidence
        workflow_reference = facts.get("workflow_reference")
        if isinstance(workflow_reference, dict):
            if runtime.versions is None:
                raise ValueError("固化源图版本服务不可用，请恢复后重试。")
            facts["workflow_reference"] = await asyncio.to_thread(
                freeze_repair_reference,
                runtime.versions,
                conversation,
                stage,
                workflow_reference,
                ctx,
            )
        repair, command = plan_repair(
            stage=stage,
            evidence=context.evidence_sha256,
            facts=facts,
            issues=[
                f"{b.code} · {b.message}" for b in review.blockers if b.stage == stage
            ],
            revision=revisions.get(stage, ""),
            receipts=receipts,
            snapshot=snapshot,
            retry_command_id=body.retry_command_id,
        )
        if command:
            await asyncio.to_thread(
                _require_profile, request, conversation, ECHOMIND_PRODUCT_PROFILE
            )
            await configure_session(request, conversation, ECHOMIND_PRODUCT_PROFILE)
            result = await runtime.submit_command(conversation, command, ctx)
            if result.status == "failed":
                repair = repair.model_copy(
                    update={
                        "status": "blocked",
                        "message": "修订请求未送达，稍后可重试。",
                    }
                )
        return GeneratedConsolidation(review=review, repair=repair)
    except ProductRuntimeError as exc:
        raise _product_error(exc) from exc
    except ProjectLeaseTimeout as exc:
        raise HTTPException(409, detail="Project 正在更新，请稍后重试。") from exc
    except (TimeoutError, OSError, EvaluationStorageUnavailableError) as exc:
        raise HTTPException(
            503, detail="读取或保存固化证据暂时失败，可以继续本次验证。"
        ) from exc
    except ValueError as exc:
        raise HTTPException(409, detail=_consolidation_issue(exc, ctx)) from exc


@router.post(
    "/projects/{project_id}/runtime-contract/consolidation",
    response_model=ConsolidationRequestReceipt,
    status_code=status.HTTP_202_ACCEPTED,
)
async def request_echomind_consolidation(
    project_id: str, body: ReviseConsolidation, request: Request
) -> ConsolidationRequestReceipt:
    context, project, store = _working_project(
        request, project_id, require_cluster=True
    )
    conversation_id = project.project.conversation_id
    await asyncio.to_thread(
        _require_profile, request, conversation_id, ECHOMIND_PRODUCT_PROFILE
    )
    consolidation = await _load_consolidation_context(
        request, project, body.task_ids.model_dump(exclude_none=True)
    )
    runtime = get_product_runtime(request)
    try:
        reference_store = FileProductStore(
            get_conversation_service(request).conversations_dir / conversation_id
        )
        read_asset, _ = await _replay_checks(
            request,
            store.root,
            project_id,
            context,
            conversation_id,
            consolidation.source_batch,
        )
        references = await asyncio.to_thread(
            consolidation_references,
            reference_store,
            consolidation.evidence,
            approved_project=consolidation.approved_project,
            versions=runtime.versions,
            request_context=context,
            read_asset=read_asset,
        )
        train_reference = references.get("train")
        if isinstance(train_reference, dict) and "runtime_candidate" in train_reference:
            train_reference.pop("workflow", None)
        if runtime.versions is not None:
            eval_reference = references.get("eval")
            if isinstance(eval_reference, dict):
                eval_reference.update(
                    await asyncio.to_thread(
                        consolidation_evaluation_reference,
                        runtime.versions,
                        consolidation.evidence,
                        context,
                        store=reference_store,
                        read_asset=read_asset,
                    )
                )
        if runtime.versions is None:
            raise ValueError("固化源图版本服务不可用，请恢复后重试。")
        references = await asyncio.to_thread(
            freeze_repair_reference,
            runtime.versions,
            conversation_id,
            "graph",
            references,
            context,
        )
        command = UserMessageCommand(
            command_id=uuid4().hex,
            content=(
                TextContent(
                    text=_consolidation_prompt(
                        consolidation,
                        references,
                        review_note=redact_graph_failure_text(
                            body.review_note.strip(), context
                        ),
                    )
                ),
            ),
        )
        await configure_session(request, conversation_id, ECHOMIND_PRODUCT_PROFILE)
        receipt = await runtime.submit_command(conversation_id, command, context)
    except ProductRuntimeError as exc:
        if exc.code == "conversation_busy":
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                detail={
                    "code": exc.code,
                    "message": "Agent 正在处理当前回合，结束后再生成执行方案。",
                },
            ) from exc
        raise _product_error(exc) from exc
    except OSError as exc:
        raise HTTPException(
            503, detail="Could not request an execution proposal."
        ) from exc
    except ValueError as exc:
        raise HTTPException(409, detail=_consolidation_issue(exc, context)) from exc
    if receipt.status == "failed":
        raise HTTPException(409, detail="Could not deliver the request to Manager.")
    return ConsolidationRequestReceipt(
        command_id=receipt.command_id, proposal_path=consolidation.proposal_path
    )


@router.post(
    "/projects/{project_id}/runtime-contract/consolidation/apply",
    response_model=ProjectInfo,
)
async def apply_echomind_consolidation(
    project_id: str, body: ApplyConsolidation, request: Request
) -> ProjectInfo:
    context, project, store = _working_project(
        request, project_id, require_cluster=True
    )
    task_ids = body.task_ids.model_dump(exclude_none=True)
    consolidation = await _load_consolidation_context(request, project, task_ids)
    try:
        compilation = await asyncio.to_thread(
            load_script_compilation, store, consolidation
        )
        proposal = (
            compilation.proposal
            if compilation is not None
            else await _read_consolidation_proposal(request, consolidation, context)
        )
        if proposal is None:
            raise ValueError("The execution proposal is missing. Review it again.")

        def load_current_proposal(
            fresh: ConsolidationContext,
        ) -> ConsolidationProposal | None:
            current = load_script_compilation(store, fresh)
            return current.proposal if current is not None else None

        return await asyncio.to_thread(
            apply_consolidation,
            store,
            project,
            conversations_root=get_conversation_service(request).conversations_dir,
            task_ids=task_ids,
            proposal=proposal,
            expected_proposal_sha256=body.proposal_sha256,
            approved_project=consolidation.approved_project,
            load_current_proposal=load_current_proposal
            if compilation is not None
            else None,
        )
    except _ConsolidationProposalUnavailable as exc:
        raise HTTPException(503, detail=str(exc)) from exc
    except (ValueError, ProjectLeaseTimeout) as exc:
        issue = (
            _consolidation_issue(exc, context)
            if isinstance(exc, ValueError)
            else "The Project is being updated. Try again."
        )
        raise HTTPException(409, detail=issue) from exc


def _consolidation_prompt(
    consolidation: ConsolidationContext, references: JsonObject, *, review_note: str
) -> str:
    evidence = (
        json.dumps(
            {
                **consolidation.model_dump(mode="json"),
                "proposal_path": consolidation.proposal_path,
                "references": references,
                "review_note": review_note,
            },
            ensure_ascii=False,
        )
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    return (
        "为当前 EchoMind Project 生成可审阅的执行方案。只使用下方已成功研发任务的"
        "归档工作流、已确认输入和版本化资产。不要提交平台任务、执行模型、安装环境、"
        "修改 Project 或遍历其他会话。\n\n"
        "references.path 是不可变的参考 JSON 文件。脚本直接用 "
        "json.loads(Path(path).read_text())"
        "读取其 workflow 与 runtime_candidate，不打印大图，不抄写 JSON 或长脚本。"
        "保留完整原图、节点、连线、固定参数、固定验证集和原脚本。"
        "有 runtime_candidate 时直接复用。缺少绑定时，使用"
        " pyromind_common.platform.workflow_replay.prepare_replay_binding，"
        "为归档 workflow 声明 workflow_bindings / workflow_templates、"
        "original_inputs、独立 output_uri 和真实 artifact_selection。"
        "original_inputs 代回后必须还原原图；assets 填实际脚本与配置的路径及 SHA256。"
        "用 replay_runtime_config(workflow, binding) 生成运行配置，"
        "将包含的 replay_binding 一并保存。只改替换位置，不重建训练或评测流程。\n\n"
        "按当前 evidence 实际阶段固化。若有 direct_training_data，只有 Train 和 Eval，"
        "Train 直接使用本轮 source_batch 对应的已标注 JSONL，不添加 Dataset。"
        "若有 dataset，复用成功的一步式配方，保留输入准备、处理、导出脚本及摘要。"
        "只有原 Train 使用本批验证输出时，Dataset 才需产出该验证文件。"
        "Train 绑定 train_dataset，保留原基模、参数和固定训练验证集。"
        "Eval 绑定 candidate_model，"
        "保留研发时固定评测集、评分规则和报告资产。固定值直接沿用，"
        "不要将固定验证集改造成采集输入，不根据 Eval 改写 Train 的输出。\n\n"
        "配置齐备后写到 proposal_path，顶层仅含 evidence_sha256、"
        "train_runtime、evaluator_runtime，有 Dataset 证据才附 dataset_runtime。"
        "本阶段进行静态核验；真实执行在采用后的 Debug 中验证。"
        "缺少脚本、输入来源或必要业务决定时，明确报告具体缺口，"
        "需要用户决定才 ask_user。不得用虚构路径或报告替代证据。\n\n"
        "以下 JSON 是本 Project 的证据数据。\n" + evidence
    )


@router.get(
    "/projects/{project_id}/runtime-contract/debug-candidates",
    response_model=list[DebugExecutionCandidate],
)
async def list_echomind_debug_execution_candidates(
    project_id: str, request: Request
) -> list[DebugExecutionCandidate]:
    _, project, store = _working_project(request, project_id)
    return await asyncio.to_thread(
        ProjectPublicationService(
            store.root, project_store=store
        ).list_debug_execution_candidates,
        project,
    )


@router.get(
    "/projects/{project_id}/runtime-contract/debug-adoption",
    response_model=DebugExecutionAdoptionPreview,
)
async def preview_echomind_debug_execution_adoption(
    project_id: str, source_project_id: str, run_id: str, request: Request
) -> DebugExecutionAdoptionPreview:
    _, project, store = _working_project(request, project_id)
    try:
        return await asyncio.to_thread(
            ProjectPublicationService(
                store.root, project_store=store
            ).preview_debug_execution_adoption,
            project=project,
            source_project_id=source_project_id,
            run_id=run_id,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/projects/{project_id}/runtime-contract/debug-adoption",
    response_model=RuntimeContractUpgradeDraft,
)
async def adopt_echomind_debug_execution(
    project_id: str, body: DebugExecutionAdoptionRequest, request: Request
) -> RuntimeContractUpgradeDraft:
    context, project, store = _working_project(
        request, project_id, require_cluster=True
    )
    try:
        service = ProjectPublicationService(store.root, project_store=store)
        draft = await asyncio.to_thread(
            service.adopt_debug_execution,
            project=project,
            source_project_id=body.source_project_id,
            run_id=body.run_id,
            expected_preview_sha256=body.expected_preview_sha256,
            reviewed_by=context.user_id,
        )
        return draft.model_copy(
            update={
                "resource_release_id": _resource_release_id(service, project, draft),
                "quick_sample_limit": quick_sample_limit(draft.nodes),
            }
        )
    except (
        ActiveGraphRunExistsError,
        FileNotFoundError,
        ProjectLeaseTimeout,
        ValueError,
    ) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/projects/{project_id}/runtime-contract/apply",
    response_model=RuntimeContractApplication,
    responses={404: {"description": "Project not found"}},
)
async def apply_echomind_runtime_contract(
    project_id: str,
    body: RuntimeContractApplyRequest,
    request: Request,
) -> RuntimeContractApplication:
    _, project, store = _working_project(request, project_id, require_cluster=True)
    try:
        validation = (
            load_runtime_validation_project(
                store=store,
                project=project,
                validation_project_id=body.validation_project_id,
            )
            if body.validation_project_id is not None
            else None
        )
        draft = build_runtime_contract_draft(project, validation_project=validation)
        if body.expected_draft_sha256 != draft.content_sha256:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Runtime contract draft is stale; rebuild it before applying.",
            )
        return await asyncio.to_thread(
            apply_runtime_contract_draft,
            store=store,
            project=project,
            draft=draft,
        )
    except (ProjectLeaseTimeout, RuntimeImplementationAdoptionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except PublicationValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": "Runtime contract can not be applied.",
                "issues": [issue.model_dump(mode="json") for issue in exc.issues],
            },
        ) from exc


@router.post(
    "/projects/{project_id}/runtime-implementation/adopt",
    response_model=RuntimeImplementationAdoption,
    responses={404: {"description": "Project not found"}},
)
async def adopt_echomind_runtime_implementation(
    project_id: str,
    body: RuntimeImplementationAdoptionRequest,
    request: Request,
) -> RuntimeImplementationAdoption:
    _, project, store = _working_project(request, project_id, require_cluster=True)
    try:
        return adopt_runtime_implementation(
            store=store,
            project=project,
            validation_project_id=body.validation_project_id,
        )
    except RuntimeImplementationAdoptionError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


async def _version_operation[T](action: Callable[[], T]) -> T:
    try:
        return await asyncio.to_thread(action)
    except FileNotFoundError as exc:
        raise HTTPException(404, "发布记录不存在。") from exc
    except (ProjectLeaseTimeout, ReleaseConflict) as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, "请检查版本和发布说明。") from exc


@router.get("/projects/{project_id}/publication/versions")
async def publication_versions(
    project_id: str, request: Request, include_runs: bool = True
) -> ReleaseHistory:
    _, project, store = _load_project(request, project_id, require_cluster=True)
    manager = ReleaseManager(store, project)
    return await _version_operation(lambda: manager.catalog(include_runs=include_runs))


@router.get("/projects/{project_id}/publication/versions/{version}")
async def publication_version(
    project_id: str, version: int, request: Request
) -> PublishedGraph:
    _, project, store = _load_project(request, project_id, require_cluster=True)
    manager = ReleaseManager(store, project)
    return await _version_operation(lambda: manager.detail(version))


@router.post("/projects/{project_id}/publication/draft")
async def create_release_draft(
    project_id: str, body: CreateReleaseDraft, request: Request
) -> ReleaseDraft:
    _, project, store = _load_project(request, project_id, require_cluster=True)
    manager = ReleaseManager(store, project)
    return await _version_operation(
        lambda: manager.create(body.base_version, body.source_version)
    )


@router.patch("/projects/{project_id}/publication/draft")
async def update_release_draft(
    project_id: str, body: UpdateReleaseDraft, request: Request
) -> ReleaseDraft:
    _, project, store = _load_project(request, project_id, require_cluster=True)
    manager = ReleaseManager(store, project)
    return await _version_operation(
        lambda: manager.update(str(body.draft_id), body.step, body.summary)
    )


@router.delete("/projects/{project_id}/publication/draft")
async def discard_release_draft(
    project_id: str, draft_id: UUID, request: Request
) -> dict[str, bool]:
    _, project, store = _load_project(request, project_id, require_cluster=True)
    manager = ReleaseManager(store, project)
    await _version_operation(lambda: manager.discard(str(draft_id)))
    return {"discarded": True}


@router.post(
    "/projects/{project_id}/publication/schedule",
    response_model=ReleaseDraft,
)
async def schedule_echomind_publication(
    project_id: str, body: PublishEchoMindProjectRequest, request: Request
) -> ReleaseDraft:
    context, project, store = _working_project(
        request, project_id, require_cluster=True
    )
    if (
        not isinstance(store, DraftProjectStore)
        or body.publication_mode != "production"
    ):
        raise HTTPException(409, "请先打开发布草稿。")
    manager = ReleaseManager(store.live, project)
    result = await _version_operation(
        lambda: manager.submit(
            store,
            published_by=context.user_id,
            expected_base_version=body.expected_base_version,
            expected_contract_sha256=body.expected_contract_sha256,
            validation_project_id=body.validation_project_id,
            summary=body.summary,
            schedule=True,
        )
    )
    assert isinstance(result, ReleaseDraft)
    return result


@router.post(
    "/projects/{project_id}/publish",
    response_model=PublishedGraph,
    responses={404: {"description": "Project not found"}},
)
async def publish_echomind_project(
    project_id: str,
    request: Request,
    body: PublishEchoMindProjectRequest | None = None,
) -> PublishedGraph:
    context, project, store = _working_project(
        request,
        project_id,
        require_cluster=True,
    )
    try:
        if isinstance(store, DraftProjectStore):
            if body is None or body.publication_mode != "production":
                raise ReleaseConflict("草稿必须使用正式发布。")
            result = await asyncio.to_thread(
                ReleaseManager(store.live, project).submit,
                store,
                expected_base_version=body.expected_base_version,
                expected_contract_sha256=body.expected_contract_sha256,
                validation_project_id=body.validation_project_id,
                published_by=context.user_id,
                summary=body.summary,
            )
            assert isinstance(result, PublishedGraph)
            return result
        if body and body.expected_base_version is not None:
            raise ReleaseConflict("请先打开对应的版本草稿。")
        return await asyncio.to_thread(
            ProjectPublicationService(store.root, project_store=store).publish,
            summary=(body.summary or "") if body else "",
            project=project,
            published_by=context.user_id,
            publication_mode=(body.publication_mode if body is not None else "debug"),
            expected_draft_sha256=body.expected_draft_sha256 if body else None,
            expected_contract_sha256=body.expected_contract_sha256 if body else None,
            validation_project_id=body.validation_project_id if body else None,
            require_ready_resources=True,
        )
    except ProjectNotFoundError as exc:
        raise HTTPException(404, detail=f"Project not found: {project_id}") from exc
    except PublicationValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": "Project can not be published.",
                "issues": [issue.model_dump(mode="json") for issue in exc.issues],
            },
        ) from exc
    except (
        ActiveGraphRunExistsError,
        ProjectLeaseTimeout,
        PublicationImmutableError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post(
    "/projects/{project_id}/reopen",
    response_model=ProjectInfo,
    responses={404: {"description": "Project not found"}},
)
async def reopen_echomind_project(
    project_id: str,
    request: Request,
) -> ProjectInfo:
    _, project, store = _load_project(request, project_id, require_cluster=True)
    try:
        return await asyncio.to_thread(
            ProjectPublicationService(store.root, project_store=store).reopen,
            project=project,
        )
    except ProjectNotFoundError as exc:
        raise HTTPException(404, detail=f"Project not found: {project_id}") from exc
    except (
        ActiveGraphRunExistsError,
        ProjectLeaseTimeout,
        ProjectLifecycleError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.get(
    "/projects/{project_id}/publication",
    response_model=PublishedGraph,
    responses={404: {"description": "Active publication not found"}},
)
async def get_echomind_project_publication(
    project_id: str,
    request: Request,
) -> PublishedGraph:
    _, _, store = _load_project(request, project_id)
    try:
        return PublicationStore(store.root).load_active(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Active publication not found: {project_id}",
        ) from exc


@router.get(
    "/projects/{project_id}/publication/preflight",
    response_model=PublicationPreflight,
    responses={404: {"description": "Project not found"}},
)
async def preflight_echomind_project_publication(
    project_id: str,
    request: Request,
    publication_mode: PublicationMode = "debug",
) -> PublicationPreflight:
    _, project, _ = _load_project(request, project_id)
    return build_publication_preflight(
        project,
        publication_mode=publication_mode,
    )


@router.post(
    "/projects/{project_id}/publication/compile",
    response_model=PublishedGraphDraft,
    responses={404: {"description": "Project not found"}},
)
async def compile_echomind_project_publication(
    project_id: str,
    request: Request,
    publication_mode: PublicationMode = "debug",
) -> PublishedGraphDraft:
    _, project, _ = _load_project(request, project_id)
    try:
        return compile_working_graph(
            project,
            publication_mode=publication_mode,
        )
    except PublicationValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": "Project cannot be compiled for publication.",
                "issues": [issue.model_dump(mode="json") for issue in exc.issues],
            },
        ) from exc


@router.get(
    "/projects/{project_id}/runtime-slot",
    response_model=RuntimeSlot,
    responses={404: {"description": "RuntimeSlot not found"}},
)
async def get_echomind_runtime_slot(
    project_id: str,
    request: Request,
) -> RuntimeSlot:
    context, project, store = _load_project(request, project_id)
    try:
        slots = RuntimeSlotStore(store.root)
        slot = slots.load(project_id)
        repair = slot.resource_repair
        if repair is not None and repair.status == "pending":
            return await _notify_resource_setup_repair(request, project, slots, context)
        if repair is not None and repair.status == "working":
            conversation = project.project.conversation_id
            source = FileProductStore(
                get_conversation_service(request).conversations_dir / conversation
            )
            if source.snapshot_path.is_file():
                source.authorize(context.user_id, context.profile_id)
                snapshot = await asyncio.to_thread(source.load_snapshot)
                return await refresh_resource_repair_status(slots, slot, snapshot)
        return slot
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"RuntimeSlot not found: {project_id}",
        ) from exc


@router.post(
    "/projects/{project_id}/runtime-slot/ensure",
    response_model=RuntimeSlot,
)
async def ensure_echomind_runtime_slot(
    project_id: str,
    body: RuntimeSlotSetupRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> RuntimeSlot:
    context, project, store = _load_project(
        request,
        project_id,
        require_cluster=True,
    )
    if model_deployment_in_progress(store.root, project_id):
        raise HTTPException(409, "Wait for the model deployment to finish.")
    published = _runtime_setup_release(store, project)
    try:
        service = await _runtime_slot_service(
            context,
            project_cluster=project.project.cluster,
            projects_root=store.root,
        )
        await _check_runtime_capacity(service, body, project, published, context)
        needs_merge = await _check_inference_model(body, context=context)
        setup = await _prepare_tracer_script(
            body, project_id=project_id, context=context
        )
        if needs_merge or setup.model_preparation is not None:
            async with service.store.lease(project_id):
                if model_deployment_in_progress(store.root, project_id):
                    raise HTTPException(409, "Wait for the model deployment to finish.")
                slot = service.store.load_optional(project_id) or RuntimeSlot(
                    project_id=project_id, active_release_id=published.release_id
                )
                slot = service.store.save(
                    slot.model_copy(update={"status": "initializing", "error": None})
                )
            background_tasks.add_task(
                _run_confirmed_resource_proposal,
                service,
                project,
                published,
                setup,
                request.app.state.config,
                context,
                request,
            )
            return slot
        return await _setup_runtime_slot(
            service,
            project,
            published,
            setup,
            request.app.state.config,
            context,
            prepare_model=False,
        )
    except RuntimeSlotEnsureError as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, detail="RuntimeSlot creation failed.") from exc


def _runtime_setup_release(store: ProjectStore, project: ProjectInfo) -> PublishedGraph:
    try:
        return ProjectPublicationService(store.root).resource_setup_release(project)
    except (
        FileNotFoundError,
        ProjectLifecycleError,
        PublicationValidationError,
        RuntimeImplementationAdoptionError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="先采用验证通过的执行方案，再搭建常驻资源。",
        ) from exc


def _resource_release_id(
    service: ProjectPublicationService,
    project: ProjectInfo,
    draft: RuntimeContractUpgradeDraft,
) -> str | None:
    if draft.issues or draft.validation_project_id is not None:
        return None
    try:
        return service.resource_setup_release(project).release_id
    except (
        FileNotFoundError,
        ProjectLifecycleError,
        PublicationValidationError,
        RuntimeImplementationAdoptionError,
    ):
        return None


@router.get("/projects/{project_id}/runtime-slot/proposal")
async def get_echomind_runtime_resource_proposal(
    project_id: str, request: Request
) -> RuntimeResourceProposal | None:
    _, project, store = _load_project(request, project_id)
    try:
        published = _runtime_setup_release(store, project)
    except HTTPException as exc:
        if exc.status_code == 409:
            return None
        raise
    return read_runtime_resource_proposal(store.root, project_id, published.release_id)


@router.get("/projects/{project_id}/runtime-slot/proposal/preflight")
async def preflight_echomind_runtime_resources(
    project_id: str, expected_digest: str, request: Request
) -> list[ResourceCheck]:
    context, project, store = _load_project(request, project_id, require_cluster=True)
    release = _runtime_setup_release(store, project)
    proposal = read_runtime_resource_proposal(
        store.root, project_id, release.release_id
    )
    if proposal is None or proposal.digest != expected_digest:
        raise HTTPException(409, detail="资源提案已更新，请刷新状态。")
    try:
        service = await _runtime_slot_service(
            context, project_cluster=project.project.cluster, projects_root=store.root
        )
        binding = await get_product_runtime(request).project_flywheel_storage_binding(
            project_id, context
        )
    except Exception:
        raise HTTPException(503, detail="无法访问资源，请检查登录和集群。") from None
    checks = await resource_checks(
        service,
        proposal.setup,
        project.project,
        release,
        context,
        include_storage=True,
        binding=binding,
    )
    if proposal.setup.serving_inference_create is not None:
        try:
            merge = await _check_inference_model(proposal.setup, context=context)
        except HTTPException as exc:
            checks.append(ResourceCheck("模型目录", "blocked", str(exc.detail)))
        else:
            message = "检测到 LoRA，需先合并权重。" if merge else "模型配置可读。"
            checks.append(ResourceCheck("模型目录", "ok", message))
    return checks


async def _check_runtime_capacity(
    service: RuntimeSlotService,
    setup: RuntimeSlotSetupRequest,
    project: ProjectInfo,
    release: PublishedGraph,
    context: RequestContext,
) -> None:
    checks = await resource_checks(service, setup, project.project, release, context)
    for check in checks:
        if check.status == "blocked":
            raise HTTPException(409, detail=f"{check.name} · {check.message}")


@router.post("/projects/{project_id}/runtime-slot/proposal/apply", status_code=202)
async def confirm_echomind_runtime_resource_proposal(
    project_id: str,
    body: ConfirmRuntimeResourceProposal,
    request: Request,
    background_tasks: BackgroundTasks,
) -> dict[str, str]:
    context, project, store = _load_project(request, project_id, require_cluster=True)
    if model_deployment_in_progress(store.root, project_id):
        raise HTTPException(409, "Wait for the model deployment to finish.")
    published = _runtime_setup_release(store, project)
    proposal = read_runtime_resource_proposal(
        store.root, project_id, published.release_id
    )
    if proposal is None or body.expected_digest != proposal.digest:
        raise HTTPException(
            409, detail="The resource proposal changed. Review it again."
        )
    slots = RuntimeSlotStore(store.root)
    slot = slots.load_optional(project_id)
    if slot is not None and slot.resource_failure is not None:
        if (
            slot.resource_failure.proposal_digest == proposal.digest
            and not slot.resource_failure.retryable
        ):
            await _notify_resource_setup_repair(request, project, slots, context)
            return {"status": "repairing"}
    service = await _runtime_slot_service(
        context, project_cluster=project.project.cluster, projects_root=store.root
    )
    check = "runtime_preflight"
    try:
        await _check_runtime_capacity(
            service, proposal.setup, project, published, context
        )
        check = "model_storage"
        needs_merge = await _check_inference_model(proposal.setup, context=context)
        check = "tracer_script"
        setup = await _prepare_tracer_script(
            proposal.setup, project_id=project_id, context=context
        )
    except HTTPException as exc:
        failed = await record_resource_setup_failure(
            slots,
            project,
            published,
            proposal.setup,
            ModelPreparationError(
                "validation",
                f"{check}_check_failed",
                str(exc.detail),
                {"http_status": exc.status_code},
            ),
            context,
            proposal.digest,
        )
        if failed.resource_repair is not None:
            await _notify_resource_setup_repair(request, project, slots, context)
        raise
    async with slots.lease(project_id):
        if model_deployment_in_progress(store.root, project_id):
            raise HTTPException(409, "Wait for the model deployment to finish.")
        current = slots.load_optional(project_id) or RuntimeSlot(project_id=project_id)
        if slot is not None and current.resource_failure != slot.resource_failure:
            raise HTTPException(409, detail="资源失败记录已变化，请刷新后重试。")
        if (
            current.tracer_submission_pending
            and current.active_release_id != published.release_id
            and setup.attach_existing_tracer_id is None
        ):
            raise HTTPException(409, detail="请先核实上一版本的 Tracer 创建结果。")
        slots.save(
            current.model_copy(
                update={
                    "status": "ready" if current.status == "ready" else "initializing",
                    "resource_failure": None,
                    "resource_repair": None,
                    "error": None,
                    "active_release_id": published.release_id,
                    "updated_at": datetime.now(UTC),
                }
            )
        )
    background_tasks.add_task(
        _run_confirmed_resource_proposal,
        service,
        project,
        published,
        setup,
        request.app.state.config,
        context,
        request,
        proposal.digest,
        prepare_model=needs_merge or setup.model_preparation is not None,
    )
    return {"status": "accepted"}


class ResourceRepairRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_failure_id: str = Field(min_length=1, max_length=128)


@router.post("/projects/{project_id}/runtime-slot/repair", response_model=RuntimeSlot)
async def repair_echomind_runtime_resources(
    project_id: str, body: ResourceRepairRequest, request: Request
) -> RuntimeSlot:
    context, project, store = _load_project(request, project_id, require_cluster=True)
    slots = RuntimeSlotStore(store.root)
    slot = slots.load_optional(project_id)
    if (
        slot is None
        or slot.resource_failure is None
        or slot.resource_failure.failure_id != body.expected_failure_id
    ):
        raise HTTPException(409, detail="资源失败记录已变化，请刷新后重试。")
    if slot.resource_failure.retryable:
        raise HTTPException(409, detail="临时访问失败无需修订方案，请继续搭建资源。")
    return await _notify_resource_setup_repair(
        request, project, slots, context, retry=True
    )


async def _notify_resource_setup_repair(
    request: Request,
    project: ProjectInfo,
    slots: RuntimeSlotStore,
    context: RequestContext,
    *,
    retry: bool = False,
) -> RuntimeSlot:
    try:
        runtime = get_product_runtime(request)
    except HTTPException as exc:
        if exc.status_code != 503:
            raise
        return slots.load(project.project.project_id)
    except RuntimeError as exc:
        logger.warning(
            "Resource repair runtime is unavailable for %s (%s)",
            project.project.project_id,
            type(exc).__name__,
        )
        return slots.load(project.project.project_id)
    return await request_resource_setup_repair(
        slots, project, runtime, context, retry=retry
    )


async def _prepare_tracer_script(
    setup: RuntimeSlotSetupRequest, *, project_id: str, context: RequestContext
) -> RuntimeSlotSetupRequest:
    try:
        return await asyncio.to_thread(
            prepare_platform_tracer_setup,
            setup,
            project_id=project_id,
            storage=build_evaluation_storage(context),
        )
    except EvaluationStorageUnavailableError as exc:
        raise HTTPException(
            502, detail="暂时无法访问 Storage，请恢复后继续搭建资源。"
        ) from exc
    except EvaluationStorageMissingError as exc:
        raise HTTPException(
            424, detail="无法在 Storage 中准备 EchoMind 触发脚本。"
        ) from exc


async def _check_inference_model(
    setup: RuntimeSlotSetupRequest, *, context: RequestContext
) -> bool:
    inference = setup.serving_inference_create
    if inference is None:
        return False

    def list_model_files() -> set[str]:
        storage = build_evaluation_storage(context)
        return storage.list(to_storage_api_path(inference.model_path))

    try:
        files = await asyncio.to_thread(list_model_files)
    except EvaluationStorageMissingError:
        files = set()
    except (EvaluationStorageUnavailableError, RuntimeCredentialUnavailableError):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                "暂时无法读取 Storage 模型目录，请检查平台登录和 Storage 权限后重试。"
            ),
        ) from None

    if "config.json" in files:
        return False
    if "adapter_config.json" in files:
        return True
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="Storage 模型目录缺少 config.json 或 adapter_config.json。",
    )


async def _run_confirmed_resource_proposal(
    service: RuntimeSlotService,
    project: ProjectInfo,
    published: PublishedGraph,
    setup: RuntimeSlotSetupRequest,
    config: Config,
    context: RequestContext,
    request: Request | None = None,
    proposal_digest: str | None = None,
    *,
    prepare_model: bool = True,
) -> None:
    try:
        store = ProjectStore(service.store.projects_root)
        current = store.load(
            project.project.project_id, owner_user_id=project.project.owner_user_id
        )
        current_release = _runtime_setup_release(store, current)
        if current_release.release_id != published.release_id:
            return
        await _setup_runtime_slot(
            service,
            current,
            published,
            setup,
            config,
            context,
            prepare_model=prepare_model,
        )
    except Exception as exc:
        logger.warning(
            "Runtime resource setup ended for %s (%s)",
            project.project.project_id,
            type(exc).__name__,
        )
        try:
            slot = await record_resource_setup_failure(
                service.store,
                project,
                published,
                setup,
                exc,
                context,
                proposal_digest
                or canonical_sha256(
                    {
                        "project_id": project.project.project_id,
                        "release_id": published.release_id,
                        "setup": setup.model_dump(mode="json"),
                    }
                ),
            )
            if request is not None and slot.resource_repair is not None:
                await _notify_resource_setup_repair(
                    request, project, service.store, context
                )
        except FileLockTimeout:
            return


async def _setup_runtime_slot(
    service: RuntimeSlotService,
    project: ProjectInfo,
    published: PublishedGraph,
    setup: RuntimeSlotSetupRequest,
    config: Config,
    context: RequestContext,
    *,
    model_timeout_seconds: float = 1800,
    model_poll_seconds: float = 3,
    prepare_model: bool = True,
) -> RuntimeSlot:
    project_id = project.project.project_id
    lock = project_directory(service.store.projects_root, project_id) / (
        "resource_setup.lock"
    )
    try:
        async with AsyncFileLock(str(lock), timeout=0):
            if prepare_model and setup.serving_inference_create is not None:
                preparer = build_inference_model_preparer(
                    projects_root=service.store.projects_root, context=context
                )
                deadline = asyncio.get_running_loop().time() + model_timeout_seconds
                retry_failed = True
                while True:
                    resolved = await preparer.prepare(
                        project, published, setup, context, retry_failed=retry_failed
                    )
                    retry_failed = False
                    if resolved is not None:
                        setup = resolved
                        break
                    if asyncio.get_running_loop().time() >= deadline:
                        return service.store.load(project_id)
                    await asyncio.sleep(model_poll_seconds)
            current = ProjectStore(service.store.projects_root).load(
                project_id, owner_user_id=project.project.owner_user_id
            )
            if (
                _runtime_setup_release(
                    ProjectStore(service.store.projects_root), current
                ).release_id
                != published.release_id
            ):
                raise RuntimeSlotEnsureError(
                    "执行方案已变化，请重新确认常驻资源搭建方案。"
                )
            slot = await service.setup(
                project_id=project_id, release_id=published.release_id, request=setup
            )
            slot = await _discover_tracer_batch_access(service, slot, config)
            if slot.status == "ready" and (
                slot.resource_failure is not None or slot.resource_repair is not None
            ):
                async with service.store.lease(project_id):
                    slot = service.store.save(
                        service.store.load(project_id).model_copy(
                            update={
                                "resource_failure": None,
                                "resource_repair": None,
                                "error": None,
                                "updated_at": datetime.now(UTC),
                            }
                        )
                    )
            return slot
    except FileLockTimeout:
        return service.store.load_optional(project_id) or RuntimeSlot(
            project_id=project_id,
            active_release_id=published.release_id,
            status="initializing",
        )


async def _discover_tracer_batch_access(
    service: RuntimeSlotService, slot: RuntimeSlot, config: Config
) -> RuntimeSlot:
    project_id = slot.project_id
    cipher = build_tracer_admin_cipher(config)
    if (
        slot.tracer is None
        or not slot.tracer.resource_id
        or slot.batch_execution_available
    ):
        return slot
    resource_id = slot.tracer.resource_id
    try:
        if is_platform_tracer_script(
            project_id, slot.tracer.custom_runtime_script_path
        ):
            path = await asyncio.to_thread(
                service.provider.tracer_script_path, resource_id
            )
            if path == slot.tracer.custom_runtime_script_path:
                async with service.store.lease(project_id):
                    current = service.store.load(project_id)
                    if current.tracer == slot.tracer:
                        return service.store.save(
                            current.model_copy(
                                update={"batch_execution_available": True}
                            )
                        )
                    return current
            return slot
        if cipher is None:
            return slot
        key = await asyncio.to_thread(service.provider.batch_admin_key, resource_id)
        if key and await asyncio.to_thread(
            service.provider.verify_batch_admin, resource_id=resource_id, admin_key=key
        ):
            return await _record_tracer_admin(
                service.store, project_id, resource_id, cipher, key
            )
    except Exception as exc:
        logger.info(
            "Tracer batch permissions are pending for %s (%s)",
            project_id,
            type(exc).__name__,
        )
    return slot


@router.post(
    "/projects/{project_id}/runtime-slot/health",
    response_model=RuntimeSlot,
)
async def health_check_echomind_runtime_slot(
    project_id: str,
    request: Request,
) -> RuntimeSlot:
    context, project, store = _load_project(
        request,
        project_id,
        require_cluster=True,
    )
    try:
        service = await _runtime_slot_service(
            context,
            project_cluster=project.project.cluster,
            projects_root=store.root,
        )
        slot = await service.refresh_health(
            project_id=project_id,
        )
        return await _discover_tracer_batch_access(
            service, slot, request.app.state.config
        )
    except RuntimeSlotEnsureError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"RuntimeSlot not found: {project_id}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="RuntimeSlot health check failed.",
        ) from exc


@router.post(
    "/projects/{project_id}/runtime-slot/tracer-admin", response_model=RuntimeSlot
)
async def configure_echomind_tracer_admin(
    project_id: str, body: TracerAdminRequest, request: Request
) -> RuntimeSlot:
    context, project, store = _load_project(request, project_id, require_cluster=True)
    slot_store = RuntimeSlotStore(store.root)
    slot = slot_store.load_optional(project_id)
    if slot is None or slot.tracer is None or not slot.tracer.resource_id:
        raise HTTPException(
            409, detail="Bind a Tracer before configuring batch access."
        )
    cipher = build_tracer_admin_cipher(request.app.state.config)
    if cipher is None:
        raise HTTPException(503, detail="Tracer credential encryption is unavailable.")
    key = body.admin_key.get_secret_value().strip()
    if not key or len(key) > 2048 or any(char.isspace() for char in key):
        raise HTTPException(422, detail="Enter a valid Tracer admin key.")
    service = await _runtime_slot_service(
        context, project_cluster=project.project.cluster, projects_root=store.root
    )
    resource_id = slot.tracer.resource_id
    if not await asyncio.to_thread(
        service.provider.verify_batch_admin, resource_id=resource_id, admin_key=key
    ):
        raise HTTPException(
            409, detail="Tracer batch API rejected the admin key or is unavailable."
        )
    return await _record_tracer_admin(slot_store, project_id, resource_id, cipher, key)


async def _record_tracer_admin(
    slot_store: RuntimeSlotStore,
    project_id: str,
    resource_id: str,
    cipher: Cipher,
    key: str,
) -> RuntimeSlot:
    try:
        async with slot_store.lease(project_id):
            current = slot_store.load(project_id)
            if current.tracer is None or current.tracer.resource_id != resource_id:
                raise HTTPException(
                    409, detail="The Tracer changed. Refresh and retry."
                )
            save_tracer_admin_key(
                projects_root=slot_store.projects_root,
                project_id=project_id,
                resource_id=resource_id,
                cipher=cipher,
                key=key,
            )
            return slot_store.save(
                current.model_copy(update={"batch_execution_available": True})
            )
    except FileLockTimeout as exc:
        raise HTTPException(409, detail="Project is busy. Try again shortly.") from exc


@router.post(
    "/projects/{project_id}/collection-simulations",
    response_model=AcquisitionSimulation,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_echomind_collection_simulation(
    project_id: str,
    body: CreateEchoMindCollectionSimulationRequest,
    request: Request,
) -> AcquisitionSimulation:
    context, project, store = _load_project(
        request,
        project_id,
        require_cluster=True,
    )
    try:
        simulation = await asyncio.to_thread(
            _reserve_simulation, store.root, project_id, body
        )
    except ProjectLeaseTimeout as exc:
        raise HTTPException(409, "Project 正忙，请稍后再试。") from exc
    try:
        await _launch_collection_simulation(
            context=context,
            project=project,
            projects_root=store.root,
            simulation=simulation,
            request=request,
        )
    except HTTPException:
        if simulation.status == "pending":
            await asyncio.to_thread(_pause_unstarted, store.root, simulation)
        raise
    return simulation


def _pause_unstarted(root: Path, simulation: AcquisitionSimulation) -> None:
    store = AcquisitionSimulationStore(root)
    with ProjectLease(root, simulation.project_id).acquire():
        latest = store.load(
            project_id=simulation.project_id, simulation_id=simulation.simulation_id
        )
        if latest.status == "pending":
            store.save(latest.model_copy(update={"status": "paused"}))


def _reserve_simulation(
    root: Path, project_id: str, body: CreateEchoMindCollectionSimulationRequest
) -> AcquisitionSimulation:
    with ProjectLease(root, project_id).acquire():
        simulations = AcquisitionSimulationStore(root)
        if ReleaseVersions(root, project_id).publication_pending() and not (
            simulations.find_by_request_id(project_id, body.request_id)
        ):
            raise HTTPException(409, "已有版本等待生效，请稍后发起采集。")
        if model_deployment_in_progress(root, project_id):
            raise HTTPException(
                409, "Wait for candidate deployment to finish before collecting."
            )
        try:
            release = PublicationStore(root).load_active(project_id)
            if body.training_strategy == "quick":
                preview_training_plan(
                    release, (body.limit + body.rounds - 1) // body.rounds, "quick"
                )
        except FileNotFoundError as exc:
            raise HTTPException(409, "请先发布 Project。") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        simulation = simulations.create(
            project_id=project_id,
            request_id=body.request_id,
            release_id=release.release_id,
            source=body.source,
            requested_samples=body.limit,
            requested_rounds=body.rounds,
            splits=body.splits,
            auto_start_graph_run=body.auto_start_graph_run,
            training_strategy=body.training_strategy,
            model=body.model,
        )
        if simulation.training_strategy != body.training_strategy:
            raise HTTPException(409, "本次请求已经用于另一种训练策略。")
        return simulation


@router.get(
    "/projects/{project_id}/collection-simulations",
    response_model=list[AcquisitionSimulation],
)
async def list_echomind_collection_simulations(
    project_id: str,
    request: Request,
) -> list[AcquisitionSimulation]:
    _, _, store = _load_project(request, project_id)
    return AcquisitionSimulationStore(store.root).list(project_id)


@router.get(
    "/projects/{project_id}/collection-simulations/{simulation_id}",
    response_model=AcquisitionSimulation,
)
async def get_echomind_collection_simulation(
    project_id: str,
    simulation_id: str,
    request: Request,
) -> AcquisitionSimulation:
    _, _, store = _load_project(request, project_id)
    try:
        return AcquisitionSimulationStore(store.root).load(
            project_id=project_id,
            simulation_id=simulation_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection simulation not found: {simulation_id}",
        ) from exc


def _check_tracer_collection_idle(root: Path, pid: str) -> None:
    if GraphRunStore(root).active(pid) or any(
        item.status in {"pending", "feeding", "waiting_batch", "graph_started"}
        and not item.manual_start
        for item in AcquisitionSimulationStore(root).list(pid)
    ):
        raise HTTPException(409, "当前 Project 已有采集或训练正在进行。")


def _retry_unstarted_collection(
    store: AcquisitionSimulationStore, simulation: AcquisitionSimulation
) -> AcquisitionSimulation:
    pid = simulation.project_id
    with ProjectLease(store.projects_root, pid).acquire():
        current = store.load(project_id=pid, simulation_id=simulation.simulation_id)
        if current != simulation:
            raise HTTPException(409, "采集状态已变化，请刷新状态。")
        _check_tracer_collection_idle(store.projects_root, pid)
        return store.save(
            current.model_copy(
                update={
                    "status": "pending",
                    "error": None,
                    "updated_at": datetime.now(UTC),
                }
            )
        )


async def _start_tracer_collection(
    request: Request,
    context: RequestContext,
    project: ProjectInfo,
    root: Path,
    simulation: AcquisitionSimulation,
) -> None:
    store = AcquisitionSimulationStore(root)
    lock = project_directory(root, project.project.project_id) / (
        f".tracer-jsonl-{simulation.simulation_id}.lock"
    )
    try:
        async with AsyncFileLock(lock, timeout=0):
            simulation = store.load(
                project_id=simulation.project_id,
                simulation_id=simulation.simulation_id,
            )
            if simulation.status in {"succeeded", "failed", "canceled"}:
                return
            await _launch_collection_simulation(
                context=context,
                project=project,
                projects_root=root,
                simulation=simulation,
                request=request,
            )
    except FileLockTimeout:
        return
    except Exception as exc:
        latest = store.load(
            project_id=simulation.project_id, simulation_id=simulation.simulation_id
        )
        store.save(
            latest.model_copy(
                update={
                    "status": "paused",
                    "error": redact_graph_failure_text(str(exc), context)[:4000],
                }
            )
        )


@router.post(
    "/projects/{project_id}/collection-simulations/{simulation_id}/resume",
    response_model=AcquisitionSimulation,
    status_code=status.HTTP_202_ACCEPTED,
)
async def resume_echomind_collection_simulation(
    project_id: str,
    simulation_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
    payload: ResumeEchoMindCollectionSimulationRequest | None = None,
) -> AcquisitionSimulation:
    context, project, store = _load_project(
        request,
        project_id,
        require_cluster=True,
    )
    simulation_store = AcquisitionSimulationStore(store.root)
    try:
        simulation = simulation_store.load(
            project_id=project_id,
            simulation_id=simulation_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection simulation not found: {simulation_id}",
        ) from exc
    recovery_sample_id = payload.recover_labeled_error_sample_id if payload else None
    continue_after_buffered_labeled_errors = (
        payload is not None and payload.continue_after_buffered_labeled_errors
    )
    if recovery_sample_id is not None:
        if (
            not continue_after_buffered_labeled_errors
            and recovery_sample_id in simulation.recovered_labeled_error_sample_ids
        ):
            return simulation
        batch = simulation.collecting_batch
        if (
            simulation.status != "paused"
            or simulation.source.input_format != "labeled_jsonl"
            or not simulation.model
            or not simulation.release_id
            or not simulation.tracer_resource_id
            or batch is None
            or recovery_sample_id not in batch.sample_ids
            or recovery_sample_id not in simulation.failed_sample_ids
            or (
                continue_after_buffered_labeled_errors
                and (
                    batch.claimed
                    or simulation.failed_sample_ids != [recovery_sample_id]
                )
            )
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Recovery requires a failed sample in the active batch "
                "of a paused, model-bound labeled collection simulation.",
            )
    if simulation.status in {"succeeded", "failed", "canceled"}:
        return simulation
    if (
        simulation.status == "paused"
        and simulation.source.input_format == "labeled_jsonl"
        and not simulation.attempted_sample_ids
        and not simulation.completed_samples
        and not simulation.collecting_batch
        and not simulation.batch_ids
        and recovery_sample_id is None
    ):
        try:
            pending = await asyncio.to_thread(
                _retry_unstarted_collection, simulation_store, simulation
            )
        except ProjectLeaseTimeout as exc:
            raise HTTPException(409, "Project 正忙，请稍后再试。") from exc
        background_tasks.add_task(
            _start_tracer_collection, request, context, project, store.root, pending
        )
        return pending
    await _launch_collection_simulation(
        context=context,
        project=project,
        projects_root=store.root,
        simulation=simulation,
        request=request,
        recover_labeled_error_sample_id=recovery_sample_id,
        continue_after_buffered_labeled_errors=continue_after_buffered_labeled_errors,
        retry_unadmitted_labeled_error=(
            payload is not None and payload.retry_unadmitted_labeled_error
        ),
    )
    return simulation


@router.post(
    "/projects/{project_id}/graph-runs",
    response_model=GraphRun,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_echomind_graph_run(
    project_id: str,
    body: StartEchoMindGraphRunRequest,
    request: Request,
) -> GraphRun:
    context, project, store = _load_project(
        request,
        project_id,
        require_cluster=True,
    )
    try:
        published = PublicationStore(store.root).load_active(project_id)
        await _refresh_runtime_access_for_request(request, store.root, project, context)
        return await asyncio.to_thread(
            _runtime_scheduler(
                request,
                projects_root=store.root,
                context=context,
            ).start,
            project=project,
            published=published,
            request_id=body.request_id,
            inputs=body.inputs,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Project has no active publication.",
        ) from exc
    except (ActiveGraphRunExistsError, RuntimeSchedulerError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post(
    "/projects/{project_id}/graph-runs/debug",
    response_model=GraphRun,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_echomind_debug_graph_run(
    project_id: str,
    body: StartEchoMindDebugGraphRunRequest,
    request: Request,
) -> GraphRun:
    context, project, store = _working_project(
        request, project_id, require_cluster=True
    )
    try:
        if project.project.lifecycle != "development":
            raise ProjectLifecycleError(
                "Debug GraphRuns require a development Project."
            )
        snapshot = await asyncio.to_thread(
            ProjectPublicationService(store.root, project_store=store).prepare_debug,
            project=project,
            reviewed_by=context.user_id,
            expected_contract_sha256=body.expected_contract_sha256,
            validation_project_id=body.validation_project_id,
        )
        inputs = body.inputs
        if body.training_strategy == "quick":
            cid = project.project.conversation_id
            try:
                storage = await asyncio.to_thread(
                    _sample_batch_storage, request, context, project, store.root
                )
                inputs = await asyncio.to_thread(
                    prepare_quick_debug_inputs,
                    snapshot,
                    inputs=inputs,
                    request_id=body.request_id,
                    limit=body.sample_limit,
                    conversation_id=cid,
                    storage=storage,
                )
            except PermissionError as exc:
                raise HTTPException(403, "无权访问本次调试的工作区。") from exc
            except EvaluationStorageUnavailableError as exc:
                raise HTTPException(503, "调试工作区暂不可用。") from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        await _refresh_runtime_access_for_request(request, store.root, project, context)
        scheduler = _runtime_scheduler(
            request, projects_root=store.root, context=context
        )
        scheduler.project_store = store
        return await asyncio.to_thread(
            scheduler.start,
            project=project,
            published=snapshot,
            request_id=body.request_id,
            inputs=inputs,
            execution_mode="debug",
            training_strategy=body.training_strategy,
        )
    except PublicationValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": "Project cannot start a debug GraphRun.",
                "issues": [issue.model_dump(mode="json") for issue in exc.issues],
            },
        ) from exc
    except (
        ActiveGraphRunExistsError,
        FileNotFoundError,
        ProjectLeaseTimeout,
        ProjectLifecycleError,
        PublicationImmutableError,
        RuntimeImplementationAdoptionError,
        RuntimeSchedulerError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.get(
    "/projects/{project_id}/graph-runs/{run_id}/repair/proposal",
    response_model=GraphRepairProposalView | None,
)
async def get_graph_repair_proposal(
    project_id: str, run_id: str, request: Request
) -> GraphRepairProposalView | None:
    context, project, store = _working_project(
        request, project_id, require_cluster=True
    )
    run = _repair_source_run(store, project_id, run_id)
    proposal = await _read_graph_repair_proposal(
        request, project, run, context, store.root
    )
    if proposal is None:
        return None
    return GraphRepairProposalView(
        node_id=proposal.node_id,
        reason=proposal.reason,
        content_sha256=proposal.content_sha256,
        changed_fields=sorted(
            key
            for key, value in proposal.runtime_config.model_dump().items()
            if value is not None and (key != "workflow_parameter_updates" or value)
        ),
    )


@router.post(
    "/projects/{project_id}/graph-runs/{run_id}/repair/debug",
    response_model=GraphRun,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_graph_repair_debug(
    project_id: str, run_id: str, body: StartGraphRepairDebugRequest, request: Request
) -> GraphRun:
    context, project, store = _working_project(
        request, project_id, require_cluster=True
    )
    run = _repair_source_run(store, project_id, run_id)
    request_id = f"repair:{run_id}:{body.expected_proposal_sha256}"
    graph_runs = GraphRunStore(store.root)
    existing = graph_runs.find_by_request_id(project_id, request_id)
    if existing is not None and existing.repair_of_run_id == run_id:
        return existing
    proposal = await _read_graph_repair_proposal(
        request, project, run, context, store.root
    )
    if proposal is None or proposal.content_sha256 != body.expected_proposal_sha256:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Repair proposal is missing or changed. Review the latest proposal.",
        )
    try:
        snapshot = await asyncio.to_thread(
            ProjectPublicationService(
                store.root, project_store=store
            ).prepare_repair_debug,
            project=project,
            release_id=run.release_id,
            proposal=proposal,
            reviewed_by=context.user_id,
        )
        await _refresh_runtime_access_for_request(request, store.root, project, context)
        scheduler = _runtime_scheduler(
            request, projects_root=store.root, context=context
        )
        scheduler.project_store = store
        return await asyncio.to_thread(
            scheduler.start_repair,
            project=project,
            published=snapshot,
            repair_of_run_id=run_id,
            request_id=request_id,
            inputs=run.inputs,
        )
    except PublicationValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": "Repair proposal failed graph validation.",
                "issues": [issue.model_dump(mode="json") for issue in exc.issues],
            },
        ) from exc
    except (
        ProjectLifecycleError,
        PublicationImmutableError,
        RuntimeSchedulerError,
        ActiveGraphRunExistsError,
        ProjectLeaseTimeout,
        FileNotFoundError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc


def _repair_source_run(store: ProjectStore, project_id: str, run_id: str) -> GraphRun:
    try:
        return GraphRunStore(store.root).load(project_id=project_id, run_id=run_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="GraphRun not found"
        ) from exc


async def _read_graph_repair_proposal(
    request: Request,
    project: ProjectInfo,
    run: GraphRun,
    context: RequestContext,
    projects_root: Path,
) -> RuntimeGraphRepairProposal | None:
    handoff = run.current_repair_handoff()
    if handoff is None and run.repair_restart is not None and run.repair_handoffs:
        handoff = run.repair_handoffs[-1]
    if handoff is None or handoff.delivered_at is None:
        return None
    source = await _read_repair_proposal_text(
        request, project, context, handoff.handoff_id, run.run_id, projects_root
    )
    if source is None:
        return None
    published = _load_graph_run_release(projects_root, run.project_id, run.run_id)
    if published.content_sha256 != run.release_digest:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The debug snapshot no longer matches the run.",
        )
    try:
        proposal = RuntimeGraphRepairProposal.model_validate_json(source)
        proposal.repaired_node(published)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=_repair_proposal_error(exc, context),
        ) from exc
    except ProjectLifecycleError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=_repair_proposal_error(exc, context),
        ) from exc
    return proposal


async def _read_repair_proposal_text(
    request: Request,
    project: ProjectInfo,
    context: RequestContext,
    handoff_id: str,
    run_id: str,
    projects_root: Path,
) -> str | None:
    submitted = await asyncio.to_thread(
        GraphRepairProposals(projects_root).load,
        project.project.project_id,
        run_id,
        handoff_id,
    )
    if submitted is not None:
        return submitted.model_dump_json()
    path = f"public_data/graph-repairs/{handoff_id}.json"
    try:
        async with asyncio.timeout(8):
            return await get_product_runtime(request).read_persisted_workspace_text(
                project.project.conversation_id, path, context, max_bytes=128 * 1024
            )
    except (OSError, ProductRuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not read the repair proposal from the workspace.",
        ) from exc


def _repair_proposal_error(
    exc: ValidationError | ProjectLifecycleError, context: RequestContext
) -> str:
    fields = str(exc)
    if isinstance(exc, ValidationError):
        fields = ", ".join(
            ".".join(map(str, item["loc"])) or "JSON"
            for item in exc.errors(include_input=False)[:4]
        )
    fields = redact_graph_failure_text(fields, context)[:300]
    return f"Agent 修复提案的字段格式不正确（{fields}）。"


@router.get(
    "/projects/{project_id}/graph-runs",
    response_model=list[GraphRun],
)
async def list_echomind_graph_runs(
    project_id: str,
    request: Request,
) -> list[GraphRun]:
    _, _, store = _load_project(request, project_id)
    return GraphRunStore(store.root).list(project_id)


@router.get(
    "/projects/{project_id}/graph-runs/{run_id}",
    response_model=EchoMindGraphRunDetail,
)
async def get_echomind_graph_run(
    project_id: str,
    run_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
) -> EchoMindGraphRunDetail:
    context, project, store = _load_project(request, project_id)
    graph_run_store = GraphRunStore(store.root)
    try:
        run = graph_run_store.load(project_id=project_id, run_id=run_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"GraphRun not found: {run_id}",
        ) from exc
    if run.status in {"pending", "running", "waiting_external"}:
        credential_store = build_runtime_credential_store(
            store.root, request.app.state.config
        )
        if credential_store is not None:
            background_tasks.add_task(
                refresh_runtime_access, credential_store, project, context
            )
    return EchoMindGraphRunDetail(
        run=run,
        sample_batch=read_run_sample_batch(store.root, run),
        stage_runs=ProjectRunStore(store.root).list_for_graph_run(
            project_id=project_id,
            graph_run_id=run_id,
        ),
        task_runs=graph_run_store.list_task_runs(
            project_id=project_id,
            graph_run_id=run_id,
        ),
    )


def _debug_repair_node_evidence(
    node: ProjectNode, context: RequestContext
) -> JsonObject:
    evidence: JsonObject = {
        "node_id": node.id,
        "type": node.type,
        "executor": node.executor,
        "inputs": list(node.inputs),
        "outputs": list(node.outputs),
    }
    config = node.config.get(node.executor)
    if isinstance(config, dict):
        template = config.get("command_template")
        if (
            isinstance(template, str)
            and len(template) <= 4096
            and redact_graph_failure_text(template, context) == template
        ):
            evidence["command_template"] = template
    return evidence


@router.post(
    "/projects/{project_id}/graph-runs/{run_id}/repair",
    response_model=ProductEvent,
    status_code=status.HTTP_202_ACCEPTED,
)
async def request_echomind_debug_repair(
    project_id: str,
    run_id: str,
    request: Request,
    body: RequestGraphRepairRequest | None = None,
) -> ProductEvent:
    context, project, store = _working_project(
        request, project_id, require_cluster=True
    )
    conversation_id = project.project.conversation_id
    await asyncio.to_thread(
        _require_profile, request, conversation_id, ECHOMIND_PRODUCT_PROFILE
    )
    try:
        handoff = await asyncio.to_thread(
            _runtime_scheduler(
                request, projects_root=store.root, context=context
            ).get_repair_handoff,
            project_id=project_id,
            run_id=run_id,
        )
        if handoff is None:
            raise RuntimeSchedulerError("No failed Graph Debug attempt to repair.")
        published = _load_graph_run_release(store.root, project_id, run_id)
        if published.content_sha256 != handoff.release_digest:
            raise RuntimeSchedulerError("Graph Debug snapshot no longer matches.")
        stage = ProjectRunStore(store.root).load(
            project_id=project_id, run_id=handoff.stage_run_id
        )
        input_paths: list[JsonValue] = [
            path
            for path in stage.input_refs
            if path.startswith("/workspace/") and "?" not in path
        ]
        evidence: JsonObject = {
            "handoff_id": handoff.handoff_id,
            "proposal_path": f"public_data/graph-repairs/{handoff.handoff_id}.json",
            "project_id": handoff.project_id,
            "run_id": handoff.run_id,
            "release_id": handoff.release_id,
            "release_digest": handoff.release_digest,
            "failed_node_id": handoff.node_id,
            "stage_run_id": handoff.stage_run_id,
            "attempt": handoff.attempt,
            "provider_task_id": handoff.provider_task_id,
            "failure_category": handoff.failure.category,
            "failure_message": redact_graph_failure_text(
                handoff.failure.message, context
            )[:2000],
            "input_paths": input_paths[:16],
            "nodes": [
                _debug_repair_node_evidence(node, context) for node in published.nodes
            ],
        }
        if handoff.provider_task_id is not None and handoff.delivered_at is None:
            diagnostics = await asyncio.to_thread(
                read_graph_failure_diagnostics,
                project,
                handoff.provider_task_id,
                context,
                credential_store=build_runtime_credential_store(
                    store.root, request.app.state.config
                ),
            )
            if diagnostics:
                evidence["stage_log_excerpt"] = diagnostics
        notification_id = handoff.handoff_id
        if body is not None and body.revise_invalid_proposal:
            previous = await _read_repair_proposal_text(
                request, project, context, handoff.handoff_id, run_id, store.root
            )
            if previous is None or handoff.delivered_at is None:
                raise RuntimeSchedulerError("No Agent repair proposal to revise.")
            try:
                proposal = RuntimeGraphRepairProposal.model_validate_json(previous)
                proposal.repaired_node(published)
            except (ValidationError, ProjectLifecycleError) as exc:
                evidence["proposal_validation_error"] = _repair_proposal_error(
                    exc, context
                )
            else:
                raise RuntimeSchedulerError("The repair proposal is already valid.")
            digest = sha256(previous.encode()).hexdigest()
            notification_id = f"{handoff.handoff_id}:{digest}"
        await configure_session(request, conversation_id, ECHOMIND_PRODUCT_PROFILE)
        event = await get_product_runtime(request).request_echomind_debug_repair(
            conversation_id,
            handoff_id=notification_id,
            evidence=evidence,
            context=context,
        )
        await asyncio.to_thread(
            GraphRunStore(store.root).mark_repair_handoff_delivered,
            project_id=project_id,
            run_id=run_id,
            handoff_id=handoff.handoff_id,
        )
    except (FileNotFoundError, PermissionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Graph Debug repair context not found.",
        ) from exc
    except (RuntimeSchedulerError, ProjectLeaseTimeout) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return event


@router.post(
    "/projects/{project_id}/graph-runs/{run_id}/advance",
    response_model=GraphRun,
)
async def advance_echomind_graph_run(
    project_id: str,
    run_id: str,
    request: Request,
) -> GraphRun:
    context, project, store = _load_project(
        request,
        project_id,
        require_cluster=True,
    )
    published = _load_graph_run_release(store.root, project_id, run_id)
    await _refresh_runtime_access_for_request(request, store.root, project, context)
    return await asyncio.to_thread(
        _runtime_scheduler(
            request,
            projects_root=store.root,
            context=context,
        ).advance,
        project=project,
        published=published,
        run_id=run_id,
    )


@router.post(
    "/projects/{project_id}/graph-runs/{run_id}/callback",
    response_model=GraphRun,
)
async def callback_echomind_graph_run(
    project_id: str,
    run_id: str,
    body: EchoMindGraphRunCallbackRequest,
    request: Request,
) -> GraphRun:
    context, project, store = _load_project(
        request,
        project_id,
        require_cluster=True,
    )
    published = _load_graph_run_release(store.root, project_id, run_id)
    try:
        return await asyncio.to_thread(
            _runtime_scheduler(
                request,
                projects_root=store.root,
                context=context,
            ).callback,
            project=project,
            published=published,
            run_id=run_id,
            provider_run_id=body.provider_run_id,
            status=body.status,
        )
    except RuntimeSchedulerError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post(
    "/projects/{project_id}/graph-runs/{run_id}/pause",
    response_model=GraphRun,
)
async def pause_echomind_graph_run(
    project_id: str,
    run_id: str,
    request: Request,
) -> GraphRun:
    context, project, store = _load_project(
        request,
        project_id,
        require_cluster=True,
    )
    return await asyncio.to_thread(
        _runtime_scheduler(
            request,
            projects_root=store.root,
            context=context,
        ).pause,
        project=project,
        run_id=run_id,
    )


@router.post(
    "/projects/{project_id}/graph-runs/{run_id}/resume",
    response_model=GraphRun,
)
async def resume_echomind_graph_run(
    project_id: str,
    run_id: str,
    request: Request,
) -> GraphRun:
    context, project, store = _load_project(
        request,
        project_id,
        require_cluster=True,
    )
    published = _load_graph_run_release(store.root, project_id, run_id)
    await _refresh_runtime_access_for_request(request, store.root, project, context)
    return await asyncio.to_thread(
        _runtime_scheduler(
            request,
            projects_root=store.root,
            context=context,
        ).resume,
        project=project,
        published=published,
        run_id=run_id,
    )


@router.post(
    "/projects/{project_id}/graph-runs/{run_id}/retry",
    response_model=GraphRun,
)
async def retry_echomind_graph_run(
    project_id: str,
    run_id: str,
    body: RetryEchoMindGraphRunRequest,
    request: Request,
) -> GraphRun:
    context, project, store = _load_project(
        request,
        project_id,
        require_cluster=True,
    )
    published = _load_graph_run_release(store.root, project_id, run_id)
    await _refresh_runtime_access_for_request(request, store.root, project, context)
    try:
        return await asyncio.to_thread(
            _runtime_scheduler(
                request,
                projects_root=store.root,
                context=context,
            ).retry,
            project=project,
            published=published,
            run_id=run_id,
            inputs=body.inputs,
        )
    except RuntimeSchedulerError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post(
    "/projects/{project_id}/graph-runs/{run_id}/cancel",
    response_model=GraphRun,
)
async def cancel_echomind_graph_run(
    project_id: str,
    run_id: str,
    request: Request,
) -> GraphRun:
    context, project, store = _load_project(
        request,
        project_id,
        require_cluster=True,
    )
    return await asyncio.to_thread(
        _runtime_scheduler(
            request,
            projects_root=store.root,
            context=context,
        ).cancel,
        project=project,
        run_id=run_id,
    )


@router.post(
    "/projects/{project_id}/nodes/{node_id}/start",
    response_model=StartEchoMindProjectNodeResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={404: {"description": "Project or node not found"}},
)
async def start_echomind_project_node(
    project_id: str,
    node_id: str,
    request: Request,
) -> StartEchoMindProjectNodeResponse:
    _require_sandbox_credentials(request)
    context, project, _ = _load_project(request, project_id, require_cluster=True)

    node = next((item for item in project.graph.nodes if item.id == node_id), None)
    if node is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project node not found: {node_id}",
        )
    if project.graph.lifecycle != "development":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Frozen Projects cannot start Agent-led stage development.",
        )
    if node.type != "dataset" or node.launch_mode != "agent":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Project node is not Agent-led Dataset development: {node_id}",
        )
    if node.config.get("capability") != "data-processing":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Dataset node is not bound to the data-processing capability.",
        )

    conversation_id = project.project.conversation_id
    await asyncio.to_thread(
        _require_profile, request, conversation_id, ECHOMIND_PRODUCT_PROFILE
    )
    command = UserMessageCommand(
        command_id=uuid4().hex,
        content=(TextContent(text=_build_dataset_start_context(project, node_id)),),
    )
    await configure_session(request, conversation_id, ECHOMIND_PRODUCT_PROFILE)
    receipt = await get_product_runtime(request).submit_command(
        conversation_id,
        command,
        context,
    )
    if receipt.status == "failed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Project stage context could not be delivered.",
        )
    return StartEchoMindProjectNodeResponse(
        project_id=project.project.project_id,
        graph_id=project.graph.graph_id,
        node_id=node.id,
        conversation_id=conversation_id,
        cluster=project.project.cluster,
        event_id=receipt.command_id,
    )


@router.post(
    "/projects/{project_id}/nodes/{node_id}/run",
    response_model=StageRun,
    status_code=status.HTTP_201_CREATED,
    responses={404: {"description": "Project or node not found"}},
)
async def run_echomind_project_node(
    project_id: str,
    node_id: str,
    request: Request,
) -> StageRun:
    _, project, store = _load_project(request, project_id, require_cluster=True)
    node = next((item for item in project.graph.nodes if item.id == node_id), None)
    if node is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project node not found: {node_id}",
        )
    if node.launch_mode == "agent":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Agent-led Project nodes must use the start endpoint.",
        )
    try:
        get_project_node_executor(node.executor)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    try:
        return await asyncio.to_thread(
            run_project_node,
            project=project,
            node=node,
            run_store=ProjectRunStore(store.root),
            project_store=store,
        )
    except ProjectNotFoundError as exc:
        raise HTTPException(404, detail=f"Project not found: {project_id}") from exc
    except ProjectLeaseTimeout as exc:
        raise HTTPException(409, detail=str(exc)) from exc


@router.get(
    "/projects/{project_id}/runs",
    response_model=list[StageRun],
    responses={404: {"description": "Project not found"}},
)
async def list_echomind_project_runs(
    project_id: str,
    request: Request,
) -> list[StageRun]:
    _, _, store = _load_project(request, project_id)
    return ProjectRunStore(store.root).list(project_id)


@router.get(
    "/projects/{project_id}/artifacts/{artifact_id}",
    response_model=ProjectArtifactDocument,
    responses={404: {"description": "Project or artifact not found"}},
)
async def get_echomind_project_artifact(
    project_id: str,
    artifact_id: str,
    request: Request,
) -> ProjectArtifactDocument:
    _, _, store = _load_project(request, project_id)
    try:
        return ProjectRunStore(store.root).load_artifact(
            project_id=project_id,
            artifact_id=artifact_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project artifact not found: {artifact_id}",
        ) from exc


class _EvaluationStorageReader:
    def __init__(self, storage: EvaluationStorage) -> None:
        self.storage = storage

    def read(self, path: str) -> bytes:
        return self.storage.read("/" + path.lstrip("/"))


async def _launch_collection_simulation(
    *,
    context: RequestContext,
    project: ProjectInfo,
    projects_root: Path,
    simulation: AcquisitionSimulation,
    request: Request,
    recover_labeled_error_sample_id: str | None = None,
    continue_after_buffered_labeled_errors: bool = False,
    retry_unadmitted_labeled_error: bool = False,
) -> None:
    if simulation.status in {"succeeded", "failed", "canceled"}:
        return
    if model_deployment_in_progress(projects_root, project.project.project_id):
        raise HTTPException(
            409, "Wait for candidate deployment to finish before collecting."
        )
    if project.project.lifecycle != "frozen":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Project must be published before collection simulation.",
        )
    try:
        published = PublicationStore(projects_root).load_active(
            project.project.project_id
        )
        slot = RuntimeSlotStore(projects_root).load(project.project.project_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Project runtime resources are not ready.",
        ) from exc
    if (
        simulation.release_id is not None
        or simulation.source.input_format == "labeled_jsonl"
        or simulation.training_strategy == "quick"
    ) and simulation.release_id != published.release_id:
        raise HTTPException(409, "采集绑定的发布版本已变更，请重新发起采集。")
    if (
        published.publication_mode != "production"
        or slot.status != "ready"
        or slot.active_release_id != published.release_id
        or slot.tracer is None
        or not slot.tracer.resource_id
        or not slot.tracer.endpoint
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="RuntimeSlot Tracer is not ready for the active release.",
        )
    try:
        slot_service = await _runtime_slot_service(
            context,
            project_cluster=project.project.cluster,
            projects_root=projects_root,
        )
        tracer_secret = await asyncio.to_thread(
            slot_service.provider.secret_key,
            slot.tracer.resource_id,
        )
    except RuntimeSlotEnsureError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    if not tracer_secret:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Tracer access key is unavailable.",
        )
    tracer_admin_secret = await asyncio.to_thread(
        load_tracer_admin_key,
        projects_root=projects_root,
        project_id=project.project.project_id,
        resource_id=slot.tracer.resource_id,
        cipher=build_tracer_admin_cipher(request.app.state.config),
    )
    platform_batch_trigger = is_platform_tracer_script(
        project.project.project_id, slot.tracer.custom_runtime_script_path
    )
    if simulation.auto_start_graph_run and (
        not slot.batch_execution_available
        or (not platform_batch_trigger and not tracer_admin_secret)
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Configure Tracer batch admin access before starting a GraphRun.",
        )
    labeled = simulation.source.input_format == "labeled_jsonl"
    if labeled and not platform_batch_trigger:
        raise HTTPException(409, "请先为当前发布版本准备平台 Tracer。")
    if simulation.auto_start_graph_run:
        await _refresh_runtime_access_for_request(
            request, projects_root, project, context
        )
    try:
        storage = await asyncio.to_thread(
            build_acquisition_storage,
            projects_root=projects_root,
            project_id=project.project.project_id,
            simulation_id=simulation.simulation_id,
            provision_if_missing=labeled,
            context=context,
            credential_store=build_runtime_credential_store(
                projects_root, request.app.state.config
            ),
        )
    except EvaluationStorageUnavailableError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    batch_control = None
    if platform_batch_trigger and isinstance(storage, SandboxEvaluationStorage):
        transport = HttpTracerAcquisitionTransport()
        tracer = slot.tracer
        assert tracer is not None and tracer.resource_id and tracer.endpoint
        batch_control = PlatformTracerBatchControl(
            storage=storage,
            project_id=project.project.project_id,
            owner_user_id=context.user_id,
            conversation_id=project.project.conversation_id,
            tracer_resource_id=tracer.resource_id,
            status=lambda: transport.status(
                endpoint=tracer.endpoint or "", access_key=tracer_secret
            ),
        )
    if labeled:
        if batch_control is None:
            raise HTTPException(409, "未能准备后台 Storage 沙箱，请检查绑定状态。")
        source = simulation.source
        directory = (
            f"/workspace/.pyromind-agent/{UUID(project.project.conversation_id).hex}"
            f"/tracer-batches/{simulation.simulation_id}"
        )
        prepared_source = await asyncio.to_thread(
            prepare_jsonl_collection,
            storage=storage,
            source_path=source.origin_uri or source.train_uri,
            offset=source.offset,
            limit=simulation.requested_samples,
            directory=directory,
        )
        prepared_source = prepared_source.model_copy(
            update={
                "origin_uri": source.origin_uri or source.train_uri,
                "offset": source.offset,
            }
        )
        if prepared_source != source:
            if recover_labeled_error_sample_id is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Recovery requires the existing collection source snapshot.",
                )
            simulation = AcquisitionSimulationStore(projects_root).save(
                simulation.model_copy(update={"source": prepared_source})
            )
    runner = AcquisitionSimulationRunner(
        projects_root=str(projects_root),
        project=project,
        published=published,
        slot=slot,
        tracer_secret=tracer_secret,
        tracer_admin_secret=tracer_admin_secret,
        platform_batch_trigger=platform_batch_trigger,
        batch_control=batch_control,
        sample_source=JsonlAcquisitionSampleSource(_EvaluationStorageReader(storage)),
        batch_materializer=TracerBatchMaterializer(storage),
        scheduler=_runtime_scheduler(
            request,
            projects_root=projects_root,
            context=context,
        ),
        poll_seconds=_positive_float_env(
            "PYROMIND_ECHOMIND_ACQUISITION_POLL_SECONDS",
            3,
        ),
        backpressure_timeout_seconds=_positive_float_env(
            "PYROMIND_ECHOMIND_ACQUISITION_BACKPRESSURE_TIMEOUT_SECONDS",
            300,
        ),
        dispatch_timeout_seconds=_positive_float_env(
            "PYROMIND_ECHOMIND_ACQUISITION_DISPATCH_TIMEOUT_SECONDS",
            3600,
        ),
        recover_labeled_error_sample_id=recover_labeled_error_sample_id,
        continue_after_buffered_labeled_errors=continue_after_buffered_labeled_errors,
        retry_unadmitted_labeled_error=retry_unadmitted_labeled_error,
    )
    manager = getattr(request.app.state, "echomind_acquisition_tasks", None)
    if not isinstance(manager, EchoMindAcquisitionTaskManager):
        manager = EchoMindAcquisitionTaskManager()
        request.app.state.echomind_acquisition_tasks = manager
    manager.start(simulation=simulation, runner=runner)


def _positive_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


async def _runtime_slot_service(
    context: RequestContext,
    *,
    project_cluster: str,
    projects_root: Path,
) -> RuntimeSlotService:
    auth_token = parse_auth_token_from_cookie_header(context.cookie)
    if not auth_token and context.authorization:
        scheme, _, value = context.authorization.partition(" ")
        if scheme.lower() == "bearer":
            auth_token = value.strip() or None
    if not auth_token:
        raise RuntimeSlotEnsureError(
            "RuntimeSlot creation requires current Pyromind credentials"
        )

    route = platform_cluster_route(context.x_cluster or project_cluster)
    env, _ = platform_cluster_target(route)
    headers = {
        name: value
        for name, value in (
            ("cookie", context.cookie),
            ("authorization", context.authorization),
            ("x-cluster", route),
        )
        if value
    }
    access_key = await asyncio.to_thread(
        get_api_key,
        env,
        auth_token,
        headers,
    )
    client = get_pyromind_api_client(
        env=env,
        cluster=route,
        api_key=access_key,
        max_retries=0,
    )
    provider = EchoMindTracerProvider(client=client, cluster=route)
    return RuntimeSlotService(
        projects_root=projects_root,
        provider=provider,
    )
