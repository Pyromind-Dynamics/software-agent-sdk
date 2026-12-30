from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import AsyncGenerator, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from pyromind_agent_server.api.execution_view import execution_event, execution_snapshot
from pyromind_agent_server.api.model_probe import probe_connection
from pyromind_agent_server.api.schemas import (
    CreateConversationRequest,
    ForkConversationRequest,
    ModelSelection,
)
from pyromind_agent_server.auth_context import request_context
from pyromind_agent_server.bootstrap import ensure_product_runtime
from pyromind_agent_server.dependencies import check_session_api_key
from pyromind_agent_server.echomind_graph_runs import GraphRunStore
from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore
from pyromind_agent_server.echomind_storage import ProjectLease, ProjectLeaseTimeout
from pyromind_agent_server.echomind_storage_cleanup import StorageCleanupError
from pyromind_agent_server.profiles import DEFAULT_PRODUCT_PROFILE, ConversationProfile
from pyromind_agent_server.service_context import ProductServiceContext
from pyromind_common.platform.evaluation_html import InvalidEvaluationHtml
from pyromind_common.platform.llm_gateways import (
    TOKEN_PLAN_URL,
    gateway_key,
    gateway_keys,
    normalize_gateway_url,
)
from pyromind_runtime.application.baseline_reports import LayoutConflict
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.conversation_storage_cleanup import (
    ConversationStorageCleanupStatus,
)
from pyromind_runtime.application.conversation_storage_inventory import (
    ConversationStorageInventory,
)
from pyromind_runtime.domain.cleanup import ScopeKind
from pyromind_runtime.domain.commands import (
    CommandReceipt,
    ProductCommand,
    RestartPreparationCommand,
)
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.echomind_chat import MANAGER_PROFILE
from pyromind_runtime.domain.errors import ProductRuntimeError, UserInputValidationError
from pyromind_runtime.domain.experiments import (
    ExperimentCatalog,
    ExperimentMetric,
    ExperimentVersion,
)
from pyromind_runtime.domain.recovery import RecoveryAction, RecoveryView
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    ConversationSummary,
    TimelineOperation,
)
from pyromind_runtime.domain.workflow_execution import EvaluationNodeRegistration
from pyromind_runtime.infrastructure.file_product_store import (
    CommandConflictError,
    FileProductStore,
    ProductStoreError,
)
from pyromind_runtime.ports.harness import SessionSpec
from pyromind_runtime.ports.storage import (
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


_SSE_HEARTBEAT_SECONDS = 15.0


class PrepareWorkflowExecutionBody(BaseModel):
    workflow_path: str = Field(min_length=1)
    continue_after_completion: bool = False
    request_id: str | None = None


def get_product_runtime(request: Request) -> ConversationRuntime:
    runtime = ensure_product_runtime(request.app)
    if runtime is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Product runtime is not available",
        )
    return runtime


def get_conversation_service(request: Request) -> ProductServiceContext:
    service = getattr(request.app.state, "conversation_service", None)
    if not isinstance(service, ProductServiceContext):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation service is not available",
        )
    return service


_AGENT_PROFILE_MARKER = ".agent-profile"


def context_for_profile(request: Request, profile: ConversationProfile):
    return replace(request_context(request), profile_id=profile.profile_id)


def _session_policy(profile: ConversationProfile) -> SessionPolicy:
    return SessionPolicy(
        configuration_version=profile.configuration_version,
        tool_allowlist=profile.tool_allowlist,
        skill_allowlist=profile.skill_allowlist,
        development_tool_allowlist=profile.development_tool_allowlist,
        development_skill_allowlist=profile.development_skill_allowlist,
        development_product_instructions=profile.development_product_instructions,
        product_instructions=profile.instructions,
        session_relay=profile.session_relay,
        replace_default_prompt=profile.replace_default_prompt,
        delegated_roles=tuple(
            role.model_dump(mode="json") for role in profile.delegated_roles or ()
        ),
        command_allowlist=profile.command_allowlist,
        preparation_policy=profile.preparation_policy,
        create_project_on_open=profile.create_project_on_open,
    )


async def configure_session(
    request: Request, conversation_id: str, profile: ConversationProfile
) -> None:
    if profile.configuration_version:
        runtime = get_product_runtime(request)
        store = FileProductStore(
            get_conversation_service(request).conversations_dir / conversation_id
        )
        store.authorize(request_context(request).user_id, profile.profile_id)
        if (
            store.harness_id() not in runtime.adapters
            or store.configuration_version() >= profile.configuration_version
        ):
            return
        context = context_for_profile(request, profile)
        if profile.model_prompts is not None:
            profile = profile.for_model(
                await runtime.session_model_id(conversation_id, context)
            )
        await runtime.apply_session_configuration(
            conversation_id,
            _session_policy(profile),
            context,
        )


def create_product_router(
    profile: ConversationProfile = DEFAULT_PRODUCT_PROFILE,
) -> APIRouter:
    def context_for(request: Request):
        return context_for_profile(request, profile)

    def public_snapshot(
        snapshot: ConversationSnapshot, *, compact_tools: bool = False
    ) -> ConversationSnapshot:
        if profile.execution_only:
            return execution_snapshot(snapshot, compact_tools=compact_tools)
        return snapshot

    router = APIRouter(
        prefix=profile.route_prefix,
        tags=["Product API"],
        dependencies=[Depends(check_session_api_key)],
    )

    @router.get("/{conversation_id}/evaluation-node-registration")
    async def evaluation_node_registration(
        conversation_id: str,
        request: Request,
        task_id: Annotated[str, Query(min_length=1)],
        node_code: Annotated[str, Query(min_length=1)],
    ) -> EvaluationNodeRegistration:
        _require_profile(request, conversation_id, profile)
        try:
            registration = await get_product_runtime(
                request
            ).get_evaluation_registration(
                conversation_id,
                context_for(request),
                task_id=task_id,
                node_code=node_code,
            )
        except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
            raise _not_found(conversation_id) from exc
        if registration is None:
            raise HTTPException(status_code=404, detail="Evaluation node was not found")
        return registration

    @router.get("/{conversation_id}/experiments", response_model=ExperimentCatalog)
    async def get_experiments(
        conversation_id: str, request: Request
    ) -> ExperimentCatalog:
        _require_profile(request, conversation_id, profile)
        try:
            return await get_product_runtime(request).get_experiments(
                conversation_id, context_for(request)
            )
        except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
            raise _not_found(conversation_id) from exc

    @router.get(
        "/{conversation_id}/experiments/{experiment_id}",
        response_model=ExperimentVersion,
    )
    async def get_experiment(
        conversation_id: str, experiment_id: str, request: Request
    ) -> ExperimentVersion:
        catalog = await get_experiments(conversation_id, request)
        result = next(
            (
                item
                for item in catalog.versions
                if item.experiment_id == experiment_id
                or any(attempt.run_id == experiment_id for attempt in item.attempts)
            ),
            None,
        )
        if result is None:
            raise HTTPException(status_code=404, detail="Experiment was not found")
        return result

    @router.get(
        "/{conversation_id}/experiment-metrics",
        response_model=tuple[ExperimentMetric, ...],
    )
    async def get_experiment_metrics(
        conversation_id: str,
        request: Request,
        metric: str | None = None,
        comparison_group: str | None = None,
    ) -> tuple[ExperimentMetric, ...]:
        _require_profile(request, conversation_id, profile)
        try:
            return await get_product_runtime(request).get_experiment_metrics(
                conversation_id,
                context_for(request),
                metric=metric,
                comparison_group=comparison_group,
            )
        except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
            raise _not_found(conversation_id) from exc

    @router.post("/{conversation_id}/workflow-executions")
    async def prepare_workflow_execution(
        conversation_id: str,
        body: PrepareWorkflowExecutionBody,
        request: Request,
    ) -> dict:
        _require_profile(request, conversation_id, profile)
        try:
            return await get_product_runtime(request).prepare_workflow_execution(
                conversation_id,
                body.workflow_path,
                context_for(request),
                request_id=body.request_id,
                continue_after_completion=body.continue_after_completion,
            )
        except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
            raise _not_found(conversation_id) from exc
        except ProductRuntimeError as exc:
            raise _product_error(exc) from exc
        except ValueError as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc

    @router.post("", response_model=ConversationSnapshot, status_code=201)
    async def create_conversation(
        body: CreateConversationRequest,
        request: Request,
    ) -> ConversationSnapshot:
        context = context_for(request)
        runtime = get_product_runtime(request)
        if profile.preparation_policy is not None:
            if not runtime.preparation_available:
                raise HTTPException(503, detail="Plan database is not configured")
            if body.workflow_xyflow is not None:
                raise HTTPException(422, detail="Workflow execution is not enabled")
        conversation_id = uuid4().hex
        conversations_dir = get_conversation_service(request).conversations_dir
        selected = profile.for_model(body.llm.model or os.getenv("LLM_MODEL"))
        try:
            model_config = (
                body.llm.echomind_configuration(context.user_id)
                if profile.profile_id == MANAGER_PROFILE
                else body.llm.model_dump(mode="json")
            )
        except OSError as exc:
            raise HTTPException(503, detail="会话密钥暂时无法保存") from exc
        except ValueError as exc:
            raise HTTPException(
                422, detail="模型、网关或密钥不可用，请重新打开模型设置"
            ) from exc
        spec = SessionSpec(
            conversation_id=conversation_id,
            user_id=context.user_id,
            workspace_root=str(conversations_dir / conversation_id),
            initial_message=((TextContent(text=body.message),) if body.message else ()),
            workflow_xyflow=body.workflow_xyflow,
            model_configuration=model_config,
            user_input_enabled=body.user_input_enabled
            or profile.preparation_policy is not None,
            extra=body.extra,
            profile_id=profile.profile_id,
            harness_id=profile.harness_id,
            product_instructions=selected.instructions,
            session_relay=selected.session_relay,
            replace_default_prompt=selected.replace_default_prompt,
            tool_allowlist=profile.tool_allowlist,
            skill_allowlist=profile.skill_allowlist,
            development_tool_allowlist=profile.development_tool_allowlist,
            development_skill_allowlist=profile.development_skill_allowlist,
            development_product_instructions=selected.development_product_instructions,
            command_allowlist=profile.command_allowlist,
            delegated_roles=profile.delegated_roles,
            preparation_policy=profile.preparation_policy,
            create_project_on_open=profile.create_project_on_open,
        )
        try:
            snapshot = await get_product_runtime(request).create_conversation(
                spec, context
            )
            _write_profile_marker(
                get_conversation_service(request), snapshot.conversation_id, profile
            )
            return public_snapshot(snapshot)
        except ProductRuntimeError as exc:
            raise _product_error(exc) from exc

    def profile_conversation_ids(request: Request) -> tuple[str, ...]:
        service = get_conversation_service(request)
        if not service.conversations_dir.is_dir():
            return ()
        user_id = context_for(request).user_id
        return tuple(
            directory.name
            for directory in service.conversations_dir.iterdir()
            if directory.is_dir()
            and _profile_matches(service, directory.name, profile)
            and _assign_profile_id(service, directory.name, profile, user_id)
        )

    @router.get("", response_model=tuple[ConversationSnapshot, ...])
    async def list_conversations(request: Request) -> tuple[ConversationSnapshot, ...]:
        ids = await asyncio.to_thread(profile_conversation_ids, request)
        snapshots = await get_product_runtime(request).list_snapshots(
            context_for(request), conversation_ids=ids
        )
        return tuple(map(public_snapshot, snapshots))

    @router.get("/summaries", response_model=tuple[ConversationSummary, ...])
    async def list_summaries(request: Request) -> tuple[ConversationSummary, ...]:
        ids = await asyncio.to_thread(profile_conversation_ids, request)
        return await get_product_runtime(request).list_summaries(
            context_for(request), conversation_ids=ids
        )

    if profile.profile_id == MANAGER_PROFILE:

        @router.get("/model-settings")
        async def model_settings():
            try:
                keys = gateway_keys()
                url = normalize_gateway_url(
                    os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1"
                )
            except ValueError as exc:
                raise HTTPException(503, detail="模型网关配置无法读取") from exc
            urls = sorted({*keys, url, TOKEN_PLAN_URL})
            return {
                "default": {"model": os.getenv("LLM_MODEL", "gpt-4o"), "base_url": url},
                "gateways": urls,
                "requires_api_key": [item for item in urls if item not in keys],
            }

        @router.get("/{conversation_id}/model-settings")
        async def conversation_model_settings(conversation_id: str, request: Request):
            context = context_for(request)
            try:
                saved = await get_product_runtime(request).session_model(
                    conversation_id, context
                )
                if saved is None:
                    raise _not_found(conversation_id)
            except (OSError, ProductStoreError, ValueError, KeyError) as exc:
                raise _not_found(conversation_id) from exc
            try:
                # Historical addresses may contain credentials or query parameters.
                url = normalize_gateway_url(saved.base_url)
            except ValueError:
                url = None
            configured = False
            if url:
                try:
                    await asyncio.to_thread(
                        gateway_key, url, saved.key_ref, context.user_id
                    )
                    configured = True
                except (ValueError, OSError):
                    pass
            return {
                "model": saved.model,
                "base_url": url,
                "api_key_configured": configured,
            }

        @router.post("/model-settings/test")
        async def check_model_connection(body: ModelSelection, request: Request):
            return await probe_connection(body, context_for(request).user_id)

        @router.put("/model-settings")
        async def prepare_model_settings(body: ModelSelection, request: Request):
            context = context_for(request)
            try:
                selection = body.resolve(context.user_id)
                return {
                    "model": selection.model,
                    "base_url": selection.base_url,
                    **({"key_ref": selection.key_ref} if selection.key_ref else {}),
                }
            except ValueError as exc:
                raise HTTPException(422, detail="网关或密钥不可用，请重新设置") from exc
            except OSError as exc:
                raise HTTPException(503, detail="模型设置暂时无法保存") from exc

        @router.get("/{conversation_id}/lifecycle/{kind}/{target}")
        @router.post("/{conversation_id}/lifecycle/{kind}/{target}")
        async def lifecycle(
            conversation_id: str, kind: ScopeKind, target: str, request: Request
        ):
            await asyncio.to_thread(_require_profile, request, conversation_id, profile)
            confirmation = (
                request.headers.get("X-Cleanup-Confirmation", "")
                if request.method == "POST"
                else None
            )
            try:
                scope = await get_product_runtime(request).manage_lifecycle(
                    conversation_id, context_for(request), kind, target, confirmation
                )
            except ProductRuntimeError as exc:
                raise _product_error(exc) from exc
            except (PermissionError, FileNotFoundError, ProductStoreError):
                raise _not_found(conversation_id) from None
            except StorageCleanupError as exc:
                raise HTTPException(409, str(exc)) from None
            except ValueError:
                raise HTTPException(
                    409, "轮次不可独立清理、存在待确认计划或项目状态已变化。"
                ) from None
            except RuntimeError:
                raise HTTPException(
                    409, "清理未完成，请检查登录状态和平台资源后重试。"
                ) from None
            return {
                "online": scope.online,
                "resources": scope.resources,
                "blocked": scope.blocked,
                "confirmation": scope.confirmation(),
                "estimated_bytes": scope.estimated_bytes,
                "delete_paths": scope.owned,
                "retained_paths": scope.protected if kind != "offline" else (),
                "unknown_paths": scope.unknown,
            }

        @router.get("/{conversation_id}/deletion/preview")
        async def preview_storage_cleanup(
            conversation_id: str, request: Request
        ) -> ConversationStorageInventory:
            await asyncio.to_thread(_require_profile, request, conversation_id, profile)
            try:
                return await get_product_runtime(
                    request
                ).preview_echomind_storage_cleanup(
                    conversation_id, context_for(request)
                )
            except ProductRuntimeError as exc:
                raise _product_error(exc) from exc
            except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
                raise _not_found(conversation_id) from exc
            except StorageCleanupError as exc:
                raise HTTPException(409, str(exc)) from None
            except ValueError:
                raise HTTPException(
                    409, "暂时无法确认清理范围，请稍后重新预览。"
                ) from None

        @router.get(
            "/{conversation_id}/deletion",
            response_model=ConversationStorageCleanupStatus,
        )
        async def get_storage_cleanup_status(
            conversation_id: str, request: Request
        ) -> ConversationStorageCleanupStatus:
            context = context_for(request)
            try:
                return await get_product_runtime(
                    request
                ).get_echomind_storage_cleanup_status(conversation_id, context)
            except ProductRuntimeError as exc:
                raise _product_error(exc) from exc
            except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
                raise _not_found(conversation_id) from exc

        @router.delete("/{conversation_id}", response_model=None)
        async def delete_conversation(
            conversation_id: str,
            request: Request,
            cleanup: Annotated[str | None, Query()] = None,
        ) -> dict[str, bool] | Response:
            context = context_for(request)
            runtime = get_product_runtime(request)
            if cleanup is not None:
                if cleanup != "storage":
                    raise HTTPException(
                        status.HTTP_400_BAD_REQUEST,
                        detail=f"Unsupported cleanup mode: {cleanup}",
                    )
                has_record = await asyncio.to_thread(
                    runtime.has_storage_cleanup_record,
                    conversation_id,
                    context.user_id,
                )
                if not has_record:
                    await asyncio.to_thread(
                        _require_profile, request, conversation_id, profile
                    )
                try:
                    conversations_dir = get_conversation_service(
                        request
                    ).conversations_dir
                    (
                        result,
                        already_completed,
                    ) = await runtime.start_echomind_storage_cleanup(
                        conversation_id,
                        context,
                        project_guard=partial(
                            _guard_project_deletion,
                            conversations_dir,
                            conversation_id,
                            context.user_id,
                        ),
                        confirmation=request.headers.get("X-Cleanup-Confirmation"),
                        persisted_cluster_lookup=partial(
                            _persisted_project_cluster,
                            conversations_dir,
                            conversation_id,
                            context.user_id,
                        ),
                    )
                except ProductRuntimeError as exc:
                    raise _product_error(exc) from exc
                except ProjectLeaseTimeout as exc:
                    raise HTTPException(
                        status.HTTP_409_CONFLICT,
                        detail="关联 Project 正在更新，请稍后重试删除。",
                    ) from exc
                except StorageCleanupError as exc:
                    raise HTTPException(409, str(exc)) from None
                except (
                    FileNotFoundError,
                    PermissionError,
                    ProductStoreError,
                    ValueError,
                ) as exc:
                    raise _not_found(conversation_id) from exc
                except RuntimeError as exc:
                    raise HTTPException(
                        409, "下线或清理未完成，请检查登录状态和资源后重试。"
                    ) from exc
                return JSONResponse(
                    status_code=(
                        status.HTTP_200_OK
                        if already_completed
                        else status.HTTP_202_ACCEPTED
                    ),
                    content=result.model_dump(mode="json"),
                )
            await asyncio.to_thread(_require_profile, request, conversation_id, profile)
            try:
                await runtime.delete_echomind_conversation(
                    conversation_id,
                    context,
                    project_guard=partial(
                        _guard_project_deletion,
                        get_conversation_service(request).conversations_dir,
                        conversation_id,
                        context.user_id,
                    ),
                )
            except ProductRuntimeError as exc:
                raise _product_error(exc) from exc
            except ProjectLeaseTimeout as exc:
                raise HTTPException(
                    status.HTTP_409_CONFLICT,
                    detail="关联 Project 正在更新，请稍后重试删除。",
                ) from exc
            except (
                FileNotFoundError,
                PermissionError,
                ProductStoreError,
                ValueError,
            ) as exc:
                raise _not_found(conversation_id) from exc
            return {"deleted": True}

    @router.get("/{conversation_id}/snapshot", response_model=ConversationSnapshot)
    async def get_snapshot(
        conversation_id: str,
        request: Request,
        compact_tools: bool = False,
    ) -> ConversationSnapshot:
        await asyncio.to_thread(_require_profile, request, conversation_id, profile)
        context = context_for(request)
        try:
            if context.cookie or context.authorization:
                await configure_session(request, conversation_id, profile)
            snapshot = await get_product_runtime(request).get_snapshot(
                conversation_id, context
            )
            return public_snapshot(snapshot, compact_tools=compact_tools)
        except ProductRuntimeError as exc:
            raise _product_error(exc) from exc
        except (
            FileNotFoundError,
            PermissionError,
            ProductStoreError,
            ValueError,
        ) as exc:
            raise _not_found(conversation_id) from exc

    @router.get("/{conversation_id}/operation")
    async def get_operation(
        conversation_id: str, operation_id: str, request: Request
    ) -> TimelineOperation:
        snapshot = await get_snapshot(conversation_id, request)
        for item in snapshot.timeline:
            if isinstance(item, TimelineOperation) and item.item_id == operation_id:
                return item
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Operation not found")

    @router.post("/{conversation_id}/recovery")
    async def recovery_action(
        conversation_id: str, action: RecoveryAction, request: Request
    ) -> RecoveryView | None:
        _require_profile(request, conversation_id, profile)
        try:
            return await get_product_runtime(request).control_recovery(
                conversation_id, action, context_for(request)
            )
        except ProductRuntimeError as exc:
            raise _product_error(exc) from exc
        except (
            FileNotFoundError,
            PermissionError,
            ProductStoreError,
            ValueError,
        ) as exc:
            raise HTTPException(404, detail="Conversation not found") from exc

    @router.post(
        "/{conversation_id}/commands",
        response_model=CommandReceipt,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def submit_command(
        conversation_id: str,
        command: ProductCommand,
        request: Request,
    ) -> CommandReceipt:
        _require_profile(request, conversation_id, profile)
        try:
            await configure_session(request, conversation_id, profile)
            runtime = get_product_runtime(request)
            context = context_for(request)
            if isinstance(command, RestartPreparationCommand):
                resolved = profile
                if profile.model_prompts is not None:
                    resolved = profile.for_model(
                        await runtime.session_model_id(conversation_id, context)
                    )
                return await runtime.submit_command(
                    conversation_id,
                    command,
                    context,
                    preparation_policy=_session_policy(resolved),
                )
            return await runtime.submit_command(conversation_id, command, context)
        except CommandConflictError as exc:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                detail={"code": "command_conflict", "message": str(exc)},
            ) from exc
        except ProductRuntimeError as exc:
            raise _product_error(exc) from exc
        except UserInputValidationError as exc:
            # Invalid answers return 422 and leave the question pending.
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"code": "invalid_input", "message": str(exc)},
            ) from exc
        except (
            FileNotFoundError,
            PermissionError,
            ProductStoreError,
        ) as exc:
            raise _not_found(conversation_id) from exc
        except ValueError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @router.get("/{conversation_id}/execution-evidence/{digest}")
    async def read_execution_evidence(
        conversation_id: str, digest: str, request: Request
    ) -> Response:
        try:
            content = await get_product_runtime(request).read_execution_evidence(
                conversation_id, digest, request_context(request)
            )
        except (FileNotFoundError, PermissionError, ProductStoreError, ValueError):
            raise _not_found(conversation_id) from None
        return Response(
            content=content,
            media_type="application/json",
            headers={"Cache-Control": "private, no-store"},
        )

    @router.get("/{conversation_id}/events")
    async def stream_events(
        conversation_id: str,
        request: Request,
        after_seq: Annotated[int | None, Query(alias="afterSeq", ge=0)] = None,
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    ) -> StreamingResponse:
        started = time.perf_counter()
        cursor = _resolve_cursor(after_seq, last_event_id)
        context = context_for(request)
        runtime = get_product_runtime(request)
        await asyncio.to_thread(_require_profile, request, conversation_id, profile)
        try:
            if context.cookie or context.authorization:
                await configure_session(request, conversation_id, profile)
            await runtime.authorize_event_stream(conversation_id, context)
        except ProductRuntimeError as exc:
            raise _product_error(exc) from exc
        except (
            FileNotFoundError,
            PermissionError,
            ProductStoreError,
            ValueError,
        ) as exc:
            raise _not_found(conversation_id) from exc
        return StreamingResponse(
            _sse_stream(
                runtime,
                conversation_id,
                cursor,
                context,
                started,
                execution_only=profile.execution_only,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @router.get("/{conversation_id}/preparation/baseline-report")
    @router.post("/{conversation_id}/preparation/baseline-report")
    async def baseline_report(
        conversation_id: str,
        run_id: Annotated[str, Query(min_length=1, max_length=128)],
        request: Request,
        preview: bool = False,
        layout_id: Annotated[str | None, Query(pattern="^[a-f0-9]{64}$")] = None,
    ) -> JSONResponse:
        _require_profile(request, conversation_id, profile)
        try:
            document = await get_product_runtime(request).baseline_report(
                conversation_id,
                context_for(request),
                run_id,
                publish=request.method == "POST",
                preview=preview,
                layout_id=layout_id,
            )
        except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
            raise _not_found(conversation_id) from exc
        except LayoutConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except InvalidEvaluationHtml as exc:
            raise HTTPException(
                409, "基模报告展示校验未通过，已保留原报告。请检查沙箱后重试。"
            ) from exc
        except EvaluationStorageMissingError as exc:
            raise HTTPException(
                409, "未找到本次基模预测或评分产物，请检查 Storage。"
            ) from exc
        except EvaluationStorageUnavailableError as exc:
            raise HTTPException(503, "暂时无法读取基模评测产物，请稍后重试。") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(409, "基模报告尚未就绪或产物校验失败。") from exc
        return JSONResponse(
            {
                "html": document.html,
                "run_id": run_id,
                "scored": document.scored,
                "layout_id": document.layout_id,
                "layout_revision": document.layout_revision,
            },
            headers={"Cache-Control": "private, no-store"},
        )

    @router.get("/{conversation_id}/preparation")
    async def get_preparation(conversation_id: str, request: Request):
        _require_profile(request, conversation_id, profile)
        try:
            return await get_product_runtime(request).get_preparation(
                conversation_id, context_for(request)
            )
        except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
            raise _not_found(conversation_id) from exc

    @router.get("/{conversation_id}/project")
    async def get_project(conversation_id: str, request: Request):
        _require_profile(request, conversation_id, profile)
        try:
            return await get_product_runtime(request).get_project(
                conversation_id, context_for(request)
            )
        except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
            raise _not_found(conversation_id) from exc

    @router.get("/{conversation_id}/experiment-executions")
    async def list_experiment_executions(conversation_id: str, request: Request):
        try:
            return await get_product_runtime(request).get_experiment_executions(
                conversation_id, context_for(request)
            )
        except ProductRuntimeError as exc:
            raise _product_error(exc) from exc
        except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
            raise _not_found(conversation_id) from exc

    @router.get("/{conversation_id}/pending-inputs/{request_id}/html")
    async def read_input_html(
        conversation_id: str,
        request_id: str,
        request: Request,
        question_id: str | None = None,
    ):
        try:
            html = await get_product_runtime(request).read_input_html(
                conversation_id, request_id, context_for(request), question_id
            )
            return JSONResponse(
                {"html": html}, headers={"Cache-Control": "private, no-store"}
            )
        except ProductRuntimeError as exc:
            raise _product_error(exc) from exc
        except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
            raise _not_found(conversation_id) from exc
        except ValueError as exc:
            raise HTTPException(409, detail=str(exc)) from exc

    @router.get(
        "/{conversation_id}/pending-inputs/{request_id}/media/{content_index}/{image_index}"
    )
    async def read_input_media(
        conversation_id: str,
        request_id: str,
        content_index: int,
        image_index: int,
        request: Request,
    ):
        try:
            result = await get_product_runtime(request).read_input_media(
                conversation_id,
                request_id,
                content_index,
                image_index,
                context_for(request),
            )
            return JSONResponse(result, headers={"Cache-Control": "private, no-store"})
        except ProductRuntimeError as exc:
            raise _product_error(exc) from exc
        except (FileNotFoundError, PermissionError, ProductStoreError) as exc:
            raise _not_found(conversation_id) from exc
        except ValueError as exc:
            raise HTTPException(409, detail=str(exc)) from exc

    @router.post(
        "/{conversation_id}/forks",
        response_model=ConversationSnapshot,
        status_code=status.HTTP_201_CREATED,
    )
    async def fork_conversation(
        conversation_id: str,
        body: ForkConversationRequest,
        request: Request,
    ) -> ConversationSnapshot:
        _require_profile(request, conversation_id, profile)
        context = context_for(request)
        try:
            snapshot = await get_product_runtime(request).fork_conversation(
                conversation_id,
                event_id=body.event_id,
                title=body.title,
                context=context,
            )
            _write_profile_marker(
                get_conversation_service(request), snapshot.conversation_id, profile
            )
            return public_snapshot(snapshot)
        except ProductRuntimeError as exc:
            raise _product_error(exc) from exc
        except (
            FileNotFoundError,
            PermissionError,
            ProductStoreError,
        ) as exc:
            raise _not_found(conversation_id) from exc

    return router


def _profile_marker_path(service: ProductServiceContext, conversation_id: str) -> Path:
    return service.conversations_dir / conversation_id / _AGENT_PROFILE_MARKER


def _profile_matches(
    service: ProductServiceContext,
    conversation_id: str,
    profile: ConversationProfile,
) -> bool:
    marker = _profile_marker_path(service, conversation_id)
    try:
        stored_profile: str | None = marker.read_text(encoding="utf-8").strip() or None
    except FileNotFoundError:
        stored_profile = None
    if profile.conversation_marker is None:
        return stored_profile is None
    return stored_profile == profile.conversation_marker


def _require_profile(
    request: Request,
    conversation_id: str,
    profile: ConversationProfile,
) -> None:
    if not _profile_matches(
        get_conversation_service(request), conversation_id, profile
    ):
        raise _not_found(conversation_id)
    if not _assign_profile_id(
        get_conversation_service(request),
        conversation_id,
        profile,
        context_for_profile(request, profile).user_id,
    ):
        raise _not_found(conversation_id)


def _assign_profile_id(
    service: ProductServiceContext,
    conversation_id: str,
    profile: ConversationProfile,
    user_id: str,
) -> bool:
    if profile.profile_id is None:
        return True
    store = FileProductStore(service.conversations_dir / conversation_id)
    try:
        return store.assign_profile_id_if_missing(
            user_id=user_id,
            profile_id=profile.profile_id,
        )
    except (FileNotFoundError, OSError, ProductStoreError):
        return False


def _write_profile_marker(
    service: ProductServiceContext,
    conversation_id: str,
    profile: ConversationProfile,
) -> None:
    if profile.conversation_marker is None:
        return
    marker = _profile_marker_path(service, conversation_id)
    marker.write_text(profile.conversation_marker, encoding="utf-8")
    marker.chmod(0o600)


def _not_found(conversation_id: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Conversation not found: {conversation_id}",
    )


def _persisted_project_cluster(
    conversations_dir: Path, conversation_id: str, user_id: str
) -> str | None:
    store = ProjectStore.for_conversations_dir(conversations_dir)
    for item in store.list(owner_user_id=user_id):
        if item.conversation_id == conversation_id and item.cluster:
            return item.cluster
    return None


@contextmanager
def _guard_project_deletion(
    conversations_dir: Path, conversation_id: str, user_id: str
) -> Iterator[None]:
    store = ProjectStore.for_conversations_dir(conversations_dir)
    graph_runs = GraphRunStore(store.root)
    stage_runs = ProjectRunStore(store.root)

    def linked_project_ids() -> list[str]:
        return sorted(
            item.project_id
            for item in store.list(owner_user_id=user_id)
            if item.conversation_id == conversation_id
        )

    project_ids = linked_project_ids()
    with ExitStack() as leases:
        for project_id in project_ids:
            leases.enter_context(
                ProjectLease(store.root, project_id, timeout_seconds=1).acquire()
            )
        if linked_project_ids() != project_ids:
            raise HTTPException(
                status.HTTP_409_CONFLICT, detail="关联 Project 已变化，请重试删除。"
            )
        for project_id in project_ids:
            project = store.load(project_id, owner_user_id=user_id)
            if project.project.lifecycle == "frozen":
                raise HTTPException(
                    status.HTTP_409_CONFLICT,
                    detail="请先将已发布的关联 Project 退回开发状态。",
                )
            if graph_runs.active(project_id) or any(
                run.status in {"pending", "running", "waiting_external"}
                for run in stage_runs.list(project_id)
            ):
                raise HTTPException(
                    status.HTTP_409_CONFLICT,
                    detail="关联 Project 仍有任务在执行，请结束任务后再删除。",
                )
        yield


def _product_error(error: ProductRuntimeError) -> HTTPException:
    status_code = {
        "plan_store_unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
        "reward_review_unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
        "storage_cleanup_unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
        "conversation_not_found": status.HTTP_404_NOT_FOUND,
        "checkpoint_not_found": status.HTTP_404_NOT_FOUND,
        "capacity_exceeded": status.HTTP_429_TOO_MANY_REQUESTS,
        "harness_operation_failed": status.HTTP_502_BAD_GATEWAY,
        "input_not_pending": status.HTTP_409_CONFLICT,
        "input_pending": status.HTTP_409_CONFLICT,
    }.get(error.code, status.HTTP_409_CONFLICT)
    return HTTPException(
        status_code=status_code,
        detail={"code": error.code, "message": error.message},
    )


def _resolve_cursor(after_seq: int | None, last_event_id: str | None) -> int:
    if after_seq is not None:
        return after_seq
    if last_event_id is None or not last_event_id.strip():
        return 0
    try:
        cursor = int(last_event_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Last-Event-ID must be a non-negative integer",
        ) from exc
    if cursor < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Last-Event-ID must be a non-negative integer",
        )
    return cursor


async def _sse_stream(
    runtime: ConversationRuntime,
    conversation_id: str,
    after_seq: int,
    context,
    started: float | None = None,
    *,
    execution_only: bool = False,
) -> AsyncGenerator[str]:
    events = runtime.stream_events(conversation_id, after_seq, context)
    if started is not None:
        logging.getLogger(__name__).info(
            "sse_first_frame_ms=%.3f profile_id=%s result=ok",
            (time.perf_counter() - started) * 1000,
            context.profile_id,
        )
    # Flush the HTTP response immediately, even when the cursor is already at
    # the latest persisted event. This lets clients establish the SSE channel
    # before submitting the first command without waiting for a heartbeat.
    yield ": connected\n\n"
    pending = asyncio.ensure_future(anext(events))
    try:
        while True:
            done, _ = await asyncio.wait({pending}, timeout=_SSE_HEARTBEAT_SECONDS)
            if not done:
                yield ": heartbeat\n\n"
                continue
            try:
                event = pending.result()
            except StopAsyncIteration:
                return
            if execution_only:
                event = execution_event(event)
            yield (
                f"id: {event.seq}\n"
                f"event: {event.type}\n"
                f"data: {event.model_dump_json()}\n\n"
            )
            pending = asyncio.ensure_future(anext(events))
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await events.aclose()
