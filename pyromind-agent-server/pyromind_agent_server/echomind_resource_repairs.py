from datetime import UTC, datetime
from typing import Literal

from pyromind_sdk.client.base import PyroMindAPIError

from pyromind_agent_server.echomind_failure_evidence import redact_graph_failure_text
from pyromind_agent_server.echomind_inference_models import ModelPreparationError
from pyromind_agent_server.echomind_projects import ProjectInfo
from pyromind_agent_server.echomind_publication import PublishedGraph
from pyromind_agent_server.echomind_runtime_slots import (
    RuntimeResourcePending,
    RuntimeSlot,
    RuntimeSlotEnsureError,
    RuntimeSlotSetupRequest,
    RuntimeSlotStore,
)
from pyromind_agent_server.echomind_storage import canonical_sha256
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_resource_repairs import (
    ResourceRepairStatus,
    ResourceSetupFailure,
)
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.infrastructure.file_deployment_store import FileDeploymentStore


async def record_resource_setup_failure(
    store: RuntimeSlotStore,
    project: ProjectInfo,
    release: PublishedGraph,
    setup: RuntimeSlotSetupRequest,
    error: Exception,
    context: RequestContext,
    proposal_digest: str,
) -> RuntimeSlot:
    async with store.lease(project.project.project_id):
        slot = store.load_optional(project.project.project_id) or RuntimeSlot(
            project_id=project.project.project_id,
            active_release_id=release.release_id,
        )
        if FileDeploymentStore(store.projects_root).has_in_progress(
            project.project.project_id
        ):
            return slot
        preparation = slot.model_preparation
        if slot.serving_inference_submission_pending or slot.tracer_submission_pending:
            return slot
        if preparation is not None and (
            preparation.submission_pending
            or preparation.status in {"running", "uncertain"}
        ):
            return slot
        if isinstance(error, RuntimeResourcePending):
            return store.save(
                slot.model_copy(
                    update={
                        "status": "degraded",
                        "resource_failure": None,
                        "resource_repair": None,
                        "error": redact_graph_failure_text(str(error), context)[:4000],
                        "active_release_id": release.release_id,
                        "updated_at": datetime.now(UTC),
                    }
                )
            )
        phase: Literal[
            "planning",
            "validation",
            "submission",
            "execution",
            "artifact_verification",
            "inference",
            "tracer",
        ]
        details: JsonObject
        if isinstance(error, ModelPreparationError):
            phase, code, details = error.phase, error.code, error.details
        else:
            phase = (
                "tracer"
                if slot.serving_inference is not None
                and slot.serving_inference.health.status == "healthy"
                else "inference"
            )
            code, details = type(error).__name__, {}
        if setup.serving_inference_create is not None:
            details = {
                **details,
                "source_uri": setup.serving_inference_create.model_path,
            }
        message = redact_graph_failure_text(
            str(error)
            if isinstance(error, RuntimeSlotEnsureError)
            else f"常驻资源准备失败（{type(error).__name__}）。",
            context,
        )[:4000]
        validate_persisted_payload(details)
        failure_id = canonical_sha256(
            {
                "project_id": project.project.project_id,
                "release_id": release.release_id,
                "proposal_digest": proposal_digest,
                "task": preparation.task_name if preparation else None,
                "phase": phase,
                "code": code,
                "message": message,
            }
        ).removeprefix("sha256:")
        http_status = details.get("http_status")
        if isinstance(error, PyroMindAPIError):
            http_status = error.status_code
        retryable = (
            isinstance(http_status, int)
            and (http_status in {401, 403, 408, 429} or 500 <= http_status < 600)
        ) or (isinstance(error, PyroMindAPIError) and error.status_code is None)
        failure = ResourceSetupFailure(
            failure_id=failure_id,
            proposal_digest=proposal_digest,
            phase=phase,
            code=code,
            message=message,
            retryable=retryable,
            details=details,
        )
        previous = slot.resource_repair
        repair = None
        if not retryable:
            repair = (
                previous
                if previous is not None and previous.failure_id == failure_id
                else ResourceRepairStatus(
                    failure_id=failure_id,
                    status="pending",
                    message="资源搭建失败，准备交给主 Agent 修订方案。",
                )
            )
        return store.save(
            slot.model_copy(
                update={
                    "status": "ready" if slot.status == "ready" else "failed",
                    "resource_failure": failure,
                    "resource_repair": repair,
                    "error": message,
                    "active_release_id": release.release_id,
                    "updated_at": datetime.now(UTC),
                }
            )
        )


async def request_resource_setup_repair(
    store: RuntimeSlotStore,
    project: ProjectInfo,
    runtime: ConversationRuntime,
    context: RequestContext,
    *,
    retry: bool = False,
) -> RuntimeSlot:
    project_id = project.project.project_id
    async with store.lease(project_id):
        slot = store.load(project_id)
        failure, previous = slot.resource_failure, slot.resource_repair
        if failure is None or previous is None:
            raise ValueError("No resource setup failure is available for repair.")
        if previous.status in {"working", "awaiting_review"}:
            return slot
        notification_id = failure.failure_id
        if previous.status == "blocked":
            if not retry:
                return slot
            notification_id = canonical_sha256(
                [failure.failure_id, previous.command_id]
            ).removeprefix("sha256:")
        elif previous.command_id:
            notification_id = previous.command_id.removeprefix(
                "echomind-resource-repair:"
            )
        command_id = f"echomind-resource-repair:{notification_id}"
        repair = previous.model_copy(
            update={"status": "pending", "command_id": command_id}
        )
        store.save(slot.model_copy(update={"resource_repair": repair}))
        preparation = slot.model_preparation
        evidence: JsonObject = {
            "project_id": project_id,
            "release_id": slot.active_release_id,
            "failure": failure.model_dump(mode="json"),
            "model_preparation": preparation.model_dump(
                mode="json", exclude={"workflow"}
            )
            if preparation
            else None,
            "next_action": "inspect_and_revise_resource_proposal",
        }
    try:
        await runtime.request_echomind_resource_repair(
            project.project.conversation_id,
            failure_id=notification_id,
            evidence=evidence,
            context=context,
        )
        status, message = "working", "主 Agent 正在修订资源方案，请在原对话查看进度。"
    except Exception as exc:
        status, message = (
            "pending",
            f"修订请求发送状态待确认（{type(exc).__name__}），将核对同一请求。",
        )
    async with store.lease(project_id):
        current = store.load(project_id)
        if current.resource_repair != repair:
            return current
        return store.save(
            current.model_copy(
                update={
                    "resource_repair": repair.model_copy(
                        update={"status": status, "message": message}
                    ),
                    "updated_at": datetime.now(UTC),
                }
            )
        )


async def refresh_resource_repair_status(
    store: RuntimeSlotStore,
    slot: RuntimeSlot,
    snapshot: ConversationSnapshot,
) -> RuntimeSlot:
    repair = slot.resource_repair
    if repair is None or repair.status != "working":
        return slot
    notification = next(
        (item for item in snapshot.external_tasks if item.task_id == repair.command_id),
        None,
    )
    if (
        notification is None
        or notification.resume_pending
        or snapshot.active_run_id
        or snapshot.pending_inputs
        or snapshot.pending_permissions
        or snapshot.status not in {"idle", "failed", "stopped"}
    ):
        return slot
    async with store.lease(slot.project_id):
        current = store.load(slot.project_id)
        if current.resource_repair != repair:
            return current
        return store.save(
            current.model_copy(
                update={
                    "resource_repair": repair.model_copy(
                        update={
                            "status": "blocked",
                            "message": (
                                "主 Agent 本轮尚未交付修订方案，"
                                "可查看原对话后再次修订。"
                            ),
                        }
                    ),
                    "updated_at": datetime.now(UTC),
                }
            )
        )
