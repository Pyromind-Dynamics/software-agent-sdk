from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from filelock import Timeout
from pyromind_sdk.client.base import PyroMindAPIError

from pyromind_agent_server.echomind_failure_evidence import redact_graph_failure_text
from pyromind_agent_server.echomind_projects import ProjectInfo
from pyromind_agent_server.echomind_publication import PublishedGraph
from pyromind_agent_server.echomind_resource_proposals import (
    runtime_resource_base_model,
)
from pyromind_agent_server.echomind_runtime_contracts import (
    RuntimeCredentialUnavailableError,
    RuntimeSubmissionNotAttemptedError,
)
from pyromind_agent_server.echomind_runtime_slots import (
    InferenceModelPreparation,
    RuntimeSlot,
    RuntimeSlotEnsureError,
    RuntimeSlotSetupRequest,
    RuntimeSlotStore,
)
from pyromind_agent_server.echomind_storage import canonical_sha256
from pyromind_agent_server.echomind_train_backend import PlatformTrainWorkflowBackend
from pyromind_agent_server.echomind_train_runtime import (
    TrainWorkflowBackend,
    TrainWorkflowSpec,
)
from pyromind_agent_server.evaluation_storage import build_evaluation_storage
from pyromind_common.tools.utils.platform_env import platform_cluster_route
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.storage_paths import to_storage_api_path
from pyromind_runtime.ports.storage import (
    EvaluationStorageMissingError,
    WorkflowStorageReader,
)


PreparationPhase = Literal[
    "planning", "validation", "submission", "execution", "artifact_verification"
]


class ModelPreparationError(RuntimeSlotEnsureError):
    def __init__(
        self,
        phase: PreparationPhase,
        code: str,
        message: str,
        details: JsonObject | None = None,
    ) -> None:
        self.phase: PreparationPhase = phase
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(message)


def _safe_reason(message: str, context: RequestContext) -> str:
    return redact_graph_failure_text(message, context)[:1800]


class InferenceModelPreparer:
    def __init__(
        self,
        projects_root: Path | str,
        *,
        storage: WorkflowStorageReader,
        backend: TrainWorkflowBackend,
    ) -> None:
        self.store = RuntimeSlotStore(projects_root)
        self.storage = storage
        self.backend = backend

    async def prepare(
        self,
        project: ProjectInfo,
        release: PublishedGraph,
        setup: RuntimeSlotSetupRequest,
        context: RequestContext,
        *,
        retry_failed: bool = False,
    ) -> RuntimeSlotSetupRequest | None:
        if setup.serving_inference_create is None:
            return setup
        if (
            project.project.owner_user_id != context.user_id
            or release.project_id != project.project.project_id
            or platform_cluster_route(context.x_cluster)
            != platform_cluster_route(project.project.cluster)
        ):
            raise PermissionError(
                "Model preparation requires the Project owner's context."
            )
        try:
            async with self.store.lease(project.project.project_id):
                return await self._prepare(
                    project, release, setup, context, retry_failed=retry_failed
                )
        except Timeout:
            raise RuntimeSlotEnsureError(
                "Runtime resources are being updated."
            ) from None

    async def _prepare(
        self,
        project: ProjectInfo,
        release: PublishedGraph,
        setup: RuntimeSlotSetupRequest,
        context: RequestContext,
        *,
        retry_failed: bool,
    ) -> RuntimeSlotSetupRequest | None:
        config = setup.serving_inference_create
        assert config is not None
        plan = setup.model_preparation
        plan_digest = canonical_sha256(plan.model_dump(mode="json")) if plan else None
        slot = (
            self.store.load_optional(project.project.project_id)
            or RuntimeSlot(project_id=project.project.project_id)
        ).model_copy(update={"active_release_id": release.release_id})
        preparation = slot.model_preparation
        if (
            preparation is not None
            and (
                preparation.source_uri != config.model_path
                or preparation.plan_digest != plan_digest
            )
            and (
                preparation.submission_pending
                or preparation.status in {"preparing", "running", "uncertain"}
            )
        ):
            raise RuntimeSlotEnsureError(
                "Continue the existing model preparation before selecting another plan."
            )
        if plan is None:
            try:
                files = await asyncio.to_thread(
                    self.storage.list, to_storage_api_path(config.model_path)
                )
            except EvaluationStorageMissingError:
                files = set()
            except Exception as exc:
                raise ModelPreparationError(
                    "validation",
                    "model_storage_unavailable",
                    "The selected model directory is temporarily unavailable.",
                    {"exception": type(exc).__name__},
                ) from None
            if "config.json" not in files:
                if "adapter_config.json" in files:
                    raise ModelPreparationError(
                        "planning",
                        "model_preparation_required",
                        "The selected adapter needs an Agent-validated "
                        "model preparation plan.",
                        {"source_uri": config.model_path},
                    )
                raise ModelPreparationError(
                    "validation",
                    "model_configuration_missing",
                    "The selected model directory has no config.json "
                    "or adapter_config.json.",
                    {"source_uri": config.model_path},
                )
            if preparation is not None:
                self.store.save(
                    slot.model_copy(
                        update={
                            "model_preparation": None,
                            "error": None,
                            "updated_at": datetime.now(UTC),
                        }
                    )
                )
            return setup
        try:
            base = runtime_resource_base_model(release)
        except ValueError:
            base = None
        same_plan = preparation is not None and (
            preparation.source_uri == config.model_path
            and preparation.plan_digest == plan_digest
        )
        if (
            preparation is not None
            and not same_plan
            and (
                preparation.submission_pending
                or preparation.status in {"preparing", "running", "uncertain"}
            )
        ):
            raise RuntimeSlotEnsureError(
                "Continue the existing model preparation before selecting another plan."
            )
        effective_config = (
            config.model_copy(update={"model_path": preparation.output_uri})
            if same_plan
            and preparation is not None
            and preparation.status == "succeeded"
            else config
        )
        if (
            (slot.serving_inference is not None and slot.serving_inference.resource_id)
            or slot.serving_inference_submission_pending
        ) and slot.serving_inference_create != effective_config:
            raise RuntimeSlotEnsureError(
                "This Project already has another Inference configuration. "
                "Use the model deployment flow to change the deployed model."
            )
        if (
            same_plan
            and preparation is not None
            and preparation.status == "failed"
            and not retry_failed
        ):
            raise ModelPreparationError(
                "execution",
                "model_preparation_failed",
                preparation.error
                or "Model preparation failed. Revise the resource plan.",
                {"task_id": preparation.task_id, "task_name": preparation.task_name},
            )
        if not same_plan or (
            preparation is not None and preparation.status == "failed"
        ):
            attempt = preparation.attempt + 1 if preparation is not None else 1
            digest = canonical_sha256(
                {
                    "project_id": project.project.project_id,
                    "source": config.model_path,
                    "plan_digest": plan_digest,
                    "attempt": attempt,
                }
            ).removeprefix("sha256:")[:24]
            preparation = InferenceModelPreparation(
                source_uri=config.model_path,
                base_model_uri=base,
                output_uri=plan.output_model_path,
                task_name=f"echomind-merge-{digest}",
                attempt=attempt,
                workflow=deepcopy(plan.workflow),
                plan_digest=plan_digest,
                workflow_path=plan.workflow_path,
                workflow_sha256=plan.workflow_sha256,
            )
            self._save(slot, preparation)
        assert preparation is not None
        if preparation.status == "succeeded":
            return self._resolved(setup, preparation.output_uri)
        spec = TrainWorkflowSpec(
            task_name=preparation.task_name,
            conversation_id=project.project.conversation_id,
            cluster=project.project.cluster,
            owner_user_id=project.project.owner_user_id,
            workflow=deepcopy(preparation.workflow),
            workflow_prepared=True,
            output_uri=preparation.output_uri,
            artifact_selection="merged_model",
        )
        if preparation.task_id is None:
            try:
                task_id = await asyncio.to_thread(
                    self.backend.find_task_by_name,
                    name=preparation.task_name,
                    spec=spec,
                    request_context=context,
                )
            except Exception as exc:
                self._save(
                    slot,
                    preparation.model_copy(
                        update={
                            "error": "Model preparation recovery is unavailable "
                            f"({type(exc).__name__})."
                        }
                    ),
                )
                return None
            if task_id is None:
                if preparation.submission_pending:
                    return None
                preparation = preparation.model_copy(
                    update={
                        "submission_pending": True,
                        "error": None,
                    }
                )
                self._save(slot, preparation)
                try:
                    task_id = await asyncio.to_thread(
                        self.backend.submit_workflow, spec=spec, request_context=context
                    )
                except (
                    RuntimeCredentialUnavailableError,
                    RuntimeSubmissionNotAttemptedError,
                ) as exc:
                    message = "Model preparation submission could not start " + (
                        f"({type(exc).__name__})."
                    )
                    self._save(
                        slot,
                        preparation.model_copy(
                            update={
                                "submission_pending": False,
                                "error": message,
                            }
                        ),
                    )
                    raise ModelPreparationError(
                        "submission",
                        "submission_not_attempted",
                        message,
                        {
                            "exception": type(exc).__name__,
                            "task_name": preparation.task_name,
                        },
                    ) from None
                except Exception as exc:
                    rejected = isinstance(
                        exc, PyroMindAPIError
                    ) and exc.status_code in {400, 401, 403, 404, 422, 429}
                    if rejected:
                        assert isinstance(exc, PyroMindAPIError)
                        reason = _safe_reason(exc.message, context)
                        message = "Model preparation was rejected " + (
                            f"(HTTP {exc.status_code}): {reason}"
                        )
                        self._save(
                            slot,
                            preparation.model_copy(
                                update={
                                    "status": "failed",
                                    "submission_pending": False,
                                    "error": message,
                                }
                            ),
                        )
                        raise ModelPreparationError(
                            "submission",
                            "platform_rejected",
                            message,
                            {
                                "http_status": exc.status_code,
                                "platform_reason": reason,
                                "task_name": preparation.task_name,
                            },
                        ) from None
                    self._save(
                        slot,
                        preparation.model_copy(
                            update={
                                "status": "uncertain",
                                "submission_pending": True,
                                "error": "Model preparation submission is unconfirmed. "
                                "Waiting to recover the same task.",
                            }
                        ),
                    )
                    return None
                self._save(
                    slot,
                    preparation.model_copy(
                        update={
                            "task_id": task_id,
                            "status": "running",
                            "submission_pending": False,
                            "error": None,
                        }
                    ),
                )
                return None
            preparation = preparation.model_copy(
                update={
                    "task_id": task_id,
                    "status": "running",
                    "submission_pending": False,
                    "error": None,
                }
            )
            self._save(slot, preparation)
        assert preparation.task_id is not None
        try:
            state = await asyncio.to_thread(
                self.backend.query_task,
                task_id=preparation.task_id,
                spec=spec,
                request_context=context,
            )
        except Exception as exc:
            self._save(
                slot,
                preparation.model_copy(
                    update={
                        "error": "Model preparation status is temporarily unavailable "
                        f"({type(exc).__name__})."
                    }
                ),
            )
            return None
        if state.status in {"failed", "canceled"}:
            reason = _safe_reason(state.message, context)
            phase: PreparationPhase = (
                "artifact_verification"
                if state.failure_category == "validation"
                else "execution"
            )
            message = (
                f"Model preparation {state.status} ({state.failure_category}): {reason}"
            )
            self._save(
                slot,
                preparation.model_copy(update={"status": "failed", "error": message}),
            )
            raise ModelPreparationError(
                phase,
                "model_artifact_invalid"
                if phase == "artifact_verification"
                else "model_preparation_failed",
                message,
                {
                    "task_id": preparation.task_id,
                    "failure_category": state.failure_category,
                    "platform_reason": reason,
                },
            )
        if state.status != "succeeded":
            return None
        try:
            matches_output = state.output_uri is not None and to_storage_api_path(
                state.output_uri
            ) == to_storage_api_path(preparation.output_uri)
        except ValueError:
            matches_output = False
        if not matches_output:
            message = "Model preparation did not produce its configured complete model."
            self._save(
                slot,
                preparation.model_copy(update={"status": "failed", "error": message}),
            )
            raise ModelPreparationError(
                "artifact_verification",
                "model_output_mismatch",
                message,
                {"task_id": preparation.task_id, "output_uri": preparation.output_uri},
            )
        preparation = preparation.model_copy(
            update={"status": "succeeded", "error": None}
        )
        self._save(slot, preparation)
        return self._resolved(setup, preparation.output_uri)

    @staticmethod
    def _resolved(
        setup: RuntimeSlotSetupRequest, output: str
    ) -> RuntimeSlotSetupRequest:
        config = setup.serving_inference_create
        assert config is not None
        return setup.model_copy(
            update={
                "serving_inference_create": config.model_copy(
                    update={"model_path": output}
                ),
                "model_preparation": None,
            }
        )

    def _save(self, slot: RuntimeSlot, preparation: InferenceModelPreparation) -> None:
        self.store.save(
            slot.model_copy(
                update={
                    "model_preparation": preparation,
                    "status": "failed"
                    if preparation.status == "failed"
                    else "initializing",
                    "error": preparation.error,
                    "updated_at": datetime.now(UTC),
                }
            )
        )


def build_inference_model_preparer(
    *, projects_root: Path | str, context: RequestContext
) -> InferenceModelPreparer:
    return InferenceModelPreparer(
        projects_root,
        storage=build_evaluation_storage(context),
        backend=PlatformTrainWorkflowBackend(
            task_kind="echomind_inference_merge", projects_root=projects_root
        ),
    )
