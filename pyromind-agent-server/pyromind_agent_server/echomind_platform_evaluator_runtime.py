from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Protocol, runtime_checkable

from filelock import FileLock
from pyromind_sdk import PyroMindAPIClient

from harness_adapter.checkpoint_merge import prepare_checkpoint_adapter
from pyromind_agent_server.echomind_graph_runs import TaskRun
from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_runtime_access import platform_request_token
from pyromind_agent_server.echomind_runtime_contracts import (
    ExternalTaskIntent,
    RuntimeArtifact,
    RuntimeCredentialUnavailableError,
    RuntimeStageContext,
    RuntimeSubmissionNotAttemptedError,
    StageCancellationResult,
    StagePollResult,
    StagePreparationResult,
    StageSubmissionResult,
)
from pyromind_agent_server.echomind_runtime_credentials import (
    RuntimeCredentialStore,
    RuntimeCredentialStoreError,
)
from pyromind_agent_server.echomind_sandbox_storage import (
    build_bound_evaluation_storage,
)
from pyromind_agent_server.echomind_stage_executors import StageArtifactPayload
from pyromind_agent_server.echomind_storage import canonical_sha256, project_directory
from pyromind_agent_server.echomind_train_runtime import _workflow_input_value
from pyromind_agent_server.evaluation_storage import (
    REPORT_MAX_BYTES,
    build_evaluation_storage,
)
from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_common.platform.evaluation_jobs import (
    CheckpointEvalRequest,
    CheckpointEvaluation,
    write_receipt,
)
from pyromind_common.tools.utils.platform_env import (
    platform_cluster_route,
    platform_cluster_target,
)
from pyromind_common.tools.utils.pyromind_api_client import get_pyromind_api_client
from pyromind_common.tools.workflow.task_submission import create_workflow_api_client
from pyromind_runtime.application.checkpoint_ready import (
    CheckpointMergeFailed,
    complete_model,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.native_evaluation import FrozenNativeEvaluation
from pyromind_runtime.domain.storage_paths import (
    from_storage_api_path,
    normalize_workspace_path,
    to_storage_api_path,
)
from pyromind_runtime.ports.storage import EvaluationStorage, WorkflowStorageResolver


PROVIDER = "pyromind.platform.evaluation"


@runtime_checkable
class _WritableStorage(EvaluationStorage, Protocol):
    pass


class PlatformEvaluatorRuntimeExecutor:
    def __init__(
        self,
        *,
        projects_root: Path | str,
        credential_store: RuntimeCredentialStore | None = None,
        recorded_storage: WorkflowStorageResolver | None = None,
        request_context: RequestContext | None = None,
    ) -> None:
        self.projects_root = Path(projects_root)
        self.credential_store = credential_store
        self.recorded_storage = recorded_storage
        self.request_context = request_context

    def prepare(self, context: RuntimeStageContext) -> StagePreparationResult:
        try:
            frozen, request = self._scope(context)
            self._script(frozen, self._storage(context, frozen, request))
            self._input_path(context, "candidate_model")
            if "eval_report" not in context.node.outputs:
                raise ValueError("Native Evaluator must expose eval_report")
        except RuntimeCredentialUnavailableError:
            raise
        except Exception as exc:
            return StagePreparationResult(
                status="failed",
                message="Frozen platform evaluation is invalid.",
                failure_category="validation",
                error=str(exc)[:4000],
            )
        return StagePreparationResult(
            status="waiting_external",
            message="Frozen platform evaluation is ready.",
            external_task=ExternalTaskIntent(
                provider=PROVIDER,
                metadata={
                    "script_uri": frozen.script_uri,
                    "script_sha256": frozen.script_sha256,
                    "development_run_id": frozen.run_id,
                },
            ),
        )

    def submit(
        self, context: RuntimeStageContext, task_run: TaskRun
    ) -> StageSubmissionResult:
        try:
            self._advance(context, task_run, inspect=False)
        except RuntimeCredentialUnavailableError:
            raise
        except ValueError as exc:
            raise RuntimeSubmissionNotAttemptedError(
                str(exc), failure_category="validation"
            ) from exc
        return StageSubmissionResult(
            status="submitted",
            provider_run_id=self._operation_id(context, task_run),
            message="Native evaluation operation registered with durable receipts.",
        )

    def poll(self, context: RuntimeStageContext, task_run: TaskRun) -> StagePollResult:
        if task_run.provider_run_id != self._operation_id(context, task_run):
            raise ValueError("Native evaluation operation belongs to another task")
        try:
            receipt, model = self._advance(context, task_run, inspect=True)
        except CheckpointMergeFailed as exc:
            return StagePollResult(
                status="failed", message=str(exc)[:4000], failure_category="external"
            )
        except ValueError as exc:
            return StagePollResult(
                status="failed", message=str(exc)[:4000], failure_category="validation"
            )
        if receipt.get("phase") == "failed":
            return StagePollResult(
                status="failed",
                message=str(receipt.get("error") or "Platform evaluation failed")[
                    :4000
                ],
                failure_category="validation"
                if receipt.get("result_validation_failed")
                else "external",
            )
        if receipt.get("phase") != "report_ready":
            return StagePollResult(
                status="running",
                message=str(receipt.get("reason") or "Platform evaluation is running")[
                    :4000
                ],
            )
        report = receipt.get("report_path")
        metrics = receipt.get("metrics_path")
        run_id = receipt.get("run_id")
        if not isinstance(report, str) or not isinstance(metrics, str) or not run_id:
            return StagePollResult(
                status="failed",
                message="Platform evaluation completed without its report artifacts.",
                failure_category="validation",
            )
        report_uri, metrics_uri = (
            from_storage_api_path(path) for path in (report, metrics)
        )
        return StagePollResult(
            status="completed",
            message="Platform evaluation report is ready.",
            artifacts=[
                RuntimeArtifact(
                    port="eval_report",
                    payload=StageArtifactPayload(
                        kind=context.node.outputs["eval_report"].artifact_type,
                        content={
                            "schema_version": 1,
                            "provider": PROVIDER,
                            "uri": report_uri,
                            "metrics_uri": metrics_uri,
                            "atifs_uri": from_storage_api_path(
                                str(PurePosixPath(report).with_name("atifs.json"))
                            ),
                            "model_uri": model,
                            "checkpoint_uri": self._input_path(
                                context, "candidate_model"
                            ),
                            "platform_receipt": receipt,
                        },
                    ),
                    metadata={
                        "source_uri": report_uri,
                        "provider_run_id": str(run_id),
                        "model_uri": model,
                    },
                )
            ],
        )

    def cancel(
        self, context: RuntimeStageContext, task_run: TaskRun
    ) -> StageCancellationResult:
        if task_run.provider_run_id not in (
            None,
            self._operation_id(context, task_run),
        ):
            raise ValueError("Native evaluation operation belongs to another task")
        frozen, request = self._scope(context)
        root = self._directory(context, task_run)
        with FileLock(str(root / "operation.lock")):
            state = self._read(root / "operation.json")
            model = state.get("model_uri")
            if not isinstance(model, str):
                return StageCancellationResult(
                    status="failed",
                    message="Model preparation has no confirmed Eval run to stop.",
                )
            storage = self._storage(context, frozen, request)
            work = self._work(context, task_run, frozen, model, storage)
            receipt = work.read()
            run_id = receipt.get("run_id")
            if not run_id:
                return StageCancellationResult(
                    status="failed",
                    message="Eval submission has no confirmed platform run to stop.",
                )
            with self._client(frozen, request) as client:
                client.evaluations.stop_run(int(run_id))
            return StageCancellationResult(
                status="canceled", message=f"Platform Eval run {run_id} was stopped."
            )

    def _advance(
        self, context: RuntimeStageContext, task_run: TaskRun, *, inspect: bool
    ) -> tuple[dict, str | None]:
        frozen, request = self._scope(context)
        storage = self._storage(context, frozen, request)
        script = self._script(frozen, storage)
        candidate = self._input_path(context, "candidate_model")
        root = self._directory(context, task_run)
        with FileLock(str(root / "operation.lock")):
            path = root / "operation.json"
            state = self._read(path)
            identity = {
                "definition": canonical_sha256(frozen.model_dump(mode="json")),
                "candidate_uri": candidate,
            }
            if state and any(
                state.get(key) != value for key, value in identity.items()
            ):
                raise ValueError(
                    "Native evaluation inputs changed within one operation"
                )
            with self._client(frozen, request) as client:
                model = state.get("model_uri")
                if not isinstance(model, str):
                    if complete_model(storage, to_storage_api_path(candidate)):
                        model = candidate
                    elif "adapter_config.json" in storage.list(
                        to_storage_api_path(candidate)
                    ):
                        model = prepare_checkpoint_adapter(
                            client,
                            request,
                            storage,
                            root / "model-preparation",
                            CheckpointProducer(
                                directory=candidate,
                                kind="lora",
                                base_model=self._input_path(context, "base_model"),
                                model_type=context.node.config.get(
                                    "evaluator_runtime", {}
                                ).get("model_type"),
                            ),
                            training_task=self._operation_id(context, task_run),
                            checkpoint=candidate,
                            gpu_product=frozen.config.gpu_product or "",
                        )
                        if model is None:
                            write_receipt(path, identity)
                            return {"phase": "preparing_model"}, None
                    else:
                        raise ValueError(
                            "Candidate has no complete model weights or adapter config"
                        )
                    write_receipt(path, {**identity, "model_uri": model})
                work = self._work(context, task_run, frozen, model, storage)
                with FileLock(str(work.root / "script.lock")):
                    if (
                        not work.script.is_file()
                        or hashlib.sha256(work.script.read_bytes()).hexdigest()
                        != frozen.script_sha256
                    ):
                        work._store_script(script, upload=True)
                receipt = work.submit(client, None, require_sample_loader=True)
                if inspect and receipt.get("run_id"):
                    receipt = work.inspect(client)
                return receipt, model

    def _work(
        self,
        context: RuntimeStageContext,
        task_run: TaskRun,
        frozen: FrozenNativeEvaluation,
        model: str,
        storage: EvaluationStorage,
    ) -> CheckpointEvaluation:
        request = CheckpointEvalRequest.model_validate(
            {
                **frozen.config.model_dump(),
                "training_run": f"graph:{context.graph_run_id}",
                "node_id": context.node.id,
                "expected_cluster": frozen.cluster,
                "kind": "test",
                "checkpoint": self._input_path(context, "candidate_model"),
                "model_path": model,
                "step": None,
                "attempt": 1,
                "operation": "submit",
            }
        )
        return CheckpointEvaluation(
            self._directory(context, task_run),
            self._operation_id(context, task_run),
            request,
            storage=storage,
            conversation_id=frozen.conversation_id,
        )

    def _scope(
        self, context: RuntimeStageContext
    ) -> tuple[FrozenNativeEvaluation, RequestContext]:
        config = context.node.config.get("evaluator_runtime")
        if not isinstance(config, dict) or config.get("provider") != PROVIDER:
            raise ValueError("Native platform evaluator configuration is required")
        frozen = FrozenNativeEvaluation.model_validate(config.get("native_evaluation"))
        project = ProjectStore(self.projects_root).load(
            context.project_id, owner_user_id=frozen.owner_user_id
        )
        if (
            frozen.project_id.replace("-", "") != context.project_id.replace("-", "")
            or frozen.conversation_id != project.project.conversation_id
            or platform_cluster_route(frozen.cluster)
            != platform_cluster_route(project.project.cluster)
            or frozen.config.inference_mode != "local"
        ):
            raise ValueError("Native evaluation belongs to another Project context")
        request = self.request_context or RequestContext(
            user_id=frozen.owner_user_id,
            profile_id="echomind",
            x_cluster=frozen.cluster,
        )
        if request.user_id != frozen.owner_user_id or (
            request.x_cluster is not None
            and platform_cluster_route(request.x_cluster)
            != platform_cluster_route(frozen.cluster)
        ):
            raise PermissionError(
                "Native evaluation requires the Project owner's context"
            )
        return frozen, replace(request, x_cluster=frozen.cluster)

    def _storage(
        self,
        context: RuntimeStageContext,
        frozen: FrozenNativeEvaluation,
        request: RequestContext,
    ) -> EvaluationStorage:
        bound = build_bound_evaluation_storage(
            projects_root=self.projects_root,
            project_id=context.project_id,
            context=request,
            credential_store=self.credential_store,
            max_read_bytes=REPORT_MAX_BYTES,
        )
        if bound is not None:
            return bound
        if self.recorded_storage is not None:
            recorded = self.recorded_storage(frozen.conversation_id, request)
            if isinstance(recorded, _WritableStorage):
                return recorded
        if platform_request_token(request):
            return build_evaluation_storage(request)
        raise RuntimeCredentialUnavailableError(
            "Native evaluation needs the Project's writable Storage or current login."
        )

    def _client(
        self, frozen: FrozenNativeEvaluation, request: RequestContext
    ) -> PyroMindAPIClient:
        route = platform_cluster_route(frozen.cluster)
        env, cluster = platform_cluster_target(route)
        if token := platform_request_token(request):
            return create_workflow_api_client(
                env=env,
                cluster=cluster,
                auth_token=token,
                headers={
                    key: value
                    for key, value in {
                        "cookie": request.cookie,
                        "authorization": request.authorization,
                        "x-cluster": route,
                    }.items()
                    if value
                },
            )
        try:
            key = (
                self.credential_store.load(frozen.owner_user_id, route)
                if self.credential_store
                else None
            )
        except RuntimeCredentialStoreError:
            key = None
        if not key:
            raise RuntimeCredentialUnavailableError(
                "The Project owner's platform evaluation credential is unavailable."
            )
        return get_pyromind_api_client(
            env=env, cluster=cluster, api_key=key, max_retries=0
        )

    @staticmethod
    def _script(frozen: FrozenNativeEvaluation, storage: EvaluationStorage) -> str:
        content = storage.read(to_storage_api_path(frozen.script_uri))
        if (
            len(content) > 1024 * 1024
            or hashlib.sha256(content).hexdigest() != frozen.script_sha256
        ):
            raise ValueError("Frozen evaluation scoring script hash changed")
        return content.decode("utf-8")

    @staticmethod
    def _input_path(context: RuntimeStageContext, name: str) -> str:
        value = _workflow_input_value(context.inputs.get(name))
        if not isinstance(value, str):
            raise ValueError(f"Native evaluation requires {name}")
        return normalize_workspace_path(value, field=name)

    @staticmethod
    def _operation_id(context: RuntimeStageContext, task_run: TaskRun) -> str:
        key = canonical_sha256(
            [
                context.project_id,
                context.release_id,
                context.graph_run_id,
                context.stage_run_id,
                task_run.idempotency_key,
            ]
        ).removeprefix("sha256:")
        return f"native-evaluation:{key}"

    def _directory(self, context: RuntimeStageContext, task_run: TaskRun) -> Path:
        root = (
            project_directory(self.projects_root, context.project_id)
            / "native-evaluations"
            / self._operation_id(context, task_run).split(":")[1]
        )
        root.mkdir(parents=True, exist_ok=True)
        return root

    @staticmethod
    def _read(path: Path) -> dict:
        if not path.exists():
            return {}
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError("Native evaluation operation receipt is invalid")
        return value
