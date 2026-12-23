from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, runtime_checkable

from filelock import FileLock
from pyromind_sdk import PyroMindAPIClient
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.token import TokenError
from requests.exceptions import RequestException

from harness_adapter.checkpoint_merge import prepare_checkpoint_adapter
from pyromind_agent_server.echomind_graph_runs import TaskRun
from pyromind_agent_server.echomind_native_evaluation import (
    native_validation_dataset,
    verify_native_reward_inputs,
)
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
    SandboxEvaluationStorage,
    build_bound_evaluation_storage,
)
from pyromind_agent_server.echomind_stage_executors import StageArtifactPayload
from pyromind_agent_server.echomind_storage import canonical_sha256, project_directory
from pyromind_agent_server.echomind_train_runtime import (
    _workflow_input_value,
    checkpoint_training_spec,
)
from pyromind_agent_server.evaluation_storage import (
    REPORT_MAX_BYTES,
    build_evaluation_storage,
)
from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_common.platform.evaluation_jobs import (
    CheckpointEvalRequest,
    CheckpointEvaluation,
    rank_checkpoint_reports,
    write_receipt,
)
from pyromind_common.platform.inspection import workflow_execution_state
from pyromind_common.tools.utils.platform_env import (
    platform_cluster_route,
    platform_cluster_target,
)
from pyromind_common.tools.utils.pyromind_api_client import get_pyromind_api_client
from pyromind_common.tools.workflow.task_submission import create_workflow_api_client
from pyromind_runtime.application.checkpoint_evaluation_coordinator import (
    CheckpointEvaluationCoordinator,
)
from pyromind_runtime.application.checkpoint_ready import (
    CheckpointMergeFailed,
    checkpoint_steps,
    complete_model,
)
from pyromind_runtime.application.checkpoint_summary import (
    checkpoint_comparison_error,
    comparison_evidence,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.native_evaluation import FrozenNativeEvaluation
from pyromind_runtime.domain.storage_paths import (
    from_storage_api_path,
    normalize_workspace_path,
    to_storage_api_path,
)
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
    WorkflowStorageResolver,
)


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
            storage = self._storage(context, frozen, request)
            self._script(frozen, storage)
            verify_native_reward_inputs(
                frozen, lambda path: storage.read(to_storage_api_path(path))
            )
            if self._all_saved(context):
                checkpoint_training_spec(
                    projects_root=str(self.projects_root),
                    context=context,
                    upstream=context.upstream_tasks["candidate_model"],
                )
            else:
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
        if self._all_saved(context):
            return self._poll_checkpoints(context, task_run)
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
        if self._all_saved(context):
            return self._cancel_checkpoints(context, task_run, frozen, request)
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
        if self._all_saved(context):
            receipt = self._advance_checkpoints(context, task_run, inspect=inspect)
            return receipt, receipt.get("model_uri")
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
                receipt = work.submit(
                    client,
                    None,
                    require_sample_loader=True,
                    pinned_script_sha256=frozen.script_sha256,
                )
                if inspect and receipt.get("run_id"):
                    work.storage = self._run_storage(storage, receipt["run_id"])
                    receipt = self._inspect_work(work, client)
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

    @staticmethod
    def _all_saved(context: RuntimeStageContext) -> bool:
        mode = context.node.config.get("evaluator_runtime", {}).get("checkpoint_mode")
        if mode not in (None, "all_saved"):
            raise ValueError(f"Unknown native evaluation checkpoint mode: {mode}")
        return mode == "all_saved"

    def _coordinator(self, context, frozen, storage):
        upstream = context.upstream_tasks.get("candidate_model")
        if upstream is None or upstream.task_run.provider_run_id is None:
            raise ValueError("Checkpoint evaluation needs this round's submitted Train")
        _, producer, training_run = checkpoint_training_spec(
            projects_root=str(self.projects_root), context=context, upstream=upstream
        )
        root = (
            project_directory(self.projects_root, context.project_id)
            / "checkpoint-evaluations"
            / canonical_sha256([training_run, context.node.id]).split(":")[1]
        )
        root.mkdir(parents=True, exist_ok=True)
        ledger = CheckpointEvaluations(root)
        config = {
            **frozen.config.model_dump(
                exclude={
                    "operation",
                    "expected_cluster",
                    "checkpoint",
                    "model_path",
                    "step",
                    "attempt",
                    "kind",
                }
            ),
            "training_run": training_run,
            "node_id": context.node.id,
            "managed": True,
        }
        watch = {
            "owner": frozen.owner_user_id,
            "conversation": frozen.conversation_id,
            "project": context.project_id,
            "route": frozen.cluster,
            "training_run": training_run,
            "training_node": upstream.node.id,
            "directory": producer.directory,
            "config": config,
        }
        ledger.watch(**watch)
        return CheckpointEvaluationCoordinator(ledger, watch, storage), producer

    def _checkpoint_work(self, context, frozen, row, storage):
        request = CheckpointEvalRequest.model_validate(row["config"])
        if request.report_html != frozen.config.report_html:
            raise ValueError("Checkpoint Eval differs from the frozen report template")
        if (
            request.frozen_reward != frozen.config.frozen_reward
            or request.sample_data != frozen.config.sample_data
        ):
            raise ValueError(
                "Checkpoint Eval differs from the frozen Reward or dataset"
            )
        return CheckpointEvaluation(
            project_directory(self.projects_root, context.project_id)
            / "checkpoint-evaluations"
            / "work",
            json.dumps([context.project_id, frozen.cluster, context.node.id]),
            request,
            storage=storage,
            conversation_id=frozen.conversation_id,
        )

    def _advance_checkpoints(
        self, context: RuntimeStageContext, task_run: TaskRun, *, inspect: bool
    ) -> dict[str, Any]:
        frozen, request = self._scope(context)
        storage = self._storage(context, frozen, request)
        script = self._script(frozen, storage)
        coordinator, producer = self._coordinator(context, frozen, storage)
        try:
            steps = checkpoint_steps(storage, producer.directory)
        except EvaluationStorageMissingError:
            steps = set()
        if isinstance(storage, SandboxEvaluationStorage):
            storage = storage.with_write_prefixes(
                write_paths=tuple(
                    f"{producer.directory}/checkpoint-{step}/checkpoint-ready.json"
                    for step in sorted(steps)
                )
            )
            coordinator.storage = storage
        root = self._directory(context, task_run)
        with FileLock(str(root / "operation.lock")):
            path = root / "operation.json"
            state = self._read(path)
            identity = {
                "definition": canonical_sha256(frozen.model_dump(mode="json")),
                "training_run": coordinator.watch["training_run"],
            }
            if state and any(state.get(k) != v for k, v in identity.items()):
                raise ValueError(
                    "Checkpoint evaluation scope changed within one attempt"
                )
            state = {**identity, **state}
            if state.get("cancel_requested"):
                return {
                    "phase": "failed",
                    "error": "Checkpoint evaluation is canceled.",
                }
            attempts = dict(state.get("attempts", {}))

            def save_attempts(value):
                state["attempts"] = value
                write_receipt(path, state)

            with self._client(frozen, request) as client:

                def prepare_adapter(checkpoint, _step, attempt):
                    return prepare_checkpoint_adapter(
                        client,
                        request,
                        storage,
                        root / "model-preparation",
                        producer,
                        training_task=coordinator.watch["training_run"],
                        checkpoint=checkpoint,
                        gpu_product=frozen.config.gpu_product or "",
                        attempt=attempt,
                    )

                def evaluate(row):
                    work = self._checkpoint_work(context, frozen, row, storage)
                    with FileLock(str(work.root / "script.lock")):
                        if (
                            not work.script.is_file()
                            or hashlib.sha256(work.script.read_bytes()).hexdigest()
                            != frozen.script_sha256
                        ):
                            work._store_script(script, upload=True)
                    receipt = work.submit(
                        client,
                        None,
                        require_sample_loader=True,
                        pinned_script_sha256=frozen.script_sha256,
                    )
                    if inspect and receipt.get("run_id"):
                        work.storage = self._run_storage(storage, receipt["run_id"])
                        receipt = self._inspect_work(work, client)
                    return self._checkpoint_receipt(row, receipt, frozen)

                progress = coordinator.advance(
                    producer=producer,
                    training_terminal=context.upstream_tasks[
                        "candidate_model"
                    ].task_run.status
                    in {"succeeded", "failed", "canceled"},
                    attempts=attempts,
                    save_attempts=save_attempts,
                    evaluate=evaluate,
                    prepare_adapter=prepare_adapter,
                    steps=steps,
                )
            reports = [self._checkpoint_report(row) for row in progress.rows]
            failed = [
                row["step"]
                for row in reports
                if row["status"] in {"failed", "canceled"}
            ]
            summary = {
                "schema_version": 1,
                "provider": PROVIDER,
                "training_run": coordinator.watch["training_run"],
                "checkpoint_reports": reports,
                "discovered_steps": sorted(progress.steps),
                "training_terminal": progress.training_terminal,
                "failed_steps": failed,
                "phase": "running",
            }
            if not progress.settled:
                if progress.training_terminal and not progress.steps:
                    summary.update(
                        phase="failed",
                        error="Train completed without saved checkpoints.",
                    )
                return summary
            return self._checkpoint_summary(
                context,
                task_run,
                frozen,
                storage,
                progress.rows,
                watch=coordinator.watch,
                phase="failed" if failed else "report_ready",
                error=f"Checkpoint evaluation failed for steps {failed}."
                if failed
                else None,
            )

    def _checkpoint_summary(
        self, context, task_run, frozen, storage, rows, *, watch, phase, error=None
    ):
        reports = [self._checkpoint_report(row) for row in rows]
        completed = [row for row in reports if row["status"] == "completed"]
        selected = None
        selection = {}
        if not frozen.ranking_order:
            selected = max(completed, key=lambda row: row["step"], default=None)
        elif phase == "report_ready":
            evidence = comparison_evidence(watch, rows, {r["step"] for r in rows}) or []
            error = checkpoint_comparison_error(watch, evidence)
            order = list(frozen.ranking_order)
            ranking = rank_checkpoint_reports(
                evidence, approved_order=None if frozen.config.frozen_reward else order
            )
            if error or not ranking or ranking["order"] != order:
                phase = "failed"
                error = error or "Checkpoint reports lack the frozen ranking metrics"
                selection = {"result_validation_failed": True}
            else:
                step = ranking["eligible_steps"][0]
                selected = next(row for row in completed if row["step"] == step)
                selection = {
                    "ranking_order": ranking["order"],
                    "eligible_steps": ranking["eligible_steps"],
                    "selected_step": step,
                    "selected_checkpoint": selected["checkpoint_uri"],
                    "selected_model": selected["model_uri"],
                }
        output = (
            "/.pyromind-agent/"
            + frozen.conversation_id
            + "/graph-evaluations/"
            + self._operation_id(context, task_run).split(":")[1]
        )
        digest = canonical_sha256(
            [phase, reports, selection] if selection else [phase, reports]
        ).split(":")[1]
        comparison = output + f"/comparison-{digest}.json"
        summary = {
            "schema_version": 1,
            "provider": PROVIDER,
            "phase": phase,
            "training_run": rows[0]["training_run"] if rows else None,
            "checkpoint_reports": reports,
            **selection,
            "failed_steps": [
                r["step"] for r in reports if r["status"] in {"failed", "canceled"}
            ],
            "uri": selected["report_uri"]
            if selected
            else from_storage_api_path(comparison),
            "metrics_uri": selected["metrics_uri"] if selected else None,
            "model_uri": selected["model_uri"] if selected else None,
            "checkpoint_uri": selected["checkpoint_uri"] if selected else None,
            "platform_receipt": selected["platform_receipt"] if selected else {},
            "comparison_uri": from_storage_api_path(comparison),
        }
        if error:
            summary["error"] = error
        storage.write(comparison, json.dumps(summary, ensure_ascii=False).encode())
        return summary

    @staticmethod
    def _checkpoint_receipt(row, receipt, frozen):
        if receipt.get("phase") != "report_ready":
            return receipt
        reward = frozen.config.frozen_reward
        if reward is not None and (
            receipt.get("reward_manifest_sha256") != reward["manifest_sha256"]
            or receipt.get("dataset_sha256") != frozen.dataset_sha256
            or receipt.get("script_sha256") != frozen.script_sha256
        ):
            return {
                **receipt,
                "phase": "failed",
                "result_validation_failed": True,
                "error": "Checkpoint report differs from frozen Eval inputs.",
            }
        identity = receipt.get("verified_execution")
        expected = {
            "run_id": receipt.get("run_id"),
            "training_run": row["training_run"],
            "stage": row["node"],
            "step": row["step"],
            "checkpoint": row["checkpoint"],
            "model_path": row["config"]["model_path"],
        }
        if (
            not expected["run_id"]
            or not isinstance(identity, dict)
            or any(identity.get(key) != value for key, value in expected.items())
        ):
            return {
                **receipt,
                "phase": "failed",
                "result_validation_failed": True,
                "error": (
                    "Checkpoint report execution identity is missing or inconsistent."
                ),
            }
        return receipt

    @staticmethod
    def _checkpoint_report(row):
        receipt = row["receipt"]
        return {
            "step": row["step"],
            "attempt": row["attempt"],
            "status": "canceled" if receipt.get("canceled") else row["status"],
            "checkpoint_uri": row["checkpoint"],
            "model_uri": row["config"].get("model_path"),
            "report_uri": from_storage_api_path(receipt["report_path"])
            if isinstance(receipt.get("report_path"), str)
            else None,
            "metrics_uri": from_storage_api_path(receipt["metrics_path"])
            if isinstance(receipt.get("metrics_path"), str)
            else None,
            "platform_receipt": receipt,
            "error": receipt.get("error"),
        }

    def _poll_checkpoints(self, context, task_run):
        try:
            result = self._advance_checkpoints(context, task_run, inspect=True)
        except ValueError as exc:
            return StagePollResult(
                status="failed", message=str(exc)[:4000], failure_category="validation"
            )
        reports = result.get("checkpoint_reports", [])
        completed = sum(row["status"] == "completed" for row in reports)
        discovered = len(result.get("discovered_steps", reports))
        failed = len(result.get("failed_steps", []))
        if result["phase"] == "running":
            message = "等待 Train 保存 checkpoint。"
            merges = [
                state["task_id"]
                for path in (
                    self._directory(context, task_run) / "model-preparation"
                ).glob("*.json")
                if (state := self._read(path)).get("task_id")
                and not state.get("ready")
                and not state.get("failed")
            ]
            evaluations = [
                f"step {row['step']}: run {row['platform_receipt']['run_id']}"
                for row in reports
                if row["platform_receipt"].get("run_id")
            ]
            if discovered:
                message = (
                    f"已发现 {discovered} 个 checkpoint，正在合并 {len(merges)}，"
                    f"已提交评测 {len(evaluations)}，完成 {completed}，失败 {failed}。"
                )
                if merges:
                    message += " 合并任务：" + ", ".join(map(str, merges)) + "。"
                if evaluations:
                    message += " 评测：" + "; ".join(evaluations) + "。"
                reasons = []
                for row in reports:
                    reason = row["platform_receipt"].get("reason")
                    if reason == "gpu_unavailable":
                        gpu = context.node.config["evaluator_runtime"][
                            "native_evaluation"
                        ]["config"]["gpu_product"]
                        reason = f"等待 GPU {gpu} 可用，尚未提交评测"
                    if reason:
                        reasons.append(f"step {row['step']}: {reason}")
                if reasons:
                    message += " 等待原因：" + "; ".join(reasons) + "。"
            return StagePollResult(status="running", message=message[:4000])
        message = (
            f"已发现 {discovered} 个 checkpoint，评测完成 {completed}，失败 {failed}。"
        )
        if result.get("selected_step") is not None:
            message += f"已选中 checkpoint-{result['selected_step']}。"
        artifacts = self._checkpoint_artifacts(context, task_run, result)
        return StagePollResult(
            status="failed" if result["phase"] == "failed" else "completed",
            message=result.get("error", message),
            artifacts=artifacts,
            failure_category="validation"
            if result.get("result_validation_failed")
            or any(
                row["platform_receipt"].get("result_validation_failed")
                for row in reports
            )
            else "external",
        )

    @staticmethod
    def _checkpoint_artifacts(context, task_run, result):
        if not result.get("uri"):
            return []
        return [
            RuntimeArtifact(
                port="eval_report",
                payload=StageArtifactPayload(
                    kind=context.node.outputs["eval_report"].artifact_type,
                    content=result,
                ),
                metadata={
                    "source_uri": result["uri"],
                    "provider_run_id": task_run.provider_run_id,
                },
            )
        ]

    def _cancel_checkpoints(self, context, task_run, frozen, request):
        storage = self._storage(context, frozen, request)
        coordinator, _ = self._coordinator(context, frozen, storage)
        root = self._directory(context, task_run)
        with FileLock(str(root / "operation.lock")):
            path = root / "operation.json"
            state = self._read(path)
            write_receipt(
                path,
                {
                    "definition": canonical_sha256(frozen.model_dump(mode="json")),
                    "training_run": coordinator.watch["training_run"],
                    **state,
                    "cancel_requested": True,
                },
            )
            with self._client(frozen, request) as client:

                def stop_confirmed(row):
                    work = self._checkpoint_work(context, frozen, row, storage)
                    receipt = work.read()
                    run_id = receipt.get("run_id")
                    if not run_id and receipt.get("phase") == "creating_job":
                        job_id = work.find_submitted_job(client, receipt)
                        if job_id is None:
                            return False
                        receipt.update(job_id=job_id, phase="job_created")
                    if not run_id and receipt.get("phase") == "creating_run":
                        runs = client.evaluations.list_runs(receipt["job_id"])["items"]
                        if len(runs) != 1:
                            return False
                        run_id = runs[0]["id"]
                    if run_id:
                        receipt["run_id"] = run_id
                        write_receipt(work.receipt, receipt)
                        work.storage = self._run_storage(storage, run_id)
                        receipt = self._checkpoint_receipt(
                            row, self._inspect_work(work, client), frozen
                        )
                        if receipt.get("phase") in {"report_ready", "failed"}:
                            coordinator.ledger.record(row["id"], receipt)
                            return True
                        if workflow_execution_state(
                            str(receipt.get("task_status") or "")
                        ) not in {"succeeded", "failed", "cancelled"}:
                            client.evaluations.stop_run(int(run_id))
                    write_receipt(
                        work.receipt, {**receipt, "phase": "failed", "canceled": True}
                    )
                    return True

                def stop(row):
                    try:
                        return stop_confirmed(row)
                    except (PyroMindAPIError, TokenError, RequestException):
                        return False

                confirmed = coordinator.cancel(stop)
                for receipt_path in (root / "model-preparation").glob("*.json"):
                    merge = self._read(receipt_path)
                    if merge.get("ready") or merge.get("failed"):
                        continue
                    merge_id = merge.get("task_id")
                    if not merge_id and merge.get("creating"):
                        try:
                            merge_tasks = client.studio.list()
                        except (PyroMindAPIError, TokenError, RequestException):
                            confirmed = False
                            continue
                        matches = [
                            item
                            for item in merge_tasks
                            if item.name
                            == "echomind-lora-merge-" + receipt_path.stem[:24]
                        ]
                        if len(matches) != 1:
                            confirmed = False
                            continue
                        merge_id = matches[0].task_id
                    if merge_id:
                        try:
                            task = client.studio.get_task(merge_id)
                            if workflow_execution_state(task.status) not in {
                                "succeeded",
                                "failed",
                                "cancelled",
                            }:
                                client.studio.stop(merge_id)
                            write_receipt(
                                receipt_path,
                                {
                                    **merge,
                                    "task_id": merge_id,
                                    "failed": True,
                                    "canceled": True,
                                },
                            )
                        except (PyroMindAPIError, TokenError, RequestException):
                            confirmed = False
            rows = coordinator.rows()
            artifacts = []
            if rows:
                summary = self._checkpoint_summary(
                    context,
                    task_run,
                    frozen,
                    storage,
                    rows,
                    watch=coordinator.watch,
                    phase="canceled" if confirmed else "failed",
                )
                artifacts = self._checkpoint_artifacts(context, task_run, summary)
            return StageCancellationResult(
                status="canceled" if confirmed else "failed",
                message="Checkpoint jobs stopped."
                if confirmed
                else "Checkpoint submission is uncertain; reconcile cancellation.",
                artifacts=artifacts,
            )

    def _scope(
        self, context: RuntimeStageContext
    ) -> tuple[FrozenNativeEvaluation, RequestContext]:
        config = context.node.config.get("evaluator_runtime")
        if not isinstance(config, dict) or config.get("provider") != PROVIDER:
            raise ValueError("Native platform evaluator configuration is required")
        frozen = FrozenNativeEvaluation.model_validate(config.get("native_evaluation"))
        if frozen.config.frozen_reward is not None and (
            not self._all_saved(context)
            or self._input_path(context, "validation_dataset")
            != native_validation_dataset(frozen)
        ):
            raise ValueError(
                "Frozen Reward requires all saved checkpoints on the approved "
                "validation dataset"
            )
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
            if isinstance(bound, SandboxEvaluationStorage):
                prefix = f"/.pyromind-agent/{frozen.conversation_id}"
                return bound.with_write_prefixes(
                    prefix + "/evaluations", prefix + "/graph-evaluations"
                )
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

    @staticmethod
    def _inspect_work(work: CheckpointEvaluation, client: PyroMindAPIClient) -> dict:
        copy_assets = (
            work.storage.copy_report_assets
            if isinstance(work.storage, SandboxEvaluationStorage)
            else None
        )
        return work.inspect(client, copy_assets=copy_assets)

    @staticmethod
    def _run_storage(
        storage: EvaluationStorage, run_id: int | str
    ) -> EvaluationStorage:
        if isinstance(storage, SandboxEvaluationStorage):
            identifier = str(run_id)
            if (
                not identifier.isascii()
                or not identifier.isdecimal()
                or int(identifier) < 1
            ):
                raise ValueError("Native evaluation needs a confirmed platform run ID")
            return storage.with_write_prefixes(
                f"/evaluations/reports/run-{identifier}",
                write_paths=(
                    f"/evaluations/output/runs/{identifier}/trajectory.atif.json",
                ),
            )
        return storage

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
