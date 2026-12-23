from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from hashlib import sha256
from typing import Literal, Self

from pydantic import Field, model_validator

from pyromind_common.platform.evaluation_dataset_loader import evaluation_sample_source
from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_comparison_task,
    checkpoint_eval_stage_id,
    checkpoint_eval_tasks,
    evaluation_role,
    frozen_checkpoint_training,
    model_evaluation_tasks,
    uses_managed_checkpoint_eval,
    validate_evaluation_inputs,
    verified_input_path,
)
from pyromind_runtime.application.plan_execution import (
    delivery_rows,
    recover_plan_delivery_rows,
)
from pyromind_runtime.application.sdk_execution_metadata import (
    verified_sdk_inference_paths,
)
from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.native_evaluation import FrozenNativeEvaluation
from pyromind_runtime.domain.pipeline import PipelineRun
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot, ExternalTaskState
from pyromind_runtime.domain.storage_paths import StoragePathError, to_storage_api_path
from pyromind_runtime.domain.workflow_execution import (
    WorkflowExecutionRequest,
    workflow_contains_training_node,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.product_store import ProductStore


type Stage = Literal["dataset", "train", "eval"]
type EvidenceSource = Literal[
    "workflow_execution_request", "pipeline_run", "checkpoint_evaluation"
]

_STAGES: tuple[Stage, ...] = ("dataset", "train", "eval")
_TASK_ID = re.compile(r"[0-9]{1,64}")


class ConsolidationEvidenceError(ValueError):
    pass


class ConsolidationWorkflowArchiveMissing(ConsolidationEvidenceError):
    stage: Stage = "dataset"

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        super().__init__(
            f"Dataset task {task_id} succeeded, but its submitted Studio workflow "
            "has not been archived. Retry with the Project owner's platform "
            "session in the Project cluster."
        )


class ConsolidationStageEvidence(ContractModel):
    task_id: str
    source: EvidenceSource
    definition_sha256: str
    revision: int
    native_evaluation: FrozenNativeEvaluation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def verify_native_evaluation(self) -> Self:
        native = self.native_evaluation
        if self.source != "checkpoint_evaluation":
            if native is not None:
                raise ValueError(
                    "Native evaluation requires checkpoint_evaluation source"
                )
            return self
        if native is None:
            raise ValueError("Checkpoint evaluation requires its frozen recipe")
        if (
            self.task_id != str(native.run_id)
            or self.revision != native.config.attempt
            or self.definition_sha256
            != consolidation_definition_sha256(native.model_dump(mode="json"))
        ):
            raise ValueError("Checkpoint evaluation evidence differs from its recipe")
        return self


class ConsolidationEvidence(ContractModel):
    conversation_id: str
    dataset: ConsolidationStageEvidence | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    train: ConsolidationStageEvidence
    eval: ConsolidationStageEvidence
    direct_training_data: TrainingDataSpec | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def verify_input_source(self) -> Self:
        if (self.dataset is None) == (self.direct_training_data is None):
            raise ValueError("Choose either a Dataset task or direct training data.")
        return self

    @property
    def task_ids(self) -> dict[str, str]:
        ids = {"train": self.train.task_id, "eval": self.eval.task_id}
        if self.dataset is not None:
            ids["dataset"] = self.dataset.task_id
        return ids


def _direct_training_data(
    project: ProjectView | None,
    receipt: WorkflowExecutionRequest | None,
) -> TrainingDataSpec:
    if project is None or any(
        stage.kind == "dataset" and stage.enabled and not stage.placeholder
        for stage in project.plan.stages
    ):
        raise ConsolidationEvidenceError("直连训练需要已确认的两阶段研发计划。")
    if not receipt or not receipt.correlation or not receipt.correlation.execution:
        raise ConsolidationEvidenceError("缺少本轮已核验的训练任务回执。")
    ref = receipt.correlation.execution
    task = next((t for t in project.plan.tasks if t.id == ref.task_id), None)
    if task is None or not task.training_data:
        raise ConsolidationEvidenceError("训练计划未声明已校验的训练文件和读取字段。")
    spec = task.training_data
    sources = {
        resource.storage_path
        for resource in project.plan.resources
        if any(item.resource_id == resource.id for item in task.inputs)
    }
    path = spec.splits["train"]
    if path not in sources or not path.lower().endswith(".jsonl"):
        raise ConsolidationEvidenceError("直连训练需要绑定本轮确认的训练 JSONL 资源。")
    binding = receipt.replay_binding
    if binding and binding.original_inputs.get("train_dataset") != path:
        raise ConsolidationEvidenceError("训练回执中的训练文件与已确认的输入不一致。")
    return spec


def select_consolidation_evidence(
    store: FileProductStore,
    *,
    approved_project: ProjectView | None = None,
    task_ids: Mapping[str, str] | None = None,
    native_evaluations: Iterable[FrozenNativeEvaluation] = (),
    direct_train: bool = False,
) -> ConsolidationEvidence:
    selected = dict(task_ids or {})
    if selected.keys() - set(_STAGES) or any(
        not _TASK_ID.fullmatch(task_id) for task_id in selected.values()
    ):
        raise ConsolidationEvidenceError("Invalid stage or platform task ID")
    snapshot = store.load_snapshot()
    tasks = _successful_development_tasks(
        snapshot.external_tasks,
        conversation_id=snapshot.conversation_id,
        include_sdk_evaluations=approved_project is not None,
    )
    candidates: dict[Stage, list[ConsolidationStageEvidence]] = {
        stage: [] for stage in _STAGES
    }
    scoped, eval_ids = _approved_sdk_tasks(store, snapshot, tasks, approved_project)
    pipelines = store.load_pipeline_runs().values()
    pipeline_ids: set[str] = set()
    for pipeline in pipelines:
        task = tasks.get(pipeline.task_id or "")
        if (
            task is not None
            and task.kind == "data_preparation"
            and (
                approved_project is None
                or not task.correlation
                or not task.correlation.execution
                or scoped.get(task.task_id) == "eval"
            )
            and pipeline.conversation_id == snapshot.conversation_id
            and pipeline.submission_status == "submitted"
            and _matches_evaluation_pipeline(pipeline, task)
        ):
            pipeline_ids.add(task.task_id)
            candidates["eval"].append(
                _evidence(
                    task=task,
                    source="pipeline_run",
                    definition=pipeline.definition,
                    revision=pipeline.execution_revision,
                )
            )
    receipts = store.load_workflow_execution_requests().values()
    for receipt in receipts:
        task_id = receipt.task_id or ""
        task = tasks.get(task_id)
        if (
            task is None
            or (
                receipt.dataset_recipe is not None
                and receipt.dataset_recipe.replay_of_task_id is not None
            )
            or task_id in pipeline_ids
            or receipt.conversation_id != snapshot.conversation_id
            or receipt.status != "submitted"
            or receipt.correlation != task.correlation
            or not receipt.workflow.get("nodes")
        ):
            continue
        stage: Stage
        if receipt.request_id.startswith("sdk:"):
            if receipt.request_id != "sdk:" + task_id or task_id not in scoped:
                continue
            if task_id in eval_ids:
                stage = "eval"
            elif (
                scoped[task_id] == "train"
                and task.kind == "workflow_run"
                and workflow_contains_training_node(receipt.workflow)
            ):
                stage = "train"
            elif scoped[task_id] == "dataset" and task.kind == "data_preparation":
                stage = "dataset"
            else:
                continue
        elif task.kind == "workflow_run" and (
            receipt.summary.get("has_training_node") is True
            or workflow_contains_training_node(receipt.workflow)
        ):
            stage = "train"
        elif (
            task.kind == "data_preparation"
            and receipt.correlation
            and receipt.correlation.task_kind == "data_preparation"
        ):
            stage = "dataset"
        else:
            continue
        if (
            task.correlation
            and task.correlation.execution
            and approved_project
            and scoped.get(task_id) != stage
        ):
            continue
        candidates[stage].append(
            _evidence(
                task=task,
                source="workflow_execution_request",
                definition=receipt.workflow,
                revision=receipt.revision,
            )
        )

    if approved_project is not None:
        missing = _missing_dataset_archive(
            tasks, scoped, receipts, approved_project.cluster, selected.get("dataset")
        )
        if missing is not None:
            raise ConsolidationWorkflowArchiveMissing(missing)

    if direct_train and "dataset" in selected:
        raise ConsolidationEvidenceError("直连训练不接受 Dataset 任务 ID。")
    dataset = (
        None
        if direct_train
        else _select_stage("dataset", candidates["dataset"], selected.get("dataset"))
    )
    train = _select_stage("train", candidates["train"], selected.get("train"))
    training_data = None
    if direct_train:
        if scoped.get(train.task_id) != "train":
            raise ConsolidationEvidenceError("直连训练必须使用当前计划的训练任务。")
        training_data = _direct_training_data(
            approved_project,
            store.load_workflow_execution_requests().get("sdk:" + train.task_id),
        )
    native = _native_evaluation_candidates(
        store, snapshot, approved_project, train, native_evaluations
    )
    if (
        approved_project
        and approved_project.reward_bundle
        and uses_managed_checkpoint_eval(approved_project)
    ):
        # A separate test of the winner cannot replay all saved checkpoints.
        candidates["eval"] = native
    else:
        candidates["eval"].extend(native)
    evaluation = _select_stage("eval", candidates["eval"], selected.get("eval"))
    studio_ids = [
        item.task_id
        for item in (dataset, train, evaluation)
        if item is not None and item.source != "checkpoint_evaluation"
    ]
    if len(studio_ids) != len(set(studio_ids)):
        raise ConsolidationEvidenceError("Each stage needs a distinct platform task")
    return ConsolidationEvidence(
        conversation_id=snapshot.conversation_id,
        dataset=dataset,
        direct_training_data=training_data,
        train=train,
        eval=evaluation,
    )


def _native_evaluation_candidates(
    store: FileProductStore,
    snapshot: ConversationSnapshot,
    project: ProjectView | None,
    train: ConsolidationStageEvidence,
    evaluations: Iterable[FrozenNativeEvaluation],
) -> list[ConsolidationStageEvidence]:
    if project is None:
        return []
    policy = store.preparation_policy()
    bindings = checkpoint_eval_tasks(project, policy)
    tasks = {task.id: task for task in project.plan.tasks}
    runs = snapshot.experiment_executions or ()
    outputs = {
        row["id"]: row.get("verified_outputs", {})
        for row in delivery_rows(
            project, recover_plan_delivery_rows(snapshot, project), runs
        )
        if row.get("business_status") == "completed"
    }
    resources = {item.id: item.reference for item in project.plan.resources}
    candidates = []
    for native in evaluations:
        if (
            native.owner_user_id != store.owner_id()
            or native.conversation_id != snapshot.conversation_id
            or native.project_id != project.project_id
            or native.plan_sequence != project.plan_sequence
            or native.cluster != project.cluster
            or native.config.frozen_reward
            != (
                project.reward_bundle.approval_result()["frozen_reward"]
                if project.reward_bundle
                else None
            )
        ):
            continue
        stage_id = checkpoint_eval_stage_id(
            project, policy, native.training_task_id, native.config.node_id
        )
        task = tasks.get(native.task_id)
        comparison = checkpoint_comparison_task(
            project, bindings, stage_id or "", native.training_task_id
        )
        if (
            stage_id is None
            or task is None
            or task.stage_id != stage_id
            or (
                bindings.get(task.id) != native.training_task_id
                and (comparison is None or comparison.id != task.id)
            )
        ):
            continue
        latest = max(
            (
                run
                for run in runs
                if run.project_id == project.project_id
                and run.plan_sequence == project.plan_sequence
                and run.role_id == "main"
                and run.task_id == native.training_task_id
            ),
            key=lambda run: run.plan_attempt or 0,
            default=None,
        )
        if (
            latest is None
            or latest.state != "succeeded"
            or latest.plan_attempt != native.training_attempt
            or latest.platform_task_id != train.task_id
        ):
            continue
        sample_data = native.config.sample_data
        try:
            sample_data = json.loads(sample_data)
        except ValueError:
            pass
        dataset = evaluation_sample_source(sample_data)
        if not isinstance(dataset, str):
            continue
        evaluated_tasks = [
            tasks[name]
            for name, trainer in bindings.items()
            if tasks[name].stage_id == stage_id and trainer == native.training_task_id
        ]
        datasets = [
            resources.get(item.resource_id)
            if item.resource_id
            else verified_input_path(item, outputs.get(item.task_id, {}))
            for evaluated in evaluated_tasks
            for item in evaluated.inputs
            if evaluation_role(item) == "dataset"
        ]
        try:
            dataset_matches = bool(datasets) and all(
                isinstance(expected, str)
                and to_storage_api_path(expected) == to_storage_api_path(dataset)
                for expected in datasets
            )
        except StoragePathError:
            dataset_matches = False
        if not dataset_matches:
            continue
        candidates.append(
            ConsolidationStageEvidence(
                task_id=str(native.run_id),
                source="checkpoint_evaluation",
                definition_sha256=consolidation_definition_sha256(
                    native.model_dump(mode="json")
                ),
                revision=native.config.attempt,
                native_evaluation=native,
            )
        )
    return candidates


def _missing_dataset_archive(
    tasks: dict[str, ExternalTaskState],
    scoped: dict[str, str],
    receipts: Iterable[WorkflowExecutionRequest],
    project_cluster: str | None,
    task_id: str | None,
) -> str | None:
    eligible = []
    for identifier, stage in scoped.items():
        task = tasks[identifier]
        correlation = task.correlation
        if (
            stage == "dataset"
            and (task_id is None or identifier == task_id)
            and task.kind == "data_preparation"
            and correlation is not None
            and correlation.task_kind == "data_preparation"
            and correlation.cluster
            and (project_cluster is None or correlation.cluster == project_cluster)
            and (task.x_cluster is None or task.x_cluster == correlation.cluster)
        ):
            eligible.append(identifier)
    if len(eligible) != 1:
        return None
    identifier = eligible[0]
    if any(
        receipt.task_id == identifier or receipt.request_id == f"sdk:{identifier}"
        for receipt in receipts
    ):
        return None
    return identifier


def _approved_sdk_tasks(
    store: FileProductStore,
    snapshot: ConversationSnapshot,
    tasks: dict[str, ExternalTaskState],
    approved_project: ProjectView | None,
) -> tuple[dict[str, str], set[str]]:
    scoped: dict[str, str] = {}
    eval_ids: set[str] = set()
    if approved_project is None:
        return scoped, eval_ids
    if approved_project.conversation_id != snapshot.conversation_id:
        raise ConsolidationEvidenceError(
            "Approved plan belongs to another conversation"
        )
    stages = {
        stage.id: stage.kind
        for stage in approved_project.plan.stages
        if stage.enabled and not stage.placeholder
    }
    planned = {task.id: task for task in approved_project.plan.tasks}
    latest: dict[str, ExperimentExecutionView] = {}
    for run in snapshot.experiment_executions or ():
        task = planned.get(run.task_id)
        if (
            run.role_id == "main"
            and run.project_id == approved_project.project_id
            and run.plan_sequence == approved_project.plan_sequence
            and task
            and run.plan_attempt is not None
            and run.stage_id == task.stage_id
            and run.stage_id in stages
        ):
            previous = latest.get(task.id)
            if previous is None or run.plan_attempt > (previous.plan_attempt or 0):
                latest[task.id] = run
    for run in latest.values():
        task = tasks.get(run.platform_task_id or "")
        correlation = task.correlation if task else None
        reference = correlation.execution if correlation else None
        stage = stages[planned[run.task_id].stage_id] or ""
        if (
            task
            and correlation
            and correlation.type == "main"
            and (correlation.task_kind != "evaluation" or stage == "eval")
            and (
                not approved_project.cluster
                or not correlation.cluster
                or correlation.cluster == approved_project.cluster
            )
            and reference
            and reference.project_id == run.project_id
            and reference.plan_sequence == run.plan_sequence
            and reference.task_id == run.task_id
            and reference.attempt == run.plan_attempt
            and store.verify_task_correlation(correlation)
        ):
            scoped[task.task_id] = stage
    required = model_evaluation_tasks(approved_project, store.preparation_policy())
    if required:
        recovered = {
            row["id"]: row
            for row in recover_plan_delivery_rows(snapshot, approved_project)
        }
        for run in latest.values():
            if (
                run.state != "succeeded"
                or scoped.get(run.platform_task_id or "") != "train"
            ):
                continue
            outputs = {**run.execution_outputs, **run.delivery_outputs}
            if not outputs:
                continue
            prior = recovered.get(run.task_id, {})
            verified = prior.get("verified_outputs")
            recovered[run.task_id] = {
                **prior,
                "id": run.task_id,
                "verified_outputs": {
                    **(verified if isinstance(verified, dict) else {}),
                    **outputs,
                },
            }
        rows = list(recovered.values())
        for identifier, paths in verified_sdk_inference_paths(
            store, approved_project, required, plan_rows=rows
        ).items():
            if scoped.get(identifier) != "eval":
                continue
            correlation = tasks[identifier].correlation
            assert correlation is not None and correlation.execution is not None
            task = planned[correlation.execution.task_id]
            if task.id not in required:
                continue
            if frozen_checkpoint_training(approved_project, task) is not None:
                run = latest[task.id]
                name = next(o.name for o in task.outputs if o.kind == "model")
                selected = run.delivery_outputs.get(name) or run.execution_outputs.get(
                    name
                )
                if (
                    run.state == "succeeded"
                    and run.report_state == "ready"
                    and selected
                    and to_storage_api_path(selected) == to_storage_api_path(paths[0])
                ):
                    eval_ids.add(identifier)
                continue
            try:
                validate_evaluation_inputs(
                    approved_project, task, rows, *paths, require_bindings=True
                )
            except ValueError:
                continue
            eval_ids.add(identifier)
    return scoped, eval_ids


def successful_dataset_recipe_runs(
    store: ProductStore, evidence: ConsolidationEvidence
) -> list[WorkflowExecutionRequest]:
    snapshot = store.load_snapshot()
    if snapshot.conversation_id != evidence.conversation_id:
        raise ConsolidationEvidenceError("Recipe belongs to another conversation")
    if evidence.dataset is None:
        return []
    tasks = _successful_development_tasks(
        snapshot.external_tasks, conversation_id=evidence.conversation_id
    )
    recipes = []
    for receipt in store.load_workflow_execution_requests().values():
        recipe = receipt.dataset_recipe
        task = tasks.get(receipt.task_id or "")
        if (
            recipe is None
            or task is None
            or task.kind != "data_preparation"
            or receipt.status != "submitted"
            or receipt.conversation_id != evidence.conversation_id
            or task.correlation != receipt.correlation
            or not task.output_dir
            or to_storage_api_path(task.output_dir)
            != to_storage_api_path(recipe.output_directory)
        ):
            continue
        if recipe.replay_of_task_id == evidence.dataset.task_id or (
            receipt.task_id == evidence.dataset.task_id
            and receipt.revision == evidence.dataset.revision
            and consolidation_definition_sha256(receipt.workflow)
            == evidence.dataset.definition_sha256
        ):
            recipes.append(receipt)
    counts = Counter(receipt.task_id for receipt in recipes)
    return sorted(
        (receipt for receipt in recipes if counts[receipt.task_id] == 1),
        key=lambda receipt: int(receipt.task_id or "0"),
    )


def _successful_development_tasks(
    tasks: tuple[ExternalTaskState, ...],
    *,
    conversation_id: str,
    include_sdk_evaluations: bool = False,
) -> dict[str, ExternalTaskState]:
    counts = Counter(task.task_id for task in tasks)
    return {
        task.task_id: task
        for task in tasks
        if counts[task.task_id] == 1
        and _TASK_ID.fullmatch(task.task_id)
        and task.status == "succeeded"
        and task.graph_run_id is None
        and task.correlation is not None
        and task.correlation.conversation_id == conversation_id
        and task.correlation.external_task_kind == task.kind
        and (
            task.correlation.task_kind != "evaluation"
            or (include_sdk_evaluations and task.correlation.execution is not None)
        )
    }


def _matches_evaluation_pipeline(
    pipeline: PipelineRun, task: ExternalTaskState
) -> bool:
    definition = pipeline.definition
    if (
        not isinstance(definition.get("input_path"), str)
        or not isinstance(definition.get("dataset_config"), dict)
        or not isinstance(definition.get("evaluation_config"), dict)
        or not isinstance(definition.get("inference"), dict)
        or task.output_dir is None
    ):
        return False
    try:
        return to_storage_api_path(task.output_dir) == to_storage_api_path(
            pipeline.output_dir
        )
    except StoragePathError:
        return False


def _evidence(
    *,
    task: ExternalTaskState,
    source: EvidenceSource,
    definition: JsonObject,
    revision: int,
) -> ConsolidationStageEvidence:
    return ConsolidationStageEvidence(
        task_id=task.task_id,
        source=source,
        definition_sha256=consolidation_definition_sha256(definition),
        revision=revision,
    )


def consolidation_definition_sha256(definition: JsonObject) -> str:
    content = json.dumps(
        definition, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return f"sha256:{sha256(content.encode()).hexdigest()}"


def _select_stage(
    stage: Stage, candidates: list[ConsolidationStageEvidence], task_id: str | None
) -> ConsolidationStageEvidence:
    if task_id is not None:
        candidates = [
            candidate for candidate in candidates if candidate.task_id == task_id
        ]
    if not candidates:
        raise ConsolidationEvidenceError(
            f"No verified successful {stage} task was found"
        )
    if len(candidates) == 1:
        return candidates[0]
    ids = sorted({candidate.task_id for candidate in candidates})
    if task_id is None and len(ids) == len(candidates):
        raise ConsolidationEvidenceError(
            f"Multiple successful {stage} tasks were found. "
            f"Select one of {', '.join(ids)}"
        )
    raise ConsolidationEvidenceError(f"Conflicting receipt evidence for {stage}")
