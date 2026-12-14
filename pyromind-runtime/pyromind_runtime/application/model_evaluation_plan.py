"""Match planned model evaluations to their frozen inputs and Studio receipts."""

from __future__ import annotations

import shlex
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import NamedTuple
from urllib.parse import unquote, urlsplit

from pyromind_common.platform.evaluation_dataset_loader import evaluation_sample_source
from pyromind_common.platform.evaluation_jobs import (
    can_repair_evaluation,
    sample_envelope,
)
from pyromind_common.tools.utils.training_source import node_id
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    ExperimentTask,
    PlanInput,
    PlanOutput,
)
from pyromind_runtime.domain.pipeline import PipelineRun
from pyromind_runtime.domain.preparation import PreparationPolicy, ProjectView
from pyromind_runtime.domain.storage_paths import (
    StoragePathError,
    from_storage_api_path,
    to_storage_api_path,
)


_MODEL_INPUTS = {"model", "merged_model", "checkpoint", "lora_adapter"}
_TRAINING_VALIDATION_INPUTS = {
    "training_validation",
    "validation_data",
    "validation_dataset",
    "val_data",
    "val_dataset",
}
_CHECKPOINT_OUTPUTS = {
    "checkpoint",
    "checkpoints",
    "checkpoint_dir",
    "checkpoint_directory",
}
_POST_TRAIN_MODEL_OUTPUTS = {"best_model", "final_model"}
MODEL_EVALUATION_DATA_INPUTS = {
    "dataset",
    "test_dataset",
    "eval_data",
    "eval_dataset",
    "evaluation_dataset",
} | _TRAINING_VALIDATION_INPUTS
MISSING_INFERENCE_RECEIPT = "缺少目标模型在指定数据集上的推理回执。"
_WAITING_INFERENCE_RECEIPT = "平台评测已成功，正在核验实际执行的工作流。"
_INVALID_INFERENCE_RECEIPT = "已归档的工作流无法验证目标模型和数据集的推理。"


def evaluation_role(item: PlanInput) -> str | None:
    if item.evaluation_role:
        return item.evaluation_role
    if item.name in _MODEL_INPUTS:
        return "model"
    if item.name in MODEL_EVALUATION_DATA_INPUTS:
        return "dataset"
    if item.task_id and item.output_name in _CHECKPOINT_OUTPUTS:
        return "model"
    return None


def model_evaluation_tasks(
    project: ProjectView, policy: PreparationPolicy | None
) -> set[str]:
    if policy is None:
        return set()
    targets = {
        (node.id, task.id): task.evaluation_target
        for node in policy.workflow_nodes
        for task in node.tasks
        if task.evaluation_target
    }
    stages = {stage.id: stage.kind for stage in project.plan.stages}
    result = set()
    for task in project.plan.tasks:
        target = targets.get((stages[task.stage_id] or "", task.kind or ""))
        if target == "model" or (
            target == "model_or_predictions"
            and any(evaluation_role(item) == "model" for item in task.inputs)
        ):
            result.add(task.id)
    return result


def checkpoint_selection_id(training_task: str) -> str:
    return training_task[:107] + "_checkpoint_selection"


def checkpoint_selection_validation(selection: ExperimentTask) -> PlanInput | None:
    inputs = [item for item in selection.inputs if evaluation_role(item) == "dataset"]
    return inputs[0] if len(inputs) == 1 else None


def with_checkpoint_selection(
    plan: ExperimentContext,
    *,
    preserved_tasks: frozenset[str] = frozenset(),
    ready_selections: frozenset[str] = frozenset(),
) -> ExperimentContext:
    """Give each pair of post-training tests an Eval-owned selection dependency."""
    stages = {
        stage.id: stage.kind
        for stage in plan.stages
        if stage.enabled and not stage.placeholder
    }
    original = {task.id: task for task in plan.tasks}
    updated = original.copy()
    for train in plan.tasks:
        if stages.get(train.stage_id) != "train":
            continue
        validation = [
            item for item in train.inputs if item.name in _TRAINING_VALIDATION_INPUTS
        ]
        if len(validation) != 1:
            continue
        candidates = [
            task
            for task in plan.tasks
            if stages.get(task.stage_id) == "eval"
            and task.kind == "model_eval"
            and any(
                item.task_id == train.id
                and evaluation_role(item) == "model"
                and item.output_name in _POST_TRAIN_MODEL_OUTPUTS
                for item in task.inputs
            )
        ]
        datasets = {_evaluation_dataset_bindings(task) for task in candidates}
        candidate_ids = {task.id for task in candidates}
        stage_ids = {task.stage_id for task in candidates}
        [val] = validation
        binding = (val.resource_id, val.task_id, val.output_name)
        selection_id = checkpoint_selection_id(train.id)
        if (
            len(stage_ids) != 1
            or len(datasets) < 2
            or any(not data or binding in data for data in datasets)
            or (
                candidate_ids & preserved_tasks and selection_id not in ready_selections
            )
            or any(
                item.task_id in candidate_ids
                for task in candidates
                for item in task.inputs
            )
        ):
            continue
        [stage_id] = stage_ids
        if any(
            task.stage_id == stage_id
            and task.kind in {"model_eval", "checkpoint_eval", "analysis"}
            and binding in _evaluation_dataset_bindings(task)
            and any(item.task_id == train.id for item in task.inputs)
            for task in plan.tasks
        ):
            continue
        outputs = {output.name for output in train.outputs if output.kind == "model"}
        source = next(
            (
                name
                for name in ("checkpoints", "checkpoint", "final_model")
                if name in outputs
            ),
            None,
        )
        if selection_id in updated or source is None:
            continue
        if any(
            task.id not in candidate_ids
            and any(
                item.task_id == train.id and item.output_name == "best_model"
                for item in task.inputs
            )
            for task in plan.tasks
        ):
            continue
        updated[train.id] = train.model_copy(
            update={
                "outputs": tuple(
                    output for output in train.outputs if output.name != "best_model"
                ),
            }
        )
        updated[selection_id] = ExperimentTask(
            id=selection_id,
            stage_id=stage_id,
            kind="analysis",
            name="Checkpoint 评测与选优",
            description=(
                "在已批准的训练验证集上评测各 checkpoint。"
                "训练成功且评测收齐后选优，并登记选中模型。"
                "独立测试使用选中的模型。"
            ),
            inputs=(
                PlanInput(
                    name="checkpoint_source",
                    evaluation_role="model",
                    task_id=train.id,
                    output_name=source,
                ),
                val.model_copy(update={"evaluation_role": "dataset"}),
            ),
            outputs=(
                PlanOutput(name="selected_model", kind="model"),
                PlanOutput(name="selection_report", kind="report"),
            ),
        )
        for candidate in candidates:
            current = updated[candidate.id]
            updated[candidate.id] = current.model_copy(
                update={
                    "inputs": tuple(
                        item.model_copy(
                            update={
                                "task_id": selection_id,
                                "output_name": "selected_model",
                            }
                        )
                        if item.task_id == train.id
                        and evaluation_role(item) == "model"
                        and item.output_name in _POST_TRAIN_MODEL_OUTPUTS
                        else item
                        for item in current.inputs
                    ),
                }
            )
    if updated == original:
        return plan
    return ExperimentContext.model_validate(
        {**plan.model_dump(), "tasks": tuple(updated.values())}
    )


def checkpoint_eval_tasks(
    project: ProjectView, policy: PreparationPolicy | None
) -> dict[str, str]:
    """Bind checkpoint evaluations and combined scoring/selection tasks."""
    if policy is None:
        return {}
    model_tasks = model_evaluation_tasks(project, policy)
    train_stages = {
        stage.id
        for stage in project.plan.stages
        if stage.kind == "train" and stage.enabled
    }
    trainers = {
        task.id: task for task in project.plan.tasks if task.stage_id in train_stages
    }
    eval_stages = {
        stage.id
        for stage in project.plan.stages
        if stage.kind == "eval" and stage.enabled and not stage.placeholder
    }
    validations = {
        task_id: frozenset(
            (item.resource_id, item.task_id, item.output_name)
            for item in task.inputs
            if item.name in _TRAINING_VALIDATION_INPUTS
        )
        for task_id, task in trainers.items()
    }
    groups: dict[tuple[str, str], list[ExperimentTask]] = {}
    for task in project.plan.tasks:
        if task.id in model_tasks:
            upstream = {
                item.task_id
                for item in task.inputs
                if item.task_id in trainers and evaluation_role(item) == "model"
            }
        elif (
            task.stage_id in eval_stages
            and task.kind == "analysis"
            and task.report_output is not None
            and sum(output.kind == "model" for output in task.outputs) == 1
        ):
            # Some approved plans combine checkpoint inference, ranking and
            # delivery of the selected model in one analysis task.
            dataset = _evaluation_dataset_bindings(task)
            upstream = {
                item.task_id
                for item in task.inputs
                if item.task_id in trainers
                and (
                    item.output_name in _CHECKPOINT_OUTPUTS
                    or (
                        item.name == "checkpoint_source"
                        and task.id == checkpoint_selection_id(item.task_id)
                    )
                )
                and any(
                    output.kind == "model" and output.name == item.output_name
                    for output in trainers[item.task_id].outputs
                )
                and dataset
                and dataset == validations[item.task_id]
            }
        else:
            continue
        if len(upstream) == 1:
            [training_task] = upstream
            train_inputs = {
                (item.resource_id, item.task_id, item.output_name)
                for item in trainers[training_task].inputs
            }
            dataset = _evaluation_dataset_bindings(task)
            # Held-out tests must not become per-checkpoint validation Watches.
            if train_inputs and dataset and not dataset.issubset(train_inputs):
                continue
            groups.setdefault((training_task, task.stage_id), []).append(task)
    bindings = {}
    for (training_task, _), candidates in groups.items():
        candidate_ids = {task.id for task in candidates}
        candidates = [
            task
            for task in candidates
            if not any(item.task_id in candidate_ids for item in task.inputs)
        ]
        datasets = {_evaluation_dataset_bindings(task) for task in candidates}
        if len(datasets) > 1:
            validation = validations[training_task]
            if validation and validation in datasets:
                candidates = [
                    task
                    for task in candidates
                    if _evaluation_dataset_bindings(task) == validation
                ]
        bindings.update((task.id, training_task) for task in candidates)
    return bindings


def _evaluation_dataset_bindings(
    task: ExperimentTask,
) -> frozenset[tuple[str | None, str | None, str | None]]:
    return frozenset(
        (item.resource_id, item.task_id, item.output_name)
        for item in task.inputs
        if evaluation_role(item) == "dataset"
    )


def has_checkpoint_eval_stage(
    project: ProjectView,
    policy: PreparationPolicy | None,
    training_task: str,
    stage: str,
) -> bool:
    """Allow candidate tasks to share one Watch when they share dataset inputs."""
    bindings = checkpoint_eval_tasks(project, policy)
    datasets = {
        _evaluation_dataset_bindings(task)
        for task in project.plan.tasks
        if task.stage_id == stage and bindings.get(task.id) == training_task
    }
    return len(datasets) == 1


def checkpoint_eval_stage_id(
    project: ProjectView,
    policy: PreparationPolicy | None,
    training_task: str,
    node_id: str,
) -> str | None:
    if has_checkpoint_eval_stage(project, policy, training_task, node_id):
        return node_id
    bindings = checkpoint_eval_tasks(project, policy)
    if bindings.get(node_id) != training_task:
        return None
    task = next(task for task in project.plan.tasks if task.id == node_id)
    if any(
        stage.id == task.stage_id and stage.enabled for stage in project.plan.stages
    ):
        return task.stage_id
    return None


def checkpoint_comparison_task(
    project: ProjectView,
    bindings: dict[str, str],
    stage_id: str,
    training_task: str,
) -> ExperimentTask | None:
    stage_evals = {
        task.id
        for task in project.plan.tasks
        if task.stage_id == stage_id and bindings.get(task.id) == training_task
    }
    evaluation_tasks = {
        task.id
        for task in project.plan.tasks
        if task.kind in {"model_eval", "checkpoint_eval"}
    }
    candidates = []
    for task in project.plan.tasks:
        if (
            task.stage_id != stage_id
            or task.kind != "analysis"
            or task.report_output is None
        ):
            continue
        inputs = {item.task_id for item in task.inputs} & (
            stage_evals | evaluation_tasks
        )
        if (inputs and inputs <= stage_evals) or (
            not inputs and task.id in stage_evals
        ):
            candidates.append(task)
    return candidates[0] if len(candidates) == 1 else None


def checkpoint_evaluation_task(
    project: ProjectView,
    bindings: dict[str, str],
    stage_id: str,
    training_task: str,
    *,
    node_id: str | None = None,
    sample_data: str | None = None,
) -> ExperimentTask | None:
    candidates = [
        task
        for task in project.plan.tasks
        if task.stage_id == stage_id and bindings.get(task.id) == training_task
    ]
    if node_id is not None:
        selected = next((task for task in candidates if task.id == node_id), None)
        if selected is not None:
            candidates = [selected]
        elif any(task.id == node_id for task in project.plan.tasks):
            return None
    if sample_data is not None:
        sample_data = evaluation_dataset_path(sample_data)
        if sample_data is None:
            return None
        resources = {
            resource.id: resource.reference for resource in project.plan.resources
        }
        candidates = [
            task
            for task in candidates
            if any(
                evaluation_role(item) == "dataset"
                and (
                    # Task outputs are resolved against verified executions by
                    # Runtime; a static plan has no path for them yet.
                    item.task_id is not None
                    or (
                        (path := resources.get(item.resource_id or ""))
                        and path.startswith("/")
                        and to_storage_api_path(path)
                        == to_storage_api_path(sample_data)
                    )
                )
                for item in task.inputs
            )
        ]
    return candidates[0] if len(candidates) == 1 else None


def evaluation_dataset_path(sample_data: str) -> str | None:
    source = evaluation_sample_source(sample_envelope(sample_data))
    if not isinstance(source, str):
        return None
    if source.startswith("file:///"):
        source = unquote(urlsplit(source).path)
    return source if source.startswith("/") else None


def inference_paths(pipeline: PipelineRun | None) -> tuple[str, str] | None:
    if pipeline is None:
        return None
    inference = pipeline.definition.get("inference")
    model = inference.get("model_path") if isinstance(inference, dict) else None
    dataset = pipeline.definition.get("input_path")
    if isinstance(model, str) and isinstance(dataset, str):
        return model, dataset
    return None


def checkpoint_watch_task(
    project: ProjectView, policy: PreparationPolicy | None, watch: dict
) -> ExperimentTask | None:
    node = watch["config"]["node_id"]
    named = next((task for task in project.plan.tasks if task.id == node), None)
    return checkpoint_evaluation_task(
        project,
        checkpoint_eval_tasks(project, policy),
        named.stage_id if named else node,
        watch["training_node"],
        node_id=node,
        sample_data=watch["config"].get("sample_data"),
    )


def verified_input_path(item: PlanInput, outputs: dict) -> str | None:
    value = outputs.get(item.output_name)
    if not isinstance(value, str) or not value:
        return None
    if evaluation_role(item) == "model" and item.output_name != "lora_adapter":
        selected = outputs.get("selected_checkpoint")
        if isinstance(selected, str) and selected:
            try:
                root = PurePosixPath(to_storage_api_path(value))
                checkpoint = PurePosixPath(to_storage_api_path(selected))
            except StoragePathError:
                return value
            if root in checkpoint.parents:
                return selected
    return value


def validate_evaluation_inputs(
    project: ProjectView,
    task: ExperimentTask,
    rows: list,
    model: str,
    dataset: str,
    *,
    require_bindings: bool = False,
) -> None:
    if require_bindings:
        roles = {evaluation_role(item) for item in task.inputs}
        if not {"model", "dataset"}.issubset(roles):
            raise ValueError("Model evaluation requires both model and dataset inputs")
    resources = {item.id: item.reference for item in project.plan.resources}
    outputs = {
        row.get("id"): row.get("verified_outputs")
        for row in rows
        if isinstance(row, dict)
    }
    for item in task.inputs:
        if evaluation_role(item) == "model":
            actual = model
        elif evaluation_role(item) == "dataset":
            actual = dataset
        else:
            continue
        expected = resources.get(item.resource_id) if item.resource_id else None
        if item.task_id:
            verified = outputs.get(item.task_id)
            expected = (
                verified_input_path(item, verified)
                if isinstance(verified, dict)
                else None
            )
            declared = (
                verified.get(item.output_name) if isinstance(verified, dict) else None
            )
            if (
                isinstance(declared, str)
                and declared.startswith("/")
                and actual.startswith("/")
                and (to_storage_api_path(actual) == to_storage_api_path(declared))
            ):
                continue
            if not isinstance(expected, str) or not expected:
                raise ValueError(
                    f"Verify {item.task_id}.{item.output_name} in workflowPLAN before "
                    f"submitting {task.id}"
                )
        if require_bindings and not expected:
            raise ValueError(f"{task.id} has no verified binding for {item.name}")
        if (
            expected
            and actual != expected
            and (
                not actual.startswith("/")
                or not expected.startswith("/")
                or to_storage_api_path(actual) != to_storage_api_path(expected)
            )
        ):
            raise ValueError(f"{task.id} requires {item.name} at {expected}")


def checkpoint_test_execution(
    project: ProjectView,
    task: ExperimentTask,
    run: ExperimentExecutionView,
    training_runs: set[str],
    inputs: list,
    attempts: list[dict],
) -> ExperimentExecutionView | None:
    """Project a native independent test onto the approved Eval attempt."""
    if len(task.outputs) != 1 or task.outputs[0].kind not in {
        "evaluation",
        "trajectory",
    }:
        return None
    candidates = []
    for row in attempts:
        if (
            row["kind"] != "test"
            or row["node"] != task.id
            or row["training_run"] not in training_runs
            or row["attempt"] != (run.plan_attempt or 1)
        ):
            continue
        config = row["config"]
        model, sample_data = config.get("model_path"), config.get("sample_data")
        if not isinstance(model, str) or not isinstance(sample_data, str):
            continue
        try:
            data = evaluation_dataset_path(sample_data)
            if not data:
                continue
            validate_evaluation_inputs(
                project, task, inputs, model, data, require_bindings=True
            )
        except ValueError:
            continue
        candidates.append(row)
    if len(candidates) != 1:
        return None
    [row] = candidates
    platform_ids = {str(row["receipt"].get("task_id") or "")}
    while can_repair_evaluation(row):
        repair = next(
            (
                other
                for other in attempts
                if other["kind"] == "test"
                and other["node"] == row["node"]
                and other["training_run"] == row["training_run"]
                and other["checkpoint"] == row["checkpoint"]
                and other["attempt"] == row["attempt"] + 1
                and other["config"] == {**row["config"], "attempt": other["attempt"]}
            ),
            None,
        )
        if repair is None or not repair["receipt"].get("task_id"):
            break
        row = repair
        platform_ids.add(str(row["receipt"]["task_id"]))
    receipt, config = row["receipt"], row["config"]
    task_id = str(receipt.get("task_id") or "")
    run_id = receipt.get("run_id")
    if not task_id.isascii() or not task_id.isdecimal() or type(run_id) is not int:
        return None
    if run.platform_task_id and run.platform_task_id not in platform_ids:
        return None
    bound = run.with_platform_binding(task_id, (task_id,))
    phase = receipt.get("phase")
    if phase == "failed":
        state = "failed"
        reason = "平台评测失败，请查看本次评测的执行回执。"
    elif phase == "submitted":
        state, reason = "waiting_platform", None
    else:
        state, reason = "waiting_analysis", "等待平台评测结果及报告校验。"
    updates: JsonObject = {
        "platform_task_id": task_id,
        "state": state,
        "waiting_reason": reason,
    }
    report_root = f"/evaluations/reports/run-{run_id}"
    report = f"{report_root}/report.html"
    metrics = f"{report_root}/metrics.json"
    predictions = receipt.get("predictions_path")
    sample_digest = receipt.get("expected_sample_ids_sha256")
    identity = {
        "run_id": run_id,
        "training_run": row["training_run"],
        "stage": task.id,
        "step": row["step"],
        "checkpoint": row["checkpoint"],
        "model_path": config["model_path"],
    }
    if (
        phase == "report_ready"
        and row["status"] == "completed"
        and receipt.get("verified_execution") == identity
        and isinstance(sample_digest, str)
        and len(sample_digest) == 64
        and receipt.get("verified_sample_ids_sha256") == sample_digest
        and receipt.get("report_path") == report
        and receipt.get("metrics_path") == metrics
        and isinstance(receipt.get("report_browser_validation"), dict)
        and bool(receipt["report_browser_validation"])
        and isinstance(predictions, str)
        and ".." not in PurePosixPath(predictions).parts
        and PurePosixPath(predictions).is_relative_to(
            f"/workspace/evaluations/output/runs/{run_id}"
        )
    ):
        updates.update(
            state="succeeded",
            execution_outputs={
                task.outputs[0].name: predictions
                if task.outputs[0].kind == "trajectory"
                else from_storage_api_path(metrics)
            },
            report_state="ready",
            report_uri=from_storage_api_path(report),
            waiting_reason=None,
        )
    return bound.model_copy(update=updates)


def requires_lora_merge(task: ExperimentTask) -> bool:
    return any(
        evaluation_role(item) == "model" and item.output_name == "lora_adapter"
        for item in task.inputs
    )


def planned_lora_bases(project: ProjectView, task: ExperimentTask) -> frozenset[str]:
    upstream = {
        item.task_id for item in task.inputs if evaluation_role(item) == "model"
    }
    train_stages = {stage.id for stage in project.plan.stages if stage.kind == "train"}
    base_resources = {
        item.resource_id for item in task.inputs if item.name == "base_model"
    }
    for train in project.plan.tasks:
        if train.id in upstream and train.stage_id in train_stages:
            base_resources.update(
                item.resource_id
                for item in train.inputs
                if item.name in {"model", "base_model"}
            )
    return frozenset(
        to_storage_api_path(resource.storage_path)
        for resource in project.plan.resources
        if resource.id in base_resources and resource.storage_path
    )


def submission_paths(
    tool_name: str | None, args: JsonObject, pipelines: dict[str, PipelineRun]
) -> tuple[str, str]:
    if tool_name == "df_submit_evaluation":
        if args.get("operation") == "inference":
            model, data = args.get("model_path"), args.get("input_path")
            if isinstance(model, str) and isinstance(data, str):
                return model, data
        if args.get("operation") == "resume":
            paths = inference_paths(pipelines.get(str(args.get("resume_run_id"))))
            data = args.get("input_path")
            if (
                paths
                and isinstance(data, str)
                and to_storage_api_path(data) == to_storage_api_path(paths[1])
            ):
                return paths
    raise ValueError(
        "This plan task requires df_submit_evaluation(operation='inference') "
        "with the planned model and dataset, or resume of that inference run"
    )


def check_inference_receipt(
    run: ExperimentExecutionView,
    receipts: dict[str, PipelineRun],
    *,
    sdk_receipts: Mapping[str, tuple[str, str] | None] | None = None,
    require_receipt: bool = False,
) -> ExperimentExecutionView:
    legacy_wait = (
        run.state == "needs_input" and run.waiting_reason == MISSING_INFERENCE_RECEIPT
    )
    if run.state in {"failed", "cancelled"} or (
        run.state == "needs_input" and not legacy_wait
    ):
        return run
    task_id = run.platform_task_id
    receipt = receipts.get(task_id) if task_id else None
    if inference_paths(receipt) or (
        task_id and sdk_receipts and sdk_receipts.get(task_id)
    ):
        if run.state == "waiting_receipt" or legacy_wait:
            return run.model_copy(
                update={"state": "waiting_analysis", "waiting_reason": None}
            )
        return run
    archived = receipt is not None or bool(
        task_id and sdk_receipts and task_id in sdk_receipts
    )
    if not (
        require_receipt
        or archived
        or legacy_wait
        or run.state in {"succeeded", "waiting_receipt"}
    ):
        return run
    waiting = bool(task_id) and not archived
    reason = (
        _WAITING_INFERENCE_RECEIPT
        if waiting
        else _INVALID_INFERENCE_RECEIPT
        if archived
        else MISSING_INFERENCE_RECEIPT
    )
    return run.model_copy(
        update={
            "state": "waiting_receipt" if waiting else "needs_input",
            "report_state": "not_started",
            "report_uri": None,
            "artifacts": (),
            "waiting_reason": reason,
        }
    )


def sdk_inference_paths(
    workflow: JsonObject,
    *,
    require_lora_merge: bool = False,
    expected_lora_bases: frozenset[str] = frozenset(),
) -> tuple[str, str] | None:
    """Recognize the frozen inference topology emitted by the SDK evaluation helper."""
    matches = _sdk_inference_matches(
        workflow,
        require_lora_merge=require_lora_merge,
        expected_lora_bases=expected_lora_bases,
    )
    paths = {(match.model, match.dataset) for match in matches}
    return next(iter(paths)) if len(paths) == 1 else None


class SDKInferenceNode(NamedTuple):
    node_code: str
    model: str
    dataset: str
    output_dir: str | None


def sdk_evaluation_node(workflow: JsonObject) -> SDKInferenceNode | None:
    matches = _sdk_inference_matches(workflow)
    if len(matches) != 1:
        return None
    match = next(iter(matches))
    output = match.output_dir
    try:
        output = from_storage_api_path(output) if output and "$" not in output else None
    except StoragePathError:
        output = None
    return match._replace(output_dir=output)


def _sdk_inference_matches(
    workflow: JsonObject,
    *,
    require_lora_merge: bool = False,
    expected_lora_bases: frozenset[str] = frozenset(),
) -> set[SDKInferenceNode]:
    nodes = workflow.get("nodes")
    edges = workflow.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return set()
    graph_nodes = {
        key: (node_id(node), config)
        for node in nodes
        if isinstance(node, dict)
        and isinstance(key := node.get("id"), str)
        and isinstance(config := node.get("data"), dict)
    }
    data = {identity: config for identity, (_, config) in graph_nodes.items()}
    if len(data) != len(nodes):
        return set()

    def sources(node: object, port: str) -> list[tuple[object, object]]:
        return [
            (edge.get("source"), edge.get("sourceHandle"))
            for edge in edges
            if isinstance(edge, dict)
            and edge.get("target") == node
            and edge.get("targetHandle") == port
        ]

    def sourced_model(
        connection: tuple[object, object], *, allow_merge: bool
    ) -> str | None:
        node, port = connection
        if not isinstance(node, str) or node not in data:
            return None
        source = data[node]
        config = source.get("config")
        if not isinstance(config, dict):
            return None
        node_type = source.get("nodeType")
        if (
            node_type == "ModelMergeLoraNode"
            and allow_merge
            and port == "merged_model_path"
        ):
            if sources(node, "lora_path") or sources(node, "output_path"):
                return None
            adapter, output = config.get("lora_path"), config.get("output_path")
            if not isinstance(adapter, str) or not isinstance(output, str):
                return None
            base = model_input(node, config, allow_merge=False)
            if base is None:
                return None
            adapter_path, output_path = (
                to_storage_api_path(adapter),
                to_storage_api_path(output),
            )
            base_path = to_storage_api_path(base) if base.startswith("/") else None
            if (
                output_path in {adapter_path, base_path}
                or expected_lora_bases
                and expected_lora_bases != {base_path}
            ):
                return None
            return adapter
        if not allow_merge or not require_lora_merge:
            field = {
                "CloneAndCacheModel": "model",
                "DownloadAndCacheModel": "modelname",
            }.get(str(node_type))
            if field and port == "model_path" and not sources(node, field):
                value = config.get(field)
                if isinstance(value, str) and value:
                    return value
        return None

    def model_input(node: object, config: dict, *, allow_merge: bool) -> str | None:
        literal = config.get("model_path")
        connections = sources(node, "model_path")
        if not connections:
            if (
                isinstance(literal, str)
                and literal
                and not (allow_merge and require_lora_merge)
            ):
                return literal
        elif len(connections) == 1 and literal in (None, ""):
            return sourced_model(connections[0], allow_merge=allow_merge)
        return None

    matches: set[SDKInferenceNode] = set()
    for edge in edges:
        if not isinstance(edge, dict) or (
            edge.get("sourceHandle"),
            edge.get("targetHandle"),
        ) != ("endpoint", "param"):
            continue
        serving, scoring = (
            data.get(str(edge.get("source"))),
            data.get(str(edge.get("target"))),
        )
        if not isinstance(serving, dict) or not isinstance(scoring, dict):
            continue
        serving_config, scoring_config = serving.get("config"), scoring.get("config")
        if (
            serving.get("nodeType") != "VLLMInference"
            or scoring.get("nodeType") != "CustomCommandCPUNode"
            or not isinstance(serving_config, dict)
            or not isinstance(scoring_config, dict)
            or scoring_config.get("param") not in (None, "")
            or sources(edge.get("target"), "param")
            != [(edge.get("source"), "endpoint")]
        ):
            continue
        command = scoring_config.get("command")
        if not isinstance(command, str):
            continue
        try:
            arguments = shlex.split(command)
        except ValueError:
            continue
        if (
            len(arguments) < 4
            or len(arguments) % 2
            or not PurePosixPath(arguments[0]).name.startswith("python")
            or PurePosixPath(arguments[1]).name != "evaluate_inference.py"
        ):
            continue
        flags = dict(zip(arguments[2::2], arguments[3::2], strict=True))
        model, dataset = flags.get("--model-reference"), flags.get("--dataset-path")
        if (
            len(flags) != (len(arguments) - 2) // 2
            or not model
            or not dataset
            or flags.get("--endpoint") != "$param"
        ):
            continue
        try:
            actual_model = model_input(
                edge.get("source"), serving_config, allow_merge=True
            )
            if actual_model is None:
                continue
            if model.startswith("/") and actual_model.startswith("/"):
                same = to_storage_api_path(model) == to_storage_api_path(actual_model)
            else:
                same = model == actual_model
            to_storage_api_path(dataset)
        except StoragePathError:
            continue
        if same:
            matches.add(
                SDKInferenceNode(
                    graph_nodes[str(edge.get("target"))][0],
                    model,
                    dataset,
                    flags.get("--output-dir"),
                )
            )
    return matches
