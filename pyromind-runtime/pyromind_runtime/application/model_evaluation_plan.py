"""Match planned model evaluations to their frozen inputs and Studio receipts."""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import NamedTuple
from urllib.parse import unquote, urlsplit

from pyromind_common.platform.evaluation_dataset_loader import evaluation_sample_source
from pyromind_common.platform.evaluation_jobs import (
    can_repair_evaluation,
    matches_evaluation_retry,
    sample_envelope,
)
from pyromind_common.tools.utils.training_source import node_id
from pyromind_runtime.application.model_artifact_bindings import model_copy_binding
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    ExperimentStage,
    ExperimentTask,
    PlanEdge,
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


_MODEL_INPUTS = {
    "model",
    "merged_model",
    "checkpoint",
    "lora_adapter",
    "selected_model",
    "candidate_model",
    "best_model",
    "final_model",
}
_TRAINING_VALIDATION_INPUTS = {
    "dev",
    "dev_data",
    "dev_dataset",
    "validation",
    "val",
    "training_validation",
    "validation_data",
    "validation_dataset",
    "val_data",
    "val_dataset",
}
TRAINING_SPLIT_INPUTS = {
    **dict.fromkeys(
        (
            "dataset",
            "train",
            "train_data",
            "train_dataset",
            "training_data",
            "training_dataset",
        ),
        "train",
    ),
    **dict.fromkeys(_TRAINING_VALIDATION_INPUTS, "val"),
    **dict.fromkeys(("test", "test_data", "test_dataset"), "test"),
}
_CHECKPOINT_OUTPUTS = (
    "checkpoints",
    "checkpoint",
    "checkpoint_dir",
    "checkpoint_directory",
)
CHECKPOINT_COLLECTIONS = frozenset(_CHECKPOINT_OUTPUTS) - {"checkpoint"}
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


def validate_evaluation_task_bindings(
    tasks: tuple[ExperimentTask, ...],
    *,
    known_tasks: tuple[ExperimentTask, ...] | None = None,
) -> None:
    producers = {task.id: task for task in known_tasks or tasks}
    for task in tasks:
        if task.kind not in {"model_eval", "checkpoint_eval"}:
            continue
        for item in task.inputs:
            if evaluation_role(item) != "model" or item.task_id not in producers:
                continue
            output = next(
                (
                    output
                    for output in producers[item.task_id].outputs
                    if output.name == item.output_name
                ),
                None,
            )
            if (
                output is not None
                and output.kind is not None
                and output.kind != "model"
            ):
                raise ValueError(
                    f"{task.id} model input references "
                    f"{item.task_id}.{item.output_name} "
                    f"of kind {output.kind}; bind a model output, and keep evaluation "
                    "reports as evidence for an analysis task."
                )
        for role in ("model", "dataset"):
            bindings = {
                (item.resource_id, item.task_id, item.output_name)
                for item in task.inputs
                if evaluation_role(item) == role
            }
            if len(bindings) > 1:
                raise ValueError(
                    f"{task.id} has multiple {role} inputs. Each evaluation task "
                    "must evaluate one model on one dataset. Use separate tasks "
                    "for validation selection and independent testing, and an "
                    "analysis task to compare existing evaluation reports."
                )


def model_evaluation_tasks(
    project: ProjectView, policy: PreparationPolicy | None
) -> set[str]:
    return _model_evaluation_tasks(project.plan, policy)


def _model_evaluation_tasks(
    plan: ExperimentContext, policy: PreparationPolicy | None
) -> set[str]:
    if policy is None:
        return set()
    targets = {
        (node.id, task.id): task.evaluation_target
        for node in policy.workflow_nodes
        for task in node.tasks
        if task.evaluation_target
    }
    stages = {stage.id: stage.kind for stage in plan.stages}
    result = set()
    for task in plan.tasks:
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


def _binding(item: PlanInput) -> tuple[str | None, str | None, str | None]:
    return item.resource_id, item.task_id, item.output_name


def dataset_output_split(plan: ExperimentContext, item: PlanInput) -> str | None:
    if not item.task_id:
        return None
    for task in plan.tasks:
        if task.id != item.task_id or not any(
            s.id == task.stage_id and s.kind == "dataset" for s in plan.stages
        ):
            continue
        for output in task.outputs:
            if output.name != item.output_name:
                continue
            if output.training_split:
                return output.training_split
            if output.kind == "dataset":
                return {
                    "train_messages": "train",
                    "validation_messages": "val",
                    "val_messages": "val",
                    "test_messages": "test",
                }.get(output.name)
    return None


def _training_split(plan: ExperimentContext, item: PlanInput) -> str | None:
    supplied = dataset_output_split(plan, item)
    requested = item.training_split or TRAINING_SPLIT_INPUTS.get(item.name)
    if supplied and requested and requested != supplied:
        raise ValueError(
            f"Dataset output {item.task_id}.{item.output_name} supplies {supplied}, "
            f"but input {item.name} requires {requested}. Review the split binding."
        )
    return supplied or requested or TRAINING_SPLIT_INPUTS.get(item.output_name or "")


def checkpoint_training_validation(
    plan: ExperimentContext, train: ExperimentTask
) -> PlanInput | None:
    """Resolve an explicit validation input without guessing from Eval datasets."""
    resources = {r.id: r.storage_path for r in plan.resources}
    splits = {
        role: from_storage_api_path(path)
        for role, path in (
            train.training_data.splits if train.training_data else {}
        ).items()
    }
    inputs = [
        item
        for item in train.inputs
        if _training_split(plan, item) == "val"
        or ("val" in splits and resources.get(item.resource_id or "") == splits["val"])
    ]
    if len(inputs) != 1:
        return None
    [validation] = inputs
    path = resources.get(validation.resource_id or "")
    if evaluation_role(validation) == "model" or (validation.resource_id and not path):
        return None
    if path and (
        path != splits.get("val", path)
        or path in (splits.get("train"), splits.get("test"))
    ):
        return None
    if any(
        item != validation
        and (
            _binding(item) == _binding(validation)
            or (path and resources.get(item.resource_id or "") == path)
        )
        for item in train.inputs
    ):
        return None
    return validation


def training_dataset_inputs(
    plan: ExperimentContext, train: ExperimentTask, *, reviewing: bool = False
) -> dict[str, PlanInput]:
    """Bind declared Dataset exports, inferring only an unambiguous training file."""
    spec = train.training_data
    if spec is None:
        return {}
    stages = {stage.id: stage.kind for stage in plan.stages}
    exports = {
        (task.id, output.name): output.kind
        for task in plan.tasks
        if stages.get(task.stage_id) == "dataset"
        for output in task.outputs
        if output.kind in (None, "dataset")
    }
    held_out = {
        _binding(item)
        for task in plan.tasks
        if stages.get(task.stage_id) == "eval"
        for item in task.inputs
        if evaluation_role(item) == "dataset"
    } | {
        _binding(item)
        for item in train.inputs
        if _training_split(plan, item) in ("val", "test")
    }
    bound: dict[str, PlanInput] = {}
    candidates: list[PlanInput] = []
    for item in train.inputs:
        key = (item.task_id or "", item.output_name or "")
        if key not in exports:
            continue
        split = _training_split(plan, item)
        if split in (None, "train") and _binding(item) in held_out:
            continue
        if split and split in spec.splits:
            if split in bound and (
                reviewing or _binding(bound[split]) != _binding(item)
            ):
                raise ValueError(f"{train.id}: multiple Dataset inputs for {split}")
            bound[split] = item
        elif not split and exports[key] == "dataset" and evaluation_role(item) is None:
            candidates.append(item)
    if not candidates and not reviewing:
        return bound

    # A directly bound file already has a reviewed source. Never substitute
    # an unrelated export just because it is the only remaining Dataset input.
    resources = {item.resource_id for item in train.inputs}
    roots = [
        PurePosixPath(resource.storage_path)
        for resource in plan.resources
        if resource.id in resources and resource.storage_path
    ]
    missing = {
        split
        for split, path in spec.splits.items()
        if split not in bound
        and not any(
            PurePosixPath(from_storage_api_path(path)).is_relative_to(root)
            for root in roots
        )
    }
    if missing == {"train"} and len(candidates) == 1:
        bound["train"] = candidates[0]
    elif missing and reviewing:
        raise ValueError(
            f"Training files for {train.id} must belong to its input resources "
            "or declared Dataset outputs. Specify training_split "
            f"({', '.join(sorted(missing))}) on the corresponding inputs."
        )
    return bound


def validate_frozen_validation(plan: ExperimentContext, train: ExperimentTask) -> None:
    """Prevent a completed export from silently binding new training to old Eval."""
    validation = checkpoint_training_validation(plan, train)
    for task in plan.tasks:
        if not any(
            item.task_id == train.id and item.output_name in _CHECKPOINT_OUTPUTS
            for item in task.inputs
        ) or task.kind not in {"checkpoint_eval", "model_eval"}:
            continue
        data = checkpoint_selection_validation(task)
        if (
            validation is None
            or data is None
            or train.training_data is None
            or "val" not in train.training_data.splits
            or _binding(validation) != _binding(data)
        ):
            raise ValueError(
                f"{task.id}: bind checkpoint selection and Train to the same "
                "reviewed validation resource or Dataset output "
                "(training_data.splits.val)"
            )


def checkpoint_validation_source(
    plan: ExperimentContext, train: ExperimentTask, selection: ExperimentTask
) -> ExperimentTask | None:
    validation = checkpoint_training_validation(plan, train)
    data = checkpoint_selection_validation(selection)
    if validation is None or data is None or not validation.task_id:
        return None
    producer = next(
        (task for task in plan.tasks if task.id == validation.task_id), None
    )
    if producer is None or not any(
        stage.id == producer.stage_id and stage.kind == "dataset" and stage.enabled
        for stage in plan.stages
    ):
        return None
    if not any(
        output.name == validation.output_name and output.kind == "dataset"
        for output in producer.outputs
    ):
        return None
    sources = [
        item
        for item in producer.inputs
        if item.name in _TRAINING_VALIDATION_INPUTS | {"fixed_dev", "fixed_validation"}
    ]
    if len(sources) != 1 or _binding(sources[0]) != _binding(data):
        return None
    paths = {resource.id: resource.storage_path for resource in plan.resources}
    path = paths.get(data.resource_id or "")
    if any(
        item != sources[0]
        and (
            _binding(item) == _binding(data)
            or (path and paths.get(item.resource_id or "") == path)
        )
        for item in producer.inputs
    ):
        return None
    return producer


def _selection_training(
    plan: ExperimentContext, task: ExperimentTask
) -> ExperimentTask | None:
    if task.report_output is None or sum(o.kind == "model" for o in task.outputs) != 1:
        return None
    models = [item for item in task.inputs if evaluation_role(item) == "model"]
    dataset = checkpoint_selection_validation(task)
    if len(models) != 1 or dataset is None:
        return None
    [model] = models
    stages = {
        stage.id: stage.kind
        for stage in plan.stages
        if stage.enabled and not stage.placeholder
    }
    train = next((t for t in plan.tasks if t.id == model.task_id), None)
    if (
        train is None
        or stages.get(train.stage_id) != "train"
        or stages.get(task.stage_id) != "eval"
        or not any(
            out.kind == "model" and out.name == model.output_name
            for out in train.outputs
        )
    ):
        return None
    validation = checkpoint_training_validation(plan, train)
    return train if validation and _binding(validation) == _binding(dataset) else None


def frozen_checkpoint_training(
    project: ProjectView, task: ExperimentTask
) -> ExperimentTask | None:
    """Identify an approved Studio selection by its Train and validation bindings."""
    if project.reward_bundle is None or task.kind not in {
        "model_eval",
        "checkpoint_eval",
    }:
        return None
    return _selection_training(project.plan, task)


def uses_managed_checkpoint_eval(project: ProjectView) -> bool:
    """Keep approved Frozen Reward Studio plans on their original execution path."""
    return project.reward_bundle is None or any(
        task.kind == "analysis"
        and any(
            item.name == "checkpoint_source" and item.evaluation_role == "model"
            for item in task.inputs
        )
        and _selection_training(project.plan, task) is not None
        for task in project.plan.tasks
    )


def _checkpoint_source(train: ExperimentTask) -> str | None:
    outputs = {o.name for o in train.outputs if o.kind == "model"} - {"best_model"}
    for name in (*_CHECKPOINT_OUTPUTS, "final_model"):
        if name in outputs:
            return name
    return next(iter(outputs)) if len(outputs) == 1 else None


def _new_selection(
    train: ExperimentTask, stage_id: str, validation: PlanInput, source: str
) -> ExperimentTask:
    return ExperimentTask(
        id=checkpoint_selection_id(train.id),
        stage_id=stage_id,
        kind="analysis",
        name="Checkpoint 评测与选优",
        description=(
            "在已批准的训练验证集上评测各 checkpoint。"
            "训练成功且评测收齐后选优，并登记选中模型。"
        ),
        inputs=(
            PlanInput(
                name="checkpoint_source",
                evaluation_role="model",
                task_id=train.id,
                output_name=source,
            ),
            validation.model_copy(
                update={"name": "training_validation", "evaluation_role": "dataset"}
            ),
        ),
        outputs=(
            PlanOutput(name="selected_model", kind="model"),
            PlanOutput(name="selection_report", kind="report"),
        ),
    )


def _selection_model(selection: ExperimentTask) -> tuple[ExperimentTask, str] | None:
    models = [o.name for o in selection.outputs if o.kind == "model"]
    if len(models) == 1:
        return selection, models[0]
    if models or any(o.name == "selected_model" for o in selection.outputs):
        return None
    selected = PlanOutput(name="selected_model", kind="model")
    return selection.model_copy(
        update={"outputs": (*selection.outputs, selected)}
    ), selected.name


def _managed_selection(
    selection: ExperimentTask, train: ExperimentTask, validation: PlanInput
) -> ExperimentTask:
    models = [item for item in selection.inputs if evaluation_role(item) == "model"]
    dataset = checkpoint_selection_validation(selection)
    if len(models) != 1 or models[0].task_id != train.id or dataset is None:
        raise ValueError(
            f"Checkpoint Eval {selection.id} requires one Train model and one "
            "training_validation input"
        )
    [model] = models
    bindings = {
        model.name: model.model_copy(
            update={"name": "checkpoint_source", "evaluation_role": "model"}
        ),
        dataset.name: dataset.model_copy(
            update={"resource_id": validation.resource_id}
        ),
    }
    outputs = selection.outputs
    if selection.report_output is None:
        outputs += (PlanOutput(name="selection_report", kind="report"),)
    return selection.model_copy(
        update={
            "kind": "analysis",
            "inputs": tuple(bindings.get(item.name, item) for item in selection.inputs),
            "outputs": outputs,
        }
    )


def _bind_train_model(
    task: ExperimentTask, train_id: str, source: str
) -> ExperimentTask:
    if task.kind not in {"model_eval", "checkpoint_eval"}:
        return task
    inputs = tuple(
        item.model_copy(update={"evaluation_role": "model"})
        if item.task_id == train_id
        and item.output_name == source
        and evaluation_role(item) is None
        else item
        for item in task.inputs
    )
    return task if inputs == task.inputs else task.model_copy(update={"inputs": inputs})


def with_checkpoint_selection(
    plan: ExperimentContext,
    *,
    frozen_reward: bool = False,
    preserved_tasks: frozenset[str] = frozenset(),
    ready_selections: frozenset[str] = frozenset(),
) -> ExperimentContext:
    """Bind post-training tests to the model selected by the validation Watch."""
    active = {stage.id: stage.kind for stage in plan.stages if stage.enabled}
    eval_stages = [key for key, kind in active.items() if kind == "eval"]
    original = {task.id: task for task in plan.tasks}
    updated = original.copy()
    new_stage_sources: dict[str, None] = {}
    for train in plan.tasks:
        if active.get(train.stage_id) != "train":
            continue
        validation = checkpoint_training_validation(plan, train)
        source = _checkpoint_source(train)
        if validation is None or source is None:
            continue
        consumers = []
        for task in plan.tasks:
            if task.stage_id not in eval_stages or task.kind not in {
                "model_eval",
                "checkpoint_eval",
                "analysis",
            }:
                continue
            if frozen_reward:
                task = _bind_train_model(updated[task.id], train.id, source)
                updated[task.id] = task
            if any(
                item.task_id == train.id and evaluation_role(item) == "model"
                for item in task.inputs
            ):
                consumers.append(task)
        validation_refs = {_binding(validation)}
        if frozen_reward and validation.resource_id:
            paths = {r.id: r.storage_path for r in plan.resources}
            validation_refs.update(
                (key, None, None)
                for key, path in paths.items()
                if path == paths[validation.resource_id]
            )
        selections = [
            task
            for task in consumers
            if len(data := _evaluation_dataset_bindings(task)) == 1
            and data <= validation_refs
        ]
        if frozen_reward and len(selections) > 1:
            raise ValueError(
                f"Train {train.id} requires exactly one checkpoint Eval task "
                "for the fixed validation dataset"
            )
        tests = [
            task
            for task in consumers
            if task.kind in {"model_eval", "checkpoint_eval"} and task not in selections
        ]
        test_ids = {task.id for task in tests}
        selection_id = (
            selections[0].id if selections else checkpoint_selection_id(train.id)
        )
        if (
            len(selections) > 1
            or (selections and not tests and not frozen_reward)
            or (test_ids & preserved_tasks and selection_id not in ready_selections)
            or any(item.task_id in test_ids for item in train.inputs)
        ):
            continue
        if selections:
            [selection] = selections
            if any(item.task_id in test_ids for item in selection.inputs):
                if frozen_reward:
                    raise ValueError(
                        f"Checkpoint Eval {selection.id} cannot depend on test results"
                    )
                continue
            selected = _selection_model(selection)
            if frozen_reward and selected is None:
                raise ValueError(
                    f"Checkpoint Eval {selection.id} requires one selected model output"
                )
            if selected is None or (
                selection.id in preserved_tasks and selected[0] != selection
            ):
                continue
            selection, selected_name = selected
            if frozen_reward:
                selection = _managed_selection(selection, train, validation)
        else:
            if selection_id in updated or len(eval_stages) > 1:
                continue
            if not eval_stages:
                reserved = set(updated) | {stage.id for stage in plan.stages}
                available = [
                    s for s in ("eval", "checkpoint_eval") if s not in reserved
                ]
                if not available:
                    continue
                eval_stages.append(available[0])
            if eval_stages[0] not in active:
                new_stage_sources[train.stage_id] = None
            selection = _new_selection(train, eval_stages[0], validation, source)
            selected_name = "selected_model"
        updated[selection.id] = selection
        if (
            train.id not in preserved_tasks
            and any(output.name == "best_model" for output in train.outputs)
            and not any(
                item.task_id == train.id and item.output_name == "best_model"
                for task in plan.tasks
                if task.id not in test_ids
                for item in task.inputs
            )
        ):
            updated[train.id] = train.model_copy(
                update={
                    "outputs": tuple(
                        output
                        for output in train.outputs
                        if output.name != "best_model"
                    ),
                }
            )
        for candidate in tests:
            current = updated[candidate.id]
            updated[candidate.id] = current.model_copy(
                update={
                    "inputs": tuple(
                        item.model_copy(
                            update={
                                "task_id": selection.id,
                                "output_name": selected_name,
                            }
                        )
                        if item.task_id == train.id and evaluation_role(item) == "model"
                        else item
                        for item in current.inputs
                    ),
                }
            )
    if updated == original:
        return plan
    stages, edges = plan.stages, plan.edges
    if new_stage_sources:
        [stage_id] = eval_stages
        stages += (ExperimentStage(id=stage_id, kind="eval", name="Eval"),)
        edges += tuple(PlanEdge(source=s, target=stage_id) for s in new_stage_sources)
    return ExperimentContext.model_validate(
        {
            **plan.model_dump(),
            "stages": stages,
            "edges": edges,
            "tasks": tuple(updated.values()),
        }
    )


def checkpoint_eval_tasks(
    project: ProjectView, policy: PreparationPolicy | None
) -> dict[str, str]:
    """Bind checkpoint evaluations and combined scoring/selection tasks."""
    return _checkpoint_eval_tasks(project.plan, policy)


def _checkpoint_eval_tasks(
    plan: ExperimentContext, policy: PreparationPolicy | None
) -> dict[str, str]:
    if policy is None:
        return {}
    model_tasks = _model_evaluation_tasks(plan, policy)
    train_stages = {
        stage.id for stage in plan.stages if stage.kind == "train" and stage.enabled
    }
    trainers = {task.id: task for task in plan.tasks if task.stage_id in train_stages}
    eval_stages = {
        stage.id
        for stage in plan.stages
        if stage.kind == "eval" and stage.enabled and not stage.placeholder
    }
    validations = {
        task_id: _binding(validation)
        for task_id, task in trainers.items()
        if (validation := checkpoint_training_validation(plan, task)) is not None
    }
    groups: dict[tuple[str, str], list[ExperimentTask]] = {}
    for task in plan.tasks:
        if task.stage_id not in eval_stages:
            continue
        if task.id in model_tasks:
            upstream = {
                item.task_id
                for item in task.inputs
                if item.task_id in trainers and evaluation_role(item) == "model"
            }
        elif (
            task.kind == "analysis"
            and task.report_output is not None
            and sum(output.kind == "model" for output in task.outputs) == 1
        ):
            # Some approved plans combine checkpoint inference, ranking and
            # delivery of the selected model in one analysis task.
            upstream = {
                item.task_id
                for item in task.inputs
                if item.task_id in validations
                and (
                    item.output_name in _CHECKPOINT_OUTPUTS
                    or (
                        item.name == "checkpoint_source"
                        and (
                            item.evaluation_role == "model"
                            or task.id == checkpoint_selection_id(item.task_id)
                        )
                    )
                )
                and any(
                    output.kind == "model" and output.name == item.output_name
                    for output in trainers[item.task_id].outputs
                )
            }
        else:
            continue
        if len(upstream) == 1:
            [training_task] = upstream
            # Old plans without Train inputs retain their historical receipts.
            if trainers[training_task].inputs:
                data = checkpoint_selection_validation(task)
                if data is None or (
                    _binding(data) != validations.get(training_task)
                    and checkpoint_validation_source(
                        plan, trainers[training_task], task
                    )
                    is None
                ):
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
        bindings.update((task.id, training_task) for task in candidates)
    return bindings


def validate_checkpoint_plan(
    plan: ExperimentContext,
    policy: PreparationPolicy,
    *,
    baseline_dataset: str | None = None,
) -> None:
    """New managed Train tasks must have exactly one eligible validation Watch."""
    stages = {stage.id: stage.kind for stage in plan.stages if stage.enabled}
    bindings = _checkpoint_eval_tasks(plan, policy)
    paths = {r.id: r.storage_path for r in plan.resources if r.storage_path}
    tasks = {task.id: task for task in plan.tasks}
    for task in plan.tasks:
        if stages.get(task.stage_id) != "eval" or task.kind not in {
            "model_eval",
            "checkpoint_eval",
        }:
            continue
        data = checkpoint_selection_validation(task)
        if not data or not data.resource_id or data.resource_id not in paths:
            continue
        for item in task.inputs:
            if (
                evaluation_role(item) != "model"
                or not item.task_id
                or item.task_id not in bindings
            ):
                continue
            selection = checkpoint_selection_validation(tasks[item.task_id])
            if (
                selection
                and selection.resource_id
                and paths.get(selection.resource_id) == paths[data.resource_id]
            ):
                raise ValueError(
                    f"{task.id}: {data.resource_id} reuses the selection dataset "
                    f"{selection.resource_id} from {item.task_id}. Bind a distinct "
                    "held-out file before approval, or omit this test until it exists. "
                    "Use the selection report for validation comparisons."
                )
    for train in plan.tasks:
        if stages.get(train.stage_id) != "train":
            continue
        validation = checkpoint_training_validation(plan, train)
        if validation is None:
            raise ValueError(
                f"Train {train.id} requires one training_validation input for "
                "platform checkpoint Eval, distinct from train and held-out test data"
            )
        if baseline_dataset is not None:
            expected = from_storage_api_path(baseline_dataset)
            if not any(
                r.id == validation.resource_id and r.storage_path == expected
                for r in plan.resources
            ):
                raise ValueError(
                    f"Train {train.id} training_validation must reference the fixed "
                    f"baseline dataset {expected} via resource_id"
                )
        if _checkpoint_source(train) is None:
            raise ValueError(
                f"Train {train.id} requires a model output such as checkpoints or "
                "final_model for platform checkpoint Eval"
            )
        if list(bindings.values()).count(train.id) != 1:
            raise ValueError(
                f"Train {train.id} requires exactly one checkpoint Eval task bound "
                "to its training_validation input"
            )


def _evaluation_dataset_bindings(
    task: ExperimentTask,
) -> frozenset[tuple[str | None, str | None, str | None]]:
    return frozenset(
        _binding(item) for item in task.inputs if evaluation_role(item) == "dataset"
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
        elif node_id != stage_id and any(
            task.id == node_id for task in project.plan.tasks
        ):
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
    config = watch["config"]
    if config.get("managed"):
        reward = project.reward_bundle
        expected = reward.approval_result()["frozen_reward"] if reward else None
        if config.get("frozen_reward") != expected:
            return None
    node = config["node_id"]
    bindings = checkpoint_eval_tasks(project, policy)
    stage_id = next(
        (
            task.stage_id
            for task in project.plan.tasks
            if task.id == node and bindings.get(task.id) == watch["training_node"]
        ),
        node,
    )
    return checkpoint_evaluation_task(
        project,
        bindings,
        stage_id,
        watch["training_node"],
        node_id=node,
        sample_data=config.get("sample_data"),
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
    model_copies: frozenset[tuple[str, str]] = frozenset(),
    checkpoint_directory: str | None = None,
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
            if checkpoint_directory is not None:
                candidate = PurePosixPath(to_storage_api_path(actual))
                if (
                    frozen_checkpoint_training(project, task) is None
                    or candidate.parent.as_posix()
                    != to_storage_api_path(checkpoint_directory)
                    or not re.fullmatch(r"checkpoint-(0|[1-9][0-9]*)", candidate.name)
                ):
                    raise ValueError(
                        f"{task.id} requires a checkpoint from this Train attempt"
                    )
                continue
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
            collection = (
                item.output_name
                in {"checkpoints", "checkpoint_dir", "checkpoint_directory"}
                and evaluation_role(item) == "model"
            )
            if (
                not collection
                and isinstance(declared, str)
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
            # An unselected collection represents the saved steps of this
            # attempt. Individual models and a pinned selection stay exact.
            if (
                collection
                and isinstance(verified, dict)
                and expected == declared
                and not verified.get("selected_checkpoint")
                and actual.startswith("/")
                and expected.startswith("/")
            ):
                candidate = PurePosixPath(to_storage_api_path(actual))
                if candidate.parent == PurePosixPath(
                    to_storage_api_path(expected)
                ) and re.fullmatch(r"checkpoint-[0-9]+", candidate.name):
                    continue
        if require_bindings and not expected:
            raise ValueError(f"{task.id} has no verified binding for {item.name}")
        if (
            evaluation_role(item) == "model"
            and isinstance(expected, str)
            and expected.startswith("/")
            and actual.startswith("/")
            and (to_storage_api_path(expected), to_storage_api_path(actual))
            in model_copies
        ):
            continue
        if (
            expected
            and actual != expected
            and (
                not actual.startswith("/")
                or not expected.startswith("/")
                or to_storage_api_path(actual) != to_storage_api_path(expected)
            )
        ):
            message = f"{task.id} requires {item.name} at {expected}"
            if require_bindings and evaluation_role(item) == "model":
                message += (
                    ". Check model_path and checkpoint. To use a serving copy, "
                    "register serving_copy_of with matching weight_files_sha256"
                )
            raise ValueError(message)


def checkpoint_test_execution(
    project: ProjectView,
    task: ExperimentTask,
    run: ExperimentExecutionView,
    training_runs: set[str],
    inputs: list,
    attempts: list[dict],
    *,
    model_copies: frozenset[tuple[str, str]] = frozenset(),
) -> ExperimentExecutionView | None:
    """Project a native independent test onto the approved Eval attempt."""
    data_outputs = [output for output in task.outputs if output.kind != "report"]
    if len(data_outputs) != 1 or data_outputs[0].kind not in {
        "evaluation",
        "trajectory",
    }:
        return None
    [evaluation_output] = data_outputs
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
                project,
                task,
                inputs,
                model,
                data,
                require_bindings=True,
                model_copies=model_copy_binding(row["checkpoint"], model, model_copies),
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
                and matches_evaluation_retry(row, other["config"])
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
                evaluation_output.name: predictions
                if evaluation_output.kind == "trajectory"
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
                if item.name in {"model", "base_model", "starting_model"}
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
