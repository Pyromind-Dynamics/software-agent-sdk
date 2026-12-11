"""Match verified native evaluation receipts to current approved plan tasks."""

from pathlib import PurePosixPath

from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_eval_tasks,
    evaluation_dataset_path,
    evaluation_role,
    model_evaluation_tasks,
    validate_evaluation_inputs,
)
from pyromind_runtime.domain.preparation import PreparationPolicy, ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.storage_paths import to_storage_api_path


def completed_model_evaluations(
    project: ProjectView,
    policy: PreparationPolicy | None,
    snapshot: ConversationSnapshot,
    attempts: list[dict],
    *,
    selected_models: dict[str, set[tuple[str, str, int | None]]] | None = None,
    issues: dict[str, str] | None = None,
) -> dict[str, dict]:
    tasks = {task.id: task for task in project.plan.tasks}
    required = model_evaluation_tasks(project, policy)
    checkpoint_tasks = checkpoint_eval_tasks(project, policy)
    runs = {}
    for run in snapshot.experiment_executions or ():
        if (
            run.project_id == project.project_id
            and run.plan_sequence == project.plan_sequence
        ):
            if run.task_id not in runs or (run.plan_attempt or 1) >= (
                runs[run.task_id].plan_attempt or 1
            ):
                runs[run.task_id] = run
    rows = [
        {
            "id": key,
            "verified_outputs": {**run.execution_outputs, **run.delivery_outputs},
        }
        for key, run in runs.items()
        if run.state == "succeeded"
    ]
    latest = {}
    for row in attempts:
        if row["kind"] not in {"test", "baseline", "checkpoint"}:
            continue
        config = row["config"]
        task = tasks.get(row["node"])
        if task is None:
            candidates = [
                task
                for task in tasks.values()
                if task.stage_id == row["node"] and task.id in required
            ]
            if len(candidates) != 1:
                continue
            [task] = candidates
        if task is None or task.id not in required:
            continue
        if row["kind"] == "checkpoint" and task.id not in checkpoint_tasks:
            continue
        expected = evaluation_training_runs(project, task.id, runs)
        if config.get("training_run") not in expected:
            if issues is not None:
                issues[task.id] = (
                    "Evaluation does not belong to the current "
                    "plan task or training attempt"
                )
            continue
        model, dataset = config.get("model_path"), config.get("sample_data")
        if not isinstance(model, str) or not isinstance(dataset, str):
            continue
        dataset = evaluation_dataset_path(dataset)
        if dataset is None:
            continue
        bound_rows = {
            item["id"]: {**item, "verified_outputs": dict(item["verified_outputs"])}
            for item in rows
        }
        checkpoint_bound = row["kind"] != "checkpoint"
        for item in task.inputs:
            source = runs.get(item.task_id)
            if evaluation_role(item) != "model" or source is None:
                continue
            if (
                row["kind"] == "checkpoint"
                and source.task_id == checkpoint_tasks[task.id]
                and source.task_id in bound_rows
                and _checkpoint_model_matches(
                    row,
                    source.run_id,
                    bound_rows[source.task_id]["verified_outputs"].get(
                        item.output_name
                    ),
                )
            ):
                bound_rows[source.task_id]["verified_outputs"][item.output_name] = model
                checkpoint_bound = True
                continue
            selections = (selected_models or {}).get(source.run_id, set())
            if (
                len(selections) == 1
                and (row["checkpoint"], model, config.get("step")) in selections
                and source.state == "succeeded"
                and source.report_state == "ready"
                and source.task_id in bound_rows
                and item.output_name in bound_rows[source.task_id]["verified_outputs"]
            ):
                bound_rows[source.task_id]["verified_outputs"][item.output_name] = model
        if not checkpoint_bound:
            continue
        try:
            validate_evaluation_inputs(
                project,
                task,
                list(bound_rows.values()),
                model,
                dataset,
                require_bindings=True,
            )
        except ValueError as error:
            if issues is not None:
                issues[task.id] = str(error)
            continue
        latest[task.id] = row
    result = {}
    for task_id, row in latest.items():
        receipt, config = row["receipt"], row["config"]
        identity = receipt.get("verified_execution")
        if (
            row["status"] != "completed"
            or receipt.get("phase") != "report_ready"
            or not receipt.get("run_id")
            or not receipt.get("verified_sample_ids_sha256")
            or not isinstance(identity, dict)
            or any(
                identity.get(key) != value
                for key, value in {
                    "run_id": receipt["run_id"],
                    "training_run": config.get("training_run"),
                    "stage": row["node"],
                    "step": config.get("step"),
                    "checkpoint": row["checkpoint"],
                    "model_path": config.get("model_path"),
                }.items()
            )
            or any(
                not isinstance(receipt.get(key), str) or not receipt[key]
                for key in ("report_path", "metrics_path", "predictions_path")
            )
        ):
            continue
        result[task_id] = row
    return result


def _checkpoint_model_matches(row: dict, training_run: str, output: object) -> bool:
    checkpoint, model = row["checkpoint"], row["config"].get("model_path")
    if (
        row["config"].get("training_run") != training_run
        or not isinstance(output, str)
        or not isinstance(checkpoint, str)
        or not isinstance(model, str)
    ):
        return False
    try:
        root, checkpoint, model = (
            PurePosixPath(to_storage_api_path(path))
            for path in (output, checkpoint, model)
        )
    except ValueError:
        return False
    return checkpoint.is_relative_to(root) and model.is_relative_to(root)


def evaluation_training_runs(
    project: ProjectView, task_id: str, runs: dict
) -> set[str]:
    """Use one ownership rule for submission and completed-result registration."""
    tasks = {task.id: task for task in project.plan.tasks}
    task, run = tasks[task_id], runs.get(task_id)
    attempt = (run.plan_attempt or 1) if run else 1
    expected = {f"{project.project_id}:{task.id}:{attempt}"}
    pending = [item.task_id for item in task.inputs if item.task_id]
    visited = set()
    while pending:
        source = pending.pop()
        if source in visited or source not in tasks:
            continue
        visited.add(source)
        if source in runs:
            expected.add(runs[source].run_id)
        pending.extend(item.task_id for item in tasks[source].inputs if item.task_id)
    # A base-model control belongs to the comparison's current training group,
    # while its model still has to match the base resource, not Train's output.
    if any(
        evaluation_role(item) == "model" and item.resource_id for item in task.inputs
    ):
        expected.update(
            source.run_id
            for source in runs.values()
            if source.state == "succeeded"
            and any(
                stage.id == source.stage_id and stage.kind == "train"
                for stage in project.plan.stages
            )
        )
    return expected
