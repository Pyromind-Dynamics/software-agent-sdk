"""Match verified native evaluation receipts to current approved plan tasks."""

from pyromind_runtime.application.model_evaluation_plan import (
    evaluation_dataset_path,
    evaluation_role,
    model_evaluation_tasks,
    validate_evaluation_inputs,
)
from pyromind_runtime.domain.preparation import PreparationPolicy, ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot


def completed_model_evaluations(
    project: ProjectView,
    policy: PreparationPolicy | None,
    snapshot: ConversationSnapshot,
    attempts: list[dict],
    *,
    selected_models: dict[str, set[tuple[str, str, int | None]]] | None = None,
) -> dict[str, dict]:
    tasks = {task.id: task for task in project.plan.tasks}
    required = model_evaluation_tasks(project, policy)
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
        if row["kind"] not in {"test", "baseline"}:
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
        run = runs.get(task.id)
        attempt = run.plan_attempt or 1 if run else 1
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
            pending.extend(
                item.task_id for item in tasks[source].inputs if item.task_id
            )
        if config.get("training_run") not in expected:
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
        for item in task.inputs:
            source = runs.get(item.task_id)
            if evaluation_role(item) != "model" or source is None:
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
        try:
            validate_evaluation_inputs(
                project,
                task,
                list(bound_rows.values()),
                model,
                dataset,
                require_bindings=True,
            )
        except ValueError:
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
