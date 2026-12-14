"""Match verified native evaluation receipts to current approved plan tasks."""

from pathlib import PurePosixPath

from pyromind_runtime.application.checkpoint_summary import (
    checkpoint_attempt_matches,
    checkpoint_comparison_error,
    comparison_evidence,
    verified_checkpoint_execution,
)
from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_eval_tasks,
    evaluation_dataset_path,
    evaluation_role,
    model_evaluation_tasks,
    validate_evaluation_inputs,
)
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import ExperimentTask
from pyromind_runtime.domain.preparation import PreparationPolicy, ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.storage_paths import to_storage_api_path


CheckpointModels = set[tuple[str, str, int | None]]


def verified_checkpoint_selection(
    watch: dict, attempts: list[dict], steps: set[int], summary: dict | None
) -> dict | None:
    """Only select a model from the current, complete platform comparison."""
    if (
        not summary
        or not isinstance(summary.get("path"), str)
        or not summary["path"]
        or summary.get("error")
        or summary.get("failed_steps")
    ):
        return None
    # Historical comparisons can predate the ledger of observed steps.
    if steps:
        reports = comparison_evidence(watch, attempts, steps)
        if (
            reports is None
            or checkpoint_comparison_error(watch, reports)
            or [report["attempt_id"] for report in reports]
            != summary.get("attempt_ids")
        ):
            return None
    selected = [
        row
        for row in attempts
        if row["training_run"] == watch["training_run"]
        and checkpoint_attempt_matches(watch, row)
        and row["kind"] == "checkpoint"
        and row["step"] == summary.get("selected_step")
        and row["id"] in summary.get("attempt_ids", [])
        and row["status"] == "completed"
    ]
    if len(selected) != 1:
        return None
    [row] = selected
    identity = verified_checkpoint_execution(row)
    if identity is None or identity["model_path"] != summary.get("selected_model"):
        return None
    return row


def watched_checkpoint_models(
    watch: dict, attempts: list[dict], observed_steps: set[int]
) -> CheckpointModels:
    """Only the initial Watch registration can establish a model for retries."""
    directory = watch.get("directory")
    if not directory:
        return set()
    return {
        (row["checkpoint"], model, row["step"])
        for row in attempts
        if row["kind"] == "checkpoint"
        and row["attempt"] == 1
        and row["training_run"] == watch["training_run"]
        and row["node"] == watch["config"]["node_id"]
        and row["step"] in observed_steps
        and row["checkpoint"] == f"{directory}/checkpoint-{row['step']}"
        and checkpoint_attempt_matches(watch, row)
        and row["config"].get("node_id") == row["node"]
        and all(
            row["config"].get(k) == row[k]
            for k in ("training_run", "step", "checkpoint")
        )
        and isinstance(model := row["config"].get("model_path"), str)
    }


def bind_evaluation_model(
    task: ExperimentTask,
    runs: dict[str, ExperimentExecutionView],
    config: dict,
    *,
    checkpoint_source: str | None = None,
    watched_models: CheckpointModels | None = None,
    selected_models: dict[str, CheckpointModels] | None = None,
) -> list[dict]:
    """Bind one request to current approved outputs without changing the snapshot."""
    outputs = {
        key: {**run.execution_outputs, **run.delivery_outputs}
        for key, run in runs.items()
        if run.state == "succeeded"
    }
    model, checkpoint = config.get("model_path"), config.get("checkpoint")
    if not isinstance(model, str) or not model:
        raise ValueError("Project evaluation requires a model path")
    identity = (checkpoint, model, config.get("step"))
    checkpoint_bound = checkpoint_source is None
    for item in task.inputs:
        if not item.task_id or not item.output_name or evaluation_role(item) != "model":
            continue
        source = runs.get(item.task_id)
        if source is None:
            continue
        declared = outputs.get(item.task_id, {}).get(item.output_name)
        if item.task_id == checkpoint_source:
            if (
                source.run_id == config.get("training_run")
                and (
                    source.state == "succeeded"
                    or (
                        source.platform_task_id
                        and source.state
                        in {"running", "waiting_platform", "waiting_analysis"}
                    )
                )
                and _checkpoint_model_matches(identity, declared, watched_models)
            ):
                outputs.setdefault(item.task_id, {})[item.output_name] = model
                checkpoint_bound = True
        elif (
            declared
            and source.report_state == "ready"
            and (selected_models or {}).get(source.run_id) == {identity}
        ):
            outputs[item.task_id][item.output_name] = model
    if not checkpoint_bound:
        raise ValueError("Checkpoint must belong to the approved training output")
    return [{"id": key, "verified_outputs": value} for key, value in outputs.items()]


def completed_model_evaluations(
    project: ProjectView,
    policy: PreparationPolicy | None,
    snapshot: ConversationSnapshot,
    attempts: list[dict],
    *,
    selected_models: dict[str, CheckpointModels] | None = None,
    watched_models: dict[str, CheckpointModels] | None = None,
    issues: dict[str, str] | None = None,
) -> dict[str, dict]:
    tasks = {task.id: task for task in project.plan.tasks}
    model_tasks = model_evaluation_tasks(project, policy)
    checkpoint_tasks = checkpoint_eval_tasks(project, policy)
    runs = {}
    for run in snapshot.experiment_executions or ():
        if (
            run.project_id == project.project_id
            and run.plan_sequence == project.plan_sequence
            and run.role_id == "main"
        ):
            if run.task_id not in runs or (run.plan_attempt or 1) >= (
                runs[run.task_id].plan_attempt or 1
            ):
                runs[run.task_id] = run
    latest = {}
    for row in attempts:
        if row["kind"] not in {"test", "baseline", "checkpoint"}:
            continue
        config = row["config"]
        checkpoint = row["kind"] == "checkpoint"
        required = checkpoint_tasks if checkpoint else model_tasks
        task = tasks.get(row["node"])
        if task is None or (checkpoint and task.id not in required):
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
        if not checkpoint and watched_models is not None and task.id in watched_models:
            continue
        expected = evaluation_training_runs(project, task.id, runs)
        if config.get("training_run") not in expected:
            if issues is not None and task.id not in latest:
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
        if checkpoint and (
            config.get("checkpoint") != row["checkpoint"]
            or config.get("step") != row["step"]
            or config.get("training_run") != row["training_run"]
        ):
            continue
        try:
            bound_rows = bind_evaluation_model(
                task,
                runs,
                config,
                checkpoint_source=checkpoint_tasks[task.id] if checkpoint else None,
                watched_models=(watched_models or {}).get(task.id),
                selected_models=selected_models,
            )
        except ValueError:
            continue
        try:
            validate_evaluation_inputs(
                project,
                task,
                bound_rows,
                model,
                dataset,
                require_bindings=True,
            )
        except ValueError as error:
            if issues is not None:
                issues[task.id] = str(error)
            continue
        if issues is not None:
            issues.pop(task.id, None)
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


def _checkpoint_model_matches(
    identity: tuple, output: object, watched_models: CheckpointModels | None
) -> bool:
    checkpoint, model, step = identity
    if not isinstance(checkpoint, str) or not isinstance(model, str):
        return False
    try:
        path = PurePosixPath(to_storage_api_path(checkpoint))
        model_path = PurePosixPath(to_storage_api_path(model))
        if watched_models is not None:
            return identity in watched_models and model_path.is_relative_to(path.parent)
        return (
            isinstance(output, str)
            and path.name == f"checkpoint-{step}"
            and path.is_relative_to(to_storage_api_path(output))
            and model_path.is_relative_to(path)
        )
    except ValueError:
        return False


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
