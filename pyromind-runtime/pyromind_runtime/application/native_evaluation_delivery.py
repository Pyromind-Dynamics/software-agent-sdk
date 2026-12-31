"""Match verified native evaluation receipts to current approved plan tasks."""

from collections.abc import Iterable
from pathlib import PurePosixPath

from pyromind_runtime.application.checkpoint_summary import (
    checkpoint_attempt_matches,
    checkpoint_comparison_error,
    checkpoint_selection_ranking,
    comparison_evidence,
    comparison_watch,
    verified_checkpoint_execution,
)
from pyromind_runtime.application.model_artifact_bindings import (
    model_copy_binding,
    registered_serving_copies,
)
from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_eval_tasks,
    checkpoint_evaluation_task,
    checkpoint_selection_validation,
    checkpoint_training_validation,
    checkpoint_validation_source,
    evaluation_dataset_path,
    evaluation_role,
    model_evaluation_tasks,
    validate_evaluation_inputs,
)
from pyromind_runtime.application.plan_execution import (
    resolved_training_data,
    with_platform_states,
)
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import ExperimentTask
from pyromind_runtime.domain.preparation import PreparationPolicy, ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.storage_paths import to_storage_api_path
from pyromind_runtime.domain.versions import ArtifactVersion
from pyromind_runtime.domain.workflow_execution import WorkflowExecutionRequest


CheckpointModels = set[tuple[str, str, int | None]]


def verified_checkpoint_validation(
    project: ProjectView,
    snapshot: ConversationSnapshot,
    train: ExperimentTask,
    selection: ExperimentTask,
    submissions: Iterable[WorkflowExecutionRequest],
) -> bool:
    """Require a successful, attempt-bound fixed-validation verifier for aliases."""
    validation = checkpoint_training_validation(project.plan, train)
    data = checkpoint_selection_validation(selection)
    if not train.inputs:
        return True
    if validation is None or data is None:
        return False
    if (validation.resource_id, validation.task_id, validation.output_name) == (
        data.resource_id,
        data.task_id,
        data.output_name,
    ):
        return True
    producer = checkpoint_validation_source(project.plan, train, selection)
    if producer is None:
        return False
    runs = current_evaluation_runs(project, snapshot)
    run = runs.get(producer.id)
    if run is None or run.state != "succeeded" or run.report_state != "ready":
        return False
    source_run = runs.get(data.task_id or "")
    source = (
        next(
            (
                r.storage_path
                for r in project.plan.resources
                if r.id == data.resource_id
            ),
            None,
        )
        if data.resource_id
        else (
            {**source_run.execution_outputs, **source_run.delivery_outputs}.get(
                data.output_name or ""
            )
            if source_run
            and source_run.state == "succeeded"
            and source_run.report_state == "ready"
            else None
        )
    )
    exported = {**run.execution_outputs, **run.delivery_outputs}.get(
        validation.output_name or ""
    )
    if not source or not exported:
        return False
    training_data = resolved_training_data(
        project, train, snapshot.experiment_executions or ()
    )
    if training_data is not None and (
        not training_data.splits.get("val")
        or to_storage_api_path(training_data.splits["val"])
        != to_storage_api_path(exported)
    ):
        return False
    task_ids = {*run.platform_task_ids, run.platform_task_id}
    for receipt in submissions:
        reference = receipt.correlation.execution if receipt.correlation else None
        recipe = receipt.dataset_recipe
        if (
            receipt.status != "submitted"
            or receipt.task_id not in task_ids
            or receipt.conversation_id != project.conversation_id
            or not receipt.correlation
            or receipt.correlation.cluster != project.cluster
            or receipt.correlation.task_kind != "data_preparation"
            or reference is None
            or reference.project_id != project.project_id
            or reference.plan_sequence != project.plan_sequence
            or reference.task_id != producer.id
            or reference.attempt != (run.plan_attempt or 1)
            or recipe is None
            or not recipe.train_uses_validation
            or not recipe.fixed_validation_path
            or not any(asset.role == "verifier" for asset in recipe.assets)
            or not any(
                task.task_id == receipt.task_id
                and task.kind == "data_preparation"
                and task.status == "succeeded"
                for task in snapshot.external_tasks
            )
        ):
            continue
        if to_storage_api_path(recipe.fixed_validation_path) != to_storage_api_path(
            source
        ):
            continue
        if to_storage_api_path(exported) != to_storage_api_path(
            str(PurePosixPath(recipe.output_directory) / "val_messages.jsonl")
        ):
            continue
        return True
    return False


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
    frozen = watch["config"].get("frozen_reward")
    if frozen and not steps:
        return None
    if steps:
        watch = comparison_watch(watch, attempts, steps)
        reports = comparison_evidence(watch, attempts, steps)
        if (
            reports is None
            or checkpoint_comparison_error(watch, reports)
            or [report["attempt_id"] for report in reports]
            != summary.get("attempt_ids")
        ):
            return None
        if frozen:
            ranking = checkpoint_selection_ranking(watch, reports)
            if (
                ranking is None
                or summary.get("ranking_order") != ranking["order"]
                or summary.get("selected_step") not in ranking["eligible_steps"]
                or summary.get("reports") != reports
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
        and isinstance(
            model := row["receipt"].get(
                "recovered_model_path", row["config"].get("model_path")
            )
            if row["status"] == "failed"
            and row["receipt"].get("failure_category") == "model_preparation"
            else row["config"].get("model_path"),
            str,
        )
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


def current_evaluation_runs(
    project: ProjectView,
    snapshot: ConversationSnapshot,
    *,
    checkpoint_sources: set[str] | None = None,
) -> dict[str, ExperimentExecutionView]:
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
    # workflowPLAN can still say "preparing" while Studio is running. Only
    # reconcile live producers so stale callbacks cannot reopen closed attempts.
    producers = tuple(
        runs[key]
        for key in checkpoint_sources or ()
        if key in runs
        and (
            runs[key].state
            in {"preparing", "running", "waiting_platform", "waiting_analysis"}
            or (runs[key].state == "queued" and runs[key].platform_task_id)
        )
    )
    if producers:
        projected = with_platform_states(
            snapshot.model_copy(update={"experiment_executions": producers})
        )
        runs.update((run.task_id, run) for run in projected.experiment_executions or ())
    return runs


def checkpoint_submission_task(
    project: ProjectView,
    bindings: dict[str, str],
    runs: dict[str, ExperimentExecutionView],
    node: str,
    training_run: str | None,
    sample_data: str | None,
) -> ExperimentTask | None:
    """Watch records use a stage ID, which can be shared by SFT and RL."""
    # Preserve exact and unique IDs. The caller always checks the attempt
    # and the resolved model and dataset against the selected task.
    task = evaluation_task(project, set(bindings), node)
    if task is not None or any(item.id == node for item in project.plan.tasks):
        return task
    sources = {
        source
        for source in bindings.values()
        if source in runs and runs[source].run_id == training_run
    }
    if len(sources) != 1:
        return None
    return checkpoint_evaluation_task(
        project,
        bindings,
        node,
        next(iter(sources)),
        node_id=node,
        sample_data=sample_data,
    )


def evaluation_task(
    project: ProjectView, required: set[str], node: str
) -> ExperimentTask | None:
    candidates = []
    for task in project.plan.tasks:
        if task.id == node:
            return task if task.id in required else None
        if task.stage_id == node and task.id in required:
            candidates.append(task)
    return candidates[0] if len(candidates) == 1 else None


def validate_native_evaluation_inputs(
    project: ProjectView,
    task: ExperimentTask,
    runs: dict[str, ExperimentExecutionView],
    config: dict,
    checkpoint_path: str,
    *,
    checkpoint_mode: bool,
    selected_models: dict[str, set[tuple[str, str, int | None]]] | None,
    model_copies: frozenset[tuple[str, str]],
    artifacts: tuple[ArtifactVersion, ...],
    plan_rows: list | None = None,
) -> None:
    """Check a request and its eventual receipt against the same approved inputs."""
    run = runs.get(task.id)
    attempt = (run.plan_attempt or 1) if run else 1
    bound_rows = {}
    # Analysis outputs can be verified before their report is registered.
    # Never replace accepted execution evidence with a workspace declaration.
    for row in plan_rows or ():
        source = runs.get(row["id"])
        recorded = row.get("attempt", row.get("plan_attempt", 1))
        if type(recorded) is not int or recorded < 1:
            continue
        if row["id"] == task.id:
            attempt = max(attempt, recorded)
        if source and (
            (source.plan_attempt or 1) != recorded
            or source.state
            in {"failed", "cancel_requested", "cancelled", "rejected", "abandoned"}
        ):
            continue
        if row.get("business_status") not in {"failed", "blocked"} and isinstance(
            row.get("verified_outputs"), dict
        ):
            bound_rows[row["id"]] = {
                "id": row["id"],
                "verified_outputs": dict(row["verified_outputs"]),
            }
    for key, source in runs.items():
        if source.state == "succeeded":
            bound_rows[key] = {
                "id": key,
                "verified_outputs": {
                    **source.execution_outputs,
                    **source.delivery_outputs,
                },
            }
    expected = evaluation_training_runs(project, task.id, runs)
    if attempt != (run.plan_attempt or 1 if run else 1):
        expected.discard(
            f"{project.project_id}:{task.id}:{run.plan_attempt or 1 if run else 1}"
        )
        expected.add(f"{project.project_id}:{task.id}:{attempt}")
    if config.get("training_run") not in expected:
        raise ValueError(
            f"{task.id} training_run must match the current evaluation "
            f"or producer run: {sorted(expected)}"
        )
    model, sample_data = config.get("model_path"), config.get("sample_data")
    if not isinstance(model, str) or not isinstance(sample_data, str):
        raise ValueError(f"{task.id} requires model_path and sample_data")
    dataset = evaluation_dataset_path(sample_data)
    if dataset is None:
        raise ValueError(
            f"{task.id} sample_data must identify the approved dataset path"
        )
    for item in task.inputs:
        source = runs.get(item.task_id) if item.task_id else None
        if evaluation_role(item) != "model" or source is None:
            continue
        selections = (selected_models or {}).get(source.run_id, set())
        if (
            len(selections) == 1
            and (checkpoint_path, model, config.get("step")) in selections
            and source.state == "succeeded"
            and source.report_state == "ready"
            and source.task_id in bound_rows
            and item.output_name in bound_rows[source.task_id]["verified_outputs"]
        ):
            bound_rows[source.task_id]["verified_outputs"][item.output_name] = model
    copies = model_copy_binding(checkpoint_path, model, model_copies)
    if checkpoint_mode and checkpoint_path != model:
        copies = registered_serving_copies(
            artifacts, receipt_pair=(checkpoint_path, model)
        )
        if not copies:
            raise ValueError(
                f"{task.id} requires a registered serving copy "
                "for checkpoint and model_path"
            )
    validate_evaluation_inputs(
        project,
        task,
        list(bound_rows.values()),
        model,
        dataset,
        require_bindings=True,
        model_copies=copies,
    )


def completed_model_evaluations(
    project: ProjectView,
    policy: PreparationPolicy | None,
    snapshot: ConversationSnapshot,
    attempts: list[dict],
    *,
    selected_models: dict[str, set[tuple[str, str, int | None]]] | None = None,
    model_copies: frozenset[tuple[str, str]] = frozenset(),
    artifacts: tuple[ArtifactVersion, ...] = (),
    watched_models: dict[str, CheckpointModels] | None = None,
    issues: dict[str, str] | None = None,
) -> dict[str, dict]:
    tasks = {task.id: task for task in project.plan.tasks}
    model_tasks = model_evaluation_tasks(project, policy)
    checkpoint_tasks = checkpoint_eval_tasks(project, policy)
    runs = current_evaluation_runs(
        project, snapshot, checkpoint_sources=set(checkpoint_tasks.values())
    )
    model_copies = model_copies | registered_serving_copies(artifacts)
    # A project retains previous Watch rows. Reusing a stage ID such as
    # "select" must not flag an earlier plan's checkpoint as a live blocker.
    previous_trainers = {
        run.run_id
        for run in snapshot.experiment_executions or ()
        if run.project_id == project.project_id
        and run.role_id == "main"
        and run.plan_sequence is not None
        and run.plan_sequence < project.plan_sequence
        and (run.stage_snapshot or {}).get("kind") == "train"
        and run.state == "succeeded"
    } - {run.run_id for run in runs.values()}
    latest = {}
    for row in attempts:
        if row["kind"] not in {"test", "baseline", "checkpoint"}:
            continue
        config = row["config"]
        checkpoint = row["kind"] == "checkpoint"
        if row["kind"] != "baseline" and project.reward_bundle:
            if (
                config.get("frozen_reward")
                != project.reward_bundle.approval_result()["frozen_reward"]
                or row["receipt"].get("reward_manifest_sha256")
                != project.reward_bundle.manifest_digest
            ):
                continue
        required = checkpoint_tasks if checkpoint else model_tasks
        standalone = model_tasks - checkpoint_tasks.keys()
        task = (
            tasks.get(row["node"])
            if checkpoint
            else evaluation_task(project, model_tasks, row["node"])
        )
        if checkpoint and task is None:
            task = checkpoint_submission_task(
                project,
                checkpoint_tasks,
                runs,
                row["node"],
                config.get("training_run"),
                config.get("sample_data"),
            )
            if task is None:
                continue
        if (
            task is not None
            and task.id in model_tasks
            and task.id not in checkpoint_tasks
        ):
            run = runs.get(task.id)
            attempt = run.plan_attempt or 1 if run else 1
            if checkpoint:
                # A standalone evaluation may have been submitted in checkpoint
                # mode. Do not select among checkpoints, retries, or stage aliases.
                receipt = row["receipt"]
                if (
                    task.id not in standalone
                    or task.id != row["node"]
                    or run is None
                    or (attempt > 1 and config.get("training_run") != run.run_id)
                    or run.state
                    in {"cancel_requested", "cancelled", "rejected", "abandoned"}
                    or config.get("node_id") != task.id
                    or config.get("checkpoint") != row["checkpoint"]
                    or not isinstance(row.get("step"), int)
                    or config.get("step") != row.get("step")
                    or config.get("training_run") != row.get("training_run")
                    or receipt.get("task_status") != "Succeeded"
                    or not receipt.get("task_id")
                    or (
                        run.platform_task_id
                        and str(receipt["task_id"]) != run.platform_task_id
                    )
                    or not receipt.get("report_browser_validation")
                    or receipt.get("expected_sample_ids_sha256")
                    != receipt.get("verified_sample_ids_sha256")
                    or any(
                        other is not row and other["node"] in {task.id, task.stage_id}
                        for other in attempts
                    )
                ):
                    continue
            try:
                validate_native_evaluation_inputs(
                    project,
                    task,
                    runs,
                    config,
                    row["checkpoint"],
                    checkpoint_mode=checkpoint,
                    selected_models=selected_models,
                    model_copies=model_copies,
                    artifacts=artifacts,
                )
            except ValueError as error:
                if issues is not None:
                    issues[task.id] = str(error)
                continue
            latest[task.id] = row
            continue
        if not checkpoint:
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
        if not checkpoint and watched_models is not None and task.id in watched_models:
            continue
        expected = evaluation_training_runs(project, task.id, runs)
        if config.get("training_run") not in expected:
            if (
                checkpoint
                and row["node"] == task.stage_id
                and config.get("training_run") == row.get("training_run")
                and row.get("training_run") in previous_trainers
            ):
                continue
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
