"""Check whether a retained Tracer batch still has work in flight."""

from pathlib import Path
from uuid import UUID

from pyromind_agent_server.echomind_acquisition import (
    AcquisitionBatch,
    AcquisitionSimulation,
)
from pyromind_agent_server.echomind_graph_runs import (
    TERMINAL_GRAPH_RUN_STATUSES,
    GraphRun,
    GraphRunStore,
    TaskRun,
)
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore, StageRun
from pyromind_runtime.domain.batch_schedule import BatchReceipt


def matches_scheduled_batch(receipt: BatchReceipt, run: GraphRun) -> bool:
    source = run.inputs.get("tracer_batch")
    return (
        run.run_id == receipt.run_id
        and run.release_id == receipt.release_id
        and run.source_tracer_resource_id == receipt.tracer_resource_id
        and run.source_batch_id == receipt.batch_id
        and isinstance(source, dict)
        and source.get("simulation_id") is None
        and source.get("resource_id") == receipt.tracer_resource_id
        and source.get("batch_id") == receipt.batch_id
        and type(source.get("batch_index")) is int
        and source["batch_index"] == receipt.batch_index
    )


def matched_acquisition_batch(
    simulation: AcquisitionSimulation, run: GraphRun
) -> AcquisitionBatch | None:
    if (
        not simulation.auto_start_graph_run
        or UUID(simulation.project_id) != UUID(run.project_id)
        or simulation.release_id not in {None, run.release_id}
        or run.run_id not in simulation.graph_run_ids
        or run.execution_mode != "published"
        or run.trigger != "tracer_batch"
        or run.source_tracer_resource_id != simulation.tracer_resource_id
        or run.source_batch_id is None
    ):
        return None
    batch = simulation.batches.get(run.source_batch_id)
    source = run.inputs.get("tracer_batch")
    if (
        batch is None
        or not batch.claimed
        or not set(batch.sample_ids).issubset(simulation.completed_sample_ids)
        or not isinstance(source, dict)
        or source.get("simulation_id") != simulation.simulation_id
        or source.get("batch_id") != run.source_batch_id
        or source.get("resource_id") != simulation.tracer_resource_id
        or type(source.get("batch_index")) is not int
        or source.get("batch_index") != batch.index
    ):
        return None
    return batch


def _task_finished(task: TaskRun) -> bool:
    if task.status not in {"succeeded", "failed", "canceled"}:
        return False
    if task.requires_request_credentials:
        return False
    # Older polling failures encoded a resumable platform task in the error.
    return not (
        task.status == "failed"
        and task.provider_run_id
        and task.error
        and (
            "request credentials" in task.error
            or "PYROMIND_RUNTIME_API_KEY" in task.error
        )
    )


def batch_run_finished(
    root: Path, run: GraphRun, *, stages: list[StageRun] | None = None
) -> bool:
    if (
        run.status not in TERMINAL_GRAPH_RUN_STATUSES
        or run.current_stage_ids
        or (run.failure and run.failure.details.get("cancellation_pending"))
    ):
        return False
    if stages is None:
        stages = ProjectRunStore(root).list_for_graph_run(
            project_id=run.project_id, graph_run_id=run.run_id
        )
    if any(
        stage.status not in {"succeeded", "failed", "canceled"}
        or not all(map(_task_finished, stage.task_runs))
        for stage in stages
    ):
        return False
    tasks = GraphRunStore(root).list_task_runs(
        project_id=run.project_id, graph_run_id=run.run_id
    )
    return all(map(_task_finished, tasks))
