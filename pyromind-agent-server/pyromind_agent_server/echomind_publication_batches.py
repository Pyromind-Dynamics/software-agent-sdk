"""Version changes reuse the Tracer, so retained data need not be released."""

from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

from pyromind_agent_server.echomind_acquisition import (
    AcquisitionSimulation,
    AcquisitionSimulationStore,
)
from pyromind_agent_server.echomind_batch_completion import (
    batch_run_finished,
    matched_acquisition_batch,
    matches_scheduled_batch,
)
from pyromind_agent_server.echomind_graph_runs import GraphRun, GraphRunStore
from pyromind_agent_server.echomind_release_versions import ReleaseConflict
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore, StageRun
from pyromind_agent_server.echomind_storage import project_directory, read_model
from pyromind_runtime.domain.batch_schedule import BatchReceipt
from pyromind_runtime.infrastructure.file_batch_schedule_store import (
    FileBatchScheduleStore,
)


class WaitingForBatch(ReleaseConflict):
    pass


def _scheduled_run(
    runs: GraphRunStore, project_id: str, receipt: BatchReceipt
) -> GraphRun:
    if (
        not receipt.claimed
        or not receipt.run_id
        or receipt.status in {"pending", "claiming", "claim_uncertain"}
    ):
        raise WaitingForBatch(
            f"批次 {receipt.batch_id} 尚未确认领取或启动，请稍后发布。"
        )
    run = runs.load(project_id=project_id, run_id=receipt.run_id)
    if not matches_scheduled_batch(receipt, run):
        raise WaitingForBatch(
            f"批次 {receipt.batch_id} 与自动调度的轮次不一致，请核对。"
        )
    return run


def _collection_runs(
    root: Path, simulation: AcquisitionSimulation
) -> Iterator[GraphRun]:
    if (
        simulation.status not in {"succeeded", "failed", "canceled"}
        or simulation.collecting_batch is not None
    ):
        raise WaitingForBatch("采集任务尚未结束，请先完成或停止采集并确认封批。")
    if not simulation.auto_start_graph_run or not simulation.batches:
        return
    remaining = set(simulation.batch_ids)
    archives = project_directory(root, simulation.project_id) / "acquisition_archives"
    runs = GraphRunStore(root)
    for run_id in simulation.graph_run_ids:
        path = archives / f"{UUID(run_id)}.json"
        if path.is_file():
            saved = read_model(path, BatchReceipt)
            if (
                saved.status == "released"
                and saved.run_id == run_id
                and saved.tracer_resource_id == simulation.tracer_resource_id
                and simulation.release_id in {None, saved.release_id}
                and saved.batch_id in remaining
                and saved.batch_index == simulation.batches[saved.batch_id].index
            ):
                remaining.remove(saved.batch_id)
                continue
        run = runs.load(project_id=simulation.project_id, run_id=run_id)
        if (
            run.run_id != run_id
            or not run.source_batch_id
            or run.source_batch_id not in remaining
            or matched_acquisition_batch(simulation, run) is None
        ):
            raise WaitingForBatch(
                f"第 {run.round_no} 轮与采集批次不一致，请核对采集记录。"
            )
        remaining.remove(run.source_batch_id)
        yield run
    if remaining:
        raise WaitingForBatch(
            f"批次 {min(remaining)} 尚未关联执行轮次，请检查采集进度。"
        )


def require_publishable_batches(
    root: Path, project_id: str, tracer_id: str, *, release_id: str
) -> None:
    try:
        pending: list[GraphRun] = []
        schedule = FileBatchScheduleStore(root).load(project_id)
        if schedule:
            runs = GraphRunStore(root)
            for receipt in schedule.receipts:
                if (
                    receipt.tracer_resource_id == tracer_id
                    and receipt.status != "released"
                ):
                    pending.append(_scheduled_run(runs, project_id, receipt))
        for simulation in AcquisitionSimulationStore(root).list(project_id):
            if UUID(simulation.project_id) != UUID(project_id):
                raise WaitingForBatch("采集记录与当前项目不一致，请核对。")
            if simulation.release_id == release_id and simulation.status == "pending":
                raise WaitingForBatch("当前版本有已预留的采集任务，请稍后发布。")
            if simulation.tracer_resource_id == tracer_id or (
                not simulation.tracer_resource_id
                and simulation.release_id == release_id
                and simulation.status == "paused"
            ):
                pending.extend(_collection_runs(root, simulation))
        if not pending:
            return
        stages: dict[str, list[StageRun]] = defaultdict(list)
        for stage in ProjectRunStore(root).list(project_id):
            if stage.graph_run_id:
                stages[stage.graph_run_id].append(stage)
        for run in pending:
            if not batch_run_finished(root, run, stages=stages[run.run_id]):
                raise WaitingForBatch(
                    f"第 {run.round_no} 轮任务未确认结束，请检查任务或重试停止。"
                )
    except WaitingForBatch:
        raise
    except (OSError, ValueError) as exc:
        raise WaitingForBatch("无法核对采集批次和执行记录，请检查后重试。") from exc
