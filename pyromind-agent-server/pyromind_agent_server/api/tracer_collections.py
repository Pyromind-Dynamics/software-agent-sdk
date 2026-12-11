"""Feed labeled JSONL samples through the Project's real Tracer."""

import asyncio
from pathlib import Path, PurePosixPath

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from filelock import AsyncFileLock, Timeout
from pydantic import BaseModel, field_validator

from pyromind_agent_server.api.echomind_projects import (
    _launch_collection_simulation,
    _load_project,
)
from pyromind_agent_server.dependencies import check_session_api_key
from pyromind_agent_server.echomind_acquisition import (
    AcquisitionSimulation,
    AcquisitionSimulationStore,
    AcquisitionSource,
)
from pyromind_agent_server.echomind_acquisition_runtime import (
    AcquisitionPaused,
    platform_run_inputs,
)
from pyromind_agent_server.echomind_cutover import model_deployment_in_progress
from pyromind_agent_server.echomind_failure_evidence import redact_graph_failure_text
from pyromind_agent_server.echomind_graph_runs import GraphRunStore
from pyromind_agent_server.echomind_platform_tracer import is_platform_tracer_script
from pyromind_agent_server.echomind_projects import ProjectInfo
from pyromind_agent_server.echomind_publication import PublicationStore
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlotStore
from pyromind_agent_server.echomind_sample_batch import BatchSampleSelection
from pyromind_agent_server.echomind_storage import (
    ProjectLease,
    ProjectLeaseTimeout,
    project_directory,
    read_model,
    write_model,
)
from pyromind_runtime.domain.context import RequestContext


router = APIRouter(
    prefix="/api/echomind/projects/{project_id}",
    tags=["EchoMind Collection"],
    dependencies=[Depends(check_session_api_key)],
)


class TracerCollectionSelection(BatchSampleSelection):
    @field_validator("source_path")
    @classmethod
    def jsonl_file(cls, value: str) -> str:
        if PurePosixPath(value).suffix.lower() != ".jsonl":
            raise ValueError("Tracer 采集路径需要是含已有 GT 的 JSONL 文件")
        return value


class _Reservation(BaseModel):
    selection: TracerCollectionSelection
    simulation_id: str
    release_id: str


def _reserve(
    root: Path, project: ProjectInfo, selection: TracerCollectionSelection
) -> AcquisitionSimulation:
    pid = project.project.project_id
    simulations = AcquisitionSimulationStore(root)
    path = (
        project_directory(root, pid)
        / "tracer_collections"
        / (f"{selection.request_id}.json")
    )
    with ProjectLease(root, pid).acquire():
        if path.is_file():
            saved = read_model(path, _Reservation)
            if saved.selection != selection:
                raise HTTPException(409, "本次请求已经用于另一组采集参数。")
            return simulations.load(project_id=pid, simulation_id=saved.simulation_id)
        if model_deployment_in_progress(root, pid):
            raise HTTPException(409, "模型部署进行中，请在切换结束后开始采集。")
        release = PublicationStore(root).load_active(pid)
        slot = RuntimeSlotStore(root).load(pid)
        tracer = slot.tracer
        if (
            project.project.lifecycle != "frozen"
            or release.publication_mode != "production"
            or release.release_id != project.project.active_release_id
            or slot.status != "ready"
            or slot.active_release_id != release.release_id
            or tracer is None
            or not tracer.resource_id
            or not tracer.endpoint
            or not is_platform_tracer_script(pid, tracer.custom_runtime_script_path)
        ):
            raise HTTPException(409, "请先发布 Project 并准备平台 Tracer。")
        size = tracer.buffer_config.batch_size
        if selection.limit % size:
            raise HTTPException(
                422, f"采集条数需要是 Tracer 封批阈值 {size} 的整数倍。"
            )
        platform_run_inputs(release, slot)
        if GraphRunStore(root).active(pid) or any(
            item.status in {"pending", "feeding", "waiting_batch", "graph_started"}
            and not item.manual_start
            for item in simulations.list(pid)
        ):
            raise HTTPException(409, "当前 Project 已有采集或训练正在进行。")
        simulation = simulations.create(
            project_id=pid,
            request_id=f"tracer-jsonl:{selection.request_id}",
            source=AcquisitionSource(
                train_uri=selection.source_path,
                val_uri=selection.source_path,
                image_root=str(PurePosixPath(selection.source_path).parent),
                input_format="labeled_jsonl",
                origin_uri=selection.source_path,
                offset=selection.offset,
            ),
            requested_samples=selection.limit,
            requested_rounds=selection.limit // size,
            splits=["train"],
            auto_start_graph_run=True,
        )
        simulation = simulations.save(
            simulation.model_copy(update={"release_id": release.release_id})
        )
        write_model(
            path,
            _Reservation(
                selection=selection,
                simulation_id=simulation.simulation_id,
                release_id=release.release_id,
            ),
        )
        return simulation


async def _start(
    request: Request,
    context: RequestContext,
    project: ProjectInfo,
    root: Path,
    simulation: AcquisitionSimulation,
) -> None:
    store = AcquisitionSimulationStore(root)
    lock = project_directory(root, project.project.project_id) / (
        f".tracer-jsonl-{simulation.simulation_id}.lock"
    )
    try:
        async with AsyncFileLock(lock, timeout=0):
            simulation = store.load(
                project_id=simulation.project_id,
                simulation_id=simulation.simulation_id,
            )
            if simulation.status in {"succeeded", "failed", "canceled"}:
                return
            await _launch_collection_simulation(
                context=context,
                project=project,
                projects_root=root,
                simulation=simulation,
                request=request,
            )
    except Timeout:
        return
    except Exception as exc:
        latest = store.load(
            project_id=simulation.project_id, simulation_id=simulation.simulation_id
        )
        store.save(
            latest.model_copy(
                update={
                    "status": "paused",
                    "error": redact_graph_failure_text(str(exc), context)[:4000],
                }
            )
        )


@router.post(
    "/tracer-collections", response_model=AcquisitionSimulation, status_code=202
)
async def start_tracer_collection(
    project_id: str,
    selection: TracerCollectionSelection,
    request: Request,
    background_tasks: BackgroundTasks,
) -> AcquisitionSimulation:
    context, project, store = _load_project(request, project_id, require_cluster=True)
    try:
        simulation = await asyncio.to_thread(_reserve, store.root, project, selection)
    except FileNotFoundError as exc:
        raise HTTPException(409, "请先发布 Project 并准备常驻资源。") from exc
    except AcquisitionPaused as exc:
        raise HTTPException(409, str(exc)) from exc
    except ProjectLeaseTimeout as exc:
        raise HTTPException(409, "Project 正在处理另一项操作，请稍后重试。") from exc
    if simulation.status not in {"succeeded", "failed", "canceled"}:
        background_tasks.add_task(
            _start, request, context, project, store.root, simulation
        )
    return simulation
