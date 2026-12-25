"""Feed labeled JSONL samples through the Project's real Tracer."""

import asyncio
from pathlib import Path, PurePosixPath

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel, field_validator

from pyromind_agent_server.api.echomind_projects import (
    _check_tracer_collection_idle,
    _load_project,
    _start_tracer_collection,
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
from pyromind_agent_server.echomind_platform_tracer import is_platform_tracer_script
from pyromind_agent_server.echomind_projects import ProjectInfo
from pyromind_agent_server.echomind_publication import PublicationStore
from pyromind_agent_server.echomind_release_versions import ReleaseVersions
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlotStore
from pyromind_agent_server.echomind_sample_batch import (
    MAX_BATCH_SAMPLE_COUNT,
    BatchSampleSelection,
    preview_training_plan,
)
from pyromind_agent_server.echomind_storage import (
    ProjectLease,
    ProjectLeaseTimeout,
    project_directory,
    read_model,
    write_model,
)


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
                raise HTTPException(409, "本次请求已经用于另一组采集参数或训练策略。")
            return simulations.load(project_id=pid, simulation_id=saved.simulation_id)
        if ReleaseVersions(root, pid).publication_pending():
            raise HTTPException(409, "已有版本等待生效，请在切换结束后开始采集。")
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
        maximum = max(MAX_BATCH_SAMPLE_COUNT, size)
        if selection.limit > maximum:
            raise HTTPException(422, f"本次最多采集 {maximum} 条。")
        if selection.limit % size:
            raise HTTPException(
                422, f"采集条数需要是 Tracer 封批阈值 {size} 的整数倍。"
            )
        platform_run_inputs(release, slot)
        _check_tracer_collection_idle(root, pid)
        if selection.training_strategy == "quick":
            try:
                preview_training_plan(release, size, selection.training_strategy)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        simulation = simulations.create(
            project_id=pid,
            request_id=f"tracer-jsonl:{selection.request_id}",
            release_id=release.release_id,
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
            training_strategy=selection.training_strategy,
        )
        if (
            simulation.training_strategy != selection.training_strategy
            or simulation.release_id != release.release_id
        ):
            raise HTTPException(409, "本次请求已经用于其他发布版本或训练策略。")
        write_model(
            path,
            _Reservation(
                selection=selection,
                simulation_id=simulation.simulation_id,
                release_id=release.release_id,
            ),
        )
        return simulation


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
            _start_tracer_collection, request, context, project, store.root, simulation
        )
    return simulation
