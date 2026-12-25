"""Run the active published graph on a manually selected range of Storage samples."""

import asyncio
from pathlib import Path, PurePosixPath
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from filelock import FileLock, Timeout

from pyromind_agent_server.api.echomind_projects import (
    _load_project,
    _runtime_scheduler,
    _sample_batch_storage,
)
from pyromind_agent_server.dependencies import check_session_api_key
from pyromind_agent_server.echomind_acquisition_runtime import (
    AcquisitionPaused,
    direct_train_node,
    platform_run_inputs,
)
from pyromind_agent_server.echomind_graph_runs import (
    ActiveGraphRunExistsError,
    GraphRun,
    GraphRunStore,
)
from pyromind_agent_server.echomind_projects import ProjectInfo
from pyromind_agent_server.echomind_publication import PublicationStore
from pyromind_agent_server.echomind_runtime_access import (
    build_runtime_credential_store,
    refresh_runtime_access,
)
from pyromind_agent_server.echomind_runtime_scheduler import RuntimeSchedulerError
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlotStore
from pyromind_agent_server.echomind_sample_batch import (
    BATCH_SAMPLE_REQUEST_PREFIX,
    MAX_BATCH_SAMPLE_COUNT,
    BatchSampleRequest,
    BatchSampleSelection,
    TrainingPlanPreview,
    batch_sample_request_path,
    materialize_sample_batch,
    preview_training_plan,
)
from pyromind_agent_server.echomind_storage import (
    ProjectLeaseTimeout,
    read_model,
    write_model,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_resources import MAX_TRACER_BATCH_SIZE
from pyromind_runtime.domain.storage_paths import normalize_workspace_path
from pyromind_runtime.domain.training_strategy import TrainingStrategy
from pyromind_runtime.ports.storage import EvaluationStorageUnavailableError


router = APIRouter(
    prefix="/api/echomind/projects/{project_id}",
    tags=["EchoMind Project"],
    dependencies=[Depends(check_session_api_key)],
)


def _start_sample_run(
    request: Request,
    context: RequestContext,
    project: ProjectInfo,
    projects_root: Path,
    selection: BatchSampleSelection,
) -> GraphRun:
    pid = project.project.project_id
    cid = project.project.conversation_id
    request_key = f"{BATCH_SAMPLE_REQUEST_PREFIX}{selection.request_id}"
    path = batch_sample_request_path(projects_root, pid, selection.request_id)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    runs = GraphRunStore(projects_root)
    with FileLock(str(path.with_suffix(".lock")), timeout=0):
        reservation = read_model(path, BatchSampleRequest) if path.is_file() else None
        if reservation is not None and reservation.selection != selection:
            raise HTTPException(409, "本次请求已绑定其他源路径、采样范围或训练策略。")
        existing = runs.find_by_request_id(pid, request_key)
        if existing is not None:
            if reservation is None or not reservation.matches_run(existing):
                raise HTTPException(409, "已有轮次与本次采样记录不一致。")
            return existing

        try:
            release = PublicationStore(projects_root).load_active(pid)
        except FileNotFoundError as exc:
            raise HTTPException(409, "请先发布正式版本。") from exc
        if (
            project.project.lifecycle != "frozen"
            or release.publication_mode != "production"
            or release.release_id != project.project.active_release_id
        ):
            raise HTTPException(409, "手动采样需要使用当前已发布的正式版本。")
        if reservation is not None and (
            reservation.release_id != release.release_id
            or reservation.release_digest != release.content_sha256
        ):
            raise HTTPException(409, "准备批次期间发布版本已变更，请重新发起采样。")
        if runs.active(pid) is not None:
            raise HTTPException(409, "当前 Project 仍有一轮正在执行。")
        slot = RuntimeSlotStore(projects_root).load_optional(pid)
        source_name, inputs = platform_run_inputs(release, slot)
        direct = direct_train_node(release, source_path=selection.source_path)
        if (
            selection.training_strategy == "quick"
            or selection.limit > MAX_BATCH_SAMPLE_COUNT
        ):
            preview = preview_training_plan(
                release, selection.limit, selection.training_strategy
            )
            maximum = max(MAX_BATCH_SAMPLE_COUNT, preview.recommended_sample_count or 0)
            if selection.limit > maximum:
                raise HTTPException(422, f"本次最多采集 {maximum} 条。")
        if reservation is None:
            reservation = BatchSampleRequest(
                selection=selection,
                release_id=release.release_id,
                release_digest=release.content_sha256,
                input_name=source_name,
            )
            write_model(path, reservation)

        output_root = (
            f"/workspace/.pyromind-agent/{UUID(cid).hex}/project-batches/"
            f"batch-sample-runs/{selection.request_id}"
        )
        storage = _sample_batch_storage(request, context, project, projects_root)
        prepared = materialize_sample_batch(
            storage=storage,
            source_path=selection.source_path,
            output_root=output_root,
            offset=selection.offset,
            limit=selection.limit,
            train_fields=direct.config["direct_train_fields"] if direct else None,
        )
        prepared = normalize_workspace_path(prepared)
        if direct is not None and not prepared.lower().endswith(".jsonl"):
            raise HTTPException(409, "直连训练需要本批次的 JSONL 文件。")
        if PurePosixPath(output_root) not in PurePosixPath(prepared).parents:
            raise HTTPException(409, "采样产物未写入本次请求的批次目录。")
        if (
            reservation.prepared_path is not None
            and reservation.prepared_path != prepared
        ):
            raise HTTPException(409, "已准备的批次输入与本次请求不一致。")
        write_model(path, reservation.model_copy(update={"prepared_path": prepared}))
        credentials = build_runtime_credential_store(
            projects_root, request.app.state.config
        )
        refresh_runtime_access(credentials, project, context, force=True)
        scheduler = _runtime_scheduler(
            request, projects_root=projects_root, context=context
        )
        return scheduler.start(
            project=project,
            published=release,
            request_id=request_key,
            training_strategy=selection.training_strategy,
            inputs={**inputs, source_name: prepared},
        )


@router.get("/batch-sample-runs/preview")
def preview_batch_sample_run(
    project_id: str,
    request: Request,
    sample_count: int = Query(ge=1, le=MAX_TRACER_BATCH_SIZE),
    training_strategy: TrainingStrategy = "quick",
) -> TrainingPlanPreview:
    _, project, store = _load_project(request, project_id, require_cluster=True)
    try:
        release = PublicationStore(store.root).load_active(project.project.project_id)
        if (
            project.project.lifecycle != "frozen"
            or release.publication_mode != "production"
            or release.release_id != project.project.active_release_id
        ):
            raise HTTPException(409, "请先发布正式版本。")
        return preview_training_plan(release, sample_count, training_strategy)
    except FileNotFoundError as exc:
        raise HTTPException(409, "请先发布正式版本。") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/batch-sample-runs", response_model=GraphRun, status_code=202)
async def start_batch_sample_run(
    project_id: str, selection: BatchSampleSelection, request: Request
) -> GraphRun:
    context, project, store = _load_project(request, project_id, require_cluster=True)
    try:
        return await asyncio.to_thread(
            _start_sample_run, request, context, project, store.root, selection
        )
    except EvaluationStorageUnavailableError as exc:
        raise HTTPException(503, "采集工作区暂不可用，请稍后重试。") from exc
    except Timeout as exc:
        raise HTTPException(409, "这次采样请求正在准备中。") from exc
    except (
        ActiveGraphRunExistsError,
        AcquisitionPaused,
        RuntimeSchedulerError,
        ProjectLeaseTimeout,
    ) as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
