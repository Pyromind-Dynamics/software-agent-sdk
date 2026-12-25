import asyncio
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from pyromind_agent_server.api.echomind_projects import _load_project
from pyromind_agent_server.api.router import get_product_runtime
from pyromind_agent_server.dependencies import check_session_api_key
from pyromind_agent_server.echomind_dashboard_context import (
    graph_dashboard_context,
    graph_dashboard_report,
)
from pyromind_agent_server.echomind_dataset_observations import flywheel_dataset_details
from pyromind_agent_server.echomind_runtime_access import build_runtime_credential_store
from pyromind_agent_server.echomind_tracer_observations import (
    TracerObservation,
    TracerObservationReader,
)
from pyromind_agent_server.echomind_training_observations import graph_training_binding
from pyromind_agent_server.evaluation_storage import build_evaluation_storage
from pyromind_common.tools.utils.platform_env import platform_eval_run_url
from pyromind_runtime.application.project_observations import TRAINING_METRICS
from pyromind_runtime.domain.dashboard_authoring import (
    DashboardAuthoringJob,
    DashboardAuthoringStatus,
)
from pyromind_runtime.domain.dashboards import (
    DashboardContext,
    DashboardQuery,
    DashboardRegistration,
    DashboardRegistrationResult,
    DashboardReport,
    DashboardView,
)
from pyromind_runtime.domain.observations import (
    ObservationOverview,
    ObservationReportDetails,
    PanelConfig,
    SeriesPage,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


def _no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"


router = APIRouter(
    prefix="/api/echomind/projects/{project_id}/observations",
    tags=["EchoMind observations"],
    dependencies=[Depends(check_session_api_key), Depends(_no_store)],
)


@router.get("/tracer-status")
async def tracer_status(project_id: str, request: Request) -> TracerObservation:
    context, info, store = _load_project(request, project_id, require_cluster=True)
    state = request.app.state
    reader: TracerObservationReader = state.echomind_tracer_observations
    return await reader.read(
        projects_root=store.root,
        project_id=info.project.project_id,
        cluster=info.project.cluster,
        context=context,
        credential_store=build_runtime_credential_store(store.root, state.config),
    )


@router.get("/overview")
async def overview(
    project_id: str,
    request: Request,
    plan_sequence: Annotated[int | None, Query(ge=0)] = None,
) -> ObservationOverview:
    context, info, _ = _load_project(request, project_id, require_cluster=True)
    try:
        result = await get_product_runtime(request).get_project_observations(
            info.project.conversation_id,
            info.project.project_id,
            context,
            plan_sequence=plan_sequence,
        )
    except PermissionError as exc:
        raise HTTPException(403, "Project conversation authorization required") from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "Project conversation is unavailable") from exc
    except ValueError as exc:
        raise HTTPException(409, "Project plan is unavailable") from exc
    nodes = []
    for node in result.nodes:
        attempts = tuple(
            {
                **attempt,
                "platform_url": platform_eval_run_url(
                    attempt.get("run_id"), info.project.cluster
                ),
            }
            for attempt in node.evaluation_attempts
        )
        nodes.append(node.model_copy(update={"evaluation_attempts": attempts}))
    return result.model_copy(update={"nodes": tuple(nodes)})


@router.get("/evaluations/{attempt_id}/report-url")
async def evaluation_attempt_report_url(
    project_id: str, attempt_id: UUID, request: Request, response: Response
) -> dict[str, str]:
    context, info, _ = _load_project(request, project_id, require_cluster=True)
    runtime = get_product_runtime(request)
    store = runtime.checkpoint_evaluations
    if store:
        rows = await asyncio.to_thread(
            store.attempts,
            context.user_id,
            info.project.conversation_id,
            project_id,
            info.project.cluster,
        )
        for row in rows:
            if (
                row["id"] == attempt_id.hex
                and row["status"] == "completed"
                and row["receipt"].get("report_path")
            ):
                _no_store(response)
                url = await asyncio.to_thread(
                    build_evaluation_storage(context).preview_url,
                    row["receipt"]["report_path"],
                )
                return {"url": url}
    raise HTTPException(404, "Evaluation report is unavailable")


class ArtifactDeliveryRetry(BaseModel):
    project_node_id: str = Field(min_length=1, max_length=128)
    report_version_id: str | None = Field(default=None, min_length=1, max_length=128)


@router.post("/retry-artifact-delivery", status_code=202)
async def retry_artifact_delivery(
    project_id: str, request: Request, payload: ArtifactDeliveryRetry
) -> dict[str, str]:
    context, info, _ = _load_project(request, project_id, require_cluster=True)
    try:
        report_id = await get_product_runtime(request).retry_project_artifact_delivery(
            info.project.conversation_id,
            info.project.project_id,
            payload.project_node_id,
            context,
            report_version_id=payload.report_version_id,
        )
    except PermissionError as exc:
        raise HTTPException(403, "Storage authorization required") from exc
    except (FileNotFoundError, EvaluationStorageMissingError) as exc:
        raise HTTPException(
            404, "Project conversation or report source is unavailable"
        ) from exc
    except (OSError, ValueError, EvaluationStorageUnavailableError) as exc:
        raise HTTPException(409, "Artifact delivery cannot be retried") from exc
    return (
        {"status": "accepted", "report_version_id": report_id}
        if report_id is not None
        else {"status": "accepted"}
    )


@router.get("/report-details")
async def report_details(
    project_id: str,
    request: Request,
    project_node_id: Annotated[str, Query(min_length=1, max_length=128)],
    analysis_job_id: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    report_version_id: Annotated[
        str | None, Query(min_length=1, max_length=128)
    ] = None,
    graph_run_id: UUID | None = None,
) -> ObservationReportDetails:
    context, info, store = _load_project(request, project_id, require_cluster=True)
    try:
        if graph_run_id is not None:
            if analysis_job_id or report_version_id:
                raise HTTPException(422, "A flywheel round requires its published node")
            return await asyncio.to_thread(
                flywheel_dataset_details,
                store.root,
                info.project.project_id,
                info.project.conversation_id,
                project_node_id,
                str(graph_run_id),
                context,
            )
        return await get_product_runtime(request).get_project_observation_report(
            info.project.conversation_id,
            info.project.project_id,
            project_node_id,
            analysis_job_id,
            context,
            report_version_id=report_version_id,
        )
    except PermissionError as exc:
        raise HTTPException(403, "Observation report authorization required") from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "Observation report is unavailable") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(409, "Observation report could not be read") from exc


@router.get("/analysis-report")
async def analysis_report(
    project_id: str,
    request: Request,
    project_node_id: Annotated[str, Query(min_length=1, max_length=128)],
    report_version_id: Annotated[str, Query(min_length=1, max_length=128)],
    include_task_source: bool = False,
) -> dict[str, str]:
    context, info, _ = _load_project(request, project_id, require_cluster=True)
    try:
        return await get_product_runtime(
            request
        ).get_project_observation_analysis_report(
            info.project.conversation_id,
            info.project.project_id,
            project_node_id,
            report_version_id,
            context,
            **({"include_task_source": True} if include_task_source else {}),
        )
    except PermissionError as exc:
        raise HTTPException(403, "Observation report authorization required") from exc
    except (FileNotFoundError, EvaluationStorageMissingError) as exc:
        raise HTTPException(404, "Baseline analysis report is unavailable") from exc
    except (OSError, ValueError, EvaluationStorageUnavailableError) as exc:
        raise HTTPException(409, "Baseline analysis report could not be read") from exc


@router.get("/series")
async def series(
    project_id: str,
    request: Request,
    project_node_id: Annotated[str, Query(min_length=1, max_length=128)],
    run_id: Annotated[str, Query(min_length=1, max_length=512)],
    keys: Annotated[list[str] | None, Query(max_length=20)] = None,
    cursor: Annotated[str | None, Query(max_length=2048)] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 1000,
    graph_run_id: UUID | None = None,
) -> SeriesPage:
    context, info, store = _load_project(request, project_id, require_cluster=True)
    runtime = get_product_runtime(request)
    try:
        if graph_run_id is not None:
            config_version, binding = await asyncio.to_thread(
                graph_training_binding,
                store.root,
                info.project.project_id,
                graph_run_id,
                project_node_id,
                UUID(run_id),
                info.project.cluster,
            )
            page = await runtime.get_bound_training_series(
                conversation_id=info.project.conversation_id,
                project_id=info.project.project_id,
                config_version=config_version,
                binding=binding,
                panel=PanelConfig(
                    project_node_id=project_node_id, metrics=TRAINING_METRICS
                ),
                keys=tuple(keys or ()),
                cursor=cursor,
                limit=limit,
                context=context,
            )
            return page.model_copy(update={"graph_run_id": str(graph_run_id)})
        return await runtime.get_project_training_series(
            info.project.conversation_id,
            info.project.project_id,
            project_node_id,
            run_id,
            tuple(keys or ()),
            cursor,
            limit,
            context,
        )
    except PermissionError as exc:
        raise HTTPException(403, "Training source authorization required") from exc
    except FileNotFoundError as exc:
        detail = (
            "Training observation source is unavailable"
            if graph_run_id is not None
            else "Project conversation is unavailable"
        )
        raise HTTPException(404, detail) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


async def _dashboard_scope(request: Request, project_id: str, query: DashboardQuery):
    context, info, store = _load_project(request, project_id, require_cluster=True)
    bound = None
    if query.graph_run_id:
        bound = await asyncio.to_thread(
            graph_dashboard_context,
            store.root,
            info.project.conversation_id,
            info.project.project_id,
            info.project.cluster,
            query,
        )
    return context, info, store, bound


def _dashboard_error(exc: Exception) -> HTTPException:
    if isinstance(exc, PermissionError):
        return HTTPException(403, "Dashboard authorization required")
    if isinstance(exc, FileNotFoundError):
        return HTTPException(404, str(exc))
    return HTTPException(422, str(exc))


@router.get("/dashboard")
async def dashboard(
    project_id: str,
    request: Request,
    query: Annotated[DashboardQuery, Depends()],
) -> DashboardView:
    try:
        context, info, _, bound = await _dashboard_scope(request, project_id, query)
        return await get_product_runtime(request).get_project_dashboard(
            info.project.conversation_id,
            info.project.project_id,
            query,
            context,
            bound_scope=bound,
        )
    except (PermissionError, FileNotFoundError, ValueError) as exc:
        raise _dashboard_error(exc) from exc


@router.get("/dashboard-state")
async def dashboard_state(
    project_id: str,
    request: Request,
    query: Annotated[DashboardQuery, Depends()],
) -> dict[str, DashboardContext]:
    try:
        context, info, _, bound = await _dashboard_scope(request, project_id, query)
        state = await get_product_runtime(request).get_project_dashboard_state(
            info.project.conversation_id,
            info.project.project_id,
            query,
            context,
            bound_scope=bound,
        )
        return {"context": state}
    except (PermissionError, FileNotFoundError, ValueError) as exc:
        raise _dashboard_error(exc) from exc


@router.post("/dashboard-templates", status_code=201)
async def register_dashboard(
    project_id: str,
    request: Request,
    payload: DashboardRegistration,
) -> DashboardRegistrationResult:
    try:
        query = DashboardQuery.model_validate(
            payload.model_dump(exclude={"html", "sdk_version", "metrics"})
        )
        context, info, _, bound = await _dashboard_scope(request, project_id, query)
        return await get_product_runtime(request).register_project_dashboard(
            info.project.conversation_id,
            info.project.project_id,
            payload,
            context,
            bound_scope=bound,
        )
    except (PermissionError, FileNotFoundError, ValueError) as exc:
        raise _dashboard_error(exc) from exc


@router.get("/dashboard-series")
async def dashboard_series(
    project_id: str,
    request: Request,
    query: Annotated[DashboardQuery, Depends()],
    keys: Annotated[list[str] | None, Query(max_length=20)] = None,
    cursor: Annotated[str | None, Query(max_length=2048)] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 1000,
) -> SeriesPage:
    try:
        context, info, _, bound = await _dashboard_scope(request, project_id, query)
        return await get_product_runtime(request).get_project_dashboard_series(
            info.project.conversation_id,
            info.project.project_id,
            query,
            context,
            keys=tuple(keys or ()),
            cursor=cursor,
            limit=limit,
            bound_scope=bound,
        )
    except (PermissionError, FileNotFoundError, ValueError) as exc:
        raise _dashboard_error(exc) from exc


@router.get("/dashboard-report")
async def dashboard_report(
    project_id: str,
    request: Request,
    query: Annotated[DashboardQuery, Depends()],
) -> DashboardReport:
    try:
        context, info, store, bound = await _dashboard_scope(request, project_id, query)
        report = (
            await asyncio.to_thread(graph_dashboard_report, store.root, bound, context)
            if bound
            else None
        )
        return await get_product_runtime(request).get_project_dashboard_report(
            info.project.conversation_id,
            info.project.project_id,
            query,
            context,
            bound_scope=bound,
            bound_report=report,
        )
    except (PermissionError, FileNotFoundError, ValueError, OSError) as exc:
        raise _dashboard_error(exc) from exc


class DashboardAuthoringJobView(BaseModel):
    job_id: str
    status: DashboardAuthoringStatus
    template_id: str | None
    error_code: str | None
    presentation_issues: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)

    @classmethod
    def from_job(cls, job: DashboardAuthoringJob) -> "DashboardAuthoringJobView":
        return cls(
            job_id=job.job_id,
            status=job.status,
            template_id=job.template_id,
            error_code=job.error_code,
            presentation_issues=job.presentation_issues,
        )


class DashboardAuthoringRequest(DashboardQuery):
    direction: str = Field(min_length=1, max_length=4000)
    request_id: str = Field(min_length=1, max_length=128)


@router.post("/dashboard-authoring", status_code=202)
async def request_dashboard_authoring(
    project_id: str, request: Request, payload: DashboardAuthoringRequest
) -> DashboardAuthoringJobView:
    try:
        query = DashboardQuery.model_validate(
            payload.model_dump(exclude={"direction", "request_id"})
        )
        context, info, _, bound = await _dashboard_scope(request, project_id, query)
        if bound is not None:
            raise ValueError("Published dashboard bindings are read-only")
        job = await get_product_runtime(request).request_dashboard_authoring(
            info.project.conversation_id,
            info.project.project_id,
            query,
            payload.direction,
            payload.request_id,
            context,
        )
        return DashboardAuthoringJobView.from_job(job)
    except (PermissionError, FileNotFoundError, ValueError) as exc:
        raise _dashboard_error(exc) from exc
    except RuntimeError as exc:
        raise HTTPException(503, "Presentation worker is unavailable") from exc


@router.get("/dashboard-authoring/{job_id}")
async def dashboard_authoring_job(
    project_id: str, job_id: UUID, request: Request
) -> DashboardAuthoringJobView:
    try:
        context, info, _ = _load_project(request, project_id, require_cluster=True)
        job = await get_product_runtime(request).get_dashboard_authoring_job(
            info.project.conversation_id, info.project.project_id, str(job_id), context
        )
        return DashboardAuthoringJobView.from_job(job)
    except (PermissionError, FileNotFoundError, ValueError) as exc:
        raise _dashboard_error(exc) from exc
