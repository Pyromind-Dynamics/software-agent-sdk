"""Validate the published flywheel and tracked work before replacing its Tracer."""

from pathlib import Path
from uuid import UUID

from pyromind_agent_server.echomind_acquisition import AcquisitionSimulationStore
from pyromind_agent_server.echomind_deployment_release import (
    deployment_training_release,
)
from pyromind_agent_server.echomind_development_lineage import archive_release
from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_publication import PublicationStore, PublishedGraph
from pyromind_agent_server.echomind_release_versions import ReleaseVersions
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlot, RuntimeSlotStore
from pyromind_agent_server.echomind_storage import project_directory, read_model
from pyromind_runtime.domain.base import utc_now
from pyromind_runtime.domain.batch_schedule import BatchReceipt
from pyromind_runtime.domain.echomind_deployments import DeploymentConflictError
from pyromind_runtime.infrastructure.file_batch_schedule_store import (
    FileBatchScheduleStore,
)
from pyromind_runtime.infrastructure.file_dashboard_store import FileDashboardStore
from pyromind_runtime.infrastructure.file_deployment_store import FileDeploymentStore


class PairedCutoverConflict(DeploymentConflictError):
    """A Project cutover precondition suitable for the user-facing API."""


def model_deployment_in_progress(projects_root: Path | str, project_id: str) -> bool:
    return FileDeploymentStore(projects_root).has_in_progress(project_id)


def require_paired_cutover(
    projects_root: Path, project_id: str, slot: RuntimeSlot
) -> PublishedGraph:
    project = ProjectStore(projects_root).load(project_id, owner_user_id=None).project
    if project.lifecycle != "frozen" or not project.active_release_id:
        raise PairedCutoverConflict("Publish the Project before switching models.")
    try:
        release = PublicationStore(projects_root).load_active(project_id)
    except FileNotFoundError as exc:
        raise PairedCutoverConflict(
            "The active Project release is unavailable."
        ) from exc
    if (
        slot.status != "ready"
        or slot.active_release_id != release.release_id
        or project.active_release_id != release.release_id
        or slot.tracer is None
        or not slot.tracer.resource_id
    ):
        raise PairedCutoverConflict(
            "The active Project release needs ready runtime resources."
        )
    require_drained_tracer(
        projects_root,
        project_id,
        slot.tracer.resource_id,
        release_id=release.release_id,
    )
    try:
        return deployment_training_release(release, published_by=release.published_by)
    except DeploymentConflictError as exc:
        raise PairedCutoverConflict(
            "当前发布版的 Train 或 Eval 配方暂无法自动绑定线上模型。"
        ) from exc


def stage_cutover_release(
    projects: ProjectStore,
    release: PublishedGraph,
    previous_release_id: str,
) -> None:
    project = projects.load(release.project_id, owner_user_id=None).project
    PublicationStore(projects.root).save(release)
    FileDashboardStore(projects.conversations_dir).inherit_release(
        project.conversation_id,
        release.project_id,
        previous_release_id,
        release.release_id,
    )


def finish_cutover_release(
    projects: ProjectStore,
    slots: RuntimeSlotStore,
    slot: RuntimeSlot,
    *,
    owner_user_id: str,
) -> None:
    previous_id = slot.deployment_previous_release_id
    if previous_id is None:
        return
    release_id = slot.active_release_id
    if not release_id:
        raise PairedCutoverConflict("The prepared model deployment release is missing.")
    project = projects.load(slot.project_id, owner_user_id=owner_user_id)
    publications = PublicationStore(projects.root)
    published = publications.load(project_id=slot.project_id, release_id=release_id)
    active = publications.load_active(slot.project_id)
    source_or_target = (previous_id, release_id)
    if (
        project.project.lifecycle != "frozen"
        or project.project.active_release_id not in source_or_target
        or active.release_id not in source_or_target
    ):
        raise PairedCutoverConflict(
            "The published release changed during model cutover."
        )
    if active.release_id != release_id:
        publications.activate(published)
    if project.project.active_release_id != release_id:
        projects.save(
            project.model_copy(
                update={
                    "project": project.project.model_copy(
                        update={"active_release_id": release_id, "frozen_at": utc_now()}
                    )
                }
            )
        )
    ReleaseVersions(projects.root, slot.project_id).follow_deployment(
        previous_id, release_id
    )
    archive_release(projects.root, published)
    slots.save(slot.model_copy(update={"deployment_previous_release_id": None}))


def require_drained_tracer(
    projects_root: Path, project_id: str, tracer_id: str, *, release_id: str
) -> None:
    schedule = FileBatchScheduleStore(projects_root).load(project_id)
    if schedule is not None and any(
        receipt.tracer_resource_id == tracer_id and receipt.status != "released"
        for receipt in schedule.receipts
    ):
        raise PairedCutoverConflict(
            "Finish the current scheduled Tracer batch before switching."
        )

    archives = project_directory(projects_root, project_id) / "acquisition_archives"
    for simulation in AcquisitionSimulationStore(projects_root).list(project_id):
        if simulation.status == "pending" and simulation.release_id == release_id:
            raise PairedCutoverConflict("当前版本有已预留的采集任务，请稍后重试。")
        if simulation.tracer_resource_id != tracer_id:
            continue
        if simulation.status in {"feeding", "waiting_batch", "graph_started"} or (
            simulation.status == "paused"
            and (simulation.collecting_batch is not None or simulation.batch_ids)
        ):
            raise PairedCutoverConflict(
                "Finish the current Tracer collection before switching."
            )
        if not simulation.auto_start_graph_run or not any(
            batch.claimed for batch in simulation.batches.values()
        ):
            continue
        for run_id in simulation.graph_run_ids:
            try:
                receipt = read_model(archives / f"{UUID(run_id)}.json", BatchReceipt)
            except FileNotFoundError:
                receipt = None
            if (
                receipt is None
                or receipt.tracer_resource_id != tracer_id
                or receipt.status != "released"
            ):
                raise PairedCutoverConflict(
                    "Wait for the previous Tracer batch to be archived "
                    "before switching."
                )
