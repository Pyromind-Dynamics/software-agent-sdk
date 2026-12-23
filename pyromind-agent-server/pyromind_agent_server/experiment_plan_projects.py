from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from pyromind_agent_server.echomind_graph_runs import GraphRunStore
from pyromind_agent_server.echomind_lineage_policy import lineage_enabled
from pyromind_agent_server.echomind_lineage_storage import ArchiveOutbox
from pyromind_agent_server.echomind_projects import ProjectInfo, ProjectStore
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlotStore
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore
from pyromind_agent_server.echomind_storage import (
    ProjectLease,
    ProjectLeaseTimeout,
    project_directory,
    write_model,
)
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.events import ExecutionResource
from pyromind_runtime.domain.experiment_plans import PlanOwner
from pyromind_runtime.domain.preparation import ProjectIdentity, ProjectView
from pyromind_runtime.infrastructure.file_deployment_store import FileDeploymentStore


def _require_restartable(root: Path, info: ProjectInfo) -> None:
    record = info.project
    project_id = record.project_id
    directory = project_directory(root, project_id)
    if (
        record.lifecycle != "development"
        or record.active_release_id
        or record.frozen_at
        or (directory / "active_release.json").exists()
    ):
        raise ValueError(
            "Only unpublished development Projects can restart preparation."
        )
    if (
        record.runtime_contract_sha256
        or record.validation_project_id
        or (directory / "adopted_debug_execution.json").exists()
        or any(
            node.executor != "contract_probe"
            or node.implementation_ref
            or "development_evidence" in node.config
            for node in info.graph.nodes
        )
    ):
        raise ValueError("Project already has an adopted execution plan.")
    if GraphRunStore(root).active(project_id) or any(
        run.status not in {"succeeded", "failed", "canceled"}
        for run in ProjectRunStore(root).list(project_id)
    ):
        raise ValueError("Finish active Project runs before restarting preparation.")
    slot = RuntimeSlotStore(root).load_optional(project_id)
    if FileDeploymentStore(root).has_in_progress(project_id) or (
        slot is not None
        and (
            slot.status in {"initializing", "ready", "degraded"}
            or slot.serving_inference
            or slot.tracer
            or slot.serving_inference_submission_pending
            or slot.tracer_submission_pending
            or slot.active_release_id
            or slot.active_graph_run_id
            or (
                slot.model_preparation
                and slot.model_preparation.status
                in {"preparing", "running", "uncertain"}
            )
        )
    ):
        raise ValueError("Project has active resources or a deployment in progress.")


class EchoMindExperimentPlanProjectBinder:
    def __init__(self, conversations_dir: Path | str) -> None:
        self._conversations_dir = Path(conversations_dir)

    @contextmanager
    def guard_restart(self, project: ProjectView, owner: PlanOwner) -> Iterator[None]:
        store = ProjectStore.for_conversations_dir(self._conversations_dir)
        directory = project_directory(store.root, project.project_id)
        path = directory / "project.json"
        with ExitStack() as lease:
            try:
                lease.enter_context(
                    ProjectLease(
                        store.root, project.project_id, timeout_seconds=1
                    ).acquire()
                )
                info = store.load(project.project_id, owner_user_id=owner.user_id)
                if (
                    project_directory(store.root, info.project.project_id) != directory
                    or info.project.conversation_id != owner.conversation_id
                    or project.conversation_id != owner.conversation_id
                ):
                    raise ValueError("Project does not belong to this conversation.")
                store.require_cluster(info, project.cluster)
                _require_restartable(store.root, info)
                write_model(path, info.project.model_copy(update={"preparing": True}))
            except ProjectLeaseTimeout as exc:
                raise ValueError("Project is busy. Retry shortly.") from exc
            except OSError as exc:
                raise ValueError(
                    "Project unavailable for this user or cluster."
                ) from exc
            try:
                yield
            except BaseException:
                write_model(path, info.project)
                raise

    def record_resource(
        self, identity: ProjectIdentity, owner: PlanOwner, resource: ExecutionResource
    ) -> None:
        if lineage_enabled(identity.project_id):
            box = ArchiveOutbox(
                self._conversations_dir.parent / "projects", identity.project_id
            )
            box.record_resource(owner.conversation_id, resource)

    def resources(self, identity: ProjectIdentity) -> list[JsonObject]:
        return ArchiveOutbox(
            self._conversations_dir.parent / "projects", identity.project_id
        ).resources()

    def bind_identity(self, identity: ProjectIdentity, owner: PlanOwner) -> None:
        ProjectStore.for_conversations_dir(self._conversations_dir).bind_identity(
            identity,
            conversation_id=owner.conversation_id,
            user_id=owner.user_id,
        )

    def bind_preparation(
        self, project: ProjectView, owner: PlanOwner, *, cluster: str
    ) -> None:
        ProjectStore.for_conversations_dir(self._conversations_dir).bind_preparation(
            project,
            cluster=cluster,
            owner_user_id=owner.user_id,
        )
