"""Lifecycle operations under the same leases as publication and deployment."""

from __future__ import annotations

import re
import shutil
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import PurePosixPath
from typing import TYPE_CHECKING
from uuid import UUID

from filelock import FileLock, Timeout

from pyromind_agent_server.echomind_deployments import (
    PlatformDeploymentProvider,
    build_manual_deployment_service,
)
from pyromind_agent_server.echomind_graph_runs import (
    TERMINAL_GRAPH_RUN_STATUSES,
    GraphRunStore,
)
from pyromind_agent_server.echomind_lineage_storage import ArchiveOutbox
from pyromind_agent_server.echomind_model_reports import GraphModelReportStore
from pyromind_agent_server.echomind_publication import _with_lifecycle
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlot, RuntimeSlotStore
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore
from pyromind_agent_server.echomind_storage import (
    ProjectLease,
    ProjectLeaseTimeout,
    project_directory,
)
from pyromind_agent_server.echomind_storage_cleanup import (
    StorageCleanupError,
    StorageClusterMismatch,
)
from pyromind_runtime.domain.cleanup import CleanupScope, ScopeKind
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_deployments import TERMINAL_DEPLOYMENT_STATUSES
from pyromind_runtime.domain.storage_paths import StoragePathError, to_storage_api_path


if TYPE_CHECKING:
    from pyromind_agent_server.project_flywheel import ProjectFlywheelServices


def references(data: object) -> set[str]:
    if isinstance(data, dict):
        data = list(data.values())
    if isinstance(data, list):
        return {p for value in data for p in references(value)}
    if isinstance(data, str) and data.startswith("/workspace/"):
        try:
            return {to_storage_api_path(data)}
        except StoragePathError:
            pass
    return set()


class ProjectLifecycle:
    def __init__(self, service: ProjectFlywheelServices):
        self.service = service
        self.root = service.root
        self.runs = GraphRunStore(self.root)
        self.stages = ProjectRunStore(self.root)
        self.slots = RuntimeSlotStore(self.root)

    def _linked(self, conversation: str, context: RequestContext) -> tuple[str, ...]:
        return tuple(
            sorted(
                p.project_id
                for p in self.service.projects.list(owner_user_id=context.user_id)
                if p.conversation_id == conversation
            )
        )

    @contextmanager
    def locked(
        self, conversation: str, context: RequestContext, kind: ScopeKind, target: str
    ) -> Iterator[CleanupScope]:
        ids = self._linked(conversation, context)
        try:
            clusters = {
                self.service.projects.load(
                    pid, owner_user_id=context.user_id
                ).project.cluster
                for pid in ids
            }
            if len(clusters) > 1:
                raise StorageCleanupError(
                    "关联项目分属多个集群，请联系管理员核对项目的集群归属后重试。"
                )
            if context.x_cluster and clusters and context.x_cluster not in clusters:
                raise StorageClusterMismatch(next(iter(clusters)))
            with ExitStack() as stack:
                for pid in ids:
                    self.service._context(pid, context)
                    stack.enter_context(self.service.schedule_store.lease(pid))
                    stack.enter_context(
                        ProjectLease(self.root, pid, timeout_seconds=0).acquire()
                    )
                    folder = project_directory(self.root, pid)
                    for name in (
                        "runtime_slot.lock",
                        "acquisition_archives.lock",
                        "lineage/outbox.sqlite3.delivery.lock",
                    ):
                        stack.enter_context(FileLock(folder / name, timeout=0))
                if ids != self._linked(conversation, context):
                    raise ValueError("项目列表已变化，请重新预览。")
                yield self.describe(context, kind, target, ids)
        except (Timeout, BlockingIOError, ProjectLeaseTimeout):
            raise ValueError("项目正在更新，请稍后重试。") from None

    def _serving(self, pid: str, slot: RuntimeSlot | None):
        serving = slot.serving_inference if slot else None
        if not serving:
            return None
        return next(
            (
                r
                for r in reversed(self.service.deployment_store.list(pid))
                if r.status == "succeeded"
                and r.target
                and r.target.resource_id == serving.resource_id
                and r.model_uri == serving.model_uri
                and (
                    r.mode != "paired"
                    or (
                        slot
                        and slot.tracer
                        and r.target.tracer_resource_id
                        and slot.tracer.resource_id == r.target.tracer_resource_id
                    )
                )
            ),
            None,
        )

    def describe(
        self,
        context: RequestContext,
        kind: ScopeKind,
        target: str,
        ids: tuple[str, ...],
    ) -> CleanupScope:
        online = False
        resources: set[str] = set()
        owned: set[str] = set()
        protected: set[str] = set()
        unknown: set[str] = set()
        blocked = None
        found = False
        single_round = kind in ("development", "flywheel")
        for item in self.service.projects.list(owner_user_id=context.user_id):
            pid = item.project_id
            if single_round and pid not in ids:
                continue
            project = self.service.projects.load(pid, owner_user_id=context.user_id)
            slot = self.slots.load_optional(pid)
            selected = pid in ids and (kind != "offline" or pid == target)
            all_runs = self.runs.list(pid)
            current = (
                next(
                    (
                        r
                        for r in all_runs
                        if r.run_id == target and r.execution_mode == "published"
                    ),
                    None,
                )
                if selected and kind == "flywheel"
                else None
            )
            found |= bool(current or (kind == "offline" and selected))
            workspace = f"/.pyromind-agent/{item.conversation_id}"
            archive = to_storage_api_path(ArchiveOutbox(self.root, pid).storage_uri)
            if not single_round and (not selected or kind != "project"):
                protected.update(references(project.graph.model_dump(mode="json")))
                for run in all_runs:
                    protected.update(references(run.model_dump(mode="json")))
            stages = self.stages.list(pid)
            for stage in stages:
                if not (selected and kind == "project") and (
                    not current
                    or stage.graph_run_id != current.run_id
                    or stage.reused_from_stage_run_id
                ):
                    if not single_round:
                        protected.update(references(stage.model_dump(mode="json")))
                    elif not stage.reused_from_stage_run_id:
                        protected.update(references([r.uri for r in stage.output_refs]))
                    continue
                job_ids = {
                    t.provider_run_id for t in stage.task_runs if t.provider_run_id
                }
                for ref in stage.output_refs:
                    for path in references(ref.uri):
                        parts = PurePosixPath(path).parts
                        local = (
                            path.startswith(workspace + "/")
                            and len(parts) >= 5
                            and path != workspace + "/public_data/workflowPLAN.json"
                        )
                        archived = current is not None and path.startswith(
                            f"{archive}/runs/{UUID(target)}/"
                        )
                        exclusive = (
                            not path.startswith("/.pyromind-agent/")
                            and len(parts) >= 4
                            and job_ids.intersection(parts[2:])
                        )
                        if local or archived or exclusive:
                            owned.add(path)
                        else:
                            unknown.add(path)
            records = self.service.deployment_store.list(pid)
            for record in records:
                if record.status == "succeeded" and pid in ids:
                    protected.update(
                        references([record.model_uri, record.previous.model_uri])
                    )
            if slot and slot.serving_inference and pid in ids:
                protected.update(references(slot.serving_inference.model_uri))
            if not selected:
                continue
            active = self._serving(pid, slot)
            online |= bool(active and active.candidate_id)
            if slot:
                for resource in (slot.tracer, slot.serving_inference):
                    if resource and resource.resource_id:
                        resources.add(resource.resource_id)
                if (
                    slot.status == "initializing"
                    or slot.tracer_submission_pending
                    or slot.serving_inference_submission_pending
                    or (
                        slot.model_preparation
                        and slot.model_preparation.status
                        in ("running", "preparing", "uncertain")
                    )
                ):
                    blocked = "项目资源仍在准备，请稍后重试。"
            if any(
                r.status not in TERMINAL_DEPLOYMENT_STATUSES
                or r.cleanup_status == "pending"
                for r in records
            ):
                blocked = "模型切换或旧资源释放仍在进行。"
            if any(
                r.status not in TERMINAL_GRAPH_RUN_STATUSES for r in all_runs
            ) or any(
                s.status in {"pending", "running", "waiting_external"} for s in stages
            ):
                blocked = "项目有工作流在执行，请先停止或等待结束。"
            if kind == "project":
                owned.add(archive)
            if current:
                if current.status not in TERMINAL_GRAPH_RUN_STATUSES or (
                    slot and slot.active_graph_run_id == target
                ):
                    blocked = "运行中或暂停中的飞轮轮次不能删除。"
                owned.add(f"{archive}/runs/{UUID(target)}")
            schedule = self.service.schedule_store.load(pid)
            for receipt in schedule.receipts if schedule else ():
                if not (
                    kind in ("project", "offline")
                    or (current and receipt.run_id == target)
                ):
                    continue
                if receipt.status != "released":
                    blocked = "飞轮仍有未释放的批次，请先处理。"
                if (
                    current
                    and re.fullmatch(r"[A-Za-z0-9_-]+", receipt.tracer_resource_id)
                    and receipt.batch_index >= 0
                ):
                    for prefix in ("", "archives/"):
                        owned.add(
                            f"{workspace}/project-batches/{prefix}{receipt.tracer_resource_id}/{receipt.batch_index}"
                        )
        if kind in ("flywheel", "offline") and not found:
            raise FileNotFoundError(target)
        return CleanupScope(
            kind=kind,
            target=target,
            projects=ids,
            online=online,
            resources=tuple(sorted(resources)),
            owned=tuple(sorted(owned)),
            protected=tuple(sorted(protected)),
            unknown=tuple(sorted(unknown)),
            blocked=blocked,
        )

    def offline(self, scope: CleanupScope, context: RequestContext) -> None:
        for pid in scope.projects:
            if scope.kind == "offline" and pid != scope.target:
                continue
            project = self.service.projects.load(pid, owner_user_id=context.user_id)
            state = self.service.schedule_store.load(pid)
            if state:
                config = state.config.model_copy(update={"enabled": False})
                self.service.schedule_store.save(
                    state.model_copy(update={"config": config, "status": "disabled"})
                )
            slot = self.slots.load_optional(pid)
            if slot and (slot.tracer or slot.serving_inference):
                with build_manual_deployment_service(
                    projects_root=self.root,
                    project_id=pid,
                    context=replace(context, x_cluster=project.project.cluster),
                    credential_store=self.service.credential_store,
                    resolve_candidate=self.service._candidate,
                    cipher=self.service.cipher,
                ) as deployment:
                    provider = deployment.provider
                    if not isinstance(provider, PlatformDeploymentProvider):
                        raise RuntimeError("资源管理服务不可用。")
                    provider.offline(
                        slot, switched=self._serving(pid, slot) is not None
                    )
            if slot:
                self.slots.save(RuntimeSlot(project_id=pid))
            if project.project.lifecycle == "frozen":
                self.service.projects.save(
                    _with_lifecycle(project, lifecycle="development")
                )

    def discard_development(self, scope: CleanupScope) -> None:
        for pid in scope.projects:
            outbox = ArchiveOutbox(self.root, pid)
            root = to_storage_api_path(outbox.storage_uri) + "/"
            for path in scope.owned:
                if path.startswith(root + "dev/"):
                    outbox.discard_development(path.removeprefix(root))

    def remove_run(self, scope: CleanupScope) -> None:
        for pid in scope.projects:
            run = next(
                (r for r in self.runs.list(pid) if r.run_id == scope.target), None
            )
            if not run:
                continue
            folder = project_directory(self.root, pid)
            stages = self.stages.list_for_graph_run(
                project_id=pid, graph_run_id=run.run_id
            )
            reports = GraphModelReportStore(self.root).candidates_for_run(run, stages)
            self.runs.remember_deleted(run)
            ArchiveOutbox(self.root, pid).discard_run(run.run_id)
            for report in reports:
                for suffix in (".json", ".html.json"):
                    (
                        folder
                        / "model_reports"
                        / (str(UUID(report.candidate_id)) + suffix)
                    ).unlink(missing_ok=True)
            for stage in stages:
                for artifact in stage.artifacts:
                    if artifact.run_id == stage.run_id:
                        (
                            folder / "artifacts" / f"{UUID(artifact.artifact_id)}.json"
                        ).unlink(missing_ok=True)
                (folder / "runs" / f"{UUID(stage.run_id)}.json").unlink(missing_ok=True)
            shutil.rmtree(folder / "graph_runs" / str(UUID(run.run_id)))
            return
        raise FileNotFoundError(scope.target)

    def purge_archived(self, conversation: str, owner: str) -> None:
        for path in self.root.glob("*/project.json"):
            if path.parent.is_symlink() or path.is_symlink():
                continue
            project = self.service.projects._load_optional(path.parent.name)
            if (
                project
                and project.project.conversation_id == conversation
                and project.project.owner_user_id == owner
            ):
                if UUID(project.project.project_id) != UUID(path.parent.name):
                    raise ValueError("项目目录与项目记录不匹配。")
                if not self.service.projects._conversation_archived(project):
                    raise ValueError("会话尚未封存。")
                with ProjectLease(
                    self.root, path.parent.name, timeout_seconds=0
                ).acquire():
                    shutil.rmtree(path.parent)
