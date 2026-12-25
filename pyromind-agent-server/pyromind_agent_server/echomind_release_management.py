"""Review version drafts without changing the live project's execution bindings."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from uuid import uuid4

from pyromind_agent_server.echomind_dashboard_metrics import freeze_dashboard_metrics
from pyromind_agent_server.echomind_deployment_release import (
    deployment_training_release,
)
from pyromind_agent_server.echomind_graph_runs import GraphRunStore
from pyromind_agent_server.echomind_projects import (
    ProjectInfo,
    ProjectNode,
    ProjectNodeInputBinding,
    ProjectStore,
)
from pyromind_agent_server.echomind_publication import (
    FOLLOW_SERVING_MODEL_CONFIG,
    ProjectPublicationService,
    PublicationStore,
    PublishedGraph,
    _with_lifecycle,
)
from pyromind_agent_server.echomind_publication_batches import (
    WaitingForBatch,
    require_publishable_batches,
)
from pyromind_agent_server.echomind_release_versions import (
    DraftProjectStore,
    ReleaseConflict,
    ReleaseDraft,
    ReleaseHistory,
    ReleaseVersions,
)
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlot, RuntimeSlotStore
from pyromind_agent_server.echomind_storage import (
    ProjectLease,
    canonical_sha256,
)
from pyromind_runtime.domain.base import utc_now
from pyromind_runtime.domain.echomind_deployments import DeploymentConflictError
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.storage_paths import (
    StoragePathError,
    normalize_workspace_path,
)
from pyromind_runtime.infrastructure.file_batch_schedule_store import (
    FileBatchScheduleStore,
)
from pyromind_runtime.infrastructure.file_dashboard_store import FileDashboardStore
from pyromind_runtime.infrastructure.file_deployment_store import FileDeploymentStore


def _follows_model(graph: PublishedGraph) -> bool:
    return any(
        node.type == "train"
        and "base_model" in node.inputs
        and node.inputs["base_model"].binding.kind == "runtime_slot"
        for node in graph.nodes
    )


def _current_draft_source(
    active: PublishedGraph, slot: RuntimeSlot | None
) -> PublishedGraph:
    if (
        slot is None
        or slot.status != "ready"
        or slot.active_release_id != active.release_id
        or slot.serving_inference is None
        or not slot.serving_inference.model_uri
    ):
        return active
    try:
        model = normalize_workspace_path(slot.serving_inference.model_uri)
    except StoragePathError:
        return active
    if not any(
        node.type == "train"
        and node.config.get(FOLLOW_SERVING_MODEL_CONFIG) is not False
        and (base := node.inputs.get("base_model")) is not None
        and base.binding.kind == "literal"
        and base.binding.value != model
        for node in active.nodes
    ):
        return active
    try:
        return deployment_training_release(active, published_by=active.published_by)
    except DeploymentConflictError:
        # Fixed workflows without a verifiable model binding remain editable.
        return active


def _working_node(node: ProjectNode, slot: RuntimeSlot | None) -> ProjectNode:
    base = node.inputs.get("base_model")
    if base is None or base.binding.kind != "runtime_slot":
        return node
    if not slot or not slot.serving_inference or not slot.serving_inference.model_uri:
        raise ReleaseConflict("请先恢复线上推理模型，再创建发布草稿。")
    binding = ProjectNodeInputBinding(
        kind="literal", value=slot.serving_inference.model_uri
    )
    return node.model_copy(
        update={
            "inputs": {
                **node.inputs,
                "base_model": base.model_copy(update={"binding": binding}),
            },
            "config": {**node.config, FOLLOW_SERVING_MODEL_CONFIG: True},
        }
    )


class ReleaseManager:
    def __init__(self, store: ProjectStore, project: ProjectInfo) -> None:
        self.store = store
        self.project_id = project.project.project_id
        self.owner = project.project.owner_user_id
        self.lease = ProjectLease(store.root, self.project_id)
        self.versions = ReleaseVersions(store.root, self.project_id)
        self.publications = PublicationStore(store.root)
        self.slots = RuntimeSlotStore(store.root)
        self.dashboards = FileDashboardStore(store.conversations_dir)

    def _current(self) -> tuple[ProjectInfo, PublishedGraph | None]:
        live = self.store.load(self.project_id, owner_user_id=self.owner)
        if live.project.lifecycle != "frozen":
            return live, None
        graph = self.publications.load_active(self.project_id)
        if graph.publication_mode != "production":
            return live, None
        if graph.release_id != live.project.active_release_id:
            raise ReleaseConflict("线上版本正在切换，请稍后重试。")
        if not self.versions.history().versions:
            # Only the active pointer proves publication in pre-history projects.
            self.versions.record(
                release_id=graph.release_id,
                published_by=graph.published_by,
                published_at=graph.published_at,
                summary="已有生产版本",
                dashboard_metrics=freeze_dashboard_metrics(
                    graph, live.project, self.store.conversations_dir
                ),
                dashboard_ids=self.dashboards.release_templates(
                    live.project.conversation_id, self.project_id, graph.release_id
                ),
            )
        return live, graph

    def catalog(self, *, include_runs: bool = True) -> ReleaseHistory:
        live = self.store.load(self.project_id, owner_user_id=self.owner)
        active = live.project.active_release_id
        if live.project.lifecycle != "frozen":
            active = None
        elif active != self.versions.history().active_release_id:
            with self.lease.acquire():
                _, graph = self._current()
                active = graph.release_id if graph else None
        return self.versions.catalog(active, include_runs=include_runs)

    @contextmanager
    def _publication_lease(self) -> Iterator[None]:
        # Match model cutover's lock order. No other operation may claim a batch
        # or persist an old slot while the active release pointers are updated.
        with ExitStack() as locks:
            try:
                locks.enter_context(
                    FileBatchScheduleStore(self.store.root).lease(self.project_id)
                )
                locks.enter_context(self.lease.acquire())
                locks.enter_context(
                    FileDeploymentStore(self.store.root).lease(self.project_id)
                )
            except (BlockingIOError, RuntimeError) as exc:
                raise WaitingForBatch("采集或资源检查正在进行，请稍后重试。") from exc
            yield

    def detail(self, version: int) -> PublishedGraph:
        entry = self.versions.history().version(version)
        return self.publications.load(
            project_id=self.project_id, release_id=entry.release_id
        )

    def _restore_source(self, version: int, active: PublishedGraph) -> PublishedGraph:
        entry = self.versions.history().version(version)
        source = self.publications.load(
            project_id=self.project_id, release_id=entry.release_ids[-1]
        )
        if not _follows_model(active):
            return source
        try:
            return deployment_training_release(source, published_by=source.published_by)
        except DeploymentConflictError as exc:
            raise ReleaseConflict("该版本无法安全绑定当前线上模型。") from exc

    def create(self, base_version: int, source_version: int | None) -> ReleaseDraft:
        with self.lease.acquire():
            live, active = self._current()
            history = self.versions.history()
            if (
                not active
                or base_version != history.active_version
                or active.release_id != history.active_release_id
            ):
                raise ReleaseConflict("当前生产版本已变更，请刷新后重试。")
            source = source_version if source_version is not None else base_version
            existing = self.versions.draft()
            if existing and existing.base_version == base_version:
                if existing.source_version != source:
                    raise ReleaseConflict("已有其他版本的发布草稿，请先完成或放弃。")
                return existing
            slot = self.slots.load_optional(self.project_id)
            if source == base_version:
                release = _current_draft_source(active, slot)
                summary = (
                    "训练与评测基模跟随线上 Inference"
                    if release.release_id != active.release_id
                    else ""
                )
            else:
                release = self._restore_source(source, active)
                summary = f"从 V{source} 恢复"
            project = _with_lifecycle(live, lifecycle="development")
            working = project.graph.model_copy(
                update={
                    "graph_id": release.source_graph_id,
                    "nodes": [_working_node(node, slot) for node in release.nodes],
                    "edges": release.edges,
                }
            )
            return self.versions.save_draft(
                ReleaseDraft(
                    base_version=base_version,
                    source_version=source,
                    original_graph_digest=canonical_sha256(
                        working.model_dump(mode="json")
                    ),
                    project=ProjectInfo(project=project.project, graph=working),
                    summary=summary,
                )
            )

    def update(
        self, draft_id: str, step: int | None, summary: str | None
    ) -> ReleaseDraft:
        with self.lease.acquire():
            draft = self.versions.editable(draft_id)
            return self.versions.save_draft(
                draft.model_copy(
                    update={
                        "step": step if step is not None else draft.step,
                        "summary": summary if summary is not None else draft.summary,
                    }
                )
            )

    def discard(self, draft_id: str) -> None:
        with self.lease.acquire():
            self.versions.require_draft(draft_id)
            self.versions.draft_path.unlink()

    def _ready_slot(self, active: PublishedGraph) -> RuntimeSlot:
        slot = self.slots.load_optional(self.project_id)
        if (
            not slot
            or slot.status != "ready"
            or slot.active_release_id != active.release_id
            or slot.active_graph_run_id
            or slot.deployment_previous_release_id
            or not slot.tracer
            or not slot.tracer.resource_id
            or not slot.serving_inference
            or slot.tracer.target_inference_resource_id
            != slot.serving_inference.resource_id
        ):
            raise ReleaseConflict("请先检查当前版本的 Inference 和 Tracer 及运行状态。")
        require_publishable_batches(
            self.store.root,
            self.project_id,
            slot.tracer.resource_id,
            release_id=active.release_id,
        )
        return slot

    def submit(
        self,
        draft_store: DraftProjectStore,
        *,
        published_by: str,
        expected_base_version: int | None,
        expected_contract_sha256: str | None,
        validation_project_id: str | None,
        summary: str | None,
        schedule: bool = False,
    ) -> PublishedGraph | ReleaseDraft:
        with self._publication_lease():
            live, active = self._current()
            draft = self.versions.editable(draft_store.draft_id)
            if (
                not active
                or expected_base_version != draft.base_version
                or not expected_contract_sha256
            ):
                raise ReleaseConflict("发布依据已过期，请重新审阅版本。")
            run = GraphRunStore(self.store.root).active(self.project_id)
            if run and (not schedule or run.execution_mode != "published"):
                raise ReleaseConflict("当前轮次尚未结束，请等待完成或选择下一轮生效。")
            if FileDeploymentStore(self.store.root).has_in_progress(self.project_id):
                raise ReleaseConflict("线上模型正在切换，请稍后发布。")
            working = draft_store.load(self.project_id, owner_user_id=self.owner)
            service = ProjectPublicationService(
                self.store.root, project_store=draft_store
            )
            reviewed = service._compile_reviewed_execution(
                project=working,
                expected_contract_sha256=expected_contract_sha256,
                validation_project_id=validation_project_id,
                publication_mode="production",
            )
            message = (draft.summary if summary is None else summary).strip()
            validate_persisted_payload(message)
            restore = (
                draft.source_version != draft.base_version
                and draft.unchanged
                and not validation_project_id
                and not reviewed.adopted_debug_run
            )
            recipe = (
                self._restore_source(draft.source_version, active)
                if restore
                else reviewed
            )
            candidate = PublishedGraph.build(
                project_id=self.project_id,
                release_id=str(uuid4()),
                published_by=published_by,
                publication_mode="production",
                source_graph_id=recipe.source_graph_id,
                source_graph_digest=recipe.source_graph_digest,
                runtime_requirements=recipe.runtime_requirements,
                promotion_policy=recipe.promotion_policy,
                nodes=recipe.nodes,
                edges=recipe.edges,
                adopted_debug_run=recipe.adopted_debug_run,
            )
            if _follows_model(active) and not _follows_model(candidate):
                raise ReleaseConflict("线上模型绑定已变更，请重新创建草稿。")
            slot = None if schedule else self._ready_slot(active)
            self.publications.save(candidate)
            cid = working.project.conversation_id
            if restore:
                self.dashboards.inherit_release(
                    cid,
                    self.project_id,
                    self.versions.history().version(draft.source_version).release_id,
                    candidate.release_id,
                )
            self.dashboards.freeze_release(
                cid,
                self.project_id,
                candidate.release_id,
                tuple(node.id for node in candidate.nodes),
            )
            draft = draft.model_copy(
                update={"summary": message, "step": 4, "schedule_error": None}
            )
            if schedule:
                return self.versions.save_draft(
                    draft.model_copy(
                        update={
                            "scheduled_release_id": candidate.release_id,
                            "scheduled_at": utc_now(),
                        }
                    )
                )
            assert slot is not None
            return self._activate(live, draft, candidate, slot)

    def activate_scheduled(self) -> None:
        if not self.versions.publication_pending():
            return
        try:
            with self._publication_lease():
                self._apply_pending()
        except WaitingForBatch:
            return

    def _apply_pending(self) -> None:
        draft = self.versions.draft()
        if not draft or not draft.scheduled_release_id:
            return
        if GraphRunStore(self.store.root).active(
            self.project_id
        ) or FileDeploymentStore(self.store.root).has_in_progress(self.project_id):
            return
        try:
            live, active = self._current()
            if (
                not active
                or self.versions.history().active_version != draft.base_version
            ):
                raise ReleaseConflict("已排期的版本基线发生变更。")
            candidate = self.publications.load(
                project_id=self.project_id, release_id=draft.scheduled_release_id
            )
            if (
                candidate.publication_mode != "production"
                or candidate.published_by != self.owner
            ):
                raise ReleaseConflict("版本不属于当前项目。")
            if _follows_model(active) and not _follows_model(candidate):
                raise ReleaseConflict("线上模型绑定已变更，请重新创建草稿。")
            self._activate(live, draft, candidate, self._ready_slot(active))
        except WaitingForBatch:
            return
        except (ValueError, FileNotFoundError):
            self.versions.save_draft(
                draft.model_copy(
                    update={
                        "scheduled_release_id": None,
                        "scheduled_at": None,
                        "schedule_error": "生效失败，请检查方案及常驻资源。",
                    }
                )
            )

    def _activate(
        self,
        live: ProjectInfo,
        draft: ReleaseDraft,
        candidate: PublishedGraph,
        slot: RuntimeSlot,
    ) -> PublishedGraph:
        dashboard_ids = self.dashboards.release_templates(
            live.project.conversation_id, self.project_id, candidate.release_id
        )
        try:
            self.slots.save(
                slot.model_copy(update={"active_release_id": candidate.release_id})
            )
            self.publications.publish_project(
                candidate,
                self.store,
                live,
                working=draft.project,
                published_by=candidate.published_by,
                summary=draft.summary or f"基于 V{draft.source_version} 发布",
                source_version=draft.source_version,
                dashboard_ids=dashboard_ids,
            )
        except Exception:
            self.slots.save(slot)
            raise
        self.versions.draft_path.unlink(missing_ok=True)
        return candidate
