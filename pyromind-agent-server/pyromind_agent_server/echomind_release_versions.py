"""Project release events have identities distinct from their graph snapshots."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from pyromind_agent_server.echomind_dashboard_metrics import DashboardMetric
from pyromind_agent_server.echomind_graph_runs import GraphRunStore
from pyromind_agent_server.echomind_projects import ProjectInfo, ProjectStore
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlotStore
from pyromind_agent_server.echomind_storage import (
    canonical_sha256,
    canonical_uuid,
    project_directory,
    read_model,
    write_model,
)
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.infrastructure.file_batch_schedule_store import (
    FileBatchScheduleStore,
)


class ReleaseConflict(ValueError):
    pass


class ReleaseVersion(BaseModel):
    model_config = ConfigDict(frozen=True)
    version: int = Field(ge=1)
    release_id: str
    release_ids: tuple[str, ...]
    published_at: datetime
    published_by: str
    summary: str = Field(max_length=500)
    source_version: int | None = None
    first_round: int | None = None
    run_ids: tuple[str, ...] = ()
    resource_config: dict[str, int | str | bool] = Field(default_factory=dict)
    dashboard_ids: dict[str, str] = Field(default_factory=dict)
    dashboard_metrics: tuple[DashboardMetric, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ReleaseDraft(BaseModel):
    model_config = ConfigDict(frozen=True)
    draft_id: str = Field(default_factory=lambda: str(uuid4()))
    base_version: int
    source_version: int
    step: int = Field(default=1, ge=1, le=4)
    summary: str = Field(default="", max_length=500)
    project: ProjectInfo
    original_graph_digest: str
    scheduled_at: datetime | None = None
    scheduled_release_id: str | None = None
    schedule_error: str | None = None

    @property
    def unchanged(self) -> bool:
        return self.original_graph_digest == canonical_sha256(
            self.project.graph.model_dump(mode="json")
        )


class ReleaseHistory(BaseModel):
    model_config = ConfigDict(frozen=True)
    versions: tuple[ReleaseVersion, ...] = ()
    draft: ReleaseDraft | None = None
    active_release_id: str | None = None
    active_version: int | None = None

    def version(self, number: int) -> ReleaseVersion:
        if number < 1 or number > len(self.versions):
            raise ReleaseConflict("发布版本不存在，请刷新版本历史。")
        record = self.versions[number - 1]
        if record.version != number:
            raise ReleaseConflict("版本记录不一致，无法继续发布。")
        return record


class ReleaseVersions:
    """Mutations run under the same ProjectLease as publication and GraphRun start."""

    def __init__(self, root: Path, project_id: str) -> None:
        self.root = root
        self.project_id = canonical_uuid(project_id, kind="project")
        self.directory = project_directory(root, project_id)
        self.path = self.directory / "release_history.json"
        self.draft_path = self.directory / "release_draft.json"

    def history(self) -> ReleaseHistory:
        try:
            return read_model(self.path, ReleaseHistory)
        except FileNotFoundError:
            return ReleaseHistory()

    def draft(self, draft_id: str | None = None) -> ReleaseDraft | None:
        try:
            draft = read_model(self.draft_path, ReleaseDraft)
        except FileNotFoundError:
            return None
        if (
            canonical_uuid(draft.project.project.project_id, kind="project")
            != self.project_id
        ):
            raise ReleaseConflict("草稿归属不一致。")
        if draft_id is not None and draft_id != draft.draft_id:
            raise ReleaseConflict("发布草稿已变更，请重新打开。")
        return draft

    def publication_pending(self) -> bool:
        draft = self.draft()
        return bool(
            draft
            and draft.scheduled_at
            and self.history().active_version == draft.base_version
        )

    def require_draft(self, draft_id: str) -> ReleaseDraft:
        draft = self.draft(draft_id)
        if draft is None or self.history().active_version != draft.base_version:
            raise ReleaseConflict("发布草稿已经失效，请刷新后重试。")
        return draft

    def editable(self, draft_id: str) -> ReleaseDraft:
        draft = self.require_draft(draft_id)
        if draft.scheduled_at:
            raise ReleaseConflict("此草稿已排期，请先取消发布。")
        return draft

    def save_draft(self, draft: ReleaseDraft) -> ReleaseDraft:
        validate_persisted_payload(draft.summary)
        write_model(self.draft_path, draft)
        return draft

    def resource_config(self) -> dict[str, int | str | bool]:
        slot = RuntimeSlotStore(self.root).load_optional(self.project_id)
        result: dict[str, int | str | bool] = {}
        if slot and slot.tracer:
            config = slot.tracer.buffer_config
            result.update(
                batch_size=config.batch_size,
                trajectory_buffer_size=config.trajectory_buffer_size,
                time_per_round_seconds=config.time_per_round_seconds,
            )
        if slot and slot.serving_inference_create:
            result.update(
                gpu_card=slot.serving_inference_create.gpu_card,
                gpu_count=slot.serving_inference_create.gpu_count,
            )
        schedule = FileBatchScheduleStore(self.root).load(self.project_id)
        if schedule:
            result.update(
                auto_trigger=schedule.config.enabled,
                poll_interval_seconds=schedule.config.poll_interval_seconds,
            )
        return result

    def record(
        self,
        *,
        release_id: str,
        published_at: datetime,
        published_by: str,
        summary: str,
        dashboard_ids: dict[str, str],
        dashboard_metrics: tuple[DashboardMetric, ...] | None = None,
        source_version: int | None = None,
    ) -> ReleaseHistory:
        previous = self.history()
        validate_persisted_payload(summary)
        record = ReleaseVersion(
            version=len(previous.versions) + 1,
            release_id=release_id,
            release_ids=(release_id,),
            published_at=published_at,
            published_by=published_by,
            summary=summary,
            source_version=source_version,
            dashboard_ids=dashboard_ids,
            dashboard_metrics=dashboard_metrics,
            resource_config=self.resource_config(),
        )
        history = ReleaseHistory(
            versions=(*previous.versions, record),
            active_version=record.version,
            active_release_id=release_id,
        )
        write_model(self.path, history)
        return history

    def follow_deployment(self, previous: str, current: str) -> None:
        history = self.history()
        if not history.versions or history.active_release_id != previous:
            return
        latest = history.versions[-1]
        updated = latest.model_copy(
            update={"release_ids": (*latest.release_ids, current)}
        )
        write_model(
            self.path,
            history.model_copy(
                update={
                    "versions": (*history.versions[:-1], updated),
                    "active_release_id": current,
                }
            ),
        )

    def catalog(
        self, active: str | None, *, include_runs: bool = True
    ) -> ReleaseHistory:
        history = self.history()
        if active is not None and active != history.active_release_id:
            raise ReleaseConflict("当前发布版本已变化，请刷新。")
        runs = (
            GraphRunStore(self.root).list(self.project_id)
            if include_runs and history.versions
            else []
        )
        grouped: dict[int, list[tuple[int, str]]] = {}
        by_id: dict[str, list[ReleaseVersion]] = {}
        for version in history.versions:
            for release_id in version.release_ids:
                by_id.setdefault(release_id, []).append(version)
        for run in runs:
            if run.execution_mode != "published":
                continue
            for version in reversed(by_id.get(run.release_id, [])):
                if run.created_at >= version.published_at:
                    grouped.setdefault(version.version, []).append(
                        (run.round_no, run.run_id)
                    )
                    break
        entries = []
        for version in history.versions:
            rounds = sorted(grouped.get(version.version, []))
            entries.append(
                version.model_copy(
                    update={
                        "first_round": rounds[0][0] if rounds else None,
                        "run_ids": tuple(identity for _, identity in rounds),
                    }
                )
            )
        draft = self.draft() if active else None
        return ReleaseHistory(
            versions=tuple(entries),
            active_version=history.active_version if active else None,
            active_release_id=active,
            draft=draft
            if draft and draft.base_version == history.active_version
            else None,
        )


class DraftProjectStore(ProjectStore):
    """Scope existing compilation and debug operations to one editable graph."""

    def __init__(self, store: ProjectStore, project_id: str, draft_id: str) -> None:
        super().__init__(store.root, conversations_dir=store.conversations_dir)
        self.live = store
        self.versions = ReleaseVersions(self.root, project_id)
        self.draft_id = canonical_uuid(draft_id, kind="draft")

    def load(self, project_id: str, *, owner_user_id: str | None) -> ProjectInfo:
        live = self.live.load(project_id, owner_user_id=owner_user_id)
        if (
            canonical_uuid(live.project.project_id, kind="project")
            != self.versions.project_id
        ):
            return live
        draft = self.versions.editable(self.draft_id)
        current = draft.project.project
        if (
            live.project.lifecycle != "frozen"
            or live.project.active_release_id
            != self.versions.history().active_release_id
            or current.owner_user_id != live.project.owner_user_id
            or current.cluster != live.project.cluster
            or current.conversation_id != live.project.conversation_id
            or current.lifecycle != "development"
        ):
            raise ReleaseConflict("线上项目与草稿不一致，请刷新后重试。")
        return draft.project

    def save(self, project: ProjectInfo) -> ProjectInfo:
        if (
            canonical_uuid(project.project.project_id, kind="project")
            != self.versions.project_id
            or project.project.lifecycle != "development"
        ):
            raise ReleaseConflict("只能修改当前草稿。")
        draft = self.versions.editable(self.draft_id)
        self.versions.save_draft(draft.model_copy(update={"project": project}))
        return project
