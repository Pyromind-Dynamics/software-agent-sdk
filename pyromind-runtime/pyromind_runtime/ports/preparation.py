from __future__ import annotations

from typing import Protocol, runtime_checkable

from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_plans import ExperimentContext, PlanOwner
from pyromind_runtime.domain.preparation import (
    IterationReward,
    PreparationBaseline,
    PreparationState,
    ProjectIdentity,
    ProjectView,
)
from pyromind_runtime.domain.reward_bundle import RewardBundle


class PreparationStore(Protocol):
    def missing_conversation_ids(self, owners: list[PlanOwner]) -> set[str]: ...

    def initialize(self, owner: PlanOwner) -> None: ...

    def ensure_identity(
        self, owner: PlanOwner, cluster: str | None
    ) -> ProjectIdentity: ...

    def identity(self, owner: PlanOwner) -> ProjectIdentity | None: ...

    def set_name(
        self, owner: PlanOwner, name: str, *, expected: str | None = None
    ) -> bool: ...

    def get(self, owner: PlanOwner) -> PreparationState: ...

    def save(
        self, owner: PlanOwner, view: PreparationState, expected_revision: int
    ) -> PreparationState: ...

    def save_reward_review(
        self, owner: PlanOwner, view: PreparationState, expected_revision: int
    ) -> PreparationState: ...

    def save_iteration(
        self, owner: PlanOwner, view: PreparationState, expected_revision: int
    ) -> PreparationState: ...

    def save_sft_init(
        self, owner: PlanOwner, project: ProjectView, baseline: PreparationBaseline
    ) -> None: ...

    def restart_preparation(
        self,
        owner: PlanOwner,
        expected_revision: int,
        *,
        cluster: str | None,
        reuse_baseline: bool = False,
    ) -> PreparationState: ...

    def save_iteration_review(
        self, owner: PlanOwner, current: PreparationState, review: IterationReward
    ) -> None: ...

    def approve_reward(
        self, owner: PlanOwner, request_id: str, bundle: RewardBundle
    ) -> bool: ...

    def invalidate(self, owner: PlanOwner, command_id: str) -> int | None: ...

    def project(self, owner: PlanOwner) -> ProjectView | None: ...

    def storage_reference_plans(
        self, owner: PlanOwner
    ) -> tuple[ExperimentContext | None, tuple[ExperimentContext, ...]]: ...

    def cleanup_plan(
        self,
        owner: PlanOwner,
        *,
        expected_revision: int | None = None,
        remaining: PreparationState | None = None,
    ) -> None: ...

    def approve_project_extension(
        self, owner: PlanOwner, expected_version: int
    ) -> PreparationState: ...

    def activate(
        self,
        owner: PlanOwner,
        expected_revision: int,
        command_id: str,
        *,
        cluster: str | None = None,
    ) -> ProjectView: ...


@runtime_checkable
class PreparationSnapshotReader(Protocol):
    def read_preparation_snapshot(
        self, owner: PlanOwner
    ) -> tuple[PreparationState, ProjectView | None, ProjectIdentity | None]:
        """Read the preparation and its optional project in one database view."""
        ...


@runtime_checkable
class ResourceMediaReader(Protocol):
    def read_media(self, path: str, context: RequestContext) -> tuple[bytes, str]:
        """Read a bounded raster preview with current request credentials."""
        ...
