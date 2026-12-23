from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Protocol

from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.events import ExecutionResource
from pyromind_runtime.domain.experiment_plans import (
    PlanOwner,
)
from pyromind_runtime.domain.preparation import ProjectIdentity, ProjectView


class ExperimentPlanProjectBinder(Protocol):
    def guard_restart(
        self, project: ProjectView, owner: PlanOwner
    ) -> AbstractContextManager[None]: ...

    def record_resource(
        self, identity: ProjectIdentity, owner: PlanOwner, resource: ExecutionResource
    ) -> None: ...

    def resources(self, identity: ProjectIdentity) -> list[JsonObject]: ...

    def bind_identity(self, identity: ProjectIdentity, owner: PlanOwner) -> None: ...

    def bind_preparation(
        self, project: ProjectView, owner: PlanOwner, *, cluster: str
    ) -> None: ...
