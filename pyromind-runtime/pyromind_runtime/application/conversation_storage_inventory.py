from __future__ import annotations

from pathlib import PurePosixPath

from pydantic import Field

from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.experiment_plans import ExperimentContext
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.storage_paths import (
    AGENT_STORAGE_ROOT,
    StoragePathError,
    to_storage_api_path,
)


class ConversationStorageInventory(ContractModel):
    online: bool = Field(default=False, exclude_if=lambda v: not v)
    resources: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)
    confirmation: str = Field(default="", exclude_if=lambda v: not v)
    blocked: str | None = Field(default=None, exclude_if=lambda v: v is None)
    estimated_bytes: int | None = Field(default=None, exclude_if=lambda v: v is None)
    delete_paths: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)
    unknown_paths: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)

    workspace: str
    registered_in_workspace: tuple[str, ...]
    registered_outside_workspace: tuple[str, ...]
    plan_input_paths: tuple[str, ...]
    referenced_by_other_plans: tuple[str, ...]


def _input_paths(plan: ExperimentContext) -> set[str]:
    resources = {
        to_storage_api_path(resource.storage_path)
        for resource in plan.resources
        if resource.storage_path
    }
    return resources | {
        to_storage_api_path(path)
        for task in plan.tasks
        if task.training_data is not None
        for path in task.training_data.splits.values()
    }


def conversation_storage_inventory(
    snapshot: ConversationSnapshot,
    plan: ExperimentContext | None,
    other_plans: tuple[ExperimentContext, ...] = (),
) -> ConversationStorageInventory:
    """Inventory recorded paths. Neither a path nor a prefix grants deletion."""
    root = PurePosixPath(AGENT_STORAGE_ROOT, snapshot.conversation_id)
    inside: set[str] = set()
    outside: set[str] = set()
    for run in snapshot.experiment_executions or ():
        for raw in (*run.execution_outputs.values(), *run.delivery_outputs.values()):
            try:
                path = to_storage_api_path(raw)
            except StoragePathError:
                continue
            if root in PurePosixPath(path).parents:
                inside.add(path)
            else:
                outside.add(path)
    references = {
        PurePosixPath(path) for other in other_plans for path in _input_paths(other)
    }
    protected = {path.as_posix() for path in references if path.is_relative_to(root)}
    for value in inside | outside | {root.as_posix()}:
        path = PurePosixPath(value)
        if any(path.is_relative_to(ref) for ref in references) or (
            path != root and any(ref.is_relative_to(path) for ref in references)
        ):
            protected.add(value)
    return ConversationStorageInventory(
        workspace=root.as_posix(),
        registered_in_workspace=tuple(sorted(inside)),
        registered_outside_workspace=tuple(sorted(outside)),
        plan_input_paths=tuple(sorted(_input_paths(plan))) if plan else (),
        referenced_by_other_plans=tuple(sorted(protected)),
    )
