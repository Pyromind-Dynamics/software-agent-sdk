"""Narrow write-once archive capability for one authorized Project."""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from pyromind_runtime.domain.context import RequestContext


class ArchiveConflict(ValueError):
    """The stable archive identity already names different evidence."""


class ArchiveRejected(ValueError):
    """An object cannot be safely frozen by this archive writer."""


class LineageWriter(Protocol):
    def put(self, relative_path: str, payload: bytes) -> tuple[str, int]: ...

    def copy(
        self, relative_path: str, source: str, expected_sha256: str | None
    ) -> tuple[str, int]: ...


@runtime_checkable
class LineageWorkspaceProvider(Protocol):
    def recorded_lineage_writer(
        self,
        conversation_id: str,
        project_id: str,
        *,
        context: RequestContext | None = None,
    ) -> LineageWriter | None: ...


type LineageStorageResolver = Callable[[str, RequestContext, str], LineageWriter | None]
