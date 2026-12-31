"""Storage port for evaluation annotation artifacts.

The save protocol only ever creates new ``*.r{N}`` object names and reads
them back; it never relies on atomic overwrite semantics.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from pyromind_common.platform.dataset_replay import DatasetReplayPaths
from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.domain.context import RequestContext


WORKFLOW_ARTIFACT_MAX_BYTES = 512 * 1024 * 1024


class StorageReader(Protocol):
    def read(self, path: str) -> bytes: ...


class WorkflowStorageReader(StorageReader, Protocol):
    def list(self, prefix: str) -> set[str]: ...


WorkflowStorageResolver = Callable[[str, RequestContext], WorkflowStorageReader | None]


@runtime_checkable
class StorageFileDigestReader(Protocol):
    def file_sha256(self, path: str) -> str:
        """Hash an authorized Storage source without loading it as a replay asset."""
        ...


@runtime_checkable
class DatasetReplayReader(Protocol):
    def read(self, path: str) -> bytes: ...

    def verify_splits(self, paths: DatasetReplayPaths) -> tuple[int, str, str]: ...


@runtime_checkable
class TrainingDataReader(Protocol):
    def verify_training_data(self, spec: TrainingDataSpec) -> dict: ...


class EvaluationStorageMissingError(LookupError):
    """A Storage object is confirmed absent (the backend answered "not found").

    Implementations raise this only when absence is explicit. Transport,
    permission, payload, and size-limit failures must raise
    :class:`EvaluationStorageUnavailableError` instead — never this one.
    """


class EvaluationStorageUnavailableError(RuntimeError):
    """A Storage operation failed for a reason other than confirmed absence.

    Covers transport errors, rejected requests, business failures riding
    HTTP 200, and unexpected payloads. The operation may be retryable, and
    the failure must never be classified as "the object does not exist".
    """

    def __init__(self, message: str, *, retryable: bool | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable


class EvaluationStorageTooLargeError(EvaluationStorageUnavailableError):
    """An object could not be downloaded within the read limit."""


class EvaluationStorageAuthenticationError(EvaluationStorageUnavailableError):
    """The Storage portal requires the owning account to sign in again."""


class EvaluationUploadLoginRequired(EvaluationStorageAuthenticationError):
    """Authorization failed before any artifact data was sent."""


class EvaluationStorage(Protocol):
    """Byte-level access to one run's Storage output directory.

    Paths are Storage-relative (``<output_dir>/<name>``). Implementations
    must raise on failure: ``list`` returning an empty set means an empty
    directory, never an unreachable one.
    """

    def read(self, path: str) -> bytes: ...

    def write(self, path: str, payload: bytes) -> None: ...

    def list(self, prefix: str) -> set[str]:
        """Names directly inside ``prefix``; raises when unreachable."""
        ...


@runtime_checkable
class BoundedStorageReader(Protocol):
    def read_bounded(self, path: str, max_bytes: int) -> bytes:
        """Read the whole object or raise if it exceeds max_bytes."""
        ...


@runtime_checkable
class CheckpointDirectoryReader(Protocol):
    def list_checkpoints(self, prefix: str) -> set[str]:
        """List training directory entries or raise if the scan failed."""
        ...


@runtime_checkable
class DeletableEvaluationStorage(Protocol):
    """Optional garbage-collection capability of a storage implementation."""

    def delete(self, path: str) -> None: ...


@runtime_checkable
class EvidenceRangeReader(Protocol):
    def read_evidence_range(self, path: str, offset: int, size: int) -> bytes:
        """Read at most size bytes from an execution artifact, starting at offset."""
        ...
