from contextlib import AbstractContextManager
from typing import Protocol

from pyromind_runtime.domain.project_storage import (
    ProjectStorageBinding,
    StorageProxyConfig,
)


class StorageBindingBlocked(RuntimeError):
    """A credential-free reason why the explicitly bound Sandbox is unusable."""


class StorageBindingVerifier(Protocol):
    @property
    def cluster(self) -> str: ...

    def verify(self, config: StorageProxyConfig) -> None: ...


class StorageSandboxProvisioner(Protocol):
    def create_or_find(self, project_id: str) -> StorageProxyConfig: ...

    def wait_until_running(self, config: StorageProxyConfig) -> None: ...


class ProjectStorageBindingStore(Protocol):
    def load(self, project_id: str) -> ProjectStorageBinding | None: ...

    def save(self, binding: ProjectStorageBinding) -> None: ...

    def lease(self, project_id: str) -> AbstractContextManager[None]: ...
