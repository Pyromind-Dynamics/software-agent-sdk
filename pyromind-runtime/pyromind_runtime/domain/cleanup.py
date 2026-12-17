"""Server-derived cleanup scopes. Never accept filesystem paths from the UI."""

from __future__ import annotations

from typing import Literal

from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.versions import fingerprint


ScopeKind = Literal["development", "flywheel", "offline", "project"]


class CleanupScope(ContractModel):
    kind: ScopeKind
    target: str
    projects: tuple[str, ...] = ()
    online: bool = False
    resources: tuple[str, ...] = ()
    owned: tuple[str, ...] = ()
    protected: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    blocked: str | None = None
    revision: str = ""
    estimated_bytes: int | None = None

    def confirmation(self) -> str:
        return fingerprint(self.model_dump(mode="json", exclude={"estimated_bytes"}))
