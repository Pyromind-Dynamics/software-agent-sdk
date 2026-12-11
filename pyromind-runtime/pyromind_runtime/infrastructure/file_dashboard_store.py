"""Conversation-owned immutable templates and presentation selections."""

import fcntl
import hashlib
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import Field

from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.dashboards import DashboardContext, DashboardTemplate
from pyromind_runtime.domain.versions import fingerprint


class _State(ContractModel):
    templates: dict[str, DashboardTemplate] = Field(default_factory=dict)
    selections: dict[str, str] = Field(default_factory=dict)
    latest: dict[str, str] = Field(default_factory=dict)
    releases: dict[str, dict[str, str]] = Field(default_factory=dict)


def _scope_key(scope: DashboardContext) -> str:
    return fingerprint(
        [
            scope.project_id,
            scope.project_node_id,
            scope.phase,
            scope.graph_run_id,
            scope.release_id,
            scope.stage_run_id,
            scope.run_id,
            scope.report_version_id,
            scope.analysis_job_id,
            scope.candidate_id,
            scope.plan_sequence,
        ]
    )


def _node_key(project_id: str, node_id: str) -> str:
    return fingerprint([project_id, node_id])


class FileDashboardStore:
    def __init__(self, root: Path | str):
        self.root = Path(root)

    @contextmanager
    def _state(self, conversation_id: str) -> Iterator[_State]:
        if (
            not conversation_id
            or conversation_id in {".", ".."}
            or "/" in conversation_id
            or "\\" in conversation_id
        ):
            raise ValueError("Invalid dashboard conversation")
        directory = self.root / conversation_id / "product" / "dashboards"
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        path = directory / "index.json"
        with (directory / ".lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = (
                    _State.model_validate_json(path.read_text())
                    if path.exists()
                    else _State()
                )
                before = state.model_dump_json()
                yield state
                after = state.model_dump_json()
                if after != before:
                    temporary = directory / ".index.pending"
                    temporary.write_text(after, encoding="utf-8")
                    temporary.chmod(0o600)
                    os.replace(temporary, path)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def register(
        self, conversation_id: str, scope: DashboardContext, template: DashboardTemplate
    ) -> DashboardTemplate:
        with self._state(conversation_id) as state:
            stored = state.templates.setdefault(template.id, template)
            state.selections[_scope_key(scope)] = stored.id
            if scope.phase == "research":
                state.latest[_node_key(scope.project_id, scope.project_node_id)] = (
                    stored.id
                )
            return stored

    def select(
        self, conversation_id: str, scope: DashboardContext, *, inherit: bool = False
    ) -> DashboardTemplate | None:
        with self._state(conversation_id) as state:
            key = _scope_key(scope)
            identity = state.selections.get(key)
            if identity is None and scope.phase == "flywheel" and scope.release_id:
                identity = state.releases.get(
                    fingerprint([scope.project_id, scope.release_id]), {}
                ).get(scope.project_node_id)
            if identity is None and scope.phase == "research" and inherit:
                identity = state.latest.get(
                    _node_key(scope.project_id, scope.project_node_id)
                )
            if identity is None:
                return None
            template = state.templates[identity]
            if (
                template.project_id != scope.project_id
                or template.project_node_id != scope.project_node_id
                or hashlib.sha256(template.html.encode()).hexdigest() != template.sha256
            ):
                raise ValueError("Dashboard template identity or digest mismatch")
            state.selections.setdefault(key, identity)
            return template

    def freeze_release(
        self,
        conversation_id: str,
        project_id: str,
        release_id: str,
        node_ids: tuple[str, ...] | None = None,
    ) -> dict[str, str]:
        with self._state(conversation_id) as state:
            key = fingerprint([project_id, release_id])
            if key not in state.releases:
                nodes = (
                    node_ids
                    if node_ids is not None
                    else tuple(
                        dict.fromkeys(
                            t.project_node_id
                            for t in state.templates.values()
                            if t.project_id == project_id
                        )
                    )
                )
                state.releases[key] = {
                    node: identity
                    for node in nodes
                    if (identity := state.latest.get(_node_key(project_id, node)))
                }
            return dict(state.releases[key])

    def release_templates(
        self, conversation_id: str, project_id: str, release_id: str
    ) -> dict[str, str]:
        with self._state(conversation_id) as state:
            return dict(state.releases.get(fingerprint([project_id, release_id]), {}))

    def inherit_release(
        self,
        conversation_id: str,
        project_id: str,
        previous_release_id: str,
        release_id: str,
    ) -> None:
        with self._state(conversation_id) as state:
            previous = fingerprint([project_id, previous_release_id])
            current = fingerprint([project_id, release_id])
            state.releases.setdefault(current, dict(state.releases.get(previous, {})))
