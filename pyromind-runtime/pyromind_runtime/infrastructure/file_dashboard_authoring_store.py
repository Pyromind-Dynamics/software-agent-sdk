"""Atomic presentation jobs and process-owned execution claims."""

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import Field

from pyromind_runtime.domain.base import ContractModel, utc_now
from pyromind_runtime.domain.dashboard_authoring import DashboardAuthoringJob


class _State(ContractModel):
    jobs: dict[str, DashboardAuthoringJob] = Field(default_factory=dict)


def _execution_identity(
    job: DashboardAuthoringJob,
) -> tuple[str, str, int | None, str, str | None]:
    return (
        job.project_id,
        job.query.project_node_id,
        job.expected_scope.plan_sequence,
        job.expected_config_version,
        job.expected_scope.run_id,
    )


def _priority(job: DashboardAuthoringJob) -> int:
    if job.trigger == "user":
        return 2
    return 1 if job.candidate is not None else 0


class FileDashboardAuthoringStore:
    def __init__(self, root: Path | str):
        self.root = Path(root)

    def _directory(self, conversation_id: str) -> Path:
        if (
            not conversation_id
            or conversation_id in {".", ".."}
            or "/" in conversation_id
            or "\\" in conversation_id
        ):
            raise ValueError("Invalid dashboard conversation")
        directory = self.root / conversation_id / "product" / "dashboards"
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        return directory

    @contextmanager
    def _state(self, conversation_id: str) -> Iterator[_State]:
        directory = self._directory(conversation_id)
        path = directory / "jobs.json"
        with (directory / ".jobs.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = (
                    _State.model_validate_json(path.read_text(encoding="utf-8"))
                    if path.exists()
                    else _State()
                )
                before = state.model_dump_json()
                yield state
                after = state.model_dump_json()
                if after != before:
                    temporary = directory / ".jobs.pending"
                    temporary.write_text(after, encoding="utf-8")
                    temporary.chmod(0o600)
                    os.replace(temporary, path)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def list_jobs(self, conversation_id: str) -> tuple[DashboardAuthoringJob, ...]:
        with self._state(conversation_id) as state:
            return tuple(state.jobs.values())

    def get(self, conversation_id: str, job_id: str) -> DashboardAuthoringJob:
        with self._state(conversation_id) as state:
            return state.jobs[job_id]

    def ensure(self, job: DashboardAuthoringJob) -> DashboardAuthoringJob:
        with self._state(job.conversation_id) as state:
            existing = next(
                (item for item in state.jobs.values() if item.identity == job.identity),
                None,
            )
            if existing is not None:
                if existing.request_fingerprint != job.request_fingerprint:
                    raise ValueError(
                        "Dashboard request_id was used for another request"
                    )
                return existing
            preferred = next(
                (
                    previous
                    for previous in state.jobs.values()
                    if previous.status in {"queued", "running"}
                    and _execution_identity(previous) == _execution_identity(job)
                    and _priority(previous) > _priority(job)
                ),
                None,
            )
            if preferred is not None:
                return preferred
            for identity, previous in tuple(state.jobs.items()):
                if (
                    previous.project_id == job.project_id
                    and previous.query.project_node_id == job.query.project_node_id
                    and previous.status in {"queued", "running"}
                ):
                    state.jobs[identity] = previous.model_copy(
                        update={
                            "status": "superseded",
                            "error_code": "newer_request",
                            "updated_at": utc_now(),
                        }
                    )
            state.jobs[job.job_id] = job
            return job

    def save(self, job: DashboardAuthoringJob) -> DashboardAuthoringJob:
        with self._state(job.conversation_id) as state:
            previous = state.jobs[job.job_id]
            if previous.status == "superseded":
                return previous
            state.jobs[job.job_id] = job
            return job

    @contextmanager
    def claim(self, conversation_id: str, job_id: str) -> Iterator[bool]:
        if not job_id or any(
            character not in "0123456789abcdef-" for character in job_id
        ):
            raise ValueError("Invalid dashboard job identity")
        directory = self._directory(conversation_id)
        with (directory / f".job-{job_id}.lock").open("a", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
