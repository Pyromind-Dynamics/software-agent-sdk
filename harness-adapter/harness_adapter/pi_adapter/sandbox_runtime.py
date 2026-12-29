"""Session-scoped sandbox lifecycle for the Pi execution plane.

The control plane (agent-server) owns credentials and container lifecycle; the
Pi runner only receives an endpoint when it is about to touch the execution
workspace. The access key therefore never reaches the runner's start frame, the
persisted ``sandbox.json``, or the logs.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import shlex
import tarfile
import tempfile
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from filelock import AsyncFileLock, FileLock
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.models import (
    ResourceConfig,
    SandboxRequest,
    SandboxResponse,
    SandboxType,
    VolumeMount,
)
from pyromind_sdk.client.sandbox import SandboxClient

from harness_adapter.pi_adapter.business_tool_host import (
    DEBUG_STATE_RELATIVE_PATH,
    PyromindBusinessToolHost,
    ToolExecutionContext,
    _auth_token,
    _debug_attempts,
    _execution_target,
    _forward_headers,
    sandbox_dataflow_environment,
)
from harness_adapter.pi_adapter.persistence import PiSessionFiles, _atomic_json
from harness_adapter.pi_adapter.platform_helper_bundle import (
    build_platform_helper_wheel,
)
from harness_adapter.pi_adapter.protocol import (
    SandboxAuthorizationRequired,
    SandboxEndpointError,
)
from harness_adapter.pi_adapter.sandbox_workspace import SandboxWorkspace
from harness_adapter.pi_adapter.sdk_environment import (
    PLATFORM_SDK_WHEEL,
    SANDBOX_SDK_DIRECTORY,
    SANDBOX_SDK_PYTHON,
    PlatformSDKSetupError,
    sandbox_sdk_bootstrap_command,
)
from pyromind_common.tools.sandbox import (
    create_sandbox_api_client,
    run_terminal_command,
    terminal_base_url,
    write_sandbox_file,
)
from pyromind_common.tools.workflow_debug.execution import WORKFLOW_ATTEMPT_STATE_KEY


logger = logging.getLogger(__name__)

DEFAULT_MOUNT_PATH = "/workspace"
# Node-side path the platform exposes the user Storage on. The container only
# sees it when the create request asks for the mount.
STORAGE_HOST_PATH = "/workspace"
PYROMIND_AGENT_STORAGE_ROOT = "/.pyromind-agent"
# Resource archives are cached inside the user's own Storage mount, next to the
# conversation workspaces. The skills tree is identical for every conversation
# of one deployment, so a conversation which finds its digest already there
# unpacks it from the mount instead of uploading it again.
PYROMIND_AGENT_RESOURCES_ROOT = "/.pyromind-agent-resources"
# The workspace symlink that used to expose the Storage mount under a short
# relative name. Storage is addressed by its mount path now, so the link is only
# remembered here to clear it out of workspaces laid out by an older runtime.
LEGACY_STORAGE_ALIAS = "storage"
# Version 6 was used both with and without the read-only prepared volume.
_WORKSPACE_LAYOUT_VERSION = 7
# The platform rejects a create request without memory; mirror the sandbox
# tool's own fallback (platform minimum 4 vCPU, 1:2 vCPU:memory ratio).
DEFAULT_CPU = "4"
DEFAULT_MEMORY = "8Gi"
_READY_STATUSES = frozenset({"running"})
_RESUMABLE_STATUSES = frozenset({"paused", "stopped"})
# A resumed container reports these statuses while its pod is still coming up;
# resume() only accepts the request, so `running` is the first usable status.
_STARTING_STATUSES = frozenset({"creating", "pending", "starting"})
_START_TIMEOUT_SECONDS = 180
_START_POLL_SECONDS = 3
# Exit codes reported by the workspace scripts so a failure can be attributed
# without grepping terminal output (the TTY bridge echoes the command line).
_MOUNT_MISSING_EXIT_CODE = 3
_FORK_MISSING_EXIT_CODE = 42
_CREATE_TIMEOUT_SECONDS = 600
_PREPARE_TIMEOUT_SECONDS = 120
# A recorded sandbox can outlive its data-plane endpoint: the control plane still
# reports it running while connections to the terminal port never complete. One
# short command tells the two apart before the session depends on it.
_PROBE_TIMEOUT_SECONDS = 15
# A fork copies an existing conversation inside the mount, so it scales with
# the amount of data the source conversation wrote to Storage.
_FORK_TIMEOUT_SECONDS = 600
_FAILURE_OUTPUT_CHARS = 500
# The skills tree is hundreds of files, so it travels as one archive instead of
# one HTTP round trip per file.
_RESOURCE_ARCHIVE_NAME = "pi-session-resources.tgz"
# Interpreter caches the agent host may have produced next to skill scripts;
# they are stale bytecode for the sandbox and only bloat the upload.
_SKIPPED_DIRECTORIES = frozenset({"__pycache__"})
# Skills are staged under this workspace-relative alias.
_SKILLS_ALIAS = ".agents/skills"
# The DataFlow runtime is pre-installed as soon as the sandbox is prepared, so
# the first data-processing run does not pay for it. The warm-up and the run
# path take the venv's own install lock, so a run that arrives while the
# warm-up is still installing waits for it instead of installing a second copy.
_DATAFLOW_SKILL = "data-processing"
_DATAFLOW_PREPARE_SCRIPT = "scripts/preparation/sandbox_sample.py"
_DATAFLOW_WARMUP_HEARTBEAT_SECONDS = 20
# Mirrors the data-processing tool's own bootstrap budget.
_DATAFLOW_WARMUP_TIMEOUT_SECONDS = 1800
_DATAFLOW_WARMUP_SWITCH = "PYROMIND_SANDBOX_DATAFLOW_WARMUP"
# Creating the container, laying out the workspace, and staging the resources
# takes tens of seconds, so a session which is about to run work starts that in
# the background instead of making its first tool call pay for it. Set to 0 to
# create the sandbox on first touch only.
_PREWARM_SWITCH = "PYROMIND_SANDBOX_PREWARM"
_DEFAULT_SANDBOX_SYSTEM_PYTHON = "python3"


class SandboxImageRequired(SandboxEndpointError):
    code = "sandbox_image_required"


def sandbox_image() -> str:
    image = os.getenv("PYROMIND_SANDBOX_IMAGE", "").strip()
    if not image:
        raise SandboxImageRequired("Set PYROMIND_SANDBOX_IMAGE to create a sandbox")
    return image


@dataclass(frozen=True, slots=True)
class SandboxSettings:
    """Session resource and mount settings with deployment defaults."""

    cpu: str | None = None
    memory: str | None = None
    gpu: str | None = None
    gpu_card: str | None = None
    mount_path: str = DEFAULT_MOUNT_PATH
    host_path: str = STORAGE_HOST_PATH

    def prepared_mount(self, conversation_id: str) -> VolumeMount:
        prepared = f"{PYROMIND_AGENT_STORAGE_ROOT}/{conversation_id}/prepared"
        return VolumeMount(
            host_path=self.host_path + prepared,
            mount_path=self.mount_path + prepared,
            read_only=True,
        )

    @classmethod
    def from_extra(cls, extra: dict[str, Any]) -> SandboxSettings:
        raw = extra.get("sandbox")
        configured = raw if isinstance(raw, dict) else {}
        cpu = (
            _configured_value(configured, "cpu", "PYROMIND_SANDBOX_CPU") or DEFAULT_CPU
        )
        memory = _configured_value(
            configured, "memory", "PYROMIND_SANDBOX_MEMORY"
        ) or _memory_for_cpu(cpu)
        mount_path = (
            _configured_value(configured, "mount_path", "PYROMIND_SANDBOX_MOUNT_PATH")
            or DEFAULT_MOUNT_PATH
        )
        if mount_path.rstrip("/") != DEFAULT_MOUNT_PATH:
            raise ValueError(
                "sandbox mount_path is fixed to /workspace so file tools, "
                "terminal commands, and scripts use one filesystem path"
            )
        return cls(
            cpu=cpu,
            memory=memory,
            gpu=_configured_value(configured, "gpu", "PYROMIND_SANDBOX_GPU"),
            gpu_card=_configured_value(
                configured, "gpu_card", "PYROMIND_SANDBOX_GPU_CARD"
            ),
            mount_path=DEFAULT_MOUNT_PATH,
            host_path=(
                _configured_value(configured, "host_path", "PYROMIND_SANDBOX_HOST_PATH")
                or STORAGE_HOST_PATH
            ),
        )


class SandboxClientLike(Protocol):
    """The slice of ``SandboxClient`` this manager drives.

    Naming the seam keeps the lifecycle testable without a live platform.
    """

    base_url: str
    api_key: str
    cluster: str

    def list(self) -> list[SandboxResponse]: ...

    def get_sandbox(self, sandbox_id: str) -> SandboxResponse: ...

    def create_and_wait(
        self, request: SandboxRequest, *, target_status: str, timeout: int
    ) -> SandboxResponse: ...

    def wait_for_sandbox_status(
        self,
        sandbox_id: str,
        target_status: str,
        timeout: int = 300,
        check_interval: int = 3,
        intermediate_statuses: list[str] | None = None,
    ) -> bool: ...

    def resume(self, sandbox_id: str) -> SandboxResponse: ...

    def delete(self, sandbox_id: str) -> None: ...

    def pause(self, sandbox_id: str) -> SandboxResponse: ...

    def read_file(self, sandbox_id: str, path: str) -> bytes: ...

    def write_file(
        self, sandbox_id: str, path: str, source: str | os.PathLike[str] | bytes
    ) -> dict[str, Any]: ...


@dataclass(slots=True)
class _SandboxState:
    client: SandboxClientLike
    endpoint: dict[str, Any]
    credential_fingerprint: str
    sdk_helper_version: str | None = None
    debug_state_path: str | None = None


@dataclass(frozen=True, slots=True)
class _Attachment:
    files: PiSessionFiles
    client: SandboxClientLike
    sandbox_id: str
    attachment_id: str

    def matches(self, record: dict[str, Any]) -> bool:
        return (
            record.get("sandbox_id") == self.sandbox_id
            and record.get("attachment_id") == self.attachment_id
        )


def _record_lock(files: PiSessionFiles) -> AsyncFileLock:
    files.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return AsyncFileLock(files.directory / "agent-sandbox.lock")


def _credential_fingerprint(context: ToolExecutionContext) -> str:
    request = context.request_context
    env, cluster = _execution_target(context)
    identity = (
        env,
        cluster,
        request.user_id,
        request.profile_id,
        _auth_token(request)
        or (
            request.platform_access_key.get_secret_value()
            if request.platform_access_key
            else None
        ),
    )
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def _configured_value(values: dict[str, Any], key: str, env: str) -> str | None:
    value = values.get(key)
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        text = str(value).strip()
        if text:
            return text
    fallback = os.getenv(env, "").strip()
    return fallback or None


def _memory_for_cpu(cpu: str) -> str:
    """Mirror the sandbox tool's 1:2 vCPU:memory platform ratio."""
    return f"{int(cpu) * 2}Gi" if cpu.isdigit() and int(cpu) > 0 else DEFAULT_MEMORY


def _failure_detail(output: str, exit_code: int | None, timed_out: bool) -> str:
    """Attach the terminal outcome to a script failure message."""
    detail = [f"exit_code={exit_code}", f"timed_out={timed_out}"]
    text = output.strip()
    if text:
        detail.append(f"output={text[-_FAILURE_OUTPUT_CHARS:]}")
    return " (" + ", ".join(detail) + ")"


def _resource_arcname(destination: str, workspace_path: str) -> str:
    """Sandbox path of one resource file, relative to the workspace root."""
    return PurePosixPath(destination).relative_to(workspace_path).as_posix()


def _debug_state_script(path: str, attempts: int, *, push: bool) -> str:
    return f"""python3 - <<'PYROMIND_DEBUG_STATE'
import fcntl
import json
import os
import tempfile
from pathlib import Path

path = Path({path!r})
key = {WORKFLOW_ATTEMPT_STATE_KEY!r}
path.parent.mkdir(parents=True, exist_ok=True)
with open(str(path) + '.lock', 'a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    exists = path.is_file()
    state = (
        json.loads(path.read_text(encoding='utf-8')) if exists else {{key: {attempts}}}
    )
    if not isinstance(state, dict):
        raise ValueError('Debug state must be a JSON object')
    count = state.get(key, 0)
    if type(count) is not int or count < 0:
        raise ValueError('Debug submission count must be a nonnegative integer')
    if {push!r} or not exists:
        state[key] = {attempts}
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=path.parent, delete=False
            ) as destination:
                temporary = Path(destination.name)
                json.dump(state, destination)
                destination.flush()
                os.fsync(destination.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    print('PYROMIND_DEBUG_ATTEMPTS:' + str(state.get(key, 0)))
PYROMIND_DEBUG_STATE
"""


async def sync_debug_budget(
    context: ToolExecutionContext,
    files: PiSessionFiles,
    workspace_path: str,
    run: Callable[[str], Awaitable[str]],
    *,
    push: bool,
) -> str:
    local = await asyncio.to_thread(
        PyromindBusinessToolHost.prepare_debug_budget, context.workspace_root
    )
    attempts = _debug_attempts(json.loads(local.read_text(encoding="utf-8")))
    remote = str(PurePosixPath(workspace_path) / DEBUG_STATE_RELATIVE_PATH)
    output = await run(_debug_state_script(remote, attempts, push=push))
    marker = "PYROMIND_DEBUG_ATTEMPTS:"
    values = [line.strip() for line in output.splitlines() if line.startswith(marker)]
    if len(values) != 1:
        raise RuntimeError("PI_DEBUG_STATE_SYNC_FAILED: missing submission count")
    count = _debug_attempts({WORKFLOW_ATTEMPT_STATE_KEY: int(values[0][len(marker) :])})

    def mirror() -> None:
        with FileLock(str(local) + ".lock"):
            budget_state = {WORKFLOW_ATTEMPT_STATE_KEY: count}
            _atomic_json(local, budget_state)
            files.save_business_state(budget_state)

    await asyncio.to_thread(mirror)
    return remote


@contextmanager
def _resource_archive(
    files: Sequence[tuple[str, str]],
    workspace_path: str,
) -> Iterator[Path]:
    """Pack resource files into one archive mirroring their sandbox layout."""
    with tempfile.TemporaryDirectory(prefix="pi-session-resources-") as directory:
        archive = Path(directory) / _RESOURCE_ARCHIVE_NAME
        with tarfile.open(archive, "w:gz") as tar:
            for destination, local_path in files:
                tar.add(
                    local_path,
                    arcname=_resource_arcname(destination, workspace_path),
                )
        yield archive


def _resource_digest(files: Sequence[tuple[str, str]], workspace_path: str) -> str:
    """Content hash naming one version of the resource tree.

    The archive bytes cannot name it: gzip stamps the packing time, so the same
    tree packs differently on every build. Hashing the workspace-relative layout
    with the file bytes gives a name a later conversation can match before it
    uploads anything, and one the host can compare without unpacking.
    """
    digest = hashlib.sha256()
    for destination, local_path in files:
        digest.update(_resource_arcname(destination, workspace_path).encode("utf-8"))
        digest.update(b"\0")
        with open(local_path, "rb") as source:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()[:32]


class SandboxExecutionManager:
    """Create, resume, and describe the sandbox backing one conversation."""

    retain_execution: Callable[[str], bool] | None = None

    def __init__(
        self,
        *,
        client_factory: Callable[[ToolExecutionContext], SandboxClientLike]
        | None = None,
        resource_roots: Sequence[tuple[str, os.PathLike[str]]] | None = None,
    ) -> None:
        self._client_factory = client_factory or _sandbox_client
        self._resource_roots = list(resource_roots or [])
        self._states: dict[str, _SandboxState] = {}
        self._attachments: dict[str, _Attachment] = {}
        self._closing = False
        self._locks: dict[str, asyncio.Lock] = {}
        self._sdk_locks: dict[str, asyncio.Lock] = {}
        self._warmups: dict[str, asyncio.Task[None]] = {}
        self._prewarms: dict[str, asyncio.Task[None]] = {}

    async def ensure(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        refresh: bool = False,
        replace: bool = False,
    ) -> dict[str, Any]:
        state = await self._ensure_state(
            context, files, refresh=refresh, replace=replace
        )
        return dict(state.endpoint)

    async def workspace(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> SandboxWorkspace:
        state = await self._ensure_state(context, files)
        endpoint = state.endpoint
        return SandboxWorkspace(
            working_dir=endpoint["workspace_path"],
            storage_path=endpoint["storage_path"],
            sandbox_id=endpoint["sandbox_id"],
            ws_base_url=endpoint["ws_base_url"],
            client=state.client,
        )

    async def sdk_python(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> str:
        lock = self._sdk_locks.setdefault(context.conversation_id, asyncio.Lock())
        async with lock:
            state = await self._ensure_state(context, files)
            endpoint = state.endpoint
            with tempfile.TemporaryDirectory(
                prefix="pi-platform-helpers-"
            ) as directory:
                bundle = await asyncio.to_thread(
                    build_platform_helper_wheel, Path(directory)
                )
                if state.sdk_helper_version == bundle.version:
                    return SANDBOX_SDK_PYTHON
                folder = f"{endpoint['workspace_path']}/.sdk-helpers"
                command = "set -e\n"
                for wheel in (PLATFORM_SDK_WHEEL, bundle.path):
                    remote = f"{folder}/{wheel.name}"
                    staging = remote + ".partial-" + secrets.token_hex(4)
                    await asyncio.to_thread(
                        write_sandbox_file,
                        state.client,
                        ws_base_url=endpoint["ws_base_url"],
                        sandbox_id=endpoint["sandbox_id"],
                        path=staging,
                        source=wheel,
                    )
                    command += f"mv {shlex.quote(staging)} {shlex.quote(remote)}\n"
                values = sandbox_dataflow_environment(state.client.cluster)
                pip_index = values.get(
                    "PYROMIND_SANDBOX_DATAFLOW_PIP_INDEX_URL"
                ) or os.environ.get("PIP_INDEX_URL")
                command += sandbox_sdk_bootstrap_command(
                    helper_wheel=f"{folder}/{bundle.path.name}",
                    helper_version=bundle.version,
                    system_python=values.get("PYROMIND_SANDBOX_SYSTEM_PYTHON"),
                    pip_index_url=pip_index,
                )
                output, exit_code, timed_out = await self._run_script(
                    state.client,
                    endpoint["sandbox_id"],
                    endpoint["ws_base_url"],
                    command,
                    timeout_seconds=300,
                )
            if exit_code != 0 or timed_out:
                stage = "transport"
                for line in output.splitlines():
                    if line.startswith("PYROMIND_SDK_SETUP_ERROR:"):
                        reported, _, outcome = line.partition(":")[2].partition(":")
                        if reported in {"lock", "python", "venv", "install", "verify"}:
                            stage = reported
                            timed_out = timed_out or outcome == "timeout"
                log_tail = None
                if stage in {"venv", "install", "verify"}:
                    try:
                        log = await asyncio.wait_for(
                            asyncio.to_thread(
                                state.client.read_file,
                                endpoint["sandbox_id"],
                                SANDBOX_SDK_DIRECTORY + ".bootstrap.log",
                            ),
                            timeout=10,
                        )
                        log_tail = "\n".join(
                            log.decode("utf-8", "replace").splitlines()[-100:]
                        )
                    except Exception:
                        pass
                raise PlatformSDKSetupError(
                    stage, exit_code, timed_out, log_tail=log_tail
                )
            state.sdk_helper_version = bundle.version
            return SANDBOX_SDK_PYTHON

    async def debug_state_path(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        initialize_only: bool = False,
    ) -> str:
        """Initialize the remote count once, then mirror its current value locally."""
        return await self._sync_debug_budget(
            context, files, push=False, initialize_only=initialize_only
        )

    async def push_debug_budget(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> None:
        """Publish the legacy count, including an explicit reset to zero."""
        await self._sync_debug_budget(context, files, push=True)

    async def _sync_debug_budget(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        push: bool,
        initialize_only: bool = False,
    ) -> str:
        lock = self._sdk_locks.setdefault(context.conversation_id, asyncio.Lock())
        async with lock:
            state = await self._ensure_state(context, files)
            if initialize_only and state.debug_state_path is not None:
                return state.debug_state_path
            endpoint = state.endpoint

            async def run(script: str) -> str:
                output, exit_code, timed_out = await self._run_script(
                    state.client,
                    endpoint["sandbox_id"],
                    endpoint["ws_base_url"],
                    script,
                    timeout_seconds=60,
                )
                if exit_code != 0 or timed_out:
                    raise RuntimeError(
                        "PI_DEBUG_STATE_SYNC_FAILED"
                        + _failure_detail(output, exit_code, timed_out)
                    )
                return output

            path = await sync_debug_budget(
                context, files, endpoint["workspace_path"], run, push=push
            )
            state.debug_state_path = path
            return path

    def prewarm(self, context: ToolExecutionContext, files: PiSessionFiles) -> None:
        """Start the execution plane while the model reads the first message.

        The container, the workspace layout, and the resource staging all happen
        before the first tool call needs them, so that call finds a ready
        endpoint instead of paying for the whole preparation. Failures only log:
        the first touch takes the same path and reports its own error.
        """
        if self._closing or os.getenv(_PREWARM_SWITCH, "").strip() == "0":
            return
        conversation_id = context.conversation_id
        running = self._prewarms.get(conversation_id)
        if running is not None and not running.done():
            return
        task = asyncio.create_task(self._prewarm(context, files))
        self._prewarms[conversation_id] = task
        task.add_done_callback(
            lambda finished: self._forget_prewarm(conversation_id, finished)
        )

    async def _delete_sandbox(self, client: SandboxClientLike, sandbox_id: str) -> None:
        """Delete a sandbox even when the platform refuses to remove it running."""

        try:
            await asyncio.to_thread(client.delete, sandbox_id)
            return
        except Exception as error:  # noqa: BLE001
            if isinstance(error, PyroMindAPIError) and error.status_code not in {
                400,
                409,
                422,
            }:
                raise
            logger.info(
                "Pi sandbox delete requires pausing first sandbox_id=%s error=%s",
                sandbox_id,
                type(error).__name__,
            )
        await asyncio.to_thread(client.pause, sandbox_id)
        await asyncio.to_thread(
            client.wait_for_sandbox_status,
            sandbox_id,
            target_status="paused",
            timeout=_START_TIMEOUT_SECONDS,
            check_interval=_START_POLL_SECONDS,
            intermediate_statuses=["running", "stopping"],
        )
        await asyncio.to_thread(client.delete, sandbox_id)

    async def cleanup_recorded(
        self, client: SandboxClientLike, files: PiSessionFiles
    ) -> None:
        await self._release_recorded(client, files, delete=True)

    async def _release_recorded(
        self,
        client: SandboxClientLike,
        files: PiSessionFiles,
        *,
        delete: bool,
        attachment: _Attachment | None = None,
    ) -> None:
        if not files.sandbox_path.is_file():
            return
        async with _record_lock(files):
            record = files.load_sandbox() or {}
            if (
                not record
                or record.get("sandbox_type", "custom") != "custom"
                or (files.directory / "actor-workspace.json").exists()
                or (attachment and not attachment.matches(record))
            ):
                return
            sandbox_id = record["sandbox_id"]
            try:
                await self._lookup(client, sandbox_id, files.directory.parent.name)
                if delete:
                    await self._delete_sandbox(client, sandbox_id)
                else:
                    await asyncio.to_thread(client.pause, sandbox_id)
                    return
            except PyroMindAPIError as error:
                if error.status_code != 404:
                    raise
            files.clear_sandbox()

    async def _release(
        self,
        key: str,
        *,
        delete: bool,
        context: ToolExecutionContext | None = None,
        files: PiSessionFiles | None = None,
    ) -> None:
        # A thread issuing create_and_wait can outlive a cancelled prewarm task.
        if task := self._prewarms.get(key):
            await asyncio.shield(task)
        async with self._locks.setdefault(key, asyncio.Lock()):
            self._cancel_warmup(key)
            self._states.pop(key, None)
            attachment = self._attachments.get(key)
            if attachment:
                client, files = attachment.client, attachment.files
            elif context and files and files.sandbox_path.is_file():
                client = await asyncio.to_thread(self._client_factory, context)
            else:
                return
            await self._release_recorded(
                client, files, delete=delete, attachment=attachment
            )
            if delete:
                self._attachments.pop(key, None)

    async def shutdown(self) -> None:
        self._closing = True
        limit = asyncio.Semaphore(8)

        async def release(key: str) -> None:
            if self.retain_execution and self.retain_execution(key):
                return
            try:
                async with limit:
                    await self._release(key, delete=True)
            except Exception as error:
                logger.warning(
                    "Pi sandbox cleanup failed conversation_id=%s error=%s",
                    key,
                    type(error).__name__,
                )
            finally:
                self._attachments.pop(key, None)

        keys = self._attachments.keys() | self._prewarms.keys()
        keys.update(key for key, lock in self._locks.items() if lock.locked())
        await asyncio.gather(*(release(key) for key in keys))

    async def delete(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> None:
        await self._release(
            context.conversation_id, delete=True, context=context, files=files
        )

    async def pause(self, context: ToolExecutionContext, files: PiSessionFiles) -> None:
        """Stop the container while keeping the execution workspace resumable."""
        await self._release(
            context.conversation_id, delete=False, context=context, files=files
        )

    def execution_workspace_path(self, conversation_id: str) -> str | None:
        state = self._states.get(conversation_id)
        if state is None:
            return None
        value = state.endpoint.get("workspace_path")
        return value if isinstance(value, str) else None

    async def _ensure_state(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        refresh: bool = False,
        replace: bool = False,
    ) -> _SandboxState:
        lock = self._locks.setdefault(context.conversation_id, asyncio.Lock())
        async with lock:
            if self._closing:
                raise RuntimeError("Sandbox service is stopping")
            if refresh or replace:
                # A failed call means the container may have been rebuilt or
                # re-keyed behind this process, so re-read the platform state and
                # mint a fresh access key instead of returning the cached bundle.
                self._cancel_warmup(context.conversation_id)
                self._cancel_prewarm(context.conversation_id)
                self._states.pop(context.conversation_id, None)
            pending_staging = files.load_pending_sandbox_staging()
            fingerprint = _credential_fingerprint(context)
            existing = self._states.get(context.conversation_id)
            if existing is not None and not replace:
                # The endpoint carries an access key minted for this request identity.
                if existing.credential_fingerprint != fingerprint:
                    self._states.pop(context.conversation_id)
                elif pending_staging is None and self._attachments[
                    context.conversation_id
                ].matches(files.load_sandbox() or {}):
                    return existing
            async with _record_lock(files):
                state = await self._ensure_state_locked(
                    context,
                    files,
                    pending_staging,
                    fingerprint,
                    replace=replace,
                )
            self._states[context.conversation_id] = state
            return state

    async def _ensure_state_locked(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        pending_staging: dict[str, Any] | None,
        fingerprint: str,
        *,
        replace: bool = False,
    ) -> _SandboxState:
        settings = SandboxSettings.from_extra(context.extra)
        record = files.load_sandbox() or {}
        if record.get("sandbox_type", "custom") != "custom":
            raise ValueError("Expected a Custom sandbox record")
        client = await asyncio.to_thread(self._client_factory, context)
        ws_base_url = terminal_base_url(
            cluster=client.cluster,
            env=_execution_target(context)[0],
            fallback=client.base_url,
        )
        mount_path = settings.mount_path
        workspace_path = (
            f"{mount_path}{PYROMIND_AGENT_STORAGE_ROOT}/{context.conversation_id}"
        )
        created_at = record.get("created_at") or datetime.now(UTC).isoformat()
        sandbox = None
        if (recorded_id := record.get("sandbox_id")) is not None:
            try:
                sandbox = await self._lookup(
                    client, recorded_id, context.conversation_id
                )
            except PyroMindAPIError as error:
                if error.status_code != 404:
                    raise
        if replace and sandbox:
            logger.info(
                "Replacing Pi sandbox after unconfirmed terminal termination "
                "conversation_id=%s sandbox_id=%s",
                context.conversation_id,
                sandbox.id,
            )
            await self._delete_sandbox(client, sandbox.id)
            files.clear_sandbox()
            record = {}
            sandbox = None
        record_needs_prepare = (
            record.get("workspace_version") != _WORKSPACE_LAYOUT_VERSION
        )
        # The Storage mount is fixed when the container is created, so a
        # container recorded under a different mount layout cannot be repaired
        # in place.
        record_version = record.get("workspace_version")
        prepared = settings.prepared_mount(context.conversation_id)
        record_layout_matches = (
            record.get("mount_path") == mount_path
            and record.get("storage_host_path") == settings.host_path
            and (
                not isinstance(record_version, int)
                or record_version >= _WORKSPACE_LAYOUT_VERSION
                or (
                    record_version == 6
                    and sandbox is not None
                    and any(
                        mount.read_only
                        and mount.mount_path == prepared.mount_path
                        and mount.host_path == prepared.host_path
                        for mount in sandbox.volume_mounts or ()
                    )
                )
            )
        )
        prepare = False
        if sandbox is None:
            sandbox = await self._create(client, settings, context.conversation_id)
            prepare = True
        elif not record_layout_matches:
            logger.warning(
                "Recreating Pi sandbox whose Storage mount no longer matches "
                "conversation_id=%s sandbox_id=%s",
                context.conversation_id,
                sandbox.id,
            )
            await self._delete_sandbox(client, sandbox.id)
            sandbox = await self._create(client, settings, context.conversation_id)
            prepare = True
        elif sandbox.status.strip().lower() in _RESUMABLE_STATUSES:
            sandbox = await self._start(client, sandbox)
            prepare = True
        elif sandbox.status.strip().lower() in _STARTING_STATUSES:
            # A sandbox whose pod is still starting (for example a resume that
            # is already in flight) must be waited for, not deleted.
            sandbox = await self._start(client, sandbox)
            prepare = True
        elif sandbox.status.strip().lower() not in _READY_STATUSES:
            logger.warning(
                "Recreating Pi sandbox in unexpected state conversation_id=%s "
                "sandbox_id=%s status=%s",
                context.conversation_id,
                sandbox.id,
                sandbox.status,
            )
            await self._delete_sandbox(client, sandbox.id)
            sandbox = await self._create(client, settings, context.conversation_id)
            prepare = True

        if (
            not prepare
            and not record_needs_prepare
            and not await self._reachable(client, sandbox.id, ws_base_url)
        ):
            # The control plane reports the container running even after its
            # terminal port stops answering, so a reuse that is never checked
            # turns every later call into a wait for a connection that will not
            # open. Rebuild it here instead.
            logger.warning(
                "Recreating Pi sandbox whose terminal stopped answering "
                "conversation_id=%s sandbox_id=%s",
                context.conversation_id,
                sandbox.id,
            )
            await self._delete_sandbox(client, sandbox.id)
            sandbox = await self._create(client, settings, context.conversation_id)
            prepare = True

        # A paused session still owns its container until another worker attaches.
        attachment = _Attachment(files, client, sandbox.id, secrets.token_hex(16))
        self._attachments[context.conversation_id] = attachment
        record = {
            "sandbox_id": sandbox.id,
            "attachment_id": attachment.attachment_id,
            "workspace_path": workspace_path,
            "mount_path": mount_path,
            "storage_host_path": settings.host_path,
            "created_at": created_at,
        }
        if not prepare and not record_needs_prepare:
            record["workspace_version"] = _WORKSPACE_LAYOUT_VERSION
        files.save_sandbox(record)
        await context.record_resource("sandbox", sandbox.id)

        if pending_staging is not None:
            await self._apply_pending_staging(
                client,
                sandbox.id,
                ws_base_url,
                mount_path,
                workspace_path,
                pending_staging,
            )
            files.clear_pending_sandbox_staging()
        if prepare or record_needs_prepare:
            logger.info(
                "Preparing Pi sandbox workspace conversation_id=%s sandbox_id=%s "
                "workspace=%s",
                context.conversation_id,
                sandbox.id,
                workspace_path,
            )
            await self._prepare_workspace(
                client, sandbox.id, ws_base_url, mount_path, workspace_path
            )
            await self._upload_resources(
                client, sandbox.id, ws_base_url, mount_path, workspace_path
            )
            self._start_dataflow_warmup(
                context.conversation_id,
                client,
                sandbox.id,
                ws_base_url,
                workspace_path,
            )
            logger.info(
                "Pi sandbox workspace ready conversation_id=%s sandbox_id=%s",
                context.conversation_id,
                sandbox.id,
            )
            files.save_sandbox(
                {**record, "workspace_version": _WORKSPACE_LAYOUT_VERSION}
            )
        endpoint = {
            "base_url": client.base_url,
            "ws_base_url": ws_base_url,
            "sandbox_id": sandbox.id,
            "api_key": client.api_key,
            "workspace_path": workspace_path,
            "storage_path": mount_path,
            "cluster": client.cluster,
        }
        return _SandboxState(
            client=client, endpoint=endpoint, credential_fingerprint=fingerprint
        )

    async def _lookup(
        self, client: SandboxClientLike, sandbox_id: str, conversation_id: str
    ) -> SandboxResponse:
        if not isinstance(sandbox_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", sandbox_id
        ):
            raise ValueError("Invalid recorded Custom sandbox ID")
        sandbox = await asyncio.to_thread(client.get_sandbox, sandbox_id)
        if (
            sandbox.id != sandbox_id
            or sandbox.type != SandboxType.CUSTOM
            or sandbox.name != f"pi-{conversation_id}"
        ):
            raise ValueError("Custom sandbox does not match this conversation")
        return sandbox

    async def _reachable(
        self, client: SandboxClientLike, sandbox_id: str, ws_base_url: str
    ) -> bool:
        """Whether the sandbox's terminal answers right now.

        The control plane keeps reporting a container as running after its data
        plane stops accepting connections, so a recorded sandbox has to be
        asked, not assumed. Anything but a clean exit means "not usable" and the
        caller rebuilds it.
        """
        try:
            _, exit_code, timed_out = await asyncio.wait_for(
                asyncio.to_thread(
                    run_terminal_command,
                    base_url=ws_base_url,
                    api_key=client.api_key,
                    sandbox_id=sandbox_id,
                    command="true",
                    timeout_seconds=_PROBE_TIMEOUT_SECONDS,
                ),
                _PROBE_TIMEOUT_SECONDS + 5,
            )
        except Exception as error:  # noqa: BLE001 - any failure means "rebuild it"
            logger.info(
                "Pi sandbox probe failed sandbox_id=%s error=%s: %s",
                sandbox_id,
                type(error).__name__,
                error,
            )
            return False
        if timed_out or exit_code != 0:
            logger.info(
                "Pi sandbox probe answered badly sandbox_id=%s exit_code=%s "
                "timed_out=%s",
                sandbox_id,
                exit_code,
                timed_out,
            )
            return False
        return True

    async def _create(
        self, client: SandboxClientLike, settings: SandboxSettings, conversation_id: str
    ) -> SandboxResponse:
        request = SandboxRequest(
            sandbox_type=SandboxType.CUSTOM,
            image=sandbox_image(),
            resources=ResourceConfig(
                cpu=settings.cpu,
                memory=settings.memory,
                gpu=settings.gpu,
                gpu_card=settings.gpu_card,
            ),
            name=f"pi-{conversation_id}",
            volume_mounts=[
                VolumeMount(
                    host_path=settings.host_path,
                    mount_path=settings.mount_path,
                    read_only=False,
                ),
                settings.prepared_mount(conversation_id),
            ],
        )
        try:
            sandbox = await asyncio.to_thread(
                client.create_and_wait,
                request,
                target_status="running",
                timeout=_CREATE_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001
            sandbox = await self._adopt_named(client, request.name, conversation_id)
            if sandbox is None:
                raise
            logger.warning(
                "Pi sandbox create failed; adopting the existing container "
                "conversation_id=%s sandbox_id=%s error=%s",
                conversation_id,
                sandbox.id,
                type(exc).__name__,
            )
        return await self._start(client, sandbox)

    async def _adopt_named(
        self,
        client: SandboxClientLike,
        name: str | None,
        conversation_id: str,
    ) -> SandboxResponse | None:
        """Find the container a previous attempt left behind under ``name``."""
        if not name:
            return None
        try:
            sandboxes = await asyncio.to_thread(client.list)
        except Exception as exc:  # noqa: BLE001
            logger.info(
                "Pi sandbox list failed conversation_id=%s error=%s",
                conversation_id,
                type(exc).__name__,
            )
            return None
        matches = [
            sandbox
            for sandbox in sandboxes
            if sandbox.name == name and sandbox.type == SandboxType.CUSTOM
        ]
        return matches[0] if len(matches) == 1 else None

    async def _start(
        self, client: SandboxClientLike, sandbox: SandboxResponse
    ) -> SandboxResponse:
        """Return the sandbox once its pod is actually serving.

        ``SandboxClient.resume`` and the platform's status both lag the pod:
        resume accepts the request before the container exists, so writing the
        workspace right after it fails with ``No Running pod found``.
        """
        if sandbox.status.strip().lower() in _READY_STATUSES:
            return sandbox
        if sandbox.status.strip().lower() in _RESUMABLE_STATUSES:
            await asyncio.to_thread(client.resume, sandbox.id)
        await asyncio.to_thread(
            client.wait_for_sandbox_status,
            sandbox.id,
            target_status="running",
            timeout=_START_TIMEOUT_SECONDS,
            check_interval=_START_POLL_SECONDS,
            intermediate_statuses=sorted(_RESUMABLE_STATUSES | _STARTING_STATUSES),
        )
        latest = await asyncio.to_thread(client.get_sandbox, sandbox.id)
        if latest.status.strip().lower() not in _READY_STATUSES:
            raise RuntimeError(
                f"PI_SANDBOX_NOT_RUNNING: sandbox {sandbox.id} is "
                f"{latest.status or 'unknown'}"
            )
        return latest

    async def _prepare_workspace(
        self,
        client: SandboxClientLike,
        sandbox_id: str,
        ws_base_url: str,
        mount_path: str,
        workspace_path: str,
    ) -> None:
        legacy_link = f"{workspace_path}/{LEGACY_STORAGE_ALIAS}"
        public_data = f"{workspace_path}/public_data"
        script = (
            f"if [ ! -d {shlex.quote(mount_path)} ]; then "
            f"exit {_MOUNT_MISSING_EXIT_CODE}; fi\n"
            f"mkdir -p {shlex.quote(workspace_path)} && "
            f"mkdir -p {shlex.quote(public_data)} && "
            # Drop the alias an older runtime left behind. Only a symlink is
            # removed, so a real directory of that name is never touched.
            f"if [ -L {shlex.quote(legacy_link)} ]; then "
            f"rm -f {shlex.quote(legacy_link)}; fi\n"
        )
        output, exit_code, timed_out = await self._run_script(
            client, sandbox_id, ws_base_url, script
        )
        if exit_code == 0:
            return
        detail = _failure_detail(output, exit_code, timed_out)
        if exit_code == _MOUNT_MISSING_EXIT_CODE:
            raise RuntimeError(
                f"PI_SANDBOX_MOUNT_MISSING: user Storage is not mounted at {mount_path}"
                f"{detail}"
            )
        raise RuntimeError(
            f"PI_SANDBOX_PREPARE_FAILED: cannot prepare {workspace_path}{detail}"
        )

    async def _run_script(
        self,
        client: SandboxClientLike,
        sandbox_id: str,
        ws_base_url: str,
        script: str,
        timeout_seconds: int = _PREPARE_TIMEOUT_SECONDS,
    ) -> tuple[str, int | None, bool]:
        """Run one shell script inside the sandbox and return its exit status.

        The terminal bridge echoes the command line back, so a marker embedded
        in the command text is indistinguishable from the command's own output.
        Shipping the script as a file keeps the echoed line marker-free.
        """
        remote_path = f"/tmp/pi-sandbox-{secrets.token_hex(8)}.sh"
        await asyncio.to_thread(
            write_sandbox_file,
            client,
            ws_base_url=ws_base_url,
            sandbox_id=sandbox_id,
            path=remote_path,
            source=script.encode("utf-8"),
        )
        quoted = shlex.quote(remote_path)
        # The subshell propagates the script's status without ending the shell
        # that the terminal bridge reuses for the exit-code echo.
        command = f"sh {quoted}; rc=$?; rm -f {quoted}; (exit $rc)"
        return await asyncio.to_thread(
            run_terminal_command,
            base_url=ws_base_url,
            api_key=client.api_key,
            sandbox_id=sandbox_id,
            command=command,
            timeout_seconds=timeout_seconds,
        )

    async def _apply_pending_staging(
        self,
        client: SandboxClientLike,
        sandbox_id: str,
        ws_base_url: str,
        mount_path: str,
        workspace_path: str,
        pending: dict[str, Any],
    ) -> None:
        source_id = pending.get("source_conversation_id")
        if source_id is not None and (
            not isinstance(source_id, str)
            or not source_id
            or "/" in source_id
            or "\\" in source_id
            or source_id == workspace_path.rsplit("/", 1)[-1]
        ):
            raise RuntimeError(
                "PI_SANDBOX_FORK_INVALID: invalid source conversation id"
            )
        if source_id is not None:
            source_path = f"{mount_path}{PYROMIND_AGENT_STORAGE_ROOT}/{source_id}"
            temporary = f"{workspace_path}.fork"
            script = (
                f"if [ ! -d {shlex.quote(source_path)} ]; then "
                f"exit {_FORK_MISSING_EXIT_CODE}; fi\n"
                f"rm -rf {shlex.quote(temporary)} && "
                f"mkdir -p {shlex.quote(temporary)} && "
                f"cp -a {shlex.quote(source_path)}/. {shlex.quote(temporary)}/ && "
                f"rm -rf {shlex.quote(workspace_path)} && "
                f"mv {shlex.quote(temporary)} {shlex.quote(workspace_path)}\n"
            )
            output, exit_code, timed_out = await self._run_script(
                client,
                sandbox_id,
                ws_base_url,
                script,
                timeout_seconds=_FORK_TIMEOUT_SECONDS,
            )
            if exit_code != 0:
                raise RuntimeError(
                    "PI_SANDBOX_FORK_FAILED: cannot copy "
                    f"{source_path} to {workspace_path}"
                    f"{_failure_detail(output, exit_code, timed_out)}"
                )
        workflow_dsl = pending.get("workflow_dsl")
        if not isinstance(workflow_dsl, str):
            return
        workflow_path = f"{workspace_path}/public_data/workflow_canvas/workflow.py"
        if workflow_dsl.strip():
            await asyncio.to_thread(
                write_sandbox_file,
                client,
                ws_base_url=ws_base_url,
                sandbox_id=sandbox_id,
                path=workflow_path,
                source=workflow_dsl.encode("utf-8"),
            )
            return
        await asyncio.to_thread(
            run_terminal_command,
            base_url=ws_base_url,
            api_key=client.api_key,
            sandbox_id=sandbox_id,
            command=f"rm -f {shlex.quote(workflow_path)}",
            timeout_seconds=_PREPARE_TIMEOUT_SECONDS,
        )

    async def _upload_resources(
        self,
        client: SandboxClientLike,
        sandbox_id: str,
        ws_base_url: str,
        mount_path: str,
        workspace_path: str,
    ) -> None:
        files = resource_files(self._resource_roots, workspace_path)
        total = len(files)
        if not total:
            return
        digest = _resource_digest(files, workspace_path)
        cached = (
            f"{mount_path}{PYROMIND_AGENT_RESOURCES_ROOT}/{digest}/"
            f"{_RESOURCE_ARCHIVE_NAME}"
        )
        reused = await self._resource_archive_cached(
            client, sandbox_id, ws_base_url, cached
        )
        staged: str | None = None
        if not reused:
            logger.info(
                "Uploading Pi session resources sandbox_id=%s files=%d digest=%s",
                sandbox_id,
                total,
                digest,
            )
            # The archive lands under a name of its own and is renamed into
            # place, so a conversation which reads the cache while another one
            # uploads it never opens a half-written archive.
            staged = f"{cached}.partial-{secrets.token_hex(4)}"
            with _resource_archive(files, workspace_path) as archive:
                try:
                    await asyncio.to_thread(
                        write_sandbox_file,
                        client,
                        ws_base_url=ws_base_url,
                        sandbox_id=sandbox_id,
                        path=staged,
                        source=archive,
                    )
                except Exception:
                    await self._remove_sandbox_file(
                        client, sandbox_id, ws_base_url, staged
                    )
                    raise
        script = (
            "set -e\n"
            f"mkdir -p {shlex.quote(workspace_path)}\n"
            + (
                f"mv {shlex.quote(staged)} {shlex.quote(cached)}\n"
                if staged is not None
                else ""
            )
            # The Storage mount can reject in-place replacement with EEXIST.
            # Unlink only the packaged resource files before extracting them.
            + f"tar --unlink-first -xzf {shlex.quote(cached)} "
            f"-C {shlex.quote(workspace_path)}\n"
        )
        output, exit_code, timed_out = await self._run_script(
            client,
            sandbox_id,
            ws_base_url,
            script,
        )
        if exit_code != 0:
            raise RuntimeError(
                "PI_SANDBOX_RESOURCE_UPLOAD_FAILED: cannot unpack session "
                f"resources into {workspace_path}"
                f"{_failure_detail(output, exit_code, timed_out)}"
            )
        logger.info(
            "Pi session resource upload complete sandbox_id=%s uploaded=%d reused=%s",
            sandbox_id,
            total,
            reused,
        )

    async def _resource_archive_cached(
        self,
        client: SandboxClientLike,
        sandbox_id: str,
        ws_base_url: str,
        cached: str,
    ) -> bool:
        """Whether the Storage mount already holds this resource archive."""
        try:
            _, exit_code, _ = await self._run_script(
                client,
                sandbox_id,
                ws_base_url,
                f"test -f {shlex.quote(cached)}\n",
            )
        except Exception as error:  # noqa: BLE001 - a failed probe re-uploads
            logger.info(
                "Pi session resource cache probe failed; staging again error=%s",
                type(error).__name__,
            )
            return False
        return exit_code == 0

    async def _remove_sandbox_file(
        self,
        client: SandboxClientLike,
        sandbox_id: str,
        ws_base_url: str,
        path: str,
    ) -> None:
        """Best-effort removal; cleanup never replaces the original failure."""
        try:
            await self._run_script(
                client,
                sandbox_id,
                ws_base_url,
                f"rm -f {shlex.quote(path)}\n",
            )
        except Exception as error:  # noqa: BLE001 - see the docstring
            logger.warning(
                "Pi sandbox file cleanup failed path=%s error=%s",
                path,
                type(error).__name__,
            )

    def _start_dataflow_warmup(
        self,
        conversation_id: str,
        client: SandboxClientLike,
        sandbox_id: str,
        ws_base_url: str,
        workspace_path: str,
    ) -> None:
        """Pre-install the DataFlow runtime without holding up the session.

        The venv lives in the sandbox, so it survives for as long as the
        container does and every later run reuses it. A warm-up which fails only
        logs: the run path still installs on demand.
        """
        if os.getenv(_DATAFLOW_WARMUP_SWITCH, "").strip() == "0":
            return
        running = self._warmups.get(conversation_id)
        if running is not None and not running.done():
            return
        command = self._dataflow_warmup_command(workspace_path, client.cluster)
        if command is None:
            return
        task = asyncio.create_task(
            self._warm_dataflow(
                conversation_id, client, sandbox_id, ws_base_url, command
            )
        )
        self._warmups[conversation_id] = task
        task.add_done_callback(
            lambda finished: self._forget_warmup(conversation_id, finished)
        )

    async def _warm_dataflow(
        self,
        conversation_id: str,
        client: SandboxClientLike,
        sandbox_id: str,
        ws_base_url: str,
        command: str,
    ) -> None:
        try:
            output, exit_code, timed_out = await asyncio.to_thread(
                run_terminal_command,
                base_url=ws_base_url,
                api_key=client.api_key,
                sandbox_id=sandbox_id,
                command=command,
                timeout_seconds=_DATAFLOW_WARMUP_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - the run path still installs
            logger.warning(
                "Pi DataFlow warm-up failed conversation_id=%s error=%s",
                conversation_id,
                type(error).__name__,
            )
            return
        if exit_code != 0:
            logger.warning(
                "Pi DataFlow warm-up did not finish conversation_id=%s%s",
                conversation_id,
                _failure_detail(output, exit_code, timed_out),
            )
            return
        logger.info(
            "Pi DataFlow environment ready conversation_id=%s report=%s",
            conversation_id,
            output.strip()[-_FAILURE_OUTPUT_CHARS:],
        )

    def _dataflow_warmup_command(self, workspace_path: str, cluster: str) -> str | None:
        """One-line command preparing the DataFlow venv, when the skill is staged."""
        for destination, source in self._resource_roots:
            if destination != _SKILLS_ALIAS:
                continue
            script = Path(source) / _DATAFLOW_SKILL / _DATAFLOW_PREPARE_SCRIPT
            if not script.is_file():
                continue
            remote = (
                f"{workspace_path}/{_SKILLS_ALIAS}/{_DATAFLOW_SKILL}/"
                f"{_DATAFLOW_PREPARE_SCRIPT}"
            )
            values = sandbox_dataflow_environment(cluster)
            system_python = (
                values.get("PYROMIND_SANDBOX_SYSTEM_PYTHON")
                or _DEFAULT_SANDBOX_SYSTEM_PYTHON
            )
            # ``env`` keeps the overrides as plain assignments instead of
            # quoting each ``NAME=value`` pair into a command of its own.
            prepare = " ".join(
                [
                    "env",
                    *(f"{name}={shlex.quote(value)}" for name, value in values.items()),
                    shlex.quote(system_python),
                    shlex.quote(remote),
                    "--prepare",
                ]
            )
            # The install runs while the session is already serving commands, so
            # it yields both CPU and disk to them instead of making the first
            # interactive command wait behind a pip install. `ionice` is
            # optional because a container may refuse the idle class, so the
            # guard falls back to `nice` alone.
            throttled = "nice -n 19 sh -c " + shlex.quote(
                "if command -v ionice >/dev/null 2>&1 && "
                "ionice -c 3 -n 7 true 2>/dev/null; then "
                f"exec ionice -c 3 -n 7 {prepare}; "
                f"else exec {prepare}; fi"
            )
            # The terminal bridge drops an idle connection and a first install is
            # silent for minutes, so the install runs in the background and the
            # foreground keeps printing progress until the status file appears.
            status = f"/tmp/pi-dataflow-warmup-{secrets.token_hex(8)}.rc"
            quoted_status = shlex.quote(status)
            return (
                f"({throttled}; printf '%s' \"$?\" > {quoted_status}) & "
                f"pm_warm_rc=''; "
                f'while [ -z "$pm_warm_rc" ]; do '
                f"sleep {_DATAFLOW_WARMUP_HEARTBEAT_SECONDS}; "
                f"pm_warm_rc=$(cat {quoted_status} 2>/dev/null); "
                f"[ -n \"$pm_warm_rc\" ] || printf '%s\\n' '...'; done; "
                f'rm -f {quoted_status}; exit "$pm_warm_rc"'
            )
        return None

    def _cancel_warmup(self, conversation_id: str) -> None:
        task = self._warmups.pop(conversation_id, None)
        if task is not None:
            task.cancel()

    def _forget_warmup(self, conversation_id: str, task: asyncio.Task[None]) -> None:
        if self._warmups.get(conversation_id) is task:
            self._warmups.pop(conversation_id, None)

    async def _prewarm(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> None:
        try:
            await self.ensure(context, files)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - the first touch retries
            logger.warning(
                "Pi sandbox pre-warm failed conversation_id=%s error=%s: %s",
                context.conversation_id,
                type(error).__name__,
                error,
            )

    def _cancel_prewarm(self, conversation_id: str) -> None:
        task = self._prewarms.pop(conversation_id, None)
        if task is not None:
            task.cancel()

    def _forget_prewarm(self, conversation_id: str, task: asyncio.Task[None]) -> None:
        if self._prewarms.get(conversation_id) is task:
            self._prewarms.pop(conversation_id, None)


def resource_files(
    resource_roots: Sequence[tuple[str, os.PathLike[str]]], workspace_path: str
) -> list[tuple[str, str]]:
    """Local resource files paired with the sandbox path each one targets."""
    files: list[tuple[str, str]] = []
    for destination_root, source_root in resource_roots:
        source = os.fspath(source_root)
        if os.path.isfile(source) and not os.path.islink(source):
            files.append((f"{workspace_path}/{destination_root}", source))
            continue
        if not os.path.isdir(source):
            continue
        for directory, directories, names in os.walk(source):
            directories[:] = [
                name for name in directories if name not in _SKIPPED_DIRECTORIES
            ]
            for name in names:
                local_path = os.path.join(directory, name)
                if os.path.islink(local_path) or not os.path.isfile(local_path):
                    continue
                relative = os.path.relpath(local_path, source)
                files.append(
                    (
                        f"{workspace_path}/{destination_root}/"
                        f"{relative.replace(os.sep, '/')}",
                        local_path,
                    )
                )
    return files


def _sandbox_client(context: ToolExecutionContext) -> SandboxClient:
    env, cluster = _execution_target(context)
    if key := context.request_context.platform_access_key:
        from pyromind_common.tools.utils.pyromind_api_client import (
            get_pyromind_api_client,
        )

        return get_pyromind_api_client(
            env=env, cluster=cluster, api_key=key.get_secret_value(), max_retries=0
        ).sandboxes
    auth_token = _auth_token(context.request_context)
    if not auth_token:
        raise SandboxAuthorizationRequired(
            "Sandbox execution requires a Pyromind auth_token cookie or "
            "Bearer authorization."
        )
    api = create_sandbox_api_client(
        env=env,
        cluster=cluster,
        auth_token=auth_token,
        headers=_forward_headers(context.request_context, include_cookie=False),
    )
    return api.sandboxes
