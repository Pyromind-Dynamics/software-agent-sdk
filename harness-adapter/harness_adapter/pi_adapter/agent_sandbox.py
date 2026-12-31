"""Conversation-owned Agent sandboxes on the platform's Substrate service."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import secrets
import shlex
import tempfile
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import monotonic, time
from typing import Any

import httpx
from filelock import AsyncFileLock
from pydantic import ValidationError
from pyromind_sdk.client.base import PyroMindAPIError, trace_id_from_exception
from pyromind_sdk.client.models import ResourceConfig, VolumeMount
from pyromind_sdk.log_redaction import MASK
from pyromind_sdk.rift.errors import RiftMisconfigured, RiftUnavailable
from pyromind_sdk.token import TokenError
from requests.exceptions import ConnectTimeout, InvalidSchema, InvalidURL, MissingSchema

from harness_adapter.pi_adapter.agent_sandbox_client import (
    AgentSandbox,
    AgentSandboxClient,
)
from harness_adapter.pi_adapter.agent_workspace import (
    AgentConnectionLost,
    AgentConnectionUnavailable,
    AgentSetupCommandError,
    AgentWorkspace,
    SandboxActivity,
)
from harness_adapter.pi_adapter.business_tool_host import (
    ToolExecutionContext,
    _auth_token,
    _execution_target,
    sandbox_dataflow_environment,
)
from harness_adapter.pi_adapter.fixed_actor import (
    actor_workspace_path,
    prepare_actor_workspace,
)
from harness_adapter.pi_adapter.fixed_actor_resources import (
    actor_sdk_archive,
    actor_sdk_directory,
    actor_sdk_version,
    prepare_actor_sdk,
)
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.platform_helper_bundle import (
    build_platform_helper_wheel,
    platform_helper_version,
)
from harness_adapter.pi_adapter.protocol import (
    SandboxAuthorizationRequired,
    SandboxEndpointError,
)
from harness_adapter.pi_adapter.sandbox_runtime import (
    DEFAULT_MOUNT_PATH,
    SandboxSettings,
    _credential_fingerprint,
    _sandbox_client,
    sandbox_image,
    sync_debug_budget,
)
from harness_adapter.pi_adapter.sdk_environment import (
    PLATFORM_SDK_WHEEL,
    SANDBOX_SDK_PYTHON,
    sandbox_sdk_bootstrap_command,
)
from pyromind_common.platform.credentials import redact_failure_text
from pyromind_common.platform.evaluation_jobs import evaluation_sdk_failure
from pyromind_common.tools.utils.platform_env import platform_cluster_target


logger = logging.getLogger(__name__)
_POLL_SECONDS = 3
_CONNECT_DELAYS = (1, 2)
_START_SECONDS = 600
_CREATE_GRACE_SECONDS = 120
_CREATE_LOOKUPS = 3
_CREATE_REJECTED = {400, 401, 403, 404, 422, 429}


class AgentSandboxUnavailable(SandboxEndpointError):
    code = "agent_sandbox_unavailable"


class _WorkspaceFull(AgentSandboxUnavailable):
    """A confirmed capacity error, before tool execution."""


class _StartFailed(AgentSandboxUnavailable):
    def __init__(self, sandbox: AgentSandbox) -> None:
        self.sandbox = sandbox
        super().__init__(
            f"Sandbox {sandbox.id} did not reach running "
            f"(stage=wait_running status={sandbox.status})"
        )


class _RiftCredentialsPending(ConnectionError):
    """The instance is running but its Rift credentials are not available yet."""


def _failure_reason(error: Exception) -> str:
    # Gateway and API messages may include credentials or command contents.
    reason = type(error).__name__
    if isinstance(error, PyroMindAPIError) and isinstance(error.status_code, int):
        return f"{reason} http_status={error.status_code}"
    if isinstance(error, AgentConnectionLost) and error.diagnostic:
        fields = " ".join(f"{k}={v}" for k, v in error.diagnostic.items())
        return f"{reason} {fields}"
    if isinstance(error, AgentSetupCommandError):
        storage = f" storage_error={error.storage_error}" if error.storage_error else ""
        return f"{reason} exit_code={error.exit_code}{storage}"
    return reason


def _preparation_failure(
    error: Exception,
    key: str,
    stage: str,
    sandbox_id: str | None,
    attempt: int = 1,
    *,
    message: str = "",
) -> AgentSandboxUnavailable:
    sandbox_id = sandbox_id or "unknown"
    detail = f"stage={stage} reason={_failure_reason(error)} attempt={attempt}"
    if message:
        detail += f" {message}"
    origin = error.__traceback__
    while origin and origin.tb_next:
        origin = origin.tb_next
    logger.warning(
        "agent_sandbox.prepare_failed conversation_id=%s sandbox_id=%s %s source=%s",
        key,
        sandbox_id,
        detail,
        origin.tb_frame.f_code.co_name if origin else None,
    )
    hint = ""
    if (
        stage == "workspace"
        and isinstance(error, AgentSetupCommandError)
        and error.storage_error
    ):
        hint = (
            " Workspace setup blocked by storage capacity or quota. "
            "The requested tool did not start. Stop sandbox calls until storage "
            "is available. Preserve existing files and report the storage error."
        )
    failure = _WorkspaceFull if hint else AgentSandboxUnavailable
    return failure(
        f"sandbox_id={sandbox_id} Agent sandbox preparation failed ({detail}){hint}"
    )


def _create_failure(
    error: Exception, context: ToolExecutionContext
) -> tuple[AgentSandboxUnavailable, bool]:
    not_sent = isinstance(error, (TokenError, ValidationError, ConnectTimeout))
    # SDK masking can consume a header name and leave its value after the mask.
    message = str(error).partition(MASK)[0]
    if isinstance(error, PyroMindAPIError):
        info = evaluation_sdk_failure(error, "create")
        not_sent = info.get("delivery") == "not_sent" or (
            error.status_code is None
            and isinstance(
                error.__cause__ or error.__context__,
                (InvalidSchema, InvalidURL, MissingSchema),
            )
        )
        if info["error"] != type(error).__name__:
            message = f"cause={info['error']} {message}"
    if trace := trace_id_from_exception(error):
        message = f"trace_id={trace} " + message.removesuffix(f" (trace_id={trace})")
    request = context.request_context
    key = request.platform_access_key
    if context.sdk_secrets:
        message = context.sdk_secrets.mask_secrets_in_output(message)
    message = redact_failure_text(
        message,
        (
            _auth_token(request),
            request.cookie,
            request.authorization,
            key.get_secret_value() if key else None,
        ),
    )
    failure = _preparation_failure(
        error,
        context.conversation_id,
        "create",
        None,
        message=" ".join(message.split())[:512],
    )
    return failure, not_sent


@contextmanager
def _preparing(key: str, stage: str, sandbox_id: str | None = None) -> Iterator[None]:
    try:
        yield
    except SandboxEndpointError:
        raise
    except Exception as error:
        raise _preparation_failure(error, key, stage, sandbox_id) from None


def _retry_connection(error: Exception) -> bool:
    if isinstance(error, PyroMindAPIError):
        return error.status_code in {502, 503, 504}
    if isinstance(error, RiftMisconfigured):
        return False
    return isinstance(error, (ConnectionError, TimeoutError, RiftUnavailable))


@dataclass(slots=True)
class _Binding:
    fingerprint: str
    workspace: AgentWorkspace
    base_url: str
    attachment_id: str
    sdk_task: asyncio.Task[str] | None = None
    sdk_version: str | None = None
    python: str | None = None
    debug_path: str | None = None

    def sdk_finished(self, task: asyncio.Task[str]) -> None:
        self.sdk_task = None
        if not task.cancelled():
            # The last waiter may have been cancelled while the thread ran.
            task.exception()


def _client(context: ToolExecutionContext) -> AgentSandboxClient:
    return AgentSandboxClient(_sandbox_client(context))


def _owner(context: ToolExecutionContext) -> str:
    request = context.request_context
    if (
        not request.user_id.strip()
        or request.user_id == "anonymous"
        or not (_auth_token(request) or request.platform_access_key)
    ):
        raise SandboxAuthorizationRequired(
            "Agent sandbox requires a signed-in platform user"
        )
    return _owner_digest(request.user_id, request.x_cluster, context.conversation_id)


def _owner_digest(user_id: str, route: str | None, key: str) -> str:
    identity = (*platform_cluster_target(route), user_id, key)
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def _lock(files: PiSessionFiles) -> AsyncFileLock:
    files.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return AsyncFileLock(files.directory / "agent-sandbox.lock")


def _record(context: ToolExecutionContext, files: PiSessionFiles) -> dict[str, Any]:
    owner = _owner(context)
    record = files.load_sandbox()
    if record is None:
        if (files.directory / "actor-workspace.json").exists():
            raise AgentSandboxUnavailable(
                "Restore the original Actor for this conversation"
            )
        return {}
    if record.get("sandbox_type") != "agent" or record.get("owner") != owner:
        raise AgentSandboxUnavailable("Sandbox ownership or cluster mismatch")
    return record


async def _wait(
    client: AgentSandboxClient, sandbox: AgentSandbox, target: str
) -> AgentSandbox:
    intermediate = {"starting", "creating", "pending", "suspended", "stopped"}
    if target == "stopped":
        intermediate = {"running", "stopping", "pausing"}
    async with asyncio.timeout(_START_SECONDS):
        while sandbox.status != target:
            if target == "running" and sandbox.status in {"failed", "error"}:
                raise _StartFailed(sandbox)
            if sandbox.status not in intermediate:
                status = (
                    sandbox.status
                    if sandbox.status in {"failed", "error"}
                    else "unexpected"
                )
                raise AgentSandboxUnavailable(
                    f"Sandbox {sandbox.id} did not reach {target} "
                    f"(stage=wait_{target} status={status})"
                )
            await asyncio.sleep(_POLL_SECONDS)
            sandbox = await asyncio.to_thread(client.get, sandbox.id)
    return sandbox


async def _get_by_id(
    client: AgentSandboxClient, sandbox_id: str, name: str
) -> AgentSandbox | None:
    try:
        current = await asyncio.to_thread(client.get, sandbox_id)
    except PyroMindAPIError as error:
        if error.status_code == 404 or (
            not error.status_code
            and error.error_code in {"404", "SANDBOX_NOT_FOUND", "NOT_FOUND"}
        ):
            return None
        raise
    if current.name != name:
        raise AgentSandboxUnavailable(
            "Sandbox name does not match the recorded instance"
        )
    return current


async def _lookup(
    client: AgentSandboxClient,
    files: PiSessionFiles,
    record: dict[str, Any],
    *,
    retry_missing: bool = False,
) -> AgentSandbox | None:
    if not record:
        return None
    sandbox_id = record.get("sandbox_id")
    name = record["name"]
    requested = record.get("create_requested_at")
    if sandbox_id is not None:
        current = await _get_by_id(client, sandbox_id, name)
        if current or requested is None:
            return current
    # Legacy requests have no timestamp. One empty result after a lost POST
    # or a newly allocated ID returning 404 does not prove creation failed.
    if requested is None:
        requested = files.sandbox_path.stat().st_mtime
    expired = retry_missing and time() - requested >= _CREATE_GRACE_SECONDS
    for attempt in range(_CREATE_LOOKUPS if expired else 1):
        if attempt:
            await asyncio.sleep(_POLL_SECONDS)
        found = await asyncio.to_thread(client.find_by_name, name)
        if found is None:
            continue
        current = await _get_by_id(client, found.id, name)
        if current is None:
            raise AgentSandboxUnavailable(
                "Sandbox listed by name but not yet available by ID"
            )
        return current
    if expired:
        return None
    cause = record.get("create_error")
    raise AgentSandboxUnavailable(
        f"Sandbox creation unconfirmed. Check {name} on the platform"
        + (f". {cause}" if cause else "")
    )


def _sdk_version() -> str:
    return actor_sdk_version(platform_helper_version(), version("protobuf"))


def _prepare_sdk(workspace: AgentWorkspace, cluster: str, revision: str) -> str:
    directory = actor_sdk_directory(revision)
    root = shlex.quote(directory)
    archive = actor_sdk_archive(workspace.storage_path, revision)
    probe = workspace.checked_command(
        "if ! test -x /opt/pyromind/sdk-venv/bin/python; then echo bootstrap; "
        f"elif test -f {root}/.ready && test -f {root}/bin/python "
        f"&& test -x {root}/bin/python; then echo ready; "
        f"elif test -f {shlex.quote(str(archive))}; then echo cached; "
        "else echo activate; fi"
    ).strip()
    if probe == "ready":
        return f"{directory}/bin/python"
    if probe == "cached":
        return prepare_actor_sdk(workspace, cached_archive=archive)
    if probe == "activate":
        return prepare_actor_sdk(workspace)
    if probe != "bootstrap":
        raise RuntimeError("Unexpected SDK environment probe response")
    with tempfile.TemporaryDirectory() as directory:
        bundle = build_platform_helper_wheel(Path(directory))
        folder = f"{workspace.working_dir}/.sdk-helpers"
        for wheel in (PLATFORM_SDK_WHEEL, bundle.path):
            workspace.write_file(f"{folder}/{wheel.name}", wheel.read_bytes())
        values = sandbox_dataflow_environment(cluster)
        command = sandbox_sdk_bootstrap_command(
            helper_wheel=f"{folder}/{bundle.path.name}",
            helper_version=bundle.version,
            system_python=values.get("PYROMIND_SANDBOX_SYSTEM_PYTHON"),
            pip_index_url=values.get("PYROMIND_SANDBOX_DATAFLOW_PIP_INDEX_URL"),
        )
        workspace.checked_command(command, timeout=300)
    return SANDBOX_SDK_PYTHON


class AgentSandboxExecutionManager:
    retain_execution: Callable[[str], bool] | None = None

    def __init__(
        self,
        *,
        resource_roots: Sequence[tuple[str, os.PathLike[str]]] = (),
        client_factory: Callable[[ToolExecutionContext], AgentSandboxClient] = _client,
    ) -> None:
        self._roots = resource_roots
        self._client_factory = client_factory
        self._bindings: dict[str, _Binding] = {}
        self._portal_outage: tuple[str, str, str, float] | None = None
        self._capacity_failures: dict[str, tuple[str, str, str, float, str]] = {}
        self._prewarms: dict[str, asyncio.Task[None]] = {}
        self._idle_seconds = max(
            0, int(os.getenv("PYROMIND_AGENT_SANDBOX_IDLE_PAUSE_SECONDS", "600"))
        )
        self._idle_tasks: dict[str, asyncio.Task[None]] = {}
        self._managed: dict[str, tuple[PiSessionFiles, AgentSandboxClient, str]] = {}
        self._closing = False

    def _cancel_idle_pause(self, key: str) -> None:
        if task := self._idle_tasks.pop(key, None):
            task.cancel()

    async def _detach(self, key: str) -> None:
        binding = self._bindings.get(key)
        if binding and binding.sdk_task:
            await asyncio.shield(
                asyncio.gather(binding.sdk_task, return_exceptions=True)
            )
        self._bindings.pop(key, None)

    def _claim(
        self,
        key: str,
        files: PiSessionFiles,
        client: AgentSandboxClient,
        record: dict[str, Any],
    ) -> str:
        attachment_id = secrets.token_hex(16)
        record["attachment_id"] = attachment_id
        files.save_sandbox(record)
        self._managed[key] = (files, client, attachment_id)
        return attachment_id

    def _watch_idle(
        self,
        key: str,
        files: PiSessionFiles,
        client: AgentSandboxClient,
        activity: SandboxActivity,
        record: dict[str, Any],
    ) -> str:
        # Only the latest attachment may pause this instance, including after
        # a conversation moves to another worker.
        attachment_id = self._claim(key, files, client, record)
        self._cancel_idle_pause(key)
        if not self._idle_seconds:
            return attachment_id

        async def check_idle() -> float:
            if not files.directory.is_dir():
                return 0
            async with _lock(files):
                latest = files.load_sandbox() or {}
                if latest.get("attachment_id") != attachment_id or any(
                    latest.get(field) != record[field]
                    for field in ("sandbox_id", "sandbox_type", "owner")
                ):
                    return 0
                remaining = activity.reserve_pause(self._idle_seconds)
                if remaining > 0:
                    return remaining
                self._bindings.pop(key, None)
                current = await self._release_record(
                    client, files, latest, delete=False
                )
                if current:
                    logger.info(
                        "Paused idle Agent sandbox conversation_id=%s sandbox_id=%s",
                        key,
                        current.id,
                    )
                return 0

        self._idle_tasks[key] = asyncio.create_task(
            self._idle_loop(key, check_idle), name=f"agent-idle-{key}"
        )
        return attachment_id

    async def _idle_loop(
        self, key: str, check_idle: Callable[[], Awaitable[float]]
    ) -> None:
        delay = float(self._idle_seconds)
        try:
            while delay > 0:
                await asyncio.sleep(delay)
                try:
                    delay = await check_idle()
                except Exception as error:
                    delay = min(60, self._idle_seconds)
                    logger.warning(
                        "Idle pause failed conversation_id=%s error=%s retry_in=%ss",
                        key,
                        type(error).__name__,
                        delay,
                    )
        finally:
            if self._idle_tasks.get(key) is asyncio.current_task():
                self._idle_tasks.pop(key, None)

    async def _create(
        self,
        client: AgentSandboxClient,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        previous: dict[str, Any],
        retry_name: str | None,
        replace_id: str | None,
    ) -> tuple[AgentSandbox, dict[str, Any]]:
        if self._closing:
            raise AgentSandboxUnavailable("Sandbox service is stopping")
        settings = SandboxSettings.from_extra(context.extra)
        image = sandbox_image()
        if (
            settings.gpu
            or settings.gpu_card
            or settings.host_path != DEFAULT_MOUNT_PATH
        ):
            raise AgentSandboxUnavailable(
                "Agent sandboxes require CPU and /workspace Storage"
            )
        owner = _owner(context)
        candidate = {
            "sandbox_type": "agent",
            "owner": owner,
            "name": retry_name or f"pi-{owner[:16]}-{secrets.token_hex(8)}",
            "create_requested_at": time(),
            "workspace_path": actor_workspace_path(context.conversation_id),
            "mount_path": DEFAULT_MOUNT_PATH,
            "storage_host_path": settings.host_path,
        }
        if previous:
            if replace_id == previous["sandbox_id"]:
                candidate["replace_id"] = replace_id
            # Preserve the current owner's idle timer until a new ID is known.
            files.save_sandbox({**previous, "pending_create": candidate})
        else:
            self._claim(context.conversation_id, files, client, candidate)
        try:
            sandbox = await asyncio.to_thread(
                client.create,
                name=candidate["name"],
                image=image,
                resources=ResourceConfig(cpu=settings.cpu, memory=settings.memory),
                volume_mounts=[
                    VolumeMount(
                        host_path=settings.host_path, mount_path=settings.mount_path
                    ),
                ],
            )
        except Exception as error:
            failure, not_sent = _create_failure(error, context)
            rejected = (
                isinstance(error, PyroMindAPIError)
                and error.status_code in _CREATE_REJECTED
            )
            # Rejecting a retry says nothing about the original POST.
            if retry_name is None and (not_sent or rejected):
                if previous:
                    files.save_sandbox(previous)
                else:
                    self._managed.pop(context.conversation_id, None)
                    files.clear_sandbox()
            else:
                if not_sent:
                    # The original POST's grace period already elapsed.
                    candidate["create_requested_at"] = 0
                candidate["create_error"] = str(failure)
                files.save_sandbox(
                    {**previous, "pending_create": candidate} if previous else candidate
                )
            raise failure from None
        return sandbox, candidate

    async def _stop(
        self,
        client: AgentSandboxClient,
        sandbox: AgentSandbox,
        *,
        delete: bool,
    ) -> None:
        if sandbox.status in {"pending", "starting", "creating", "suspended"}:
            sandbox = await _wait(client, sandbox, "running")
        if sandbox.status == "running":
            sandbox = await asyncio.to_thread(client.pause, sandbox.id)
        if sandbox.status not in {"failed", "error", "stopped"}:
            await _wait(client, sandbox, "stopped")
        if delete:
            try:
                await asyncio.to_thread(client.delete, sandbox.id)
            except PyroMindAPIError as error:
                if error.status_code != 404:
                    raise

    async def _release_record(
        self,
        client: AgentSandboxClient,
        files: PiSessionFiles,
        record: dict[str, Any],
        *,
        delete: bool,
    ) -> AgentSandbox | None:
        current = await _lookup(client, files, record)
        if current:
            await self._stop(client, current, delete=delete)
            if not delete and not record.get("sandbox_id"):
                files.save_sandbox({**record, "sandbox_id": current.id})
        pending = record.get("pending_create")
        replacement = None
        if pending:
            replacement = await _lookup(client, files, pending)
            if replacement:
                await self._stop(client, replacement, delete=delete)
                pending["sandbox_id"] = replacement.id
            if delete or not replacement:
                record.pop("pending_create")
            files.save_sandbox(record)
        if delete or (not current and not record.get("pending_create")):
            files.clear_sandbox()
        return current or replacement

    def recorded_workspace(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> AgentWorkspace | None:
        """Passive storage access must never create, resume or adopt a sandbox."""
        if self._closing or not (
            _auth_token(context.request_context)
            or context.request_context.platform_access_key
        ):
            return None
        binding = self._bindings.get(context.conversation_id)
        if not binding or binding.fingerprint != _credential_fingerprint(context):
            return None
        record = _record(context, files)
        if (
            not record.get("workspace_ready")
            or record.get("attachment_id") != binding.attachment_id
            or record.get("sandbox_id") != binding.workspace.sandbox_id
            or files.load_pending_sandbox_staging() is not None
            or not binding.workspace.connected
        ):
            return None
        return binding.workspace

    async def _connect_workspace(
        self,
        key: str,
        client: AgentSandboxClient,
        current: AgentSandbox,
        activity: SandboxActivity,
        pending: dict[str, Any] | None,
    ) -> AgentWorkspace:
        sid = current.id
        attempt = 1
        while True:
            stage = "rift_credentials"
            try:
                if current.rift_password is None and current.rift_enabled is not False:
                    current = await asyncio.to_thread(client.get, sid)
                if current.rift_enabled is False:
                    raise AgentSandboxUnavailable(
                        f"sandbox_id={sid} Agent sandbox unavailable "
                        "(stage=connect reason=rift_disabled)"
                    )
                if current.rift_password is None:
                    raise _RiftCredentialsPending()
                stage = "connect"
                workspace = AgentWorkspace(
                    working_dir=actor_workspace_path(key),
                    client=await client.connect(current),
                    sdk=client.sdk,
                    activity=activity,
                )
                stage = "workspace"
                await asyncio.to_thread(
                    prepare_actor_workspace, workspace, pending or {}, self._roots
                )
                return workspace
            except SandboxEndpointError:
                raise
            except Exception as error:
                # Staging may already have copied a fork or written a workflow.
                retryable = (
                    not pending and isinstance(error, AgentConnectionUnavailable)
                    if stage == "workspace"
                    else _retry_connection(error)
                )
                if not retryable or attempt > len(_CONNECT_DELAYS):
                    raise _preparation_failure(
                        error, key, stage, sid, attempt
                    ) from None
                delay = _CONNECT_DELAYS[attempt - 1]
                logger.warning(
                    "agent_sandbox.retry conversation_id=%s sandbox_id=%s "
                    "stage=%s reason=%s attempt=%d delay_s=%s",
                    key,
                    sid,
                    stage,
                    _failure_reason(error),
                    attempt,
                    delay,
                )
            attempt += 1
            await asyncio.sleep(delay)

    async def _select_sandbox(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        client: AgentSandboxClient,
        record: dict[str, Any],
        replace_id: str | None,
    ) -> tuple[AgentSandbox, AgentSandbox | None, dict[str, Any]]:
        key = context.conversation_id
        confirmed = record.get("sandbox_id") and "create_requested_at" not in record
        previous = record.copy() if confirmed else {}
        candidate = previous.pop("pending_create", {}) if previous else record
        replace_id = candidate.get("replace_id") or replace_id
        with _preparing(key, "lookup", previous.get("sandbox_id")):
            old = await _lookup(client, files, previous)
            current = await _lookup(client, files, candidate, retry_missing=True)
        if current is None:
            if old and old.id != replace_id:
                return old, None, previous
            with _preparing(key, "create"):
                current, candidate = await self._create(
                    client, context, files, previous, candidate.get("name"), replace_id
                )
        if current.name != candidate["name"] or current.id == previous.get(
            "sandbox_id"
        ):
            raise AgentSandboxUnavailable("Unexpected replacement sandbox identity")
        candidate.pop("create_error", None)
        candidate["sandbox_id"] = current.id
        staged = {**previous, "pending_create": candidate} if previous else candidate
        return current, old, staged

    async def _attach(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        refresh: bool = False,
        replace_id: str | None = None,
    ) -> _Binding:
        if self._closing:
            raise AgentSandboxUnavailable("Sandbox service is stopping")
        key = context.conversation_id
        record = _record(context, files)
        fingerprint = _credential_fingerprint(context)
        # Sibling tools share the same failed setup under the session lock.
        # Recheck immediately for an explicit refresh or a new turn/attachment.
        failure = self._capacity_failures.get(key)
        active = files.load_inflight() or {}
        run_id = active.get("run_id")
        if failure:
            if (
                not refresh
                and replace_id is None
                and failure[:3] == (run_id, record.get("attachment_id"), fingerprint)
                and monotonic() < failure[3]
            ):
                raise _WorkspaceFull(failure[4])
            self._capacity_failures.pop(key, None)
        pending = files.load_pending_sandbox_staging()
        cached = self._bindings.get(key)
        if (
            cached
            and not refresh
            and cached.workspace.connected
            and replace_id is None
            and pending is None
            and "pending_create" not in record
            and cached.fingerprint == fingerprint
            and cached.attachment_id == record.get("attachment_id")
            and cached.workspace.sandbox_id == record.get("sandbox_id")
        ):
            cached.workspace.activity.touch()
            return cached
        started = monotonic()
        await self._detach(key)
        # Calls queued behind a failed Portal connection share the same
        # session lock. Avoid repeating its full timeout for every tool.
        # Only the latest failure is retained, never credentials or exceptions.
        outage = self._portal_outage
        if (
            outage
            and outage[:3] == (key, run_id, fingerprint)
            and not refresh
            and replace_id is None
            and started < outage[3]
        ):
            raise AgentSandboxUnavailable(
                "Portal connection unavailable. Tool did not start. "
                "Wait for connectivity before another sandbox call."
            )
        with _preparing(key, "lookup", record.get("sandbox_id")):
            try:
                client = await asyncio.to_thread(self._client_factory, context)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if isinstance(run_id, str) and run_id:
                    self._portal_outage = (key, run_id, fingerprint, monotonic() + 15)
                raise _preparation_failure(
                    exc,
                    key,
                    "portal_connect",
                    record.get("sandbox_id"),
                    message="Tool did not start. Wait for Portal recovery.",
                ) from None
        if outage and outage[0] == key and self._portal_outage is outage:
            self._portal_outage = None
        current, previous, record = await self._select_sandbox(
            context, files, client, record, replace_id
        )
        activity = (
            cached.workspace.activity
            if cached and cached.workspace.sandbox_id == current.id
            else SandboxActivity()
        )
        candidate = record.get("pending_create")
        attachment_id = self._watch_idle(key, files, client, activity, record)
        with _preparing(key, "record_resource", current.id):
            await context.record_resource("sandbox", current.id)
        if current.status in {"pausing", "stopping"}:
            with _preparing(key, "wait_stopped", current.id):
                current = await _wait(client, current, "stopped")
        if current.status == "stopped":
            with _preparing(key, "resume", current.id):
                current = await asyncio.to_thread(client.resume, current.id)
        with _preparing(key, "wait_running", current.id):
            try:
                current = await _wait(client, current, "running")
            except _StartFailed as error:
                if candidate:
                    await self._stop(client, error.sandbox, delete=True)
                    record.pop("pending_create")
                    files.save_sandbox(record)
                raise
        try:
            workspace = await self._connect_workspace(
                key, client, current, activity, pending
            )
        except _WorkspaceFull as exc:
            if isinstance(run_id, str) and run_id:
                now = monotonic()
                self._capacity_failures = {
                    k: v for k, v in self._capacity_failures.items() if v[3] > now
                }
                self._capacity_failures[key] = (
                    run_id,
                    attachment_id,
                    fingerprint,
                    now + 45,
                    str(exc),
                )
            raise
        ready = _record(context, files)
        if ready.get("pending_create", ready).get("sandbox_id") != current.id:
            raise AgentSandboxUnavailable("Sandbox changed during preparation")
        if pending and pending == files.load_pending_sandbox_staging():
            files.clear_pending_sandbox_staging()
        if candidate:
            if previous:
                with _preparing(key, "replace", previous.id):
                    await self._stop(client, previous, delete=True)
            candidate["workspace_ready"] = True
            candidate.pop("replace_id", None)
            candidate.pop("create_requested_at", None)
            attachment_id = self._watch_idle(key, files, client, activity, candidate)
        elif not ready.get("workspace_ready"):
            ready.pop("create_requested_at", None)
            files.save_sandbox({**ready, "workspace_ready": True})
        activity.touch()
        binding = _Binding(fingerprint, workspace, client.base_url, attachment_id)
        self._bindings[key] = binding
        logger.info(
            "agent_sandbox.attach conversation_id=%s sandbox_id=%s "
            "refresh=%s replace=%s duration_ms=%d",
            key,
            current.id,
            refresh,
            replace_id is not None,
            (monotonic() - started) * 1000,
        )
        return binding

    async def ensure(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        refresh: bool = False,
        replace: bool = False,
        replace_id: str | None = None,
    ) -> dict[str, Any]:
        if replace and not replace_id:
            raise AgentSandboxUnavailable(
                "Replacement requires the previous sandbox ID"
            )
        with _preparing(context.conversation_id, "attach"):
            async with _lock(files):
                binding = await self._attach(
                    context,
                    files,
                    refresh=refresh,
                    replace_id=replace_id if replace else None,
                )
        workspace = binding.workspace
        return {
            "sandbox_type": "agent",
            "idle_pause_seconds": self._idle_seconds,
            "base_url": binding.base_url,
            "sandbox_id": workspace.sandbox_id,
            "workspace_path": workspace.working_dir,
            "storage_path": workspace.storage_path,
        }

    async def workspace(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> AgentWorkspace:
        async with _lock(files):
            return (await self._attach(context, files)).workspace

    def execution_workspace_path(self, conversation_id: str) -> str | None:
        binding = self._bindings.get(conversation_id)
        return binding.workspace.working_dir if binding else None

    async def sdk_python(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        prewarm: bool = False,
    ) -> str:
        async with _lock(files):
            binding = await self._attach(context, files)
            if binding.sdk_task is None:
                binding.sdk_task = asyncio.create_task(
                    self._activate_sdk(binding, context, prewarm)
                )
                binding.sdk_task.add_done_callback(binding.sdk_finished)
            task = binding.sdk_task
        # Keep file tools available during activation. Cancelling a waiter cannot
        # stop the worker thread, so the binding owns it until detach.
        return await asyncio.shield(task)

    async def _activate_sdk(
        self, binding: _Binding, context: ToolExecutionContext, prewarm: bool
    ) -> str:
        async with binding.workspace.activity.using():
            revision = await asyncio.to_thread(_sdk_version)
            if binding.python and binding.sdk_version == revision:
                return binding.python
            started = monotonic()
            binding.python = None
            try:
                with _preparing(
                    context.conversation_id, "sdk", binding.workspace.sandbox_id
                ):
                    python = await asyncio.to_thread(
                        _prepare_sdk,
                        binding.workspace,
                        _execution_target(context)[1],
                        revision,
                    )
                if self._bindings.get(context.conversation_id) is not binding:
                    raise AgentSandboxUnavailable("Sandbox changed during SDK setup")
                binding.python = python
                binding.sdk_version = revision
                return binding.python
            finally:
                logger.info(
                    "platform_sdk.activation conversation_id=%s sandbox_id=%s "
                    "prewarm=%s success=%s duration_ms=%d",
                    context.conversation_id,
                    binding.workspace.sandbox_id,
                    prewarm,
                    binding.python is not None,
                    (monotonic() - started) * 1000,
                )

    async def debug_state_path(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        initialize_only: bool = False,
        push: bool = False,
    ) -> str:
        async with _lock(files):
            binding = await self._attach(context, files)
            if initialize_only and binding.debug_path:
                return binding.debug_path

            async def run(script: str) -> str:
                return await asyncio.to_thread(
                    binding.workspace.checked_command, script, timeout=60
                )

            binding.debug_path = await sync_debug_budget(
                context, files, binding.workspace.working_dir, run, push=push
            )
            return binding.debug_path

    async def push_debug_budget(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> None:
        await self.debug_state_path(context, files, push=True)

    def prewarm(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        prepare_sdk: bool = False,
    ) -> None:
        key = context.conversation_id
        if (
            self._closing
            or os.getenv("PYROMIND_SANDBOX_PREWARM", "").strip() == "0"
            or key in self._prewarms
        ):
            return

        async def warm() -> None:
            try:
                if prepare_sdk:
                    # Warm only the interpreter, never credentials or project state.
                    await self.sdk_python(context, files, prewarm=True)
                else:
                    await self.ensure(context, files)
            except Exception as error:
                logger.warning(
                    "Agent sandbox prewarm failed conversation_id=%s error=%s",
                    key,
                    type(error).__name__,
                )
            finally:
                self._prewarms.pop(key, None)

        self._prewarms[key] = asyncio.create_task(warm())

    async def _release(
        self, context: ToolExecutionContext, files: PiSessionFiles, *, delete: bool
    ) -> None:
        key = context.conversation_id
        if task := self._prewarms.get(key):
            await asyncio.shield(task)
        async with _lock(files):
            if not files.load_sandbox():
                self._cancel_idle_pause(key)
                await self._detach(key)
                self._managed.pop(key, None)
                return
            record = _record(context, files)
            await self._detach(key)
            managed = self._managed.get(key)
            if managed and managed[2] != record.get("attachment_id"):
                self._managed.pop(key, None)
                self._cancel_idle_pause(key)
                return
            client = await asyncio.to_thread(self._client_factory, context)
            current = await self._release_record(client, files, record, delete=delete)
            self._cancel_idle_pause(key)
            if delete or not current:
                self._managed.pop(key, None)

    async def pause(self, context: ToolExecutionContext, files: PiSessionFiles) -> None:
        await self._release(context, files, delete=False)

    async def delete(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> None:
        await self._release(context, files, delete=True)

    async def cleanup_recorded(
        self,
        client: AgentSandboxClient,
        files: PiSessionFiles,
        user_id: str,
        route: str,
    ) -> None:
        key = files.directory.parent.name
        async with _lock(files):
            record = files.load_sandbox()
            if not record:
                return
            if record.get("sandbox_type") != "agent" or record.get(
                "owner"
            ) != _owner_digest(user_id, route, key):
                raise AgentSandboxUnavailable("Sandbox owner or route changed")
            await self._release_record(client, files, record, delete=True)

    async def shutdown(self) -> None:
        self._closing = True
        timers = tuple(self._idle_tasks.values())
        for timer in timers:
            timer.cancel()
        await asyncio.gather(
            *timers, *tuple(self._prewarms.values()), return_exceptions=True
        )
        limit = asyncio.Semaphore(8)

        async def release(key: str) -> None:
            if self.retain_execution and self.retain_execution(key):
                return
            files, client, attachment_id = self._managed[key]
            try:
                if not files.sandbox_path.is_file():
                    return
                async with limit, _lock(files):
                    record = files.load_sandbox()
                    if not record or record.get("attachment_id") != attachment_id:
                        return
                    await self._detach(key)
                    current = await self._release_record(
                        client, files, record, delete=True
                    )
                    if current:
                        logger.info("Removed Agent sandbox %s on shutdown", current.id)
            except Exception as exc:
                logger.warning(
                    "Agent cleanup deferred conversation_id=%s error=%s",
                    key,
                    type(exc).__name__,
                )
            finally:
                self._bindings.pop(key, None)
                self._managed.pop(key, None)
                self._cancel_idle_pause(key)

        await asyncio.gather(*(release(key) for key in tuple(self._managed)))
