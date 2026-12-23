"""Attach development sessions to an operations-managed sandbox Actor."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shlex
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Self
from urllib.parse import urlsplit

import httpx
from filelock import FileLock

from harness_adapter.pi_adapter.actor_workspace import (
    ActorStartupUnconfirmed,
    ActorTransport,
    ActorWorkspace,
    _transient,
)
from harness_adapter.pi_adapter.agent_workspace import AgentWorkspace
from harness_adapter.pi_adapter.business_tool_host import ToolExecutionContext
from harness_adapter.pi_adapter.fixed_actor_resources import (
    prepare_actor_resources,
    prepare_actor_sdk,
)
from harness_adapter.pi_adapter.persistence import (
    PiSessionFiles,
    _atomic_json,
    _load_object,
)
from harness_adapter.pi_adapter.protocol import FixedActorUnavailable
from harness_adapter.pi_adapter.sandbox_runtime import (
    DEFAULT_MOUNT_PATH,
    PYROMIND_AGENT_STORAGE_ROOT,
    resource_files,
    sync_debug_budget,
)


logger = logging.getLogger(__name__)


_PROCESSOR_PYTHON = "/opt/pyromind/processor-venv/bin/python"


_FORK_SCRIPT = """\
set -eu
source_dir=$1
target=$2
receipt=$3
marker=.pyromind-actor-fork
matches_receipt() {
    test -d "$target" && test ! -L "$target" && test -f "$target/$marker" &&
        test ! -L "$target/$marker" && test "$(cat -- "$target/$marker")" = "$receipt"
}
if test -e "$target" || test -L "$target"; then
    matches_receipt || exit 43
    exit 0
fi
test -d "$source_dir" && test ! -L "$source_dir" || exit 42
temporary=$(mktemp -d -- "${target%/*}/.fork-XXXXXXXX")
trap 'rm -rf -- "$temporary"' EXIT
cp -a -- "$source_dir"/. "$temporary"/
rm -f -- "$temporary/$marker"
printf '%s\n' "$receipt" > "$temporary/$marker"
mv -nT -- "$temporary" "$target"
matches_receipt || exit 43
"""


def actor_workspace_path(conversation_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", conversation_id):
        raise ValueError("Invalid Actor workspace conversation id")
    return f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/{conversation_id}"


def prepare_actor_workspace(
    workspace: ActorWorkspace | AgentWorkspace,
    pending: dict[str, Any],
    resource_roots: Sequence[tuple[str, os.PathLike[str]]],
) -> None:
    source = pending.get("source_conversation_id")
    if source is not None:
        if not isinstance(source, str):
            raise ValueError("Invalid Actor fork source conversation id")
        source_path = actor_workspace_path(source)
        if source_path == workspace.working_dir:
            raise ValueError("An Actor conversation cannot fork itself")
        command = shlex.join(
            [
                "/bin/bash",
                "-c",
                _FORK_SCRIPT,
                "actor-fork",
                source_path,
                workspace.working_dir,
                f"{source_path} -> {workspace.working_dir}",
            ]
        )
        result = workspace.execute_command(
            command, cwd=workspace.storage_path, timeout=600
        )
        if result.exit_code:
            reason = {
                42: "source workspace is unavailable",
                43: "target workspace already exists",
            }.get(result.exit_code, f"copy failed (exit code {result.exit_code})")
            raise RuntimeError(f"PI_SANDBOX_FORK_FAILED: {reason}")
    canvas = PurePosixPath(workspace.working_dir) / "public_data/workflow_canvas"
    validated = canvas.parent / "workflow-validation"
    workspace.checked_command(
        shlex.join(["mkdir", "-p", "--", str(canvas), str(validated)]),
        cwd=workspace.storage_path,
    )
    workflow = pending.get("workflow_dsl")
    workflow_path = str(canvas / "workflow.py")
    if isinstance(workflow, str):
        if workflow.strip():
            workspace.write_file(workflow_path, workflow.encode())
        else:
            workspace.checked_command(f"rm -f -- {shlex.quote(workflow_path)}")
    prepare_actor_resources(
        workspace, resource_files(resource_roots, workspace.working_dir)
    )


def _retryable_setup_error(error: httpx.HTTPError) -> bool:
    if not _transient(error):
        return False
    try:
        request = error.request
    except RuntimeError:
        return isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout))
    path = request.url.path
    return (
        (request.method == "GET" and path.endswith("/readyz"))
        or (request.method == "PUT" and path.endswith("/files"))
        or (
            request.method == "POST"
            and path.endswith("/exec")
            and isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout))
        )
    )


class FixedActorExecutionManager:
    def __init__(
        self,
        transport: ActorTransport,
        *,
        resource_roots: Sequence[tuple[str, os.PathLike[str]]] = (),
        sdk_ca_bundle: str | None = None,
        legacy_targets: Sequence[str] = (),
    ) -> None:
        if sdk_ca_bundle is not None and (
            not PurePosixPath(sdk_ca_bundle).is_absolute() or "\0" in sdk_ca_bundle
        ):
            raise ValueError(
                "PYROMIND_SANDBOX_ACTOR_CA_BUNDLE must be an absolute Actor file path"
            )
        self._transport = transport
        owner = transport.actor_target.partition("/")[0]
        if any(
            not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", target)
            or target.partition("/")[0] != owner
            for target in legacy_targets
        ):
            raise ValueError(
                "Legacy Actor targets must belong to the configured account"
            )
        self._legacy_targets = frozenset(legacy_targets)
        self._resource_roots = tuple(resource_roots)
        self._sdk_ca_bundle = sdk_ca_bundle
        self._locks: dict[str, asyncio.Lock] = {}
        self._prepared: dict[str, ActorWorkspace] = {}
        self._interpreters: dict[str, str] = {}
        self._debug_paths: dict[str, str] = {}

    @classmethod
    def from_env(
        cls, *, resource_roots: Sequence[tuple[str, os.PathLike[str]]] = ()
    ) -> Self | None:
        base = os.environ.get("PYROMIND_SANDBOX_ACTOR_URL", "").strip()
        target = os.environ.get("PYROMIND_SANDBOX_ACTOR_TARGET", "").strip()
        if not base and not target:
            return None
        if not base or not target:
            raise ValueError(
                "Set PYROMIND_SANDBOX_ACTOR_URL and PYROMIND_SANDBOX_ACTOR_TARGET "
                "together"
            )
        url = urlsplit(base)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or any(ord(ch) < 33 for ch in base)
        ):
            raise ValueError("PYROMIND_SANDBOX_ACTOR_URL must be a router HTTP(S) URL")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", target):
            raise ValueError("PYROMIND_SANDBOX_ACTOR_TARGET requires account/actor")
        return cls(
            ActorTransport(base.rstrip("/"), target),
            resource_roots=resource_roots,
            sdk_ca_bundle=os.environ.get("PYROMIND_SANDBOX_ACTOR_CA_BUNDLE", "").strip()
            or None,
            legacy_targets=tuple(
                target.strip()
                for target in os.environ.get(
                    "PYROMIND_SANDBOX_ACTOR_LEGACY_TARGETS", ""
                ).split(",")
                if target.strip()
            ),
        )

    def sdk_trust_environment(self) -> dict[str, str]:
        if self._sdk_ca_bundle is None:
            return {}
        return {
            "SSL_CERT_FILE": self._sdk_ca_bundle,
            "REQUESTS_CA_BUNDLE": self._sdk_ca_bundle,
        }

    async def processor_python(self, conversation_id: str | None = None) -> str | None:
        transport = self._transport
        if conversation_id is not None:
            workspace = self._prepared.get(conversation_id)
            if workspace is None:
                return None
            transport = workspace.transport
        try:
            result = await asyncio.to_thread(
                transport.execute,
                shlex.join(["test", "-x", _PROCESSOR_PYTHON]),
                DEFAULT_MOUNT_PATH,
                10,
            )
        except (ActorStartupUnconfirmed, httpx.HTTPError, TimeoutError):
            return None
        return _PROCESSOR_PYTHON if result.exit_code == 0 else None

    async def terminal_interpreters(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> tuple[str, str | None]:
        python = await self.sdk_python(context, files)
        workspace = self._prepared.get(context.conversation_id)
        if workspace is None:
            return python, None
        marker = str(PurePosixPath(python).parent.parent / ".ready")
        # The Actor mount survives a restart, but its SDK environment in /tmp may not.
        probe = (
            f"test -x {shlex.quote(python)} && test -f {shlex.quote(marker)} "
            "|| echo sdk-missing; "
            f"test -x {shlex.quote(_PROCESSOR_PYTHON)}"
        )
        try:
            result = await asyncio.to_thread(
                workspace.transport.execute, probe, DEFAULT_MOUNT_PATH, 10
            )
        except httpx.HTTPError as error:
            if _retryable_setup_error(error):
                python = await self.sdk_python(context, files, stale=workspace)
            elif isinstance(
                error, httpx.HTTPStatusError
            ) and error.response.status_code in {401, 403}:
                raise
            return python, None
        except (ActorStartupUnconfirmed, TimeoutError):
            return python, None
        if result.stdout.strip() == "sdk-missing":
            logger.info(
                "actor.sdk_cache_missing conversation_id=%s", context.conversation_id
            )
            python = await self.sdk_python(context, files, stale=workspace)
        return python, _PROCESSOR_PYTHON if result.exit_code == 0 else None

    def _workspace(
        self, conversation_id: str, actor_target: str | None = None
    ) -> ActorWorkspace:
        path = actor_workspace_path(conversation_id)
        transport = (
            ActorTransport(self._transport.base_url, actor_target)
            if actor_target
            else self._transport
        )
        return ActorWorkspace(working_dir=path, transport=transport)

    def _endpoint(self, workspace: ActorWorkspace) -> dict[str, Any]:
        return {
            "base_url": workspace.transport.base_url,
            "actor_target": workspace.transport.actor_target,
            "sandbox_id": workspace.transport.actor_target,
            "workspace_path": workspace.working_dir,
            "storage_path": workspace.storage_path,
        }

    @staticmethod
    def _record(files: PiSessionFiles) -> dict[str, Any] | None:
        try:
            return _load_object(files.directory / "actor-workspace.json")
        except FileNotFoundError:
            return None

    def recorded_workspace(
        self, conversation_id: str, files: PiSessionFiles
    ) -> ActorWorkspace | None:
        record = self._record(files)
        return (
            self._bound_workspace(conversation_id, record)
            if record is not None
            else None
        )

    def _bound_workspace(
        self, conversation_id: str, record: dict[str, Any]
    ) -> ActorWorkspace | None:
        target = record.get("actor_target")
        if not isinstance(target, str) or (
            target != self._transport.actor_target
            and target not in self._legacy_targets
        ):
            return None
        workspace = self._workspace(conversation_id, target)
        if record != self._endpoint(workspace):
            return None
        if urlsplit(self._transport.base_url).hostname not in {
            "127.0.0.1",
            "localhost",
        }:
            return workspace

        # Local routes preserve the original session binding for audit.
        routes = Path.home() / ".config" / "pyromind" / "actor-routes"
        path = routes / f"{conversation_id}.json"
        try:
            info = path.lstat()
        except FileNotFoundError:
            return workspace
        if path.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Actor route must be a private operator file")
        route = _load_object(path)
        replacement = route.get("target")
        if (
            route.get("source") != record
            or not isinstance(replacement, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", replacement)
            or replacement.partition("/")[0] != target.partition("/")[0]
        ):
            raise ValueError(
                "Actor route does not match the bound workspace and account"
            )
        return self._workspace(conversation_id, replacement)

    def execution_workspace_path(self, conversation_id: str) -> str | None:
        workspace = self._prepared.get(conversation_id)
        return workspace.working_dir if workspace else None

    def _prepare(self, workspace: ActorWorkspace, pending: dict[str, Any]) -> None:
        workspace.transport.ready()
        prepare_actor_workspace(workspace, pending, self._resource_roots)

    def _attach(
        self,
        conversation_id: str,
        files: PiSessionFiles,
        expected_transport: ActorTransport | None = None,
    ) -> ActorWorkspace:
        files.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with FileLock(files.directory / "actor-workspace.lock"):
            record = self._record(files)
            workspace = (
                self._bound_workspace(conversation_id, record)
                if record is not None
                else self._workspace(conversation_id)
            )
            if workspace is None:
                raise RuntimeError(
                    "Conversation is already bound to another Actor or router URL. "
                    "Restore its original route or start a new conversation."
                )
            if (
                expected_transport is not None
                and workspace.transport != expected_transport
            ):
                raise FixedActorUnavailable("Actor route changed during SDK setup")
            pending = files.load_pending_sandbox_staging()
            try:
                self._prepare(workspace, pending or {})
            except ActorStartupUnconfirmed as error:
                # Plain attachment only ensures directories and versioned resources
                # under a file lock. Never repeat a fork or workflow staging.
                if pending is not None:
                    raise
                logger.warning(
                    "actor.attach_reconnect conversation_id=%s run_id=%s status=%s",
                    conversation_id,
                    error.run_id,
                    error.http_status,
                )
                self._prepare(workspace, {})
            if record is None:
                _atomic_json(
                    files.directory / "actor-workspace.json", self._endpoint(workspace)
                )
            if pending is not None and files.load_pending_sandbox_staging() == pending:
                files.clear_pending_sandbox_staging()
            return workspace

    async def workspace(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        refresh: bool = False,
    ) -> ActorWorkspace:
        key = context.conversation_id
        async with self._locks.setdefault(key, asyncio.Lock()):
            return await self._workspace_locked(context, files, refresh=refresh)

    async def _workspace_locked(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        refresh: bool,
        expected_transport: ActorTransport | None = None,
    ) -> ActorWorkspace:
        key = context.conversation_id
        pending = files.load_pending_sandbox_staging()
        if key not in self._prepared or pending is not None or refresh:
            self._prepared.pop(key, None)
            self._interpreters.pop(key, None)
            self._debug_paths.pop(key, None)
            workspace = await asyncio.to_thread(
                self._attach, key, files, expected_transport
            )
            await context.record_resource("actor", workspace.transport.actor_target)
            self._prepared[key] = workspace
        elif (
            expected_transport is not None
            and self._prepared[key].transport != expected_transport
        ):
            raise FixedActorUnavailable("Actor route changed during SDK setup")
        return self._prepared[key]

    async def ensure(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        refresh: bool = False,
        replace: bool = False,
    ) -> dict[str, Any]:
        try:
            if replace:
                raise RuntimeError("A pre-provisioned Actor cannot be replaced")
            workspace = await self.workspace(context, files, refresh=refresh)
            return self._endpoint(workspace)
        except Exception as exc:
            raise FixedActorUnavailable(
                f"Cannot attach to Actor {self._transport.actor_target}: {exc}"
            ) from exc

    async def sdk_python(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        stale: ActorWorkspace | None = None,
    ) -> str:
        key = context.conversation_id

        async def prepare(refresh: bool) -> str:
            workspace = await self._workspace_locked(
                context, files, refresh=refresh, expected_transport=expected_transport
            )
            if key not in self._interpreters:
                self._interpreters[key] = await asyncio.to_thread(
                    prepare_actor_sdk, workspace
                )
            return self._interpreters[key]

        async with self._locks.setdefault(key, asyncio.Lock()):
            # A local operator may update a route while a retry is waiting.
            bound = (
                stale or self._prepared.get(key) or self.recorded_workspace(key, files)
            )
            expected_transport = bound.transport if bound else self._transport
            try:
                return await prepare(
                    stale is not None and self._prepared.get(key) is stale
                )
            except httpx.HTTPError as error:
                if stale is not None or not _retryable_setup_error(error):
                    raise
                logger.warning(
                    "actor.sdk_reconnect conversation_id=%s error=%s",
                    key,
                    type(error).__name__,
                )
            await asyncio.sleep(0.5)
            return await prepare(True)

    async def _debug_budget(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        push: bool,
        initialize_only: bool = False,
    ) -> str:
        workspace = await self.workspace(context, files)

        async def run(script: str) -> str:
            return await asyncio.to_thread(
                workspace.checked_command, script, timeout=60
            )

        key = context.conversation_id
        async with self._locks[key]:
            if initialize_only and key in self._debug_paths:
                return self._debug_paths[key]
            path = await sync_debug_budget(
                context, files, workspace.working_dir, run, push=push
            )
            self._debug_paths[key] = path
            return path

    async def debug_state_path(
        self,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        *,
        initialize_only: bool = False,
    ) -> str:
        return await self._debug_budget(
            context, files, push=False, initialize_only=initialize_only
        )

    async def push_debug_budget(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> None:
        await self._debug_budget(context, files, push=True)

    def prewarm(self, context: ToolExecutionContext, files: PiSessionFiles) -> None:
        """A fixed Actor is already running. Attach on the first workspace request."""

    async def pause(self, context: ToolExecutionContext, files: PiSessionFiles) -> None:
        del files
        key = context.conversation_id
        async with self._locks.setdefault(key, asyncio.Lock()):
            self._prepared.pop(key, None)
            self._interpreters.pop(key, None)
            self._debug_paths.pop(key, None)

    async def delete(
        self, context: ToolExecutionContext, files: PiSessionFiles
    ) -> None:
        await self.pause(context, files)
