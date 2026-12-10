from __future__ import annotations

import asyncio
import os
import re
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

from harness_adapter.actor_workspace import ActorTransport, ActorWorkspace
from harness_adapter.fixed_actor_resources import (
    prepare_actor_resources,
    prepare_actor_sdk,
)
from harness_adapter.sandbox_runtime import _sandbox_client, resource_files
from harness_adapter.session_files import SessionFiles, _atomic_json, _load_object
from harness_adapter.tool_context import ToolExecutionContext
from pyromind_common.tools.utils.platform_env import platform_cluster_route


class ActorExecutionManager:
    def __init__(
        self, transport: ActorTransport, resources: Sequence[tuple[str, Path]]
    ) -> None:
        self.transport = transport
        self._resources = tuple(resources)
        self._prepared: set[str] = set()
        self._locks: dict[str, asyncio.Lock] = {}

    @classmethod
    def from_environment(cls, resources: Sequence[tuple[str, Path]]) -> Self | None:
        base = os.getenv("PYROMIND_SANDBOX_ACTOR_URL", "").strip()
        target = os.getenv("PYROMIND_SANDBOX_ACTOR_TARGET", "").strip()
        if not base and not target:
            return None
        url = urlsplit(base)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or any(ord(ch) < 33 for ch in base)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", target)
        ):
            raise ValueError("Configure a trusted Actor router URL and account/actor")
        return cls(ActorTransport(base.rstrip("/"), target), resources)

    async def workspace(
        self, context: ToolExecutionContext, files: SessionFiles
    ) -> ActorWorkspace:
        cid = context.conversation_id
        if not re.fullmatch(r"[A-Za-z0-9_-]+", cid):
            raise ValueError("Invalid Actor conversation ID")
        workspace = ActorWorkspace(
            working_dir="/workspace/.pyromind-agent/" + cid,
            transport=self.transport,
        )
        binding = {
            "base_url": self.transport.base_url,
            "actor_target": self.transport.actor_target,
            "workspace_path": workspace.working_dir,
        }
        record = files.directory / "actor-workspace.json"
        async with self._locks.setdefault(cid, asyncio.Lock()):
            if record.exists() and _load_object(record) != binding:
                raise PermissionError("Conversation belongs to another Actor binding")
            if cid not in self._prepared:
                await asyncio.to_thread(self.transport.ready)
                await asyncio.to_thread(
                    workspace.checked_command,
                    "mkdir -p -- "
                    + shlex.quote(workspace.working_dir)
                    + " && chmod 700 -- "
                    + shlex.quote(workspace.working_dir),
                    cwd="/workspace",
                )
                files.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                _atomic_json(record, binding)
                await context.record_resource("actor", self.transport.actor_target)
                self._prepared.add(cid)
        return workspace

    async def ensure(
        self, context: ToolExecutionContext, files: SessionFiles
    ) -> dict[str, Any]:
        workspace = await self.workspace(context, files)
        client = await asyncio.to_thread(_sandbox_client, context)
        return {
            "base_url": client.base_url,
            "ws_base_url": client.base_url,
            "sandbox_id": self.transport.actor_target,
            "workspace_path": workspace.working_dir,
            "storage_path": workspace.storage_path,
            "cluster": platform_cluster_route(context.request_context.x_cluster),
            "api_key": client.api_key,
        }

    async def stage_resources(
        self, context: ToolExecutionContext, files: SessionFiles
    ) -> None:
        workspace = await self.workspace(context, files)
        await asyncio.to_thread(
            prepare_actor_resources,
            workspace,
            resource_files(self._resources, workspace.working_dir),
        )

    async def sdk_python(
        self, context: ToolExecutionContext, files: SessionFiles
    ) -> str:
        workspace = await self.workspace(context, files)
        return await asyncio.to_thread(prepare_actor_sdk, workspace)

    async def pause(self, context: ToolExecutionContext, files: SessionFiles) -> None:
        del files
        self._prepared.discard(context.conversation_id)

    async def delete(self, context: ToolExecutionContext, files: SessionFiles) -> None:
        await self.pause(context, files)
