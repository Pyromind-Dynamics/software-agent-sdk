"""Reclaim conversation sandboxes at the boundaries of a service process."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

from filelock import AsyncReadWriteLock, Timeout
from pydantic import SecretStr

from harness_adapter.pi_adapter.agent_sandbox import AgentSandboxExecutionManager
from harness_adapter.pi_adapter.agent_sandbox_client import AgentSandboxClient
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.sandbox_runtime import SandboxExecutionManager
from pyromind_common.tools.utils.platform_env import platform_cluster_target
from pyromind_common.tools.utils.pyromind_api_client import get_pyromind_api_client


logger = logging.getLogger(__name__)
RecoveryAccess = Callable[[str], tuple[str, str, SecretStr] | None]
_CLEANUP_SECONDS = 45


class SandboxLifecycle:
    def __init__(
        self,
        root: Path,
        agent: AgentSandboxExecutionManager,
        custom: SandboxExecutionManager,
    ) -> None:
        self._root = root
        self._agent = agent
        self._custom = custom
        self._workers: AsyncReadWriteLock | None = None
        self.closing = False
        self.retain: Callable[[str], bool] | None = None

    def protect(self, retain: Callable[[str], bool]) -> None:
        self.retain = self._agent.retain_execution = self._custom.retain_execution = (
            retain
        )

    async def start(self, access: RecoveryAccess) -> None:
        if self._workers is not None:
            return
        self._root.mkdir(exist_ok=True, parents=True)
        # An extra worker must not sweep sandboxes used by a live peer.
        workers = AsyncReadWriteLock(
            self._root / ".sandbox-workers.lock", is_singleton=False
        )
        self._workers = workers
        try:
            async with workers.write_lock(blocking=False):
                await self._recover(access)
        except Timeout:
            logger.info("Skipping sandbox recovery while another worker is live")
        await workers.acquire_read()

    async def _recover(self, access: RecoveryAccess) -> None:
        limit = asyncio.Semaphore(8)

        async def sweep(path: Path) -> None:
            directory = path.parent.parent
            if path.is_symlink() or path.parent.is_symlink() or directory.is_symlink():
                return
            try:
                async with limit:
                    if self.retain and await asyncio.to_thread(
                        self.retain, directory.name
                    ):
                        return
                    credentials = await asyncio.to_thread(access, directory.name)
                    if not credentials:
                        logger.warning(
                            "Sandbox recovery needs owner access conversation_id=%s",
                            directory.name,
                        )
                        return
                    user_id, route, key = credentials
                    env, _ = platform_cluster_target(route)
                    files = PiSessionFiles(directory)
                    record = files.load_sandbox()
                    if not record:
                        return
                    with get_pyromind_api_client(
                        env=env,
                        cluster=route,
                        api_key=key.get_secret_value(),
                        timeout=10,
                        max_retries=0,
                    ) as api:
                        if record.get("sandbox_type") == "agent":
                            await self._agent.cleanup_recorded(
                                AgentSandboxClient(api.sandboxes), files, user_id, route
                            )
                        elif record.get("sandbox_type", "custom") == "custom":
                            await self._custom.cleanup_recorded(api.sandboxes, files)
                    if not files.sandbox_path.exists():
                        logger.info(
                            "Reclaimed previous sandbox conversation_id=%s",
                            directory.name,
                        )
            except Exception as exc:
                logger.warning(
                    "Sandbox recovery deferred conversation_id=%s error=%s",
                    directory.name,
                    type(exc).__name__,
                )

        try:
            async with asyncio.timeout(_CLEANUP_SECONDS):
                paths = await asyncio.to_thread(
                    lambda: list(self._root.glob("*/pi/sandbox.json"))
                )
                await asyncio.gather(*(sweep(path) for path in paths))
        except TimeoutError:
            logger.warning("Sandbox recovery timed out, keeping outstanding records")

    async def shutdown(self) -> None:
        self.closing = True
        try:
            async with asyncio.timeout(_CLEANUP_SECONDS):
                results = await asyncio.gather(
                    self._agent.shutdown(),
                    self._custom.shutdown(),
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, BaseException):
                        logger.warning(
                            "Sandbox cleanup failed: %s", type(result).__name__
                        )
        except TimeoutError:
            logger.warning("Sandbox cleanup timed out, keeping outstanding records")
        finally:
            if self._workers is not None:
                await self._workers.close()
                self._workers = None
