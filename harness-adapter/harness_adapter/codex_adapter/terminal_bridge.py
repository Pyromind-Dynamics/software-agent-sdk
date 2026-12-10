from __future__ import annotations

import asyncio
import json
import secrets
from collections.abc import Sequence

import aiohttp
from aiohttp import web
from pydantic import SecretStr

from harness_adapter.codex_adapter.rpc import MAX_FRAME_BYTES, CodexRpcError
from harness_adapter.codex_adapter.terminal_channel import (
    ProcessFactory,
    RpcProcess,
    TerminalProcess,
    TerminalTarget,
)


class TerminalExecServerBridge:
    """Relay native exec-server frames over an authenticated platform terminal."""

    def __init__(
        self,
        terminal_url: TerminalTarget,
        *,
        command: Sequence[str],
        startup_timeout: float = 30,
        process_factory: ProcessFactory | None = None,
    ) -> None:
        self._terminal_url = terminal_url
        self._command = tuple(command)
        self._timeout = startup_timeout
        self._process_factory = process_factory
        self.token = SecretStr(secrets.token_urlsafe(32))
        self.url: str | None = None
        self._runner: web.AppRunner | None = None
        self._channel: RpcProcess | None = None

    async def start(self) -> None:
        if self._runner is not None:
            raise CodexRpcError("Execution bridge is already started")
        application = web.Application()
        application.router.add_get("/", self._connect)
        self._runner = web.AppRunner(application, access_log=None, shutdown_timeout=5)
        try:
            await self._runner.setup()
            site = web.TCPSite(self._runner, "127.0.0.1", 0)
            await site.start()
            self.url = f"ws://127.0.0.1:{self._runner.addresses[0][1]}/"
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        if self._channel is not None:
            await self._channel.close()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        self.url = None

    async def _connect(self, request: web.Request) -> web.StreamResponse:
        expected = "Bearer " + self.token.get_secret_value()
        if not secrets.compare_digest(
            request.headers.get("Authorization", ""), expected
        ):
            raise web.HTTPUnauthorized()
        if self._channel is not None or self._runner is None:
            raise web.HTTPConflict()
        channel = (
            self._process_factory(self._command)
            if self._process_factory is not None
            else TerminalProcess(
                self._terminal_url, self._command, timeout=self._timeout
            )
        )
        self._channel = channel
        local: web.WebSocketResponse | None = None
        try:
            await channel.start()
            local = web.WebSocketResponse(heartbeat=30, max_msg_size=MAX_FRAME_BYTES)
            await local.prepare(request)
            tasks = [
                asyncio.create_task(self._to_remote(local, channel)),
                asyncio.create_task(self._to_local(channel, local)),
            ]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            return local
        except (aiohttp.ClientError, CodexRpcError, TimeoutError, ValueError):
            if local is None:
                raise web.HTTPBadGateway(
                    text="Execution transport could not start"
                ) from None
            return local
        finally:
            await channel.close()
            self._channel = None
            if local is not None:
                await local.close()

    @staticmethod
    async def _to_remote(local: web.WebSocketResponse, channel: RpcProcess) -> None:
        async for message in local:
            if message.type != aiohttp.WSMsgType.TEXT:
                return
            payload = json.loads(message.data)
            if not isinstance(payload, dict):
                raise CodexRpcError("Execution request must be an RPC object")
            await channel.send(payload)

    @staticmethod
    async def _to_local(channel: RpcProcess, local: web.WebSocketResponse) -> None:
        while True:
            await local.send_json(await channel.read())
