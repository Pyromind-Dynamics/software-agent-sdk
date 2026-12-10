from __future__ import annotations

import asyncio
import json
import secrets
import shlex
from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol

import aiohttp
from pydantic import SecretStr
from pyromind_sdk.token import ws_auth_frame

from harness_adapter.codex_adapter.rpc import MAX_FRAME_BYTES, CodexRpcError, RpcObject


type TerminalTarget = SecretStr | Callable[[], Awaitable[tuple[SecretStr, SecretStr]]]


class RpcProcess(Protocol):
    async def start(self) -> None: ...
    async def close(self) -> None: ...
    async def read(self) -> RpcObject: ...
    async def send(self, payload: RpcObject) -> None: ...


type ProcessFactory = Callable[[Sequence[str]], RpcProcess]


class TerminalProcess:
    """Run a framed bidirectional process on the authenticated platform PTY."""

    def __init__(
        self,
        terminal_url: TerminalTarget,
        command: Sequence[str],
        *,
        timeout: float = 30,
        keepalive_interval: float = 60,
    ) -> None:
        self._url = terminal_url
        self._command = tuple(command)
        self._timeout = timeout
        self._keepalive_interval = keepalive_interval
        self._pinger: asyncio.Task[None] | None = None
        self._client: aiohttp.ClientSession | None = None
        self._socket: aiohttp.ClientWebSocketResponse | None = None
        self._buffer = b""
        self._write_lock = asyncio.Lock()

    async def start(self) -> None:
        if self._client is not None:
            raise CodexRpcError("Terminal process already started")
        self._client = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=self._timeout)
        )
        try:
            token = None
            if isinstance(self._url, SecretStr):
                url = self._url
            else:
                async with asyncio.timeout(self._timeout):
                    url, token = await self._url()
            self._socket = await self._client.ws_connect(
                url.get_secret_value(),
                heartbeat=30,
                max_msg_size=MAX_FRAME_BYTES,
            )
            if token is not None:
                await self._socket.send_str(ws_auth_frame(token.get_secret_value()))
            marker = "__CODEX_EXEC_READY_" + secrets.token_hex(16) + "__"
            # Splitting the marker prevents matching PTY input echo during startup.
            launch = (
                "bind 'set enable-bracketed-paste off' 2>/dev/null || true\n"
                "PS1= PS2= PROMPT_COMMAND= HISTFILE=/dev/null\n"
                "stty raw -echo && printf '\\n%s%s\\n' "
                + shlex.quote(marker[:19])
                + " "
                + shlex.quote(marker[19:])
                + "\n"
            )
            await self._socket.send_bytes(launch.encode())
            async with asyncio.timeout(self._timeout):
                while await self._line(limit=65536) != marker.encode():
                    pass
            # Canonical PTYs can discard a long command before stty takes effect.
            await self._socket.send_bytes(
                ("exec " + shlex.join(self._command) + " 2>/dev/null\n").encode()
            )
            self._pinger = asyncio.create_task(self._keep_alive())
        except (aiohttp.ClientError, OSError, TimeoutError):
            await self.close()
            raise CodexRpcError(
                "Authenticated terminal process could not start"
            ) from None
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        if self._pinger is not None:
            self._pinger.cancel()
            await asyncio.gather(self._pinger, return_exceptions=True)
            self._pinger = None
        if self._socket is not None:
            await self._socket.close()
            self._socket = None
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def _keep_alive(self) -> None:
        try:
            while True:
                await asyncio.sleep(self._keepalive_interval)
                async with self._write_lock:
                    if self._socket is None:
                        return
                    await self._socket.send_str('{"type":"ping"}')
        except (aiohttp.ClientError, OSError):
            return

    async def read(self) -> RpcObject:
        payload = json.loads(await self._line(limit=MAX_FRAME_BYTES))
        if not isinstance(payload, dict):
            raise CodexRpcError("Terminal frame must be an RPC object")
        return payload

    async def send(self, payload: RpcObject) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        if len(encoded) > MAX_FRAME_BYTES:
            raise CodexRpcError("Terminal frame exceeds its limit")
        async with self._write_lock:
            if self._socket is None:
                raise CodexRpcError("Terminal process is disconnected")
            await self._socket.send_bytes(encoded + b"\n")

    async def _line(self, *, limit: int) -> bytes:
        while True:
            if b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                if len(line) > limit:
                    raise CodexRpcError("Terminal frame exceeds its limit")
                return line.rstrip(b"\r")
            if len(self._buffer) > limit:
                raise CodexRpcError("Terminal frame exceeds its limit")
            if self._socket is None:
                raise CodexRpcError("Terminal process is disconnected")
            message = await self._socket.receive()
            if message.type == aiohttp.WSMsgType.BINARY:
                self._buffer += message.data
            elif message.type == aiohttp.WSMsgType.TEXT:
                control = json.loads(message.data)
                if not isinstance(control, dict) or control.get("type") not in {
                    "ready",
                    "pong",
                    "auth_ok",
                }:
                    raise CodexRpcError("Invalid terminal control frame")
            else:
                raise CodexRpcError("Terminal process disconnected")
