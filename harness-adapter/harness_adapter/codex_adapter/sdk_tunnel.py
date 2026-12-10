from __future__ import annotations

import asyncio
import base64
import json
import secrets
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, SecretStr

from harness_adapter.codex_adapter.rpc import CodexRpcError, RpcObject
from harness_adapter.codex_adapter.terminal_channel import (
    ProcessFactory,
    TerminalProcess,
    TerminalTarget,
)
from harness_adapter.submission_ledger import SubmissionRejected, SubmissionUncertain


class SDKRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["GET", "POST", "PUT", "DELETE"]
    path: str = Field(min_length=1, max_length=4096)
    cluster: str
    body: JsonValue = None


@dataclass(frozen=True, slots=True)
class SDKReply:
    status: int
    body: JsonValue


type SDKHandler = Callable[[SDKRequest], Awaitable[SDKReply]]


class SandboxSDKTunnel:
    """Serve the ordinary SDK through a session-scoped loopback capability."""

    def __init__(
        self,
        terminal_url: TerminalTarget,
        handler: SDKHandler,
        *,
        command_prefix: Sequence[str] = (),
        python: str = "python3",
        lifetime: float = 3600,
        process_factory: ProcessFactory | None = None,
    ) -> None:
        if lifetime <= 0:
            raise ValueError("SDK ticket lifetime must be positive")
        self.ticket = SecretStr(secrets.token_urlsafe(32))
        source = Path(__file__).with_name("sdk_proxy_process.py").read_text()
        command = [
            *command_prefix,
            python,
            "-u",
            "-c",
            source,
            self.ticket.get_secret_value(),
        ]
        self._process = (
            process_factory(command)
            if process_factory is not None
            else TerminalProcess(terminal_url, command)
        )
        self._handler = handler
        self._expires = time.monotonic() + lifetime
        self._reader: asyncio.Task[None] | None = None
        self._requests: set[asyncio.Task[None]] = set()
        self.base_url: str | None = None

    @property
    def active(self) -> bool:
        return (
            self.base_url is not None
            and self._reader is not None
            and not self._reader.done()
            and time.monotonic() < self._expires
        )

    async def start(self) -> None:
        await self._process.start()
        try:
            async with asyncio.timeout(30):
                ready = await self._process.read()
            port = ready.get("port")
            if (
                ready.get("type") != "ready"
                or type(port) is not int
                or not 0 < port < 65536
            ):
                raise CodexRpcError("SDK listener did not return a loopback port")
            self.base_url = f"http://127.0.0.1:{port}"
            self._reader = asyncio.create_task(self._read())
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
            self._reader = None
        for task in self._requests:
            task.cancel()
        await asyncio.gather(*self._requests, return_exceptions=True)
        if self.base_url is not None:
            try:
                async with asyncio.timeout(3):
                    await self._process.send({"type": "shutdown"})
                    while await self._process.read() != {"type": "closed"}:
                        pass
            except (CodexRpcError, OSError, TimeoutError, ValueError):
                pass
        await self._process.close()
        self.base_url = None

    async def _read(self) -> None:
        try:
            while True:
                frame = await self._process.read()
                if len(self._requests) >= 16:
                    await self._respond(
                        frame.get("id"), SDKReply(429, {"error": "SDK tunnel is busy"})
                    )
                    continue
                task = asyncio.create_task(self._dispatch(frame))
                self._requests.add(task)
                task.add_done_callback(self._requests.discard)
        except asyncio.CancelledError:
            raise
        except Exception:
            await self._process.close()

    async def _dispatch(self, frame: RpcObject) -> None:
        request_id = frame.get("id")
        try:
            if time.monotonic() >= self._expires:
                reply = SDKReply(
                    401, {"error": "SDK ticket expired; refresh the session"}
                )
            else:
                data = base64.b64decode(frame["body"], validate=True)
                if len(data) > 4 * 1024 * 1024:
                    raise ValueError("SDK request exceeds its limit")
                request = SDKRequest.model_validate(
                    {
                        "method": frame["method"],
                        "path": frame["path"],
                        "cluster": frame["cluster"],
                        "body": json.loads(data) if data else None,
                    }
                )
                reply = (
                    self._token_exchange(request)
                    if request.path == "/auth/token"
                    else await self._handler(request)
                )
        except PermissionError:
            reply = SDKReply(
                403, {"error": "SDK operation is outside this session authorization"}
            )
        except SubmissionRejected as error:
            reply = SDKReply(
                error.status_code, {"error": "Platform rejected this submission"}
            )
        except SubmissionUncertain:
            reply = SDKReply(
                409,
                {
                    "error": (
                        "Submission receipt is unknown; reconcile before resubmitting"
                    )
                },
            )
        except (ValueError, KeyError):
            reply = SDKReply(400, {"error": "Invalid SDK request"})
        except Exception:
            reply = SDKReply(
                502, {"error": "Platform operation did not return a verified result"}
            )
        await self._respond(request_id, reply)

    def _token_exchange(self, request: SDKRequest) -> SDKReply:
        body = request.body
        if (
            request.method != "POST"
            or not isinstance(body, dict)
            or body.get("purpose") != "http"
            or not isinstance(body.get("cluster"), str)
            or not body["cluster"]
            or body.keys() - {"purpose", "cluster", "sdk_version"}
            or self.base_url is None
        ):
            raise PermissionError("Only scoped HTTP SDK tickets are available")
        return SDKReply(
            200,
            {
                "success": True,
                "data": {
                    "token": self.ticket.get_secret_value(),
                    "expires_in": max(1, int(self._expires - time.monotonic())),
                    "api_base_url": self.base_url,
                },
            },
        )

    async def _respond(self, request_id: object, reply: SDKReply) -> None:
        if not isinstance(request_id, str) or len(request_id) > 64:
            raise CodexRpcError("Invalid SDK request identity")
        body = json.dumps(reply.body, ensure_ascii=False, allow_nan=False).encode()
        if len(body) > 4 * 1024 * 1024:
            reply = SDKReply(502, {"error": "Platform response exceeds its limit"})
            body = json.dumps(reply.body).encode()
        try:
            await self._process.send(
                {
                    "id": request_id,
                    "status": reply.status,
                    "body": base64.b64encode(body).decode(),
                }
            )
        except (CodexRpcError, OSError):
            pass
