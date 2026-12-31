"""Execute commands and transfer files over the sandbox's dedicated Rift tunnels."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path, PurePosixPath
from threading import Lock
from time import monotonic
from typing import BinaryIO

from aiohttp import WSServerHandshakeError
from pydantic import PrivateAttr, ValidationError
from pyromind_sdk.client.models import SandboxExecStreamChunk
from pyromind_sdk.client.sandbox import SandboxClient
from pyromind_sdk.exec_stream import SandboxExecStreamError
from pyromind_sdk.rift.errors import (
    RiftError,
    RiftMisconfigured,
    RiftPermissionDenied,
    RiftUnauthenticated,
)
from pyromind_sdk.rift.ws_client import RiftWsClient
from pyromind_sdk.token import TokenError

from harness_adapter.pi_adapter.agent_command import COMMAND, METRICS, CommandStatus
from harness_adapter.pi_adapter.sandbox_workspace import (
    RemoteSandboxWorkspace,
    _workspace_path,
)
from pyromind_common.sdk.workspace.models import CommandResult


logger = logging.getLogger(__name__)

_MIDDLEWARE_CLOSE = "exec stream closed by server before any exit"

_TRANSFER = """\
import shutil, sys, tempfile
from pathlib import Path

root = Path(sys.argv[1]).resolve(strict=True)
path = Path(sys.argv[2])
if not path.resolve().is_relative_to(root):
    raise ValueError("Outside Storage")
if len(sys.argv) == 3:
    if not path.is_file():
        raise FileNotFoundError()
    with path.open("rb") as source:
        shutil.copyfileobj(source, sys.stdout.buffer)
else:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        staging = Path(out.name)
        try:
            shutil.copyfileobj(sys.stdin.buffer, out)
            out.close()
            if staging.stat().st_size != int(sys.argv[3]):
                raise ValueError("Incomplete upload")
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
"""


class AgentConnectionLost(RuntimeError):
    """The transport failed before the command returned an exit code."""

    diagnostic: dict[str, str | int] | None = None
    status: CommandStatus | None = None


class AgentCommandRejected(AgentConnectionLost):
    """The command did not reach the sandbox."""


class AgentConnectionUnavailable(AgentCommandRejected):
    """The Rift handshake failed before sending the command."""


class AgentRiftMisconfigured(AgentCommandRejected):
    """The Rift gateway configuration prevents a connection."""


class AgentRiftAccessDenied(AgentCommandRejected):
    """The gateway rejected authentication or sandbox access."""


@dataclass(slots=True)
class _CommandStream:
    sandbox_id: str
    started: float = field(default_factory=monotonic)
    channel: str = "unknown"
    output_bytes: int = 0

    def failure(
        self,
        reason: str,
        kind: type[AgentConnectionLost] = AgentConnectionLost,
        close_code: int | None = None,
    ) -> AgentConnectionLost:
        message = (
            "Agent sandbox command not started"
            if issubclass(kind, AgentCommandRejected)
            else "Agent sandbox connection lost. Command outcome unconfirmed."
        )
        error = kind(f"sandbox_id={self.sandbox_id} {message} ({reason})")
        error.diagnostic = {
            "connection_reason": reason,
            "channel": self.channel,
            "elapsed_ms": round((monotonic() - self.started) * 1000),
            "output_bytes": self.output_bytes,
        }
        if close_code is not None:
            error.diagnostic["ws_close_code"] = close_code
        return error

    def disconnected(self, error: Exception, *, opening: bool) -> AgentConnectionLost:
        if isinstance(error, TokenError) and not self.output_bytes:
            rejected = self.failure("token_exchange", AgentCommandRejected)
            # SDK 0.1.24 preserves the request exception as the cause, but
            # HTTP status only in the message. Never forward the URL or detail.
            cause = type(error.__cause__).__name__
            if rejected.diagnostic is not None:
                if cause in {
                    "ReadTimeout",
                    "ConnectTimeout",
                    "Timeout",
                    "ConnectionError",
                    "ProxyError",
                    "SSLError",
                }:
                    rejected.diagnostic["transport_error"] = cause
                elif match := re.match(
                    r"token exchange (?:rejected|failed) \(HTTP ([1-5][0-9]{2})\)",
                    str(error),
                ):
                    rejected.diagnostic["http_status"] = int(match[1])
            return rejected
        cause = error.__cause__ if isinstance(error, SandboxExecStreamError) else error
        if isinstance(cause, RiftError):
            self.channel = "rift"
            # SDK 0.1.24 only retains the Rift close code in this exact form.
            match = re.fullmatch(
                r"(?:rift ws tunnel closed: )?closed with ([1-4][0-9]{3})", str(cause)
            )
            code = int(match[1]) if match else None
            if isinstance(cause, (RiftUnauthenticated, RiftPermissionDenied)):
                kind = AgentRiftAccessDenied if opening else AgentConnectionLost
                return self.failure("access_denied", kind, code)
            if opening and not self.output_bytes:
                if isinstance(cause, RiftMisconfigured):
                    return self.failure("gateway_config", AgentRiftMisconfigured)
                return self.failure("handshake", AgentConnectionUnavailable, code)
            return self.failure(
                "socket_closed" if code else "rift_stream", close_code=code
            )

        if isinstance(error, SandboxExecStreamError):
            if isinstance(cause, WSServerHandshakeError) and not self.output_bytes:
                self.channel = "middleware"
                return self.failure("handshake", AgentCommandRejected)
            if str(error).startswith(_MIDDLEWARE_CLOSE):
                self.channel = "middleware"
                code = (
                    int(error.code)
                    if error.code and re.fullmatch(r"[1-4][0-9]{3}", error.code)
                    else None
                )
                rejection = (
                    {
                        4001: "access_denied",
                        4003: "unsupported_type",
                        4004: "sandbox_unavailable",
                    }.get(code)
                    if code
                    else None
                )
                if rejection and not self.output_bytes:
                    return self.failure(rejection, AgentCommandRejected, code)
                return self.failure("socket_closed", close_code=code)
            if str(error) == "rift exec stream ended without an exit frame":
                self.channel = "rift"
                return self.failure("missing_exit")
        if isinstance(error, TimeoutError):
            return self.failure("transport_timeout")
        if isinstance(error, ConnectionResetError):
            return self.failure("connection_reset")
        return self.failure("stream_lost")


class AgentSetupCommandError(RuntimeError):
    def __init__(
        self, exit_code: int, *, transfer: bool = False, stderr: str = ""
    ) -> None:
        self.exit_code = exit_code
        # Only expose known OS errors. Remote stderr may contain private paths
        # or command arguments and must not reach the agent or logs.
        self.storage_error = None
        if "No space left on device" in stderr or "[Errno 28]" in stderr:
            self.storage_error = "ENOSPC"
        elif "Disk quota exceeded" in stderr or "[Errno 122]" in stderr:
            self.storage_error = "EDQUOT"
        operation = "file transfer" if transfer else "command"
        super().__init__(f"Agent sandbox {operation} failed (exit {exit_code})")


class SandboxActivity:
    """Rift calls may run on the runner loop or in synchronous tool threads."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._running = 0
        self._last_used = monotonic()
        self._retiring = False

    def touch(self) -> None:
        with self._lock:
            self._last_used = monotonic()

    @asynccontextmanager
    async def using(self) -> AsyncIterator[None]:
        with self._lock:
            if self._retiring:
                raise RuntimeError("Agent sandbox is being paused")
            self._running += 1
        try:
            yield
        finally:
            with self._lock:
                self._running -= 1
                self._last_used = monotonic()

    def reserve_pause(self, idle_seconds: float) -> float:
        """Return the delay until the next check, or claim the idle workspace."""
        with self._lock:
            if self._running:
                return idle_seconds
            remaining = self._last_used + idle_seconds - monotonic()
            if remaining > 0:
                return remaining
            self._retiring = True
            return 0


class AgentCommandTimeout(TimeoutError):
    """Our command deadline elapsed. The process may still be running."""

    status: CommandStatus | None = None


class AgentWorkspace(RemoteSandboxWorkspace):
    _client: RiftWsClient = PrivateAttr()
    _sdk: SandboxClient = PrivateAttr()
    _activity: SandboxActivity = PrivateAttr()
    _connected: bool = PrivateAttr(default=True)

    @property
    def connected(self) -> bool:
        """False after a transport failure until the manager reattaches."""
        return self._connected

    def __init__(
        self,
        working_dir: str,
        client: RiftWsClient,
        *,
        sdk: SandboxClient,
        activity: SandboxActivity | None = None,
    ) -> None:
        super().__init__(working_dir=working_dir)
        self._client = client
        self._sdk = sdk
        self._activity = activity or SandboxActivity()

    @property
    def activity(self) -> SandboxActivity:
        return self._activity

    @property
    def sandbox_id(self) -> str:
        return self._client.sandbox_id

    @property
    def storage_path(self) -> str:
        return "/workspace"

    async def _stream(
        self,
        stream: _CommandStream,
        argv: list[str],
        cwd: str,
        timeout: float,
        on_data: Callable[[bytes], Awaitable[None]] | None,
    ) -> tuple[int, bytes, bytes]:
        stdout, stderr = bytearray(), bytearray()

        def first_frame() -> tuple[float, float, SandboxExecStreamChunk | None]:
            # The SDK exchanges the ticket and opens the tunnel in the first
            # next(). A silent command also runs to completion before yielding.
            started = monotonic()
            chunk = next(chunks, None)
            return started, monotonic(), chunk

        # The SDK exchanges the ticket before dispatch in the first next().
        # Never reopen after a frame, an auth denial or an ambiguous disconnect.
        retried = False
        while True:
            chunks = self._sdk.exec_command_stream(
                sandbox_id=self.sandbox_id,
                command=argv,
                cwd=cwd,
                timeout=max(1, math.ceil(timeout)),
                use_rift=True,
            )
            try:
                worker, first, chunk = await asyncio.to_thread(first_frame)
                break
            except TokenError as error:
                reason = type(error.__cause__).__name__
                if retried or reason not in {
                    "ProxyError",
                    "ConnectionError",
                    "ConnectTimeout",
                    "ReadTimeout",
                    "Timeout",
                }:
                    raise
                logger.warning(
                    "agent_sandbox.token_retry sandbox_id=%s transport_error=%s",
                    stream.sandbox_id,
                    reason,
                )
                retried = True
                await asyncio.sleep(0.5)
                timeout -= monotonic() - stream.started
                if timeout <= 0:
                    raise
        first_type = chunk.type if chunk is not None else None
        forwarded = 0.0
        while chunk is not None:
            if chunk.channel:
                stream.channel = chunk.channel
            if chunk.type == "exit":
                if chunk.returncode is None:
                    break
                finished = monotonic()
                if finished - stream.started >= 2:
                    logger.info(
                        "agent_sandbox.stream_latency sandbox_id=%s channel=%s "
                        "first_frame=%s worker_wait_ms=%d first_frame_ms=%d "
                        "after_first_frame_ms=%d forward_ms=%d total_ms=%d",
                        stream.sandbox_id,
                        stream.channel,
                        first_type,
                        round((worker - stream.started) * 1000),
                        round((first - worker) * 1000),
                        round((finished - first) * 1000),
                        round(forwarded * 1000),
                        round((finished - stream.started) * 1000),
                    )
                return chunk.returncode, bytes(stdout), bytes(stderr)
            data = chunk.data.encode() if isinstance(chunk.data, str) else chunk.data
            stream.output_bytes += len(data)
            if on_data is not None:
                sending = monotonic()
                await on_data(data)
                forwarded += monotonic() - sending
            else:
                (stdout if chunk.type == "stdout" else stderr).extend(data)
            chunk = await asyncio.to_thread(next, chunks, None)
        raise stream.failure("missing_exit")

    async def _exec(
        self,
        argv: list[str],
        cwd: str,
        timeout: float,
        *,
        env: dict[str, str] | None = None,
        stdin: BinaryIO | None = None,
        on_data: Callable[[bytes], Awaitable[None]] | None = None,
    ) -> tuple[int, bytes, bytes]:
        stdout, stderr = bytearray(), bytearray()
        code = None
        session = None
        stream = _CommandStream(self.sandbox_id)
        opening = False
        deadline = asyncio.timeout(timeout)
        try:
            async with self._activity.using(), deadline:
                if env == {"PYTHONDONTWRITEBYTECODE": "1"}:
                    argv = ["/usr/bin/env", "PYTHONDONTWRITEBYTECODE=1", *argv]
                    env = None
                if not env and stdin is None:
                    try:
                        return await self._stream(stream, argv, cwd, timeout, on_data)
                    except SandboxExecStreamError as error:
                        # Middleware rejects agent sandboxes before reading the
                        # command. Only that rejection is safe to send via Rift.
                        if (
                            error.code != "4003"
                            or not str(error).startswith(_MIDDLEWARE_CLOSE)
                            or error.__cause__ is not None
                            or stream.output_bytes
                        ):
                            raise
                # exec_command_stream has no env or stdin. Keep credentials and
                # binary uploads in Rift frames, never in the process arguments.
                stream.channel = "rift"
                opening = True
                session = await self._client.open_exec(
                    argv, cwd=cwd, env=env, stdin=stdin is not None
                )
                opening = False
                try:
                    if stdin is not None:
                        while chunk := stdin.read(256 * 1024):
                            await session.write_stdin(chunk)
                    await session.close_stdin()
                    async for frame in session.frames():
                        kind = frame.WhichOneof("body")
                        if kind == "exit":
                            code = int(frame.exit.code)
                        elif kind in {"stdout", "stderr"}:
                            data = frame.stdout if kind == "stdout" else frame.stderr
                            stream.output_bytes += len(data)
                            if on_data is not None:
                                await on_data(data)
                            else:
                                (stdout if kind == "stdout" else stderr).extend(data)
                finally:
                    await session.cancel()
        except (asyncio.CancelledError, AgentConnectionLost):
            self._connected = False
            raise
        except (
            TimeoutError,
            ConnectionError,
            RiftError,
            SandboxExecStreamError,
            TokenError,
        ) as error:
            self._connected = False
            if deadline.expired() or (
                isinstance(error, SandboxExecStreamError)
                and (
                    error.code in {"EXEC_TIMEOUT", "TIMEOUT", "timeout"}
                    or str(error).startswith(
                        ("rift exec timed out after ", "exec stream timed out after ")
                    )
                )
            ):
                raise AgentCommandTimeout(
                    f"sandbox_id={self.sandbox_id} Agent sandbox execution timed out"
                ) from None
            # Only a direct Rift handshake rejection proves that open_exec
            # never sent the command. An SDK stream can fail after dispatch.
            raise stream.disconnected(error, opening=opening) from None
        except Exception:
            # Discard a broken connection on the next operation. Never
            # repeat a command whose completion was not confirmed.
            self._connected = False
            # Gateway errors may echo request data, including credentials.
            raise RuntimeError(
                f"sandbox_id={self.sandbox_id} Agent sandbox execution unconfirmed. "
                "Do not replay the command."
            ) from None
        if code is None:
            self._connected = False
            raise stream.failure("missing_exit")
        return code, bytes(stdout), bytes(stderr)

    async def execute_stream(
        self,
        command: str,
        cwd: str,
        env: dict[str, str],
        timeout: int,
        on_data: Callable[[bytes], Awaitable[None]],
    ) -> int:
        code, _, _ = await self._exec(
            ["/bin/bash", "-c", command],
            _workspace_path(self.working_dir, cwd),
            timeout,
            env=env,
            on_data=on_data,
        )
        return code

    async def execute_tracked(
        self,
        command: str,
        cwd: str,
        env: dict[str, str],
        timeout: int,
        on_data: Callable[[bytes], Awaitable[None]],
        directory: str,
    ) -> int:
        deadline = monotonic() + timeout
        probe = ["python3", "-I", "-c", COMMAND, directory]
        async with self._activity.using():
            try:
                code, _, _ = await self._exec(
                    [*probe, command, "|".join(METRICS)],
                    _workspace_path(self.working_dir, cwd),
                    timeout,
                    env=env,
                    on_data=on_data,
                )
                return code
            except AgentCommandRejected:
                raise
            except (AgentConnectionLost, AgentCommandTimeout) as error:
                error.status = await self._observe_command(probe, deadline, on_data)
                if error.status and error.status.exit_code is not None:
                    await on_data(
                        (
                            f"\nRecovered exit {error.status.exit_code}. Output may "
                            f"be incomplete.\n{error.status.summary()}\n"
                            f"{directory}/status.json\n"
                        ).encode()
                    )
                    return error.status.exit_code
                raise

    async def _observe_command(
        self,
        probe: list[str],
        deadline: float,
        on_data: Callable[[bytes], Awaitable[None]],
    ) -> CommandStatus | None:
        # Every probe opens a fresh tunnel to the original sandbox and carries
        # no user command or environment, even when the exit frame was lost.
        previous = None
        retried = False
        while True:
            status = await self._command_status(probe)
            if not status or (status.exit_code is None and not status.running):
                if retried or deadline - monotonic() < 1:
                    return None
                # The original tunnel can close before the first atomic write.
                retried = True
                await asyncio.sleep(0.5)
                continue
            if status.exit_code is not None:
                return status
            retried = False
            if status != previous:
                await on_data(
                    f"\nPID {status.pid} running.\n{status.summary()}\n".encode()
                )
                previous = status
            remaining = deadline - monotonic()
            if remaining <= 0:
                return status
            await asyncio.sleep(min(remaining, 5))

    async def _command_status(self, probe: list[str]) -> CommandStatus | None:
        try:
            code, data, _ = await self._exec(probe, self.working_dir, 5)
            return CommandStatus.model_validate_json(data) if code == 0 else None
        except (AgentConnectionLost, TimeoutError, ValidationError):
            return None

    def execute_command(
        self, command: str, cwd: str | Path | None = None, timeout: float = 30.0
    ) -> CommandResult:
        directory = _workspace_path(self.working_dir, cwd or self.working_dir)
        try:
            code, stdout, stderr = asyncio.run(
                self._exec(["/bin/bash", "-c", command], directory, timeout)
            )
            timed_out = False
        except TimeoutError:
            code, stdout, stderr, timed_out = -1, b"", b"", True
        return CommandResult(
            command=command,
            exit_code=code,
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
            timeout_occurred=timed_out,
        )

    def checked_command(
        self, command: str, cwd: str | Path | None = None, timeout: float = 30.0
    ) -> str:
        result = self.execute_command(command, cwd, timeout)
        if result.timeout_occurred:
            raise TimeoutError(
                f"sandbox_id={self.sandbox_id} Agent sandbox execution timed out"
            )
        if result.exit_code:
            raise AgentSetupCommandError(result.exit_code, stderr=result.stderr)
        return result.stdout

    def _transfer(
        self, path: str, source: BinaryIO | None = None, size: int = 0
    ) -> bytes:
        remote = PurePosixPath(_workspace_path(self.working_dir, path))
        if not remote.parent.is_relative_to(self.storage_path) or ".." in remote.parts:
            raise ValueError("Agent sandbox files must be inside /workspace")
        argv = ["python3", "-I", "-c", _TRANSFER, self.storage_path, str(remote)]
        if source is not None:
            argv.append(str(size))
        code, data, stderr = asyncio.run(
            self._exec(argv, self.storage_path, 300, stdin=source)
        )
        if code:
            raise AgentSetupCommandError(
                code, transfer=True, stderr=stderr.decode(errors="replace")
            )
        return data

    def _upload_file(self, source: Path, destination: str) -> None:
        with source.open("rb") as stream:
            self._transfer(destination, stream, source.stat().st_size)

    def write_file(self, path: str, content: bytes) -> None:
        self._transfer(path, BytesIO(content), len(content))

    def _read_file(self, source: str) -> bytes:
        return self._transfer(source)
