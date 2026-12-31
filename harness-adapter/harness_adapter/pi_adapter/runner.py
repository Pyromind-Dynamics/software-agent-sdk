from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, time_ns
from typing import Any, Literal
from uuid import uuid4

import certifi

from harness_adapter.pi_adapter.protocol import (
    MAX_PLAN_FRAME_BYTES,
    PROTOCOL_VERSION,
    PiProtocolError,
    SandboxEndpointError,
    decode_frame,
    encode_frame,
)


logger = logging.getLogger(__name__)
_STREAM_LIMIT = MAX_PLAN_FRAME_BYTES + 2
_CONTROL_RPC_TIMEOUT = 5.0
_CONTROL_METHODS = frozenset(
    {"close", "cancel", "run.suspend", "prompt.prepare", "prompt.cancel"}
)
RequestHandler = Callable[[str, dict[str, Any]], Awaitable[Any]]
EventHandler = Callable[[dict[str, Any]], Awaitable[None]]
PiRunnerExitReason = Literal["shutdown", "restart", "unexpected"]
PlannedPiRunnerExitReason = Literal["shutdown", "restart"]


@dataclass(frozen=True, slots=True)
class PiRunnerExit:
    returncode: int | None
    reason: PiRunnerExitReason


ExitHandler = Callable[[PiRunnerExit], Awaitable[None]]


class PiRunnerError(RuntimeError):
    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class PiRunnerProcess:
    """One private Node runner connected by bounded stdin/stdout JSONL."""

    def __init__(
        self,
        *,
        request_handler: RequestHandler,
        event_handler: EventHandler,
        exit_handler: ExitHandler,
        entrypoint: Path | None = None,
    ) -> None:
        runtime = Path(
            os.getenv("PYROMIND_PI_RUNTIME")
            or Path(__file__).parents[2] / "pi-runtime" / "dist" / "index.js"
        )
        self._entrypoint = entrypoint or runtime
        self._request_handler = request_handler
        self._event_handler = event_handler
        self._exit_handler = exit_handler
        self._process: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        # Handler tasks for runner-initiated requests (e.g. input.request,
        # which waits for a human answer); they must end with the runner.
        self._request_tasks: set[asyncio.Task[None]] = set()
        self._pending: dict[str, asyncio.Future[Any]] = {}
        self._start_request_id: str | None = None
        self._start_response_at: float | None = None
        self.start_response_wall_ms: int | None = None
        self._write_lock = asyncio.Lock()
        self._planned_exit_reason: PlannedPiRunnerExitReason | None = None
        self._exit_notified = False
        self._owns_process_group = False
        self._pid: int | None = None

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    @property
    def pid(self) -> int | None:
        return self._pid

    @property
    def start_response_at(self) -> float | None:
        return self._start_response_at

    async def start(self, config: dict[str, Any]) -> Any:
        if self.running:
            raise PiRunnerError("Pi runner is already running")
        if not self._entrypoint.is_file():
            raise PiRunnerError(
                f"Pi runner is not built: {self._entrypoint}; run npm run build"
            )
        self._start_request_id = None
        self._start_response_at = None
        self.start_response_wall_ms = None
        self._planned_exit_reason = None
        self._exit_notified = False
        self._owns_process_group = os.name == "posix"
        process_options: dict[str, Any] = {}
        if self._owns_process_group:
            process_options["start_new_session"] = True
        self._process = await asyncio.create_subprocess_exec(
            "node",
            str(self._entrypoint),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_runner_environment(),
            limit=_STREAM_LIMIT,
            **process_options,
        )
        self._pid = self._process.pid
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())
        try:
            return await self.request("start", config)
        except Exception:
            await self.terminate(reason="shutdown")
            raise

    async def request(self, method: str, params: dict[str, Any]) -> Any:
        if method not in _CONTROL_METHODS:
            return await self._request(method, params)
        try:
            return await asyncio.wait_for(
                self._request(method, params), _CONTROL_RPC_TIMEOUT
            )
        except TimeoutError as exc:
            await self.terminate(
                reason="shutdown" if method == "close" else "unexpected"
            )
            raise PiRunnerError(f"Pi control RPC timed out: {method}") from exc

    async def _request(self, method: str, params: dict[str, Any]) -> Any:
        process = self._process
        if process is None or process.returncode is not None or process.stdin is None:
            raise PiRunnerError("Pi runner is not running")
        request_id = uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        if method == "start":
            self._start_request_id = request_id
        try:
            await self._write(
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "type": "request",
                    "requestId": request_id,
                    "method": method,
                    "params": params,
                }
            )
            return await future
        finally:
            self._pending.pop(request_id, None)

    async def close(self, *, reason: PlannedPiRunnerExitReason = "shutdown") -> None:
        self._mark_planned_exit(reason)
        if not self.running:
            await self.terminate(reason=reason)
            return
        try:
            with contextlib.suppress(Exception):
                await self.request("close", {})
        finally:
            await self.terminate(reason=reason)

    async def terminate(self, *, reason: PiRunnerExitReason = "shutdown") -> None:
        if reason != "unexpected":
            self._mark_planned_exit(reason)
        process = self._process
        if process is not None and process.returncode is None:
            self._signal_process(process, signal.SIGTERM)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(process.wait(), 5)
            if process.returncode is None:
                self._signal_process(process, signal.SIGKILL)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(process.wait(), 5)
        current = asyncio.current_task()
        tasks = tuple(
            task
            for task in (
                self._reader_task,
                self._stderr_task,
                *self._request_tasks,
            )
            if task is not None and task is not current
        )
        for task in tasks:
            # stdout may already be persisting the terminal receipt. Cancelling
            # it after the once-only exit flag is set loses that receipt.
            if task is self._reader_task and self._exit_notified:
                continue
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._request_tasks.clear()
        if process is not None:
            await self._notify_exit(process.returncode)
        self._process = None
        self._reader_task = None
        self._stderr_task = None

    def _mark_planned_exit(self, reason: PlannedPiRunnerExitReason) -> None:
        if self._planned_exit_reason is None:
            self._planned_exit_reason = reason

    def _signal_process(
        self, process: asyncio.subprocess.Process, requested_signal: signal.Signals
    ) -> None:
        if self._owns_process_group:
            try:
                os.killpg(process.pid, requested_signal)
                return
            except OSError:
                logger.debug(
                    "Could not signal Pi runner process group; falling back to the "
                    "runner process",
                    exc_info=True,
                )
        try:
            if requested_signal == signal.SIGTERM:
                process.terminate()
            else:
                process.kill()
        except ProcessLookupError:
            pass

    async def _read_stdout(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        error: Exception | None = None
        try:
            while line := await self._process.stdout.readline():
                frame = decode_frame(line.rstrip(b"\n"))
                await self._handle_frame(frame)
        except Exception as exc:
            error = exc
            logger.exception("Pi runner protocol failed")
            if self._process.returncode is None:
                self._signal_process(self._process, signal.SIGTERM)
                # A corrupt frame can leave stdout backpressured. Drain while
                # stopping the runner so process.wait cannot block notification.
                try:
                    async with asyncio.timeout(5):
                        while await self._process.stdout.read(65536):
                            pass
                        await self._process.wait()
                except TimeoutError:
                    self._signal_process(self._process, signal.SIGKILL)
        finally:
            # Descendants can inherit the pipe. Never hold pending requests
            # indefinitely waiting for their descriptors after the runner exits.
            try:
                code = await asyncio.wait_for(self._process.wait(), 5)
            except TimeoutError:
                code = self._process.returncode
            failure = error or PiRunnerError(f"Pi runner exited with code {code}")
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(failure)
            await self._notify_exit(code)
            tasks = tuple(self._request_tasks)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._request_tasks.difference_update(tasks)

    async def _notify_exit(self, code: int | None) -> None:
        if self._exit_notified:
            return
        self._exit_notified = True
        await self._exit_handler(
            PiRunnerExit(
                returncode=code,
                reason=self._planned_exit_reason or "unexpected",
            )
        )

    async def _read_stderr(self) -> None:
        assert self._process is not None and self._process.stderr is not None
        while line := await self._process.stderr.readline():
            logger.warning("Pi runner: %s", line.decode(errors="replace").rstrip())

    async def _handle_frame(self, frame: dict[str, Any]) -> None:
        frame_type = frame.get("type")
        if frame_type == "response":
            request_id = frame.get("requestId")
            if not isinstance(request_id, str):
                raise PiProtocolError("response requestId must be a string")
            future = self._pending.get(request_id)
            if future is None or future.done():
                return
            if request_id == self._start_request_id:
                self._start_response_at = monotonic()
                self.start_response_wall_ms = time_ns() // 1_000_000
            error = frame.get("error")
            if isinstance(error, dict):
                future.set_exception(
                    PiRunnerError(
                        f"{error.get('code', 'runner_error')}: "
                        f"{error.get('message', 'runner request failed')}",
                        code=str(error.get("code", "runner_error")),
                    )
                )
            else:
                future.set_result(frame.get("result"))
            return
        if frame_type == "pi.event":
            await self._event_handler(frame)
            return
        if frame_type == "request":
            task = asyncio.create_task(self._answer_request(frame))
            self._request_tasks.add(task)
            task.add_done_callback(self._request_tasks.discard)
            return
        raise PiProtocolError("unexpected runner frame")

    async def _answer_request(self, frame: dict[str, Any]) -> None:
        request_id = frame.get("requestId")
        try:
            method = frame.get("method")
            params = frame.get("params")
            if not isinstance(request_id, str) or not isinstance(method, str):
                raise PiProtocolError("invalid runner request")
            if not isinstance(params, dict):
                raise PiProtocolError("runner request params must be an object")
            result = await self._request_handler(method, params)
            response = {
                "protocolVersion": PROTOCOL_VERSION,
                "type": "response",
                "requestId": request_id,
                "result": result,
            }
        except Exception as exc:
            response = {
                "protocolVersion": PROTOCOL_VERSION,
                "type": "response",
                "requestId": request_id,
                "error": {
                    "code": exc.code
                    if isinstance(exc, SandboxEndpointError)
                    else "request_failed",
                    "message": str(exc),
                },
            }
        await self._write(response)

    async def _write(self, frame: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise PiRunnerError("Pi runner stdin is closed")
        async with self._write_lock:
            process.stdin.write(encode_frame(frame))
            await process.stdin.drain()


def _runner_environment() -> dict[str, str]:
    allowed = (
        "PATH",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "OH_SANDBOX_VMEM_LIMIT",
        "OH_SANDBOX_NPROC_LIMIT",
        "PYROMIND_PI_TERMINAL_RESOLVE_TIMEOUT_MS",
        "PYROMIND_PI_TERMINAL_STARTUP_TIMEOUT_MS",
        "PYROMIND_PI_TERMINAL_QUEUE_TIMEOUT_MS",
        "PYROMIND_PI_TERMINAL_SCRIPT_CHUNK_CHARS",
        "PYROMIND_PI_TERMINAL_FAST_PATH",
        "PYROMIND_PI_TERMINAL_TRACE",
        "PYROMIND_PI_MODEL_MAX_RETRIES",
        "PYROMIND_PI_MODEL_RETRY_BASE_DELAY_MS",
        "PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS",
        "PYROMIND_PI_IDLE_SUMMARY",
        "PYROMIND_PI_RESEARCH_CONTEXT",
        "PYROMIND_PI_PROGRESSIVE_TOOLS",
        "PYROMIND_PI_PRELOAD_TOOLS",
        "PYROMIND_PI_MEMORY_DELTAS",
        "PYROMIND_PI_CONTEXT_FOLD_MIN_CHARS",
        "PYROMIND_PI_EVIDENCE_ANALYSIS",
        "PYROMIND_PI_CONTEXT_FOLDING",
        "PYROMIND_PI_CONTEXT_KEEP_ROUNDS",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_USER_ID",
        "LANGFUSE_TRACING_ENABLED",
        "LANGFUSE_TRACING_ENVIRONMENT",
        "LANGFUSE_RELEASE",
        "OPENHANDS_BUILD_GIT_SHA",
        "PYROMIND_BUILD_DIRTY",
        "LANGFUSE_MEDIA_UPLOAD_ENABLED",
        "PI_LANGFUSE_MAX_CHARS",
        "PI_LANGFUSE_DEBUG",
        "PYROMIND_OBSERVABILITY_API_BASE",
        "PYROMIND_OBSERVABILITY_RUN_KIND",
        "PYROMIND_OBSERVABILITY_USER_NAME",
        "PYROMIND_PI_MODEL_IDLE_TIMEOUT_MS",
        "PYROMIND_PI_MAX_OUTPUT_TOKENS",
    )
    environment = {name: os.environ[name] for name in allowed if name in os.environ}
    ca_bundle = os.environ.get("NODE_EXTRA_CA_CERTS") or _node_ca_bundle()
    if ca_bundle:
        environment["NODE_EXTRA_CA_CERTS"] = ca_bundle
    return environment


def _node_ca_bundle() -> str | None:
    """Give the runner the same trust store the Python clients verify against.

    Node ships its own root store, which does not carry the platform CA chain,
    so sandbox HTTP and WebSocket calls fail TLS verification without this.
    """
    bundle = Path(certifi.where())
    return os.fspath(bundle) if bundle.is_file() else None
