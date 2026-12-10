from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any


MAX_FRAME_BYTES = 8 * 1024 * 1024
type RpcObject = dict[str, Any]
type RequestHandler = Callable[[str, RpcObject], Awaitable[RpcObject]]
type NotificationHandler = Callable[[str, RpcObject], Awaitable[None]]
type ExitHandler = Callable[[], Awaitable[None]]


class CodexRpcError(RuntimeError):
    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class CodexRpcClient:
    """A private bidirectional JSONL connection to one app-server process."""

    def __init__(
        self,
        *,
        command: Sequence[str],
        home: Path,
        environment: Mapping[str, str],
        request_handler: RequestHandler,
        notification_handler: NotificationHandler,
        exit_handler: ExitHandler,
        timeout: float = 30,
        queue_size: int = 1024,
    ) -> None:
        self._command = tuple(command)
        self._home = home
        self._environment = dict(environment)
        self._request_handler = request_handler
        self._notification_handler = notification_handler
        self._exit_handler = exit_handler
        self._timeout = timeout
        self._notifications: asyncio.Queue[tuple[str, RpcObject]] = asyncio.Queue(
            maxsize=queue_size
        )
        self._process: asyncio.subprocess.Process | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._requests: set[asyncio.Task[None]] = set()
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._write_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._next_id = 0
        self._closing = False

    @property
    def running(self) -> bool:
        return (
            self._process is not None
            and self._process.returncode is None
            and not self._closing
        )

    async def start(self) -> RpcObject:
        if self._process is not None:
            raise CodexRpcError("Codex RPC clients cannot be started twice")
        self._home.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._home.chmod(0o700)
        self._process = await asyncio.create_subprocess_exec(
            *self._command,
            cwd=self._home,
            env=self._environment,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=MAX_FRAME_BYTES + 2,
            start_new_session=os.name == "posix",
        )
        for worker in (self._read, self._drain_stderr, self._dispatch_notifications):
            task = asyncio.create_task(worker())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        try:
            result = await self.request(
                "initialize",
                {
                    "clientInfo": {
                        "name": "pyromind_harness_adapter",
                        "version": "0.1.0",
                    },
                    "capabilities": {"experimentalApi": True},
                },
            )
            await self.notify("initialized", {})
            return result
        except BaseException:
            await self.close()
            raise

    async def request(self, method: str, params: RpcObject) -> Any:
        self._next_id += 1
        request_id = self._next_id
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            async with asyncio.timeout(self._timeout):
                await self._write(
                    {"id": request_id, "method": method, "params": params}
                )
                return await future
        except TimeoutError:
            # A timed-out mutation may already have executed. Never retry it here.
            raise CodexRpcError(f"Codex RPC timed out: {method}") from None
        finally:
            self._pending.pop(request_id, None)
            if not future.done():
                future.cancel()

    async def notify(self, method: str, params: RpcObject) -> None:
        await self._write({"method": method, "params": params})

    async def _write(self, frame: RpcObject) -> None:
        encoded = json.dumps(frame, ensure_ascii=False, allow_nan=False).encode()
        if len(encoded) > MAX_FRAME_BYTES:
            raise CodexRpcError("Codex RPC frame exceeds size limit")
        async with self._write_lock:
            process = self._process
            if not self.running or process is None or process.stdin is None:
                raise CodexRpcError("Codex RPC is disconnected")
            try:
                process.stdin.write(encoded + b"\n")
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                raise CodexRpcError("Codex RPC is disconnected") from None

    async def _read(self) -> None:
        process = self._process
        assert process is not None and process.stdout is not None
        try:
            while line := await process.stdout.readline():
                if len(line) > MAX_FRAME_BYTES + 1:
                    raise CodexRpcError("Codex RPC frame exceeds size limit")
                frame = json.loads(line)
                if not isinstance(frame, dict):
                    raise CodexRpcError("Codex RPC frame must be an object")
                self._receive(frame)
        except (ValueError, CodexRpcError, asyncio.QueueFull):
            pass
        finally:
            if not self._closing:
                await self.close()
                await self._exit_handler()

    def _receive(self, frame: RpcObject) -> None:
        method = frame.get("method")
        if isinstance(method, str):
            params = frame.get("params", {})
            if not isinstance(params, dict):
                raise CodexRpcError("Codex RPC params must be an object")
            if "id" in frame:
                request_id = frame["id"]
                if type(request_id) not in (int, str):
                    raise CodexRpcError("Invalid Codex RPC request id")
                if len(self._requests) >= self._notifications.maxsize:
                    raise CodexRpcError("Too many outstanding Codex requests")
                task = asyncio.create_task(self._respond(request_id, method, params))
                self._requests.add(task)
                task.add_done_callback(self._requests.discard)
            else:
                self._notifications.put_nowait((method, params))
            return
        request_id = frame.get("id")
        if type(request_id) is not int:
            raise CodexRpcError("Invalid Codex RPC response id")
        future = self._pending.get(request_id)
        if future is None or future.done():
            return
        if "error" in frame:
            error = frame["error"]
            code = error.get("code") if isinstance(error, dict) else None
            future.set_exception(
                CodexRpcError(
                    "Codex RPC request failed",
                    code=code if type(code) is int else None,
                )
            )
        elif "result" in frame:
            future.set_result(frame["result"])
        else:
            raise CodexRpcError("Invalid Codex RPC response")

    async def _respond(
        self, request_id: int | str, method: str, params: RpcObject
    ) -> None:
        try:
            result = await self._request_handler(method, params)
            response = {"id": request_id, "result": result}
        except Exception:
            response = {
                "id": request_id,
                "error": {"code": -32603, "message": "Tool request failed"},
            }
        with contextlib.suppress(CodexRpcError):
            await self._write(response)

    async def _dispatch_notifications(self) -> None:
        try:
            while True:
                method, params = await self._notifications.get()
                await self._notification_handler(method, params)
        except asyncio.CancelledError:
            raise
        except Exception:
            await self.close()
            await self._exit_handler()

    async def _drain_stderr(self) -> None:
        process = self._process
        assert process is not None and process.stderr is not None
        # Raw provider diagnostics may contain credentials or tool payloads.
        while await process.stderr.read(65536):
            pass

    async def close(self) -> None:
        async with self._close_lock:
            if self._closing:
                return
            self._closing = True
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(CodexRpcError("Codex RPC disconnected"))
            process = self._process
            if process is not None and process.returncode is None:
                self._signal(signal.SIGTERM)
                try:
                    await asyncio.wait_for(process.wait(), 5)
                except TimeoutError:
                    self._signal(signal.SIGKILL)
                    await process.wait()
            current = asyncio.current_task()
            tasks = (self._tasks | self._requests) - {current}
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    def _signal(self, sig: signal.Signals) -> None:
        process = self._process
        assert process is not None
        with contextlib.suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(process.pid, sig)
            else:
                process.send_signal(sig)
