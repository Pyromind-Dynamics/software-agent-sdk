from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Sequence
from uuid import uuid4

import httpx
from pydantic import BaseModel

from harness_adapter.actor_workspace import ActorTransport
from harness_adapter.codex_adapter.rpc import MAX_FRAME_BYTES, CodexRpcError, RpcObject


_BROKER = """\
import json,os,shutil,signal,subprocess,sys,threading,time
from pathlib import Path
directory=Path(sys.argv[1]);directory.mkdir(mode=0o700)
print(json.dumps({'actor_channel_ready':True}),flush=True)
process=subprocess.Popen(json.loads(sys.argv[2]),stdin=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
def stop(*args):
    if process.poll() is None:
        process.terminate()
signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)
def forward():
    sequence=0
    while process.poll() is None:
        path=directory/(str(sequence)+'.json')
        try:
            data=path.read_bytes()
            if not data.endswith(b'\\n'):
                time.sleep(.02);continue
            json.loads(data)
        except (FileNotFoundError,ValueError):
            time.sleep(.02);continue
        try:
            process.stdin.write(data);process.stdin.flush()
        except (BrokenPipeError,OSError):
            return
        path.unlink();sequence+=1
threading.Thread(target=forward,daemon=True).start()
try:
    sys.exit(process.wait())
finally:
    stop()
    shutil.rmtree(directory)
"""


class _ActorRun(BaseModel):
    status: str
    stdout: str
    stderr: str
    stdout_offset: int
    stderr_offset: int
    stdout_truncated: bool
    stderr_truncated: bool


class ActorProcess:
    """Carry native RPC frames through the Actor's exec and file APIs."""

    def __init__(
        self, transport: ActorTransport, cwd: str, command: Sequence[str]
    ) -> None:
        self._run_id = uuid4().hex
        self._control = cwd + "/.codex-rpc-" + self._run_id
        self._cwd = cwd
        self._command = tuple(command)
        self._client = httpx.AsyncClient(
            base_url=transport.base_url.rstrip("/") + "/",
            headers={"ate-target-actor": transport.actor_target},
            timeout=15,
        )
        self._offsets = {"stdout": 0, "stderr": 0}
        self._buffer = b""
        self._sequence = 0
        self._write_lock = asyncio.Lock()
        self._ended = False
        self._registered = False

    async def start(self) -> None:
        try:
            try:
                response = await self._client.post(
                    "exec",
                    json={
                        "run_id": self._run_id,
                        "command": [
                            "python3",
                            "-I",
                            "-u",
                            "-c",
                            _BROKER,
                            self._control,
                            json.dumps(self._command),
                        ],
                        "cwd": self._cwd,
                        "timeout_seconds": 3600,
                    },
                )
                response.raise_for_status()
            except (httpx.TransportError, httpx.HTTPStatusError) as error:
                if isinstance(error, httpx.HTTPStatusError) and (
                    error.response.status_code < 500
                ):
                    raise
                # Reconcile the same run ID; a lost launch receipt is not a retry.
            async with asyncio.timeout(30):
                if await self.read() != {"actor_channel_ready": True}:
                    raise CodexRpcError("Actor RPC broker did not become ready")
        except BaseException:
            await self.close()
            raise

    async def read(self) -> RpcObject:
        while True:
            if b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                if len(line) > MAX_FRAME_BYTES:
                    raise CodexRpcError("Actor RPC frame exceeds its limit")
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise CodexRpcError("Actor RPC frame must be an object")
                return value
            if self._ended:
                raise CodexRpcError("Actor RPC process ended")
            if len(self._buffer) > MAX_FRAME_BYTES:
                raise CodexRpcError("Actor RPC frame exceeds its limit")
            response = await self._client.get(
                "exec/" + self._run_id,
                params={name + "_offset": v for name, v in self._offsets.items()},
            )
            if response.status_code == 404 and not self._registered:
                await asyncio.sleep(0.05)
                continue
            response.raise_for_status()
            self._registered = True
            view = _ActorRun.model_validate(response.json())
            page_full = False
            for name, encoded, offset, truncated in (
                ("stdout", view.stdout, view.stdout_offset, view.stdout_truncated),
                ("stderr", view.stderr, view.stderr_offset, view.stderr_truncated),
            ):
                chunk = base64.b64decode(encoded, validate=True)
                if truncated or offset != self._offsets[name] + len(chunk):
                    raise CodexRpcError("Actor RPC output was lost")
                self._offsets[name] = offset
                page_full |= len(chunk) == 64 * 1024
                if name == "stdout":
                    self._buffer += chunk
            self._ended = view.status != "running" and not page_full
            if not self._buffer and not self._ended:
                await asyncio.sleep(0.05)

    async def send(self, payload: RpcObject) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        if len(body) > MAX_FRAME_BYTES:
            raise CodexRpcError("Actor RPC frame exceeds its limit")
        async with self._write_lock:
            response = await self._client.put(
                "files",
                params={"path": self._control + f"/{self._sequence}.json"},
                content=body + b"\n",
            )
            response.raise_for_status()
            self._sequence += 1

    async def close(self) -> None:
        if self._client.is_closed:
            return
        try:
            await self._client.post("exec/" + self._run_id + "/cancel")
        except httpx.HTTPError:
            pass
        finally:
            await self._client.aclose()
