"""Workspace port for a pre-provisioned Substrate sandbox Actor."""

from __future__ import annotations

import base64
import math
import shlex
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import httpx
from pydantic import PrivateAttr

from harness_adapter.pi_adapter.sandbox_workspace import (
    RemoteSandboxWorkspace,
    _workspace_path,
)
from pyromind_common.sdk.workspace.models import CommandResult


_RECONNECT_TIMEOUT = 30.0
_REQUEST_TIMEOUT = 5.0


def _transient(error: httpx.HTTPError) -> bool:
    return isinstance(error, httpx.TransportError) or (
        isinstance(error, httpx.HTTPStatusError)
        and (
            error.response.status_code in {408, 429}
            or error.response.status_code >= 500
        )
    )


class ActorCommandFailed(RuntimeError):
    def __init__(self, result: CommandResult) -> None:
        self.exit_code = result.exit_code
        self.timed_out = result.timeout_occurred
        super().__init__(f"Actor command failed (exit code {result.exit_code})")


class ActorStartupUnconfirmed(Exception):
    def __init__(self, run_id: str, error: httpx.HTTPError) -> None:
        self.run_id = run_id
        self.http_status = (
            error.response.status_code
            if isinstance(error, httpx.HTTPStatusError)
            else None
        )
        self.method = "GET"
        self.path = f"/exec/{run_id}"
        super().__init__(
            f"Actor command startup is unconfirmed (run_id={run_id}); "
            "do not replay the command."
        )


@dataclass(frozen=True)
class ActorTransport:
    base_url: str
    actor_target: str

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url.rstrip("/") + "/",
            headers={"ate-target-actor": self.actor_target},
            timeout=30,
        )

    def ready(self, *, timeout: float = _RECONNECT_TIMEOUT) -> None:
        with self._client() as client:
            self._request(client, "readyz", deadline=time.monotonic() + timeout)

    def _request(
        self,
        client: httpx.Client,
        path: str,
        *,
        params: dict[str, int] | None = None,
        payload: dict[str, str | int | list[str]] | None = None,
        deadline: float = math.inf,
        await_registration: bool = False,
    ) -> httpx.Response:
        deadline = min(deadline, time.monotonic() + _RECONNECT_TIMEOUT)
        delay = 0.25
        while True:
            try:
                return client.request(
                    "POST" if payload is not None else "GET",
                    path,
                    params=params,
                    json=payload,
                    timeout=min(
                        _REQUEST_TIMEOUT, max(0.001, deadline - time.monotonic())
                    ),
                ).raise_for_status()
            except httpx.HTTPError as error:
                retryable = (
                    isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout))
                    if payload is not None
                    else _transient(error)
                    or (
                        await_registration
                        and isinstance(error, httpx.HTTPStatusError)
                        and error.response.status_code == 404
                    )
                )
                if not retryable:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                if time.monotonic() >= deadline:
                    raise
                delay = min(delay * 2, 2)

    def read_file(
        self, path: str, *, timeout: float = 30, max_bytes: int | None = None
    ) -> bytes:
        with (
            self._client() as client,
            client.stream(
                "GET", "files", params={"path": path}, timeout=timeout
            ) as response,
        ):
            response.raise_for_status()
            if max_bytes is None:
                return response.read()
            data = bytearray()
            for chunk in response.iter_bytes(chunk_size=64 * 1024):
                if len(data) + len(chunk) > max_bytes:
                    raise ValueError("Actor file exceeds the requested size limit")
                data.extend(chunk)
            return bytes(data)

    def write_file(self, path: str, content: bytes) -> None:
        with self._client() as client:
            response = client.put("files", params={"path": path}, content=content)
            response.raise_for_status()

    def execute(self, command: str, cwd: str, timeout: float) -> CommandResult:
        seconds = max(1, min(math.ceil(timeout), 3600))
        run_id = uuid.uuid4().hex
        with self._client() as client:
            deadline = time.monotonic() + seconds + 10
            try:
                view = self._request(
                    client,
                    "exec",
                    payload={
                        "run_id": run_id,
                        "command": ["/bin/bash", "-c", command],
                        "cwd": cwd,
                        "timeout_seconds": seconds,
                    },
                    deadline=deadline,
                ).json()
            except (httpx.ConnectError, httpx.ConnectTimeout):
                raise
            except httpx.HTTPError as error:
                if not _transient(error):
                    raise
                # The launch may have succeeded even when its response was lost.
                try:
                    view = self._request(
                        client,
                        f"exec/{run_id}",
                        params={"stdout_offset": 0, "stderr_offset": 0},
                        deadline=deadline,
                        await_registration=True,
                    ).json()
                except httpx.HTTPError as recovery_error:
                    if not _transient(recovery_error) and not (
                        isinstance(recovery_error, httpx.HTTPStatusError)
                        and recovery_error.response.status_code == 404
                    ):
                        raise
                    raise ActorStartupUnconfirmed(run_id, recovery_error) from None
            streams = {"stdout": bytearray(), "stderr": bytearray()}
            while True:
                page_full = False
                for name, stream in streams.items():
                    if view[f"{name}_truncated"]:
                        stream.extend(b"\n[Actor output truncated]\n")
                    data = base64.b64decode(view[name], validate=True)
                    stream.extend(data)
                    page_full |= len(data) == 64 * 1024
                status = view["status"]
                if status != "running" and not page_full:
                    break
                if time.monotonic() > deadline:
                    client.post(f"exec/{run_id}/cancel").raise_for_status()
                    raise TimeoutError("Actor did not return a final command result")
                if not page_full and status == "running":
                    time.sleep(0.1)
                view = self._request(
                    client,
                    f"exec/{run_id}",
                    params={
                        "stdout_offset": view["stdout_offset"],
                        "stderr_offset": view["stderr_offset"],
                    },
                    deadline=deadline,
                ).json()
        return CommandResult(
            command=command,
            exit_code=view.get("exit_code", -1),
            stdout=streams["stdout"].decode(errors="replace"),
            stderr=streams["stderr"].decode(errors="replace") or view.get("error", ""),
            timeout_occurred=status == "timed_out",
        )


class ActorWorkspace(RemoteSandboxWorkspace):
    _transport: ActorTransport = PrivateAttr()

    def __init__(self, *, working_dir: str, transport: ActorTransport) -> None:
        super().__init__(working_dir=working_dir)
        self._transport = transport

    @property
    def transport(self) -> ActorTransport:
        return self._transport

    @property
    def storage_path(self) -> str:
        return "/workspace"

    def execute_command(
        self,
        command: str,
        cwd: str | Path | None = None,
        timeout: float = 30.0,
    ) -> CommandResult:
        directory = _workspace_path(self.working_dir, cwd or self.working_dir)
        return self.transport.execute(command, directory, timeout)

    def checked_command(
        self, command: str, cwd: str | Path | None = None, timeout: float = 30.0
    ) -> str:
        result = self.execute_command(command, cwd, timeout)
        if result.exit_code or result.timeout_occurred:
            raise ActorCommandFailed(result)
        return result.stdout

    def write_file(self, path: str, content: bytes) -> None:
        self.transport.write_file(path, content)

    def _upload_file(self, source: Path, destination: str) -> None:
        parent = PurePosixPath(destination).parent
        if not parent.is_relative_to(self.storage_path) or ".." in parent.parts:
            raise ValueError("Actor destination must be inside /workspace")
        if source.stat().st_size > 64 << 20:
            raise ValueError("Actor file exceeds 64 MiB")
        content = source.read_bytes()
        try:
            self._write_file_verified(destination, content)
            return
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 404:
                raise
            try:
                missing_parent = error.response.json() == {
                    "error": "file or parent directory not found"
                }
            except ValueError:
                missing_parent = False
            if not missing_parent:
                raise
        pending: ActorStartupUnconfirmed | None = None
        try:
            self.checked_command(f"mkdir -p -- {shlex.quote(str(parent))}")
        except ActorStartupUnconfirmed as error:
            pending = error
        try:
            self._write_file_verified(destination, content)
        except httpx.HTTPError as error:
            if pending is not None and not (
                isinstance(error, httpx.HTTPStatusError)
                and error.response.status_code in {401, 403}
            ):
                raise pending from None
            raise

    def _write_file_verified(self, destination: str, content: bytes) -> None:
        for attempt in range(2):
            try:
                self.transport.write_file(destination, content)
                return
            except httpx.HTTPError as error:
                if not _transient(error):
                    raise
                if self._uploaded_file_matches(destination, content):
                    return
                if attempt:
                    raise

    def _uploaded_file_matches(self, destination: str, content: bytes) -> bool:
        try:
            return (
                self.transport.read_file(destination, timeout=5, max_bytes=len(content))
                == content
            )
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404 or _transient(error):
                return False
            raise
        except (httpx.TransportError, ValueError):
            return False

    def _read_file(self, source: str) -> bytes:
        return self.transport.read_file(source)

    def pause(self) -> None:
        """A fixed Actor has an externally managed lifetime."""

    def resume(self) -> None:
        self.transport.ready()
