"""Definitions of the Pyromind Sandbox service tools.

The Pyromind Sandbox service provisions disposable headless containers
(CUSTOM) for experiments, debugging and reproducible demos. These tools let an
agent create and delete sandboxes and read files (``SandboxClient.read_file``)
via pyromind-sdk >= 0.1.9. Commands inside a sandbox are executed through the
agent session's terminal (``pyromind terminal`` TTY bridge), never through the
exec API.

Auth/env wiring mirrors ``workflow_debug``: every executor builds an
authenticated ``PyroMindAPIClient`` from conversation secrets plus the
env/cluster/header context injected by the agent-server Pyromind router.
"""

from __future__ import annotations

import base64
import json
import os
import posixpath
import re
import secrets
import shlex
import ssl
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, Self, cast

import certifi
from pydantic import BaseModel, Field
from pyromind_sdk import PyroMindAPIClient
from pyromind_sdk.client.models import (
    PortMapping,
    ResourceConfig,
    SandboxRequest,
    SandboxResponse,
    SandboxType,
    VolumeMount,
)
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus
from websockets.sync.client import ClientConnection, connect

from pyromind_common.sdk.tool import (
    Action,
    Observation,
    ToolAnnotations,
    ToolDefinition,
    ToolExecutor,
    register_tool,
)
from pyromind_common.tools.utils.platform_env import (
    platform_client_route,
    platform_cluster_route,
    platform_cluster_target,
)
from pyromind_common.tools.workflow.task_submission import (
    PYROMIND_WORKFLOW_AUTH_TOKEN_SECRET,
    create_workflow_api_client,
)


if TYPE_CHECKING:
    from pyromind_sdk.client.sandbox import SandboxClient

    from pyromind_common.sdk.conversation.base import ToolConversation
    from pyromind_common.sdk.conversation.state import ToolState


DEFAULT_CPU = 4
DEFAULT_WAIT_TIMEOUT = 600
MAX_FILE_TEXT_CHARS = 20000


DEFAULT_SANDBOX_IMAGE = "pyrominddynamics/jupyter-lab-with-ssh:v0.9"
_CN_EAST_SANDBOX_IMAGE = (
    "pyromind-registry-vpc.cn-shanghai.cr.aliyuncs.com/pyromind/"
    "sweb.eval.x86_64.astropy_1776_astropy-12907:latest"
)


def default_sandbox_image(cluster: str | None) -> str:
    _, region = platform_cluster_target(cluster)
    return _CN_EAST_SANDBOX_IMAGE if region == "cn-east-1" else DEFAULT_SANDBOX_IMAGE


def create_sandbox_api_client(
    *,
    env: str | None,
    cluster: str | None,
    auth_token: str | None,
    headers: dict[str, str],
) -> PyroMindAPIClient:
    """Create an authenticated client for the Pyromind Sandbox API.

    Reuses the workflow submission auth flow (auth token -> access key) so a
    sandbox tool only needs the same ``auth_token`` conversation secret.
    """
    return create_workflow_api_client(
        env=env,
        cluster=cluster,
        auth_token=auth_token,
        headers=headers,
    )


def _sandbox_type_value(sandbox_type: SandboxType | str) -> str:
    return sandbox_type.value if isinstance(sandbox_type, SandboxType) else sandbox_type


def _sandbox_lines(sandbox: SandboxResponse) -> list[str]:
    lines = [
        f"sandbox_id: {sandbox.id}",
        f"name: {sandbox.name}",
        f"type: {_sandbox_type_value(sandbox.type)}",
        f"status: {sandbox.status}",
    ]
    if sandbox.endpoint_url:
        lines.append(f"endpoint_url: {sandbox.endpoint_url}")
    if sandbox.endpoint:
        lines.append(f"endpoint: {sandbox.endpoint}")
    if sandbox.web_vnc_url:
        lines.append(f"web_vnc_url: {sandbox.web_vnc_url}")
    return lines


class SandboxObservation(Observation):
    """Snapshot of one sandbox in a lifecycle observation."""

    sandbox_id: str | None = Field(default=None, description="Sandbox identifier.")
    status: str | None = Field(
        default=None,
        description=(
            "Sandbox lifecycle status: 'creating', 'pending', 'starting', "
            "'running', 'stopped', or 'error'."
        ),
    )
    name: str | None = Field(default=None, description="Sandbox display name.")
    type: str | None = Field(default=None, description="Sandbox type ('custom').")
    endpoint_url: str | None = Field(
        default=None, description="Optional sandbox endpoint URL."
    )
    web_vnc_url: str | None = Field(
        default=None, description="Web VNC viewer URL for the sandbox desktop."
    )
    count: int | None = Field(
        default=None, description="Number of sandboxes in a list result."
    )
    cpu_percent: float | None = Field(
        default=None, description="Current CPU usage in percent (when reported)."
    )
    memory_used: str | None = Field(
        default=None, description="Current memory usage (when reported)."
    )


def _observation_from_sandbox[O: SandboxObservation](
    observation_type: type[O],
    sandbox: SandboxResponse,
    *,
    text: str,
    is_error: bool = False,
) -> O:
    return observation_type.from_text(
        text=text,
        is_error=is_error,
        sandbox_id=sandbox.id,
        status=sandbox.status,
        name=sandbox.name,
        type=_sandbox_type_value(sandbox.type),
        endpoint_url=sandbox.endpoint_url or sandbox.endpoint,
        web_vnc_url=sandbox.web_vnc_url,
        cpu_percent=sandbox.usage.cpu_percent if sandbox.usage else None,
        memory_used=sandbox.usage.memory_used if sandbox.usage else None,
    )


class _SandboxExecutorMixin:
    """Shared plumbing: build the authenticated sandbox client per tool call."""

    cluster: str | None
    env: str | None
    headers: dict[str, str]

    def __init__(
        self,
        *,
        cluster: str | None = None,
        env: str | None = None,
        current_user: object | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.cluster = cluster
        self.env = env
        self.current_user = current_user
        self.headers = headers or {}

    def _sandbox_client(self, conversation: ToolConversation | None) -> SandboxClient:
        if conversation is None:
            raise ValueError("Sandbox tools require an active conversation.")
        state = cast("ToolState", conversation.state)
        auth_token = state.secret_registry.get_secret_value(
            PYROMIND_WORKFLOW_AUTH_TOKEN_SECRET
        )
        client = create_sandbox_api_client(
            env=self.env,
            cluster=self.cluster,
            auth_token=auth_token,
            headers=self.headers,
        )
        return client.sandboxes


# ---------------------------------------------------------------------------
# Sandbox lifecycle, file operations, and terminal execution
# ---------------------------------------------------------------------------


class SandboxMountInput(BaseModel):
    """Host-to-container volume mount for custom sandboxes."""

    host_path: str = Field(description="Path on the node, e.g. '/workspace'.")
    mount_path: str = Field(
        description="Mount point inside the container, e.g. '/data'."
    )
    read_only: bool = Field(
        default=False, description="Mount as read-only inside the container."
    )


class SandboxPortInput(BaseModel):
    """Container port exposed via a node port (custom sandboxes)."""

    container_port: int = Field(
        description="Port the container listens on (1-65535).",
        ge=1,
        le=65535,
    )
    host_port: int | None = Field(
        default=None,
        description="Optional port exposed on the node (defaults to container_port).",
        ge=1,
        le=65535,
    )
    protocol: str = Field(default="TCP", description="Port protocol: 'TCP' or 'UDP'.")


class SandboxCreateAction(Action):
    """Create a disposable Pyromind custom (headless) sandbox."""

    name: str | None = Field(
        default=None, description="Optional display name for the sandbox."
    )
    image: str | None = Field(
        default=None,
        description=(
            "Container image to run. Defaults to the deployment-configured image, "
            "then to the cluster default image when deployment has no override."
        ),
    )
    volume_mounts: list[SandboxMountInput] | None = Field(
        default=None,
        description=(
            "Host path mounts for custom sandboxes; use the mount_path as "
            "the target in sandbox_read_file calls."
        ),
    )
    port_mappings: list[SandboxPortInput] | None = Field(
        default=None,
        description="Ports to expose for custom sandboxes (docker -p style).",
    )
    cpu: int = Field(
        default=DEFAULT_CPU,
        description="vCPU count for the sandbox (platform minimum is 4).",
        ge=1,
    )
    memory: str | None = Field(
        default=None,
        description=(
            "Memory requested for the sandbox, e.g. '16Gi'. Defaults to "
            "cpu x 2 Gi (the platform 1:2 ratio) when omitted."
        ),
    )
    wait_timeout: int = Field(
        default=DEFAULT_WAIT_TIMEOUT,
        description=(
            "Seconds to wait for the sandbox to become 'running' after "
            "submission (0 returns right after creation)."
        ),
        ge=0,
    )


class SandboxCreateObservation(SandboxObservation):
    """Result of creating a sandbox."""


class SandboxCreateExecutor(
    _SandboxExecutorMixin,
    ToolExecutor[SandboxCreateAction, SandboxCreateObservation],
):
    """Create a custom sandbox and optionally wait until it is running."""

    def __init__(
        self,
        *,
        default_image: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.default_image = default_image

    def _build_request(self, action: SandboxCreateAction) -> SandboxRequest:
        route = platform_client_route(self.headers, cluster=self.cluster, env=self.env)
        resources = ResourceConfig(
            cpu=str(action.cpu),
            memory=action.memory or f"{action.cpu * 2}Gi",
        )
        return SandboxRequest(
            name=action.name,
            sandbox_type=SandboxType.CUSTOM,
            resources=resources,
            image=action.image or self.default_image or default_sandbox_image(route),
            volume_mounts=[
                VolumeMount(
                    host_path=mount.host_path,
                    mount_path=mount.mount_path,
                    read_only=mount.read_only,
                )
                for mount in action.volume_mounts or []
            ]
            or None,
            port_mappings=[
                PortMapping(
                    container_port=port.container_port,
                    host_port=port.host_port,
                    protocol=port.protocol,
                )
                for port in action.port_mappings or []
            ]
            or None,
        )

    def __call__(
        self,
        action: SandboxCreateAction,
        conversation: ToolConversation | None = None,
    ) -> SandboxCreateObservation:
        try:
            sandboxes = self._sandbox_client(conversation)
            request = self._build_request(action)
            created = sandboxes.create(request)
            if action.wait_timeout <= 0:
                return _observation_from_sandbox(
                    SandboxCreateObservation,
                    created,
                    text="Created sandbox: " + "\n".join(_sandbox_lines(created)),
                )
            reached = sandboxes.wait_for_sandbox_status(
                created.id,
                target_status="running",
                timeout=action.wait_timeout,
            )
            latest = sandboxes.get_sandbox(created.id)
            if not reached:
                return _observation_from_sandbox(
                    SandboxCreateObservation,
                    latest,
                    text=(
                        "Sandbox was created but did not reach 'running' "
                        f"within {action.wait_timeout}s (status: "
                        f"{latest.status}). Poll the sandbox status to "
                        "continue."
                    ),
                )
            return _observation_from_sandbox(
                SandboxCreateObservation,
                latest,
                text="Created sandbox: " + "\n".join(_sandbox_lines(latest)),
            )
        except Exception as exc:  # noqa: BLE001
            return SandboxCreateObservation.from_text(
                text=f"Failed to create sandbox: {exc}",
                is_error=True,
            )


class SandboxDeleteAction(Action):
    """Permanently destroy a sandbox and release its resources."""

    sandbox_id: str = Field(description="The sandbox id to delete.")


class SandboxDeleteObservation(SandboxObservation):
    """Acknowledgment that the sandbox was deleted."""


class SandboxDeleteExecutor(
    _SandboxExecutorMixin,
    ToolExecutor[SandboxDeleteAction, SandboxDeleteObservation],
):
    """Delete a sandbox."""

    def __call__(
        self,
        action: SandboxDeleteAction,
        conversation: ToolConversation | None = None,
    ) -> SandboxDeleteObservation:
        client = self._sandbox_client(conversation)
        try:
            try:
                client.delete(action.sandbox_id)
            except Exception as exc:  # noqa: BLE001
                if "can not delete" not in str(exc).lower():
                    raise
                # Platform rejects DELETE while running: pause first, then retry.
                client.pause(action.sandbox_id)
                client.delete(action.sandbox_id)
            return SandboxDeleteObservation.from_text(
                text=f"Sandbox {action.sandbox_id} deleted.",
                sandbox_id=action.sandbox_id,
            )
        except Exception as exc:  # noqa: BLE001
            return SandboxDeleteObservation.from_text(
                text=f"Failed to delete sandbox {action.sandbox_id}: {exc}",
                is_error=True,
            )


# ---------------------------------------------------------------------------
# sandbox_read_file
# ---------------------------------------------------------------------------


def _decode_file_text(raw: bytes) -> tuple[str, str]:
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return base64.b64encode(raw).decode("ascii"), "base64"


class SandboxReadFileAction(Action):
    """Read a file (custom sandbox) as text, or base64 for binary files."""

    sandbox_id: str = Field(description="The id of the custom sandbox.")
    path: str = Field(
        description="Absolute path of the file inside the container (use the "
        "mount_path of a volume_mount for mounted directories)."
    )


class SandboxReadFileObservation(Observation):
    """Content of a file read from a custom sandbox."""

    sandbox_id: str | None = Field(
        default=None, description="The sandbox the file was read from."
    )
    path: str | None = Field(
        default=None, description="Path of the file inside the container."
    )
    file_content: str | None = Field(
        default=None, description="File content (utf-8 text, or base64 for binary)."
    )
    encoding: str | None = Field(
        default=None, description="How content is encoded: 'utf-8' or 'base64'."
    )
    truncated: bool | None = Field(
        default=None,
        description="Whether the content was truncated because it is very large.",
    )


class SandboxReadFileExecutor(
    _SandboxExecutorMixin,
    ToolExecutor[SandboxReadFileAction, SandboxReadFileObservation],
):
    """Read one file from a custom sandbox."""

    def __call__(
        self,
        action: SandboxReadFileAction,
        conversation: ToolConversation | None = None,
    ) -> SandboxReadFileObservation:
        try:
            raw = self._sandbox_client(conversation).read_file(
                action.sandbox_id, action.path
            )
            content, encoding = _decode_file_text(raw)
            truncated = len(content) > MAX_FILE_TEXT_CHARS
            if truncated:
                content = (
                    content[:MAX_FILE_TEXT_CHARS]
                    + f"\n...[truncated, full size {len(raw)} bytes]"
                )
            return SandboxReadFileObservation.from_text(
                text=content,
                sandbox_id=action.sandbox_id,
                path=action.path,
                file_content=content,
                encoding=encoding,
                truncated=truncated,
            )
        except Exception as exc:  # noqa: BLE001
            return SandboxReadFileObservation.from_text(
                text=(
                    f"Failed to read file {action.path} from sandbox "
                    f"{action.sandbox_id}: {exc}"
                ),
                is_error=True,
            )


# ---------------------------------------------------------------------------
# sandbox_write_file
# ---------------------------------------------------------------------------


class SandboxWriteFileAction(Action):
    """Write a file into a custom sandbox."""

    sandbox_id: str = Field(description="The id of the custom sandbox.")
    path: str = Field(
        description="Absolute path of the file inside the container (parent "
        "directories are created automatically)."
    )
    content: str = Field(description="File content to write (UTF-8 text).")


class SandboxWriteFileObservation(Observation):
    """Confirmation that a file was written."""

    sandbox_id: str | None = Field(
        default=None, description="The sandbox the file was written to."
    )
    path: str | None = Field(
        default=None, description="Path of the file inside the container."
    )
    size: int | None = Field(default=None, description="Number of bytes written.")


class SandboxWriteFileExecutor(
    _SandboxExecutorMixin,
    ToolExecutor[SandboxWriteFileAction, SandboxWriteFileObservation],
):
    """Write one file into a custom sandbox."""

    def _terminal_base_url(self, client: SandboxClient) -> str:
        return terminal_base_url(
            cluster=self.cluster or client.cluster,
            env=self.env,
            fallback=client.base_url,
        )

    def __call__(
        self,
        action: SandboxWriteFileAction,
        conversation: ToolConversation | None = None,
    ) -> SandboxWriteFileObservation:
        try:
            raw = action.content.encode("utf-8")
            client = self._sandbox_client(conversation)
            write_sandbox_file(
                client,
                ws_base_url=self._terminal_base_url(client),
                sandbox_id=action.sandbox_id,
                path=action.path,
                source=raw,
            )
            return SandboxWriteFileObservation.from_text(
                text=f"Wrote {len(raw)} bytes to {action.path}.",
                sandbox_id=action.sandbox_id,
                path=action.path,
                size=len(raw),
            )
        except Exception as exc:  # noqa: BLE001
            return SandboxWriteFileObservation.from_text(
                text=(
                    f"Failed to write file {action.path} to sandbox "
                    f"{action.sandbox_id}: {exc}"
                ),
                is_error=True,
            )


# ---------------------------------------------------------------------------
# sandbox_delete_file
# ---------------------------------------------------------------------------


class SandboxDeleteFileAction(Action):
    """Delete a file or directory from a custom sandbox."""

    sandbox_id: str = Field(description="The id of the custom sandbox.")
    path: str = Field(
        description="Absolute path of the file or directory inside the container."
    )
    recursive: bool = Field(
        default=False,
        description="Recursively delete a directory; required when path is a "
        "non-empty directory.",
    )


class SandboxDeleteFileObservation(Observation):
    """Confirmation that a file was deleted."""

    sandbox_id: str | None = Field(
        default=None, description="The sandbox the file was deleted from."
    )
    path: str | None = Field(
        default=None, description="Path of the deleted file or directory."
    )


class SandboxDeleteFileExecutor(
    _SandboxExecutorMixin,
    ToolExecutor[SandboxDeleteFileAction, SandboxDeleteFileObservation],
):
    """Delete one file or directory from a custom sandbox."""

    def __call__(
        self,
        action: SandboxDeleteFileAction,
        conversation: ToolConversation | None = None,
    ) -> SandboxDeleteFileObservation:
        try:
            self._sandbox_client(conversation).delete_file(
                action.sandbox_id, action.path, recursive=action.recursive
            )
            return SandboxDeleteFileObservation.from_text(
                text=f"Deleted {action.path}.",
                sandbox_id=action.sandbox_id,
                path=action.path,
            )
        except Exception as exc:  # noqa: BLE001
            return SandboxDeleteFileObservation.from_text(
                text=(
                    f"Failed to delete {action.path} from sandbox "
                    f"{action.sandbox_id}: {exc}"
                ),
                is_error=True,
            )


# ---------------------------------------------------------------------------


_EXIT_MARKER = "__PYROMIND_TERMINAL_EXIT__"
_ACK_MARKER = "__PM_ACK__"
# Base64 characters one staging line carries. A canonical PTY silently drops a
# line longer than its input cap and leaves the shell waiting for a quote which
# never closes; the cap is 1024 bytes on macOS and 4096 on Linux, so the line -
# chunk plus quoting - stays under the smaller one.
_WRITE_CHUNK_CHARS = 512
# Bytes of one staging burst written to the TTY before it is acknowledged. The
# canonical input queue holds 4096 bytes, so the burst plus the short
# acknowledgement line that trails it still fits; the Pi runtime stages under
# the same budget so both transports acknowledge at the same cadence.
_WRITE_BATCH_BUDGET_BYTES = 3584
# Staging directory holding the transient base64 payload of one write.
_WRITE_STAGING_DIRNAME = ".pyromind-agent-staging"
_TERMINAL_COLS = 160
_TERMINAL_ROWS = 48
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*(?:\x07|\x1b\\)")
PROD_ENVS = frozenset({"prod", "production", "online"})


def terminal_base_url(
    *,
    cluster: str | None,
    env: str | None,
    fallback: str,
) -> str:
    """Resolve the per-cluster base URL used by the terminal WebSocket.

    The portal domain does not proxy WebSocket, so terminal connections must be
    reached through the per-cluster direct domain (``cluster[#env]``), matching
    the ``pyromind terminal`` CLI. ``fallback`` is used when the cluster route is
    unknown or absent.
    """
    route = platform_cluster_route(cluster)
    environment = (env or "").strip()
    if route and "#" not in route and environment and environment not in PROD_ENVS:
        route = f"{route}#{environment}"
    region, _, target = route.partition("#")
    # The legacy PTY endpoint uses a cluster-direct host, unlike SDK REST calls.
    hosts = {
        "us-west-1": ("api.pyromind.ai", 8001),
        "us-west-2": ("api-us-west-2.pyromind.ai", 8002),
        "us-west-3": ("api-us-west-3.pyromind.ai", 8003),
        "cn-east-1": ("api-cn-east-1.pyromind-asia.cn", 8002),
    }
    if region not in hosts or target not in {"", "prod", "pre", "pre2", "dev"}:
        return fallback
    host, port = hosts[region]
    if target == "dev":
        return f"http://localhost:{port}/api/v1"
    prefix = f"{target}-" if target in {"pre", "pre2"} else ""
    return f"https://{prefix}{host}/api/v1"


def terminal_websocket_url(
    *,
    base_url: str,
    sandbox_id: str,
    api_key: str,
) -> str:
    base = base_url.rstrip("/")
    for http_scheme, ws_scheme in (("https://", "wss://"), ("http://", "ws://")):
        if base.startswith(http_scheme):
            base = ws_scheme + base[len(http_scheme) :]
            break
    query = f"cols={_TERMINAL_COLS}&rows={_TERMINAL_ROWS}"
    if api_key:
        query = f"token={api_key}&" + query
    return f"{base}/sandboxes/{sandbox_id}/terminal?{query}"


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def _terminal_exit_code(text: str, marker: str) -> int | None:
    """Last complete ``<marker>:<exit code>`` line in the terminal stream.

    The TTY bridge echoes the line that prints the marker, so the echoed copy
    matches the prefix but never the digits. Requiring the value and the line
    ending keeps the echoed command line from being mistaken for the result.
    """
    matches = re.findall(rf"{re.escape(marker)}:\s*(-?\d+)(?:\r\n?|\n)", text)
    if not matches:
        return None
    return int(matches[-1])


@contextmanager
def _terminal_connection(
    url: str, ssl_context: ssl.SSLContext
) -> Iterator[ClientConnection]:
    for attempt in range(3):
        try:
            terminal = connect(url, ssl=ssl_context, open_timeout=30, close_timeout=5)
        except InvalidStatus as error:
            if error.response.status_code not in {429, 502, 503, 504} or attempt == 2:
                raise
        except (OSError, ConnectionClosed, InvalidHandshake):
            if attempt == 2:
                raise
        else:
            with terminal:
                yield terminal
            return
        time.sleep(0.25 * (2**attempt))


def run_terminal_command(
    *,
    base_url: str,
    api_key: str,
    sandbox_id: str,
    command: str,
    timeout_seconds: int,
) -> tuple[str, int | None, bool]:
    """Run one command through the sandbox terminal WebSocket (TTY bridge).

    The command runs in a fresh interactive shell, so cwd is folded into the
    command line. The exit code is captured with an echo marker because the
    terminal protocol is a raw byte stream.
    """
    url = terminal_websocket_url(
        base_url=base_url,
        sandbox_id=sandbox_id,
        api_key=api_key,
    )
    # The REST client (requests) verifies TLS with the certifi bundle; the
    # websockets library defaults to the system CA store, which is empty on
    # some hosts (e.g. Homebrew OpenSSL without a populated CA file) and
    # fails with CERTIFICATE_VERIFY_FAILED. Align with the REST path.
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    # A per-call suffix keeps a status line left by an earlier command on a
    # reused terminal session from being read as this command's exit code.
    marker = f"{_EXIT_MARKER}{secrets.token_hex(4)}"
    buffer = bytearray()
    timed_out = False
    with _terminal_connection(url, ssl_context) as terminal:
        terminal.send((command + "\r\n").encode("utf-8", "replace"))
        terminal.send(f"echo {marker}:$?\r\n".encode("ascii"))
        deadline = time.monotonic() + timeout_seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            # Wait for the printed status line, not for the marker text: the
            # TTY echoes the command that prints it long before it runs.
            marker_at = buffer.find(marker.encode("ascii"))
            if (
                marker_at >= 0
                and _terminal_exit_code(
                    buffer[marker_at:].decode("utf-8", "replace"), marker
                )
                is not None
            ):
                break
            try:
                message = terminal.recv(timeout=remaining)
            except TimeoutError:
                timed_out = True
                break
            if isinstance(message, str):
                try:
                    control = json.loads(message)
                    if isinstance(control, dict) and control.get("type") == "pong":
                        continue
                except (json.JSONDecodeError, TypeError):
                    pass
                buffer.extend(message.encode("utf-8", "replace"))
            else:
                buffer.extend(message)
        try:
            terminal.send(b"exit\r\n")
        except Exception:  # noqa: BLE001
            pass
    text = _strip_ansi(buffer.decode("utf-8", "replace"))
    return text, _terminal_exit_code(text, marker), timed_out


class SandboxFileClient(Protocol):
    """The slice of ``SandboxClient`` needed to write one file."""

    api_key: str


def _write_batches(encoded: str, staging: str) -> list[str]:
    """Group the base64 payload into acknowledged staging bursts.

    Each line stays below the PTY line cap; the bursts stay below the canonical
    input queue so the shell can consume one before the next arrives.
    """
    quoted_staging = shlex.quote(staging)
    batches: list[str] = []
    lines: list[str] = []
    size = 0
    for at in range(0, len(encoded), _WRITE_CHUNK_CHARS):
        chunk = encoded[at : at + _WRITE_CHUNK_CHARS]
        line = f"printf '%s' {shlex.quote(chunk)} >> {quoted_staging}"
        line_size = len(line.encode("utf-8")) + 1
        if lines and size + line_size > _WRITE_BATCH_BUDGET_BYTES:
            batches.append("\n".join(lines))
            lines = []
            size = 0
        lines.append(line)
        size += line_size
    if lines:
        batches.append("\n".join(lines))
    return batches


_WRITE_DECODER = (
    "import base64,os,sys\n"
    "src,dst,size=sys.argv[1],sys.argv[2],int(sys.argv[3])\n"
    "data=base64.b64decode(open(src,'rb').read())\n"
    "open(dst,'wb').write(data)\n"
    "os.remove(src)\n"
    "raise SystemExit(0 if len(data)==size else 1)\n"
)


def _acknowledgement(*, token: str, index: int) -> tuple[str, str]:
    """Shell line acknowledging one burst, and the marker it prints.

    The marker is split across two ``printf`` arguments, so the command line the
    PTY echoes back never carries it: only the shell running the line does. An
    echoed line would acknowledge the bytes reaching the input queue, not the
    shell consuming them.
    """
    stage = f"{token}:{index}"
    command = f"printf '%s%s:%s\\n' '{_ACK_MARKER}' '{stage}' ok"
    return command, f"{_ACK_MARKER}{stage}:ok"


def _write_script(*, path: str, staging: str, size: int) -> str:
    """One shell line staging the payload, decoding it, and checking the size.

    The caller appends the status echo, so the decode stays chained to the
    directory creation: a failure reports its status instead of ending the
    shell which prints it.
    """
    quoted_path = shlex.quote(path)
    directory = posixpath.dirname(path)
    quoted_directory = shlex.quote(directory) if directory else "."
    return (
        f"mkdir -p {quoted_directory} && "
        f"python3 -c {shlex.quote(_WRITE_DECODER)} "
        f"{shlex.quote(staging)} {quoted_path} {size}\n"
    )


def _read_source(source: str | os.PathLike[str] | bytes) -> bytes:
    if isinstance(source, bytes):
        return source
    return Path(source).read_bytes()


def _wait_for_marker(
    terminal: Any,
    buffer: bytearray,
    *,
    needle: bytes,
    deadline: float,
    exit_marker: str | None = None,
) -> bool:
    """Read terminal output until ``needle`` arrives before ``deadline``.

    ``exit_marker`` additionally requires the exit code the shell printed,
    because the echoed command line carries the marker text alone.
    """
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        at = buffer.find(needle)
        if at >= 0 and (
            exit_marker is None
            or _terminal_exit_code(buffer[at:].decode("utf-8", "replace"), exit_marker)
            is not None
        ):
            return True
        try:
            message = terminal.recv(timeout=remaining)
        except TimeoutError:
            return False
        if isinstance(message, str):
            try:
                control = json.loads(message)
                if isinstance(control, dict) and control.get("type") == "pong":
                    continue
            except (json.JSONDecodeError, TypeError):
                pass
            buffer.extend(message.encode("utf-8", "replace"))
        else:
            buffer.extend(message)


def write_sandbox_file(
    client: SandboxFileClient,
    *,
    ws_base_url: str,
    sandbox_id: str,
    path: str,
    source: str | os.PathLike[str] | bytes,
    timeout_seconds: int = 60,
) -> None:
    """Write one file into a sandbox through the terminal WebSocket.

    The file API is reached through a portal domain which is neither
    cluster-direct nor reliable from every runner, while the terminal socket is
    cluster-direct. The payload therefore travels the same channel as commands:
    base64 lines are staged into a transient file in acknowledged bursts, then
    decoded and size-checked in one command.
    """
    payload = _read_source(source)
    encoded = base64.b64encode(payload).decode("ascii")
    staging = f"{_WRITE_STAGING_DIRNAME}/payload-{secrets.token_hex(6)}.b64"
    batches = _write_batches(encoded, staging)
    script = _write_script(path=path, staging=staging, size=len(payload))
    # One round trip per burst, so the deadline scales with the payload instead
    # of failing a large write on the default command budget.
    deadline = time.monotonic() + max(timeout_seconds, 30 + 5 * len(batches))
    url = terminal_websocket_url(
        base_url=ws_base_url,
        sandbox_id=sandbox_id,
        api_key=client.api_key,
    )
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    token = secrets.token_hex(4)
    buffer = bytearray()
    timed_out = False
    with _terminal_connection(url, ssl_context) as terminal:
        staged = True
        # The staging file has to exist before the first burst is written, so
        # an empty payload decodes from an empty file instead of failing.
        terminal.send(
            (
                f"mkdir -p {shlex.quote(_WRITE_STAGING_DIRNAME)}\n"
                f": > {shlex.quote(staging)}\r\n"
            ).encode("ascii")
        )
        for index, batch in enumerate(batches):
            ack, ack_marker = _acknowledgement(token=token, index=index)
            # The burst and its acknowledgement travel as one input, so the
            # shell has consumed the whole burst when it prints the marker.
            terminal.send((batch + f"\n{ack}\r\n").encode("utf-8", "replace"))
            if not _wait_for_marker(
                terminal,
                buffer,
                needle=ack_marker.encode("ascii"),
                deadline=deadline,
            ):
                staged = False
                break
        marker = f"{_EXIT_MARKER}{token}"
        if staged:
            terminal.send((script + f"echo {marker}:$?\r\n").encode("utf-8", "replace"))
            if not _wait_for_marker(
                terminal,
                buffer,
                needle=marker.encode("ascii"),
                deadline=deadline,
                exit_marker=marker,
            ):
                timed_out = True
        try:
            terminal.send(b"exit\r\n")
        except Exception:  # noqa: BLE001
            pass
    text = _strip_ansi(buffer.decode("utf-8", "replace"))
    exit_code = _terminal_exit_code(text, marker)
    if staged and not timed_out and exit_code == 0:
        return
    raise RuntimeError(
        f"PI_SANDBOX_WRITE_FAILED: cannot write file {path} "
        f"(exit_code={exit_code}, timed_out={timed_out}, "
        f"output={text.strip()[-200:]})"
    )


class SandboxTerminalAction(Action):
    """Run one command inside a sandbox through its terminal TTY channel."""

    sandbox_id: str = Field(description="The sandbox id to run the command in.")
    command: str = Field(
        description="Shell command to run inside the sandbox (via the sandbox "
        "terminal WebSocket; runs in a fresh shell)."
    )
    cwd: str | None = Field(
        default=None,
        description="Optional working directory; prefixed as 'cd <cwd> && ...'.",
    )
    timeout_seconds: int | None = Field(
        default=None,
        description="Command timeout in seconds. Defaults to 60.",
        ge=1,
    )


class SandboxTerminalObservation(Observation):
    """Result of a sandbox terminal command."""

    sandbox_id: str | None = Field(
        default=None, description="The sandbox the command ran in."
    )
    returncode: int | None = Field(
        default=None, description="Command exit code (0 = success)."
    )
    output: str | None = Field(
        default=None, description="Combined terminal output of the command."
    )
    timed_out: bool | None = Field(
        default=None, description="Whether the command hit the timeout."
    )


class SandboxTerminalExecutor(
    _SandboxExecutorMixin,
    ToolExecutor[SandboxTerminalAction, SandboxTerminalObservation],
):
    """Execute a command in a sandbox over the terminal TTY WebSocket."""

    def _terminal_base_url(self, client: SandboxClient) -> str:
        return terminal_base_url(
            cluster=self.cluster or client.cluster,
            env=self.env,
            fallback=client.base_url,
        )

    def __call__(
        self,
        action: SandboxTerminalAction,
        conversation: ToolConversation | None = None,
    ) -> SandboxTerminalObservation:
        try:
            client = self._sandbox_client(conversation)
            command = (
                f"cd {shlex.quote(action.cwd)} && {action.command}"
                if action.cwd
                else action.command
            )
            output, returncode, timed_out = run_terminal_command(
                base_url=self._terminal_base_url(client),
                api_key=client.api_key,
                sandbox_id=action.sandbox_id,
                command=command,
                timeout_seconds=action.timeout_seconds or 60,
            )
            truncated = len(output) > MAX_FILE_TEXT_CHARS
            if truncated:
                output = output[:MAX_FILE_TEXT_CHARS] + "\n...[truncated]"
            lines = [
                f"sandbox_id: {action.sandbox_id}",
                f"returncode: {returncode}",
            ]
            if timed_out:
                lines.append("timed_out: True")
            lines.append(f"output:\n{output}")
            return SandboxTerminalObservation.from_text(
                text="\n".join(lines),
                sandbox_id=action.sandbox_id,
                returncode=returncode,
                output=output,
                timed_out=timed_out,
            )
        except Exception as exc:  # noqa: BLE001
            return SandboxTerminalObservation.from_text(
                text=(
                    f"Failed to run terminal command in sandbox "
                    f"{action.sandbox_id}: {exc}"
                ),
                is_error=True,
            )


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------


class SandboxCreateTool(ToolDefinition[SandboxCreateAction, SandboxCreateObservation]):
    """Create a disposable Pyromind custom (headless) sandbox."""

    @classmethod
    def create(
        cls,
        conv_state: Any = None,  # noqa: ARG003
        **params: Any,
    ) -> Sequence[Self]:
        return [
            cls(
                description=(
                    "Create a disposable Pyromind custom (headless) sandbox "
                    "and wait until it is running. If image is omitted the "
                    "deployment or cluster default image is used. The sandbox "
                    "can run commands (sandbox_terminal / agent terminal) and "
                    "read files (sandbox_read_file)."
                ),
                action_type=SandboxCreateAction,
                observation_type=SandboxCreateObservation,
                executor=SandboxCreateExecutor(
                    cluster=params.get("cluster"),
                    env=params.get("env"),
                    current_user=params.get("current_user"),
                    headers=params.get("headers", {}),
                    default_image=params.get("default_image"),
                ),
                annotations=ToolAnnotations(
                    title="Sandbox Create",
                    readOnlyHint=False,
                    destructiveHint=False,
                    idempotentHint=False,
                    openWorldHint=True,
                ),
            )
        ]


class SandboxDeleteTool(ToolDefinition[SandboxDeleteAction, SandboxDeleteObservation]):
    """Delete a sandbox."""

    @classmethod
    def create(
        cls,
        conv_state: Any = None,  # noqa: ARG003
        **params: Any,
    ) -> Sequence[Self]:
        return [
            cls(
                description=(
                    "Permanently delete a Pyromind sandbox and release its resources."
                ),
                action_type=SandboxDeleteAction,
                observation_type=SandboxDeleteObservation,
                executor=SandboxDeleteExecutor(
                    cluster=params.get("cluster"),
                    env=params.get("env"),
                    current_user=params.get("current_user"),
                    headers=params.get("headers", {}),
                ),
                annotations=ToolAnnotations(
                    title="Sandbox Delete",
                    readOnlyHint=False,
                    destructiveHint=True,
                    idempotentHint=False,
                    openWorldHint=True,
                ),
            )
        ]


class SandboxReadFileTool(
    ToolDefinition[SandboxReadFileAction, SandboxReadFileObservation]
):
    """Read a file (custom sandbox) as text or base64."""

    @classmethod
    def create(
        cls,
        conv_state: Any = None,  # noqa: ARG003
        **params: Any,
    ) -> Sequence[Self]:
        return [
            cls(
                description=(
                    "Read a file from a custom (headless) Pyromind sandbox. "
                    "Text files are returned as utf-8, binary files as "
                    "base64; very large files are truncated."
                ),
                action_type=SandboxReadFileAction,
                observation_type=SandboxReadFileObservation,
                executor=SandboxReadFileExecutor(
                    cluster=params.get("cluster"),
                    env=params.get("env"),
                    current_user=params.get("current_user"),
                    headers=params.get("headers", {}),
                ),
                annotations=ToolAnnotations(
                    title="Sandbox read file",
                    readOnlyHint=True,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=True,
                ),
            )
        ]


class SandboxWriteFileTool(
    ToolDefinition[SandboxWriteFileAction, SandboxWriteFileObservation]
):
    """Write a file into a custom sandbox."""

    @classmethod
    def create(
        cls,
        conv_state: Any = None,  # noqa: ARG003
        **params: Any,
    ) -> Sequence[Self]:
        return [
            cls(
                description=(
                    "Write a file into a custom (headless) Pyromind sandbox. "
                    "The content is written as UTF-8 text; parent directories "
                    "are created automatically."
                ),
                action_type=SandboxWriteFileAction,
                observation_type=SandboxWriteFileObservation,
                executor=SandboxWriteFileExecutor(
                    cluster=params.get("cluster"),
                    env=params.get("env"),
                    current_user=params.get("current_user"),
                    headers=params.get("headers", {}),
                ),
                annotations=ToolAnnotations(
                    title="Sandbox write file",
                    readOnlyHint=False,
                    destructiveHint=False,
                    idempotentHint=False,
                    openWorldHint=True,
                ),
            )
        ]


class SandboxDeleteFileTool(
    ToolDefinition[SandboxDeleteFileAction, SandboxDeleteFileObservation]
):
    """Delete a file or directory from a custom sandbox."""

    @classmethod
    def create(
        cls,
        conv_state: Any = None,  # noqa: ARG003
        **params: Any,
    ) -> Sequence[Self]:
        return [
            cls(
                description=(
                    "Delete a file or directory from a custom (headless) "
                    "Pyromind sandbox. Use recursive=True for non-empty "
                    "directories."
                ),
                action_type=SandboxDeleteFileAction,
                observation_type=SandboxDeleteFileObservation,
                executor=SandboxDeleteFileExecutor(
                    cluster=params.get("cluster"),
                    env=params.get("env"),
                    current_user=params.get("current_user"),
                    headers=params.get("headers", {}),
                ),
                annotations=ToolAnnotations(
                    title="Sandbox delete file",
                    readOnlyHint=False,
                    destructiveHint=True,
                    idempotentHint=False,
                    openWorldHint=True,
                ),
            )
        ]


class SandboxTerminalTool(
    ToolDefinition[SandboxTerminalAction, SandboxTerminalObservation]
):
    """Run one command in a sandbox over its terminal TTY WebSocket."""

    @classmethod
    def create(
        cls,
        conv_state: Any = None,  # noqa: ARG003
        **params: Any,
    ) -> Sequence[Self]:
        return [
            cls(
                description=(
                    "Run one shell command inside a running Pyromind sandbox "
                    "through its terminal WebSocket (the same TTY bridge the "
                    "'pyromind terminal' CLI uses). Runs in a fresh shell, "
                    "returns the combined output and exit code."
                ),
                action_type=SandboxTerminalAction,
                observation_type=SandboxTerminalObservation,
                executor=SandboxTerminalExecutor(
                    cluster=params.get("cluster"),
                    env=params.get("env"),
                    current_user=params.get("current_user"),
                    headers=params.get("headers", {}),
                ),
                annotations=ToolAnnotations(
                    title="Sandbox terminal command",
                    readOnlyHint=False,
                    destructiveHint=False,
                    idempotentHint=False,
                    openWorldHint=True,
                ),
            )
        ]


register_tool(SandboxCreateTool.name, SandboxCreateTool)
register_tool(SandboxDeleteTool.name, SandboxDeleteTool)
register_tool(SandboxReadFileTool.name, SandboxReadFileTool)
register_tool(SandboxTerminalTool.name, SandboxTerminalTool)
register_tool(SandboxWriteFileTool.name, SandboxWriteFileTool)
register_tool(SandboxDeleteFileTool.name, SandboxDeleteFileTool)
