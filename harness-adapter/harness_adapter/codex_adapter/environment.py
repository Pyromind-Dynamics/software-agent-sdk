from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from pydantic import SecretStr

from harness_adapter.codex_adapter.rpc import CodexRpcClient, CodexRpcError, RpcObject


@dataclass(frozen=True, slots=True)
class CodexEnvironment:
    """A trusted execution binding supplied by the platform resource manager."""

    environment_id: str
    cwd: str
    exec_server_url: str
    bearer_token: SecretStr = field(repr=False)

    def __post_init__(self) -> None:
        endpoint = urlsplit(self.exec_server_url)
        if (
            endpoint.scheme not in {"ws", "wss"}
            or not endpoint.hostname
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError(
                "Execution endpoint must be a credential-free WebSocket URL"
            )
        if endpoint.scheme == "ws" and endpoint.hostname not in {
            "127.0.0.1",
            "::1",
            "localhost",
        }:
            raise ValueError("Remote execution requires TLS or a local secure tunnel")
        root = PurePosixPath(self.cwd)
        if not root.is_absolute() or ".." in root.parts:
            raise ValueError("Execution cwd must be an absolute sandbox path")
        if not self.environment_id or not self.bearer_token.get_secret_value():
            raise ValueError("Execution binding requires identity and authentication")

    async def connect(self, rpc: CodexRpcClient) -> None:
        await rpc.request(
            "environment/add",
            {
                "environmentId": self.environment_id,
                "execServerUrl": self.exec_server_url,
                "authBearerToken": self.bearer_token.get_secret_value(),
            },
        )
        for attempt in range(3):
            try:
                await rpc.request(
                    "environment/info", {"environmentId": self.environment_id}
                )
                result = await rpc.request(
                    "environment/status", {"environmentId": self.environment_id}
                )
                if result.get("status") == "ready":
                    return
            except CodexRpcError:
                if attempt == 2:
                    raise
            if attempt != 2:
                await asyncio.sleep(0.25 * (2**attempt))
        raise CodexRpcError("Remote execution environment is not ready")

    def selection(self) -> RpcObject:
        return {
            "environmentId": self.environment_id,
            "cwd": self.cwd,
            "runtimeWorkspaceRoots": [self.cwd],
        }
