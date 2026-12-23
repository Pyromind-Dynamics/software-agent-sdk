"""Private streaming RPC between one Pi runner and its Agent sandbox."""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness_adapter.pi_adapter.agent_command import command_directory
from harness_adapter.pi_adapter.agent_sandbox import AgentSandboxExecutionManager
from harness_adapter.pi_adapter.agent_workspace import (
    AgentCommandRejected,
    AgentCommandTimeout,
    AgentConnectionLost,
)
from harness_adapter.pi_adapter.business_tool_host import ToolExecutionContext
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.protocol import SandboxEndpointError
from harness_adapter.pi_adapter.runner import PiRunnerProcess


logger = logging.getLogger(__name__)


class _CommandError(SandboxEndpointError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"Agent sandbox command failed ({code})")


class _Command(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)

    sandbox_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    execution_id: str = Field(min_length=1, max_length=64)
    command: str = Field(repr=False)
    cwd: str
    env: dict[str, str] = Field(repr=False)
    timeout: int = Field(ge=1, le=3600)
    track: bool = False


class AgentSandboxCalls:
    def __init__(self) -> None:
        self._calls: dict[str, asyncio.Task[int]] = {}

    def cancel(self, params: dict[str, Any]) -> dict[str, bool]:
        execution_id = params.get("execution_id")
        if not isinstance(execution_id, str):
            raise ValueError("Invalid sandbox execution ID")
        task = self._calls.get(execution_id)
        return {"cancelled": task is not None and task.cancel()}

    async def execute(
        self,
        manager: AgentSandboxExecutionManager,
        context: ToolExecutionContext,
        files: PiSessionFiles,
        runner: PiRunnerProcess,
        params: dict[str, Any],
    ) -> dict[str, int | str]:
        try:
            request = _Command.model_validate(params)
            key = request.execution_id
            UUID(key)
        except (ValidationError, ValueError):
            raise ValueError("Invalid sandbox command request") from None

        def log_failure(code: str, detail: dict[str, str | int] | None = None) -> None:
            logger.warning(
                "agent_sandbox.command_failed sandbox_id=%s conversation_id=%s "
                "execution_id=%s code=%s timeout_s=%d diagnostic=%s",
                request.sandbox_id,
                context.conversation_id,
                key,
                code,
                request.timeout,
                detail,
            )

        async def output(data: bytes) -> None:
            for offset in range(0, len(data), 256 * 1024):
                part = data[offset : offset + 256 * 1024]
                await runner.request(
                    "sandbox.output",
                    {
                        "execution_id": key,
                        "data": base64.b64encode(part).decode("ascii"),
                    },
                )

        async def run() -> int:
            try:
                workspace = await manager.workspace(context, files)
            except Exception:
                raise _CommandError("preparation_failed") from None
            if workspace.sandbox_id != request.sandbox_id:
                raise _CommandError("stale_sandbox_endpoint")
            try:
                if request.track:
                    return await workspace.execute_tracked(
                        request.command,
                        request.cwd,
                        request.env,
                        request.timeout,
                        output,
                        command_directory(workspace.working_dir, str(UUID(key))),
                    )
                return await workspace.execute_stream(
                    request.command, request.cwd, request.env, request.timeout, output
                )
            except (AgentCommandTimeout, AgentConnectionLost):
                raise
            except TimeoutError:
                raise _CommandError("execution_timeout") from None
            except Exception:
                raise _CommandError("execution_unconfirmed") from None

        if key in self._calls:
            raise ValueError("Duplicate sandbox execution ID")
        task = asyncio.create_task(run())
        self._calls[key] = task
        try:
            return {"exit_code": await task}
        except _CommandError as error:
            log_failure(error.code)
            raise
        except (AgentConnectionLost, AgentCommandTimeout) as error:
            detail: dict[str, int | str] = {}
            if isinstance(error, AgentCommandTimeout):
                code = "execution_timeout"
            else:
                code = (
                    "preparation_failed"
                    if isinstance(error, AgentCommandRejected)
                    else "connection_lost"
                )
                if error.diagnostic:
                    detail.update(error.diagnostic)
            if error.status:
                detail.update(pid=error.status.pid, progress=error.status.summary())
            log_failure(code, detail)
            if not detail and isinstance(error, AgentConnectionLost):
                raise _CommandError(code) from None
            return {"error_code": code, **detail}
        except asyncio.CancelledError:
            log_failure("cancelled")
            if (caller := asyncio.current_task()) and caller.cancelling():
                raise
            raise RuntimeError("Agent sandbox command cancelled") from None
        finally:
            self._calls.pop(key, None)
