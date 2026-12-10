from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol

from harness_adapter.codex_adapter.environment import CodexEnvironment
from harness_adapter.codex_adapter.product_tools import PreparedReview
from harness_adapter.codex_adapter.rpc import RpcObject
from pyromind_common.sdk.workspace.base import BaseWorkspace
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.ports.harness import ExternalTaskNotification, SessionSpec


@dataclass(frozen=True, slots=True)
class PreparedExecution:
    environment: CodexEnvironment
    workspace: BaseWorkspace
    tools: tuple[RpcObject, ...]
    instructions: str = ""
    environment_variables: dict[str, str] = field(default_factory=dict)
    sandbox_policy: RpcObject | None = None
    before_turn: Callable[[RequestContext], Awaitable[None]] | None = None
    refresh_context: Callable[[RequestContext], None] | None = None
    external_task: (
        Callable[[ExternalTaskNotification, RequestContext], Awaitable[None]] | None
    ) = None


class ExecutionServices(Protocol):
    """Platform operations shared by the native agent and product tool callbacks."""

    async def prepare(
        self, spec: SessionSpec, context: RequestContext
    ) -> PreparedExecution: ...

    async def execute_tool(
        self,
        spec: SessionSpec,
        context: RequestContext,
        name: str,
        arguments: RpcObject,
        operation_id: str,
    ) -> RpcObject | PreparedReview: ...

    async def release(
        self, spec: SessionSpec, context: RequestContext, *, pause: bool = True
    ) -> None: ...

    async def purge(self, spec: SessionSpec, context: RequestContext) -> None: ...
