from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pyromind_common.platform.auth import (
    CurrentLoginUser,
    get_current_login_user_from_token,
    parse_auth_token_from_cookie_header,
)
from pyromind_common.sdk.conversation.secret_registry import SecretRegistry
from pyromind_common.sdk.workspace.base import BaseWorkspace
from pyromind_common.tools.utils.platform_env import platform_cluster_route
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ExecutionResource
from pyromind_runtime.ports.harness import ResourceReporter


def current_user_from_context(context: RequestContext) -> CurrentLoginUser | None:
    """Build a request-scoped tool identity with its Cookie and cluster route."""
    token = parse_auth_token_from_cookie_header(context.cookie)
    current_user = get_current_login_user_from_token(token)
    if current_user is not None:
        return current_user.model_copy(
            update={"cookie": context.cookie, "x_cluster": context.x_cluster}
        )
    try:
        user_id = int(context.user_id)
    except ValueError:
        return None
    return CurrentLoginUser(
        username=f"debug-user-{user_id}",
        email=f"debug-user-{user_id}@example.test",
        user_id=user_id,
        group_id=0,
        cookie=context.cookie,
        x_cluster=context.x_cluster,
    )


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    conversation_id: str
    workspace_root: Path
    request_context: RequestContext
    model_configuration: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)
    workspace: BaseWorkspace | None = None
    evaluation_reward: JsonObject | None = None
    sdk_submissions_enabled: bool = False
    sdk_secrets: SecretRegistry | None = None
    resource_scope: str | None = None
    resource_reporter: ResourceReporter | None = None

    async def record_resource(self, kind: str, resource_id: str) -> None:
        if self.resource_scope and self.resource_reporter:
            await self.resource_reporter(
                self.resource_scope,
                self.conversation_id,
                self.request_context,
                ExecutionResource(
                    kind=kind,
                    resource_id=resource_id,
                    cluster=platform_cluster_route(self.request_context.x_cluster),
                ),
            )
