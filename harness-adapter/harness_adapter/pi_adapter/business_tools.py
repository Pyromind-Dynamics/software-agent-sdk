from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from threading import Lock
from types import SimpleNamespace
from typing import Any, cast

from pyromind_sdk.client.workflow import DslConverter

from harness_adapter.workflow_validation import (
    RESOURCE_TOOL_DESCRIPTION,
    ResourceValidatedWorkflowDslExecutor,
)
from pyromind_common.sdk.conversation.secret_registry import SecretRegistry
from pyromind_common.sdk.workspace.base import BaseWorkspace
from pyromind_common.tools.utils.platform_env import platform_cluster_route
from pyromind_common.tools.workflow.validate_workflow_dsl import (
    ValidateWorkflowDslAction,
    ValidateWorkflowDslObservation,
    ValidateWorkflowDslTool,
)
from pyromind_runtime.application.reward_workflows import (
    training_workflow,
    validate_reward_workflow,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.reward_bundle import RewardBundle


def validation_tool_spec() -> dict[str, Any]:
    tool = ValidateWorkflowDslTool.create()[0]
    definition = tool.to_mcp_tool()
    schema = definition["inputSchema"]
    if not isinstance(schema, dict):
        raise TypeError("validate_workflow_dsl schema must be an object")
    return {
        "name": tool.name,
        "description": RESOURCE_TOOL_DESCRIPTION,
        "input_schema": schema,
    }


type ProjectRewardReader = Callable[
    [str, RequestContext], Awaitable[RewardBundle | None]
]


class RewardChecks:
    """Keep only digests of successful pure checks, never graphs or credentials."""

    def __init__(self) -> None:
        self._ok: OrderedDict[bytes, None] = OrderedDict()
        self._lock = Lock()

    def check(self, scope: str, dsl: str, name: str, reward: RewardBundle) -> bool:
        key = hashlib.sha256(
            json.dumps(
                [scope, name, dsl, reward.model_dump(mode="json")], sort_keys=True
            ).encode()
        ).digest()
        with self._lock:
            if key in self._ok:
                self._ok.move_to_end(key)
                return True
        workflow = DslConverter().from_python(dsl, name=name)
        if training_workflow(workflow):
            validate_reward_workflow(workflow, reward)
        with self._lock:
            self._ok[key] = None
            if len(self._ok) > 128:
                self._ok.popitem(last=False)
        return False


async def execute_validation_tool(
    workspace: BaseWorkspace,
    arguments: dict[str, Any],
    context: RequestContext,
    reward: RewardBundle | None = None,
    checks: RewardChecks | None = None,
    conversation_id: str = "",
) -> dict[str, Any]:
    action = ValidateWorkflowDslAction.model_validate(arguments)
    headers = {
        name: value
        for name, value in (
            ("cookie", context.cookie),
            ("authorization", context.authorization),
            ("x-cluster", platform_cluster_route(context.x_cluster)),
            ("accept-language", context.accept_language),
        )
        if value
    }
    if context.platform_access_key and not (context.cookie or context.authorization):
        key = context.platform_access_key.get_secret_value()
        headers["authorization"] = f"Bearer {key}"
    executor = ResourceValidatedWorkflowDslExecutor(headers=headers)
    conversation = SimpleNamespace(
        workspace=workspace,
        state=SimpleNamespace(agent_state={}, secret_registry=SecretRegistry()),
    )

    cached = False
    timings: dict[str, int] = {}

    def validate():
        nonlocal cached
        started = time.monotonic()
        if reward is not None:
            try:
                dsl = executor._resolve_dsl(action, cast(Any, conversation))
                scope = json.dumps(
                    [
                        conversation_id,
                        context.user_id,
                        context.profile_id,
                        context.x_cluster,
                    ]
                )
                cached = (checks or RewardChecks()).check(
                    scope, dsl, action.name, reward
                )
                action_to_validate = ValidateWorkflowDslAction(
                    dsl=dsl, name=action.name, test_mode=action.test_mode
                )
            except (SyntaxError, ValueError) as exc:
                return ValidateWorkflowDslObservation.from_text(
                    text=str(exc), is_error=True, valid=False
                )
        else:
            action_to_validate = action
        prepared = time.monotonic()
        timings["reward_check"] = round((prepared - started) * 1000)
        result = executor(action_to_validate, cast(Any, conversation))
        timings.update(executor.timings_ms)
        timings["validation"] = round((time.monotonic() - prepared) * 1000)
        return result

    observation = await asyncio.to_thread(validate)
    content = [block.model_dump(mode="json") for block in observation.to_llm_content]
    details = observation.model_dump(
        mode="json",
        exclude={"content", "is_error"},
    )
    details.update(timings_ms=timings, reward_check_hit=cached)
    return {
        "is_error": observation.is_error,
        "content": content,
        "details": details,
    }
