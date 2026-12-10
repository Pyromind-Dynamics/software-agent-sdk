from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from uuid import uuid4

from harness_adapter.codex_adapter.rpc import RpcObject
from harness_adapter.submission_ledger import SubmissionReceipt
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.graph_repair import (
    GRAPH_REPAIR_PROPOSAL,
    GraphRepairRequest,
)
from pyromind_runtime.domain.preparation import (
    PREPARATION_REVIEW_TOOLS,
    PREPARATION_TOOLS,
)
from pyromind_runtime.domain.task_correlation import TaskCorrelation
from pyromind_runtime.domain.user_input import PreparedUserInput, UserInputRequest
from pyromind_runtime.ports.harness import SessionSpec


type PreparationCall = Callable[
    [str, str, JsonObject, RequestContext], Awaitable[JsonObject]
]
type RevisionReader = Callable[[str, RequestContext], Awaitable[int]]
type ReviewCall = Callable[
    [str, str, JsonObject, str, RequestContext], Awaitable[PreparedUserInput]
]
type SDKContextReader = Callable[[str, RequestContext], Awaitable[dict[str, str]]]
type PlanSubmission = Callable[..., Awaitable[str | None]]
type ReceiptRecorder = Callable[
    [str, SubmissionReceipt, TaskCorrelation, RequestContext], Awaitable[None]
]
type GraphRepairCall = Callable[
    [str, JsonObject, RequestContext], Awaitable[JsonObject]
]


@dataclass(slots=True)
class ProductHooks:
    preparation: PreparationCall | None = None
    revision: RevisionReader | None = None
    review: ReviewCall | None = None
    sdk_context: SDKContextReader | None = None
    plan_submission: PlanSubmission | None = None
    record_receipt: ReceiptRecorder | None = None
    graph_repair: GraphRepairCall | None = None


@dataclass(frozen=True, slots=True)
class PreparedReview:
    request_id: str
    review: PreparedUserInput


class ProductTools:
    def __init__(self, hooks: ProductHooks) -> None:
        self.hooks = hooks

    def definitions(self, spec: SessionSpec) -> list[RpcObject]:
        definitions: list[RpcObject] = []
        if self.hooks.preparation is not None:
            definitions.extend(
                {
                    "name": name,
                    "description": (
                        "Submit the complete workflow plan for user review. "
                        "The user confirms it in the workbench before execution. "
                        "Runtime manages review revisions."
                    ),
                    "inputSchema": model.model_json_schema(),
                }
                for name, model in PREPARATION_TOOLS.items()
            )
        if self.hooks.review is not None and spec.user_input_enabled:
            definitions.extend(
                {
                    "name": name,
                    "description": (model.__doc__ or "").strip(),
                    "inputSchema": model.model_json_schema(),
                }
                for name, model in PREPARATION_REVIEW_TOOLS.items()
            )
        if self.hooks.graph_repair is not None:
            definitions.append(
                {
                    "name": GRAPH_REPAIR_PROPOSAL,
                    "description": (GraphRepairRequest.__doc__ or "").strip(),
                    "inputSchema": GraphRepairRequest.model_json_schema(),
                }
            )
        if spec.user_input_enabled:
            definitions.append(
                {
                    "name": "ask_user",
                    "description": "Ask up to three questions for a user decision.",
                    "inputSchema": UserInputRequest.tool_json_schema(),
                }
            )
        return definitions

    async def turn_context(
        self, spec: SessionSpec, context: RequestContext
    ) -> RequestContext:
        if (
            self.hooks.revision is not None
            and spec.tool_allowlist is not None
            and "set_preparation_plan" in spec.tool_allowlist
        ):
            revision = await self.hooks.revision(spec.conversation_id, context)
            return replace(context, preparation_revision=revision)
        return context

    async def execute(
        self,
        spec: SessionSpec,
        context: RequestContext,
        name: str,
        arguments: JsonObject,
    ) -> RpcObject | PreparedReview | None:
        if spec.tool_allowlist is not None and name not in spec.tool_allowlist:
            raise PermissionError("Product tool is outside the session policy")
        if name in PREPARATION_TOOLS:
            callback = self.hooks.preparation
            if callback is None or context.preparation_revision is None:
                raise PermissionError("Preparation requires a current model revision")
            return _result(
                await callback(spec.conversation_id, name, arguments, context)
            )
        if name in PREPARATION_REVIEW_TOOLS:
            callback = self.hooks.review
            if callback is None or not spec.user_input_enabled:
                raise PermissionError("Prepared review is disabled")
            request_id = uuid4().hex
            review = await callback(
                spec.conversation_id, name, arguments, request_id, context
            )
            return PreparedReview(request_id, review)
        if name == GRAPH_REPAIR_PROPOSAL:
            callback = self.hooks.graph_repair
            if callback is None:
                raise PermissionError("Graph repair is disabled")
            result = await callback(spec.conversation_id, arguments, context)
            return _result(result, is_error=result.get("status") == "invalid")
        return None


def _result(value: JsonObject, *, is_error: bool = False) -> RpcObject:
    return {
        "details": value,
        "is_error": is_error,
        "content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}],
    }
