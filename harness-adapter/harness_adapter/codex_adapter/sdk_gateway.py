from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import parse_qs, urlsplit

from pydantic import BaseModel, Field, JsonValue, TypeAdapter
from pyromind_sdk.client.models import TrainingTaskCreateRequest, TrainingTaskResponse

from harness_adapter.codex_adapter.sdk_credentials import requires_wandb_credential
from harness_adapter.codex_adapter.sdk_tunnel import SDKHandler, SDKReply, SDKRequest
from harness_adapter.submission_ledger import (
    SubmissionLedger,
    SubmissionOwner,
    SubmissionReceipt,
    SubmissionRejected,
    SubmissionUncertain,
)
from pyromind_common.sdk.utils.redact import (
    is_secret_key,
    redact_text_secrets,
    sanitize_dict,
)
from pyromind_common.tools.utils.platform_env import platform_cluster_route
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.task_correlation import (
    TaskCorrelation,
    parse_task_correlation,
)


type SDKContextProvider = Callable[[], Awaitable[dict[str, str]]]
type SubmissionGuard = Callable[[JsonObject, TaskCorrelation], Awaitable[None]]
type ReceiptRecorder = Callable[
    [JsonObject, SubmissionReceipt, TaskCorrelation], Awaitable[None]
]


class _Execution(BaseModel):
    project_id: str
    task_id: str
    attempt: int = Field(ge=1)
    out_ids: dict[str, str]
    is_current_turn: bool = False
    platform_task_ids: tuple[str, ...] = ()
    blocked_by: tuple[str, ...] = ()
    waiting_for: tuple[str, ...] = ()


class _Association(BaseModel):
    task_id: str


class PlatformSDKGateway:
    """Authorize SDK operations before adding trusted platform credentials."""

    def __init__(
        self,
        *,
        owner: SubmissionOwner,
        ledger: SubmissionLedger,
        context_provider: SDKContextProvider,
        forward: SDKHandler,
        guard_submission: SubmissionGuard,
        record_receipt: ReceiptRecorder,
    ) -> None:
        self._owner = owner
        self._ledger = ledger
        self._context = context_provider
        self._forward = forward
        self._guard = guard_submission
        self._record = record_receipt
        self._submit_lock = asyncio.Lock()

    async def handle(self, request: SDKRequest) -> SDKReply:
        if platform_cluster_route(request.cluster) != self._owner.cluster:
            raise PermissionError("SDK cluster differs from the conversation")
        path, query = self._target(request.path)
        if request.method == "GET" and path == "/__context" and not query:
            if request.body is not None:
                raise ValueError("SDK context does not accept a body")
            environment = await self._context()
            public = {
                name: environment.get(name, default)
                for name, default in (
                    ("PYROMIND_TASK_CONTEXTS", "{}"),
                    ("PYROMIND_PROJECT_EXECUTIONS", "[]"),
                    ("PYROMIND_TASK_ASSOCIATIONS", "[]"),
                )
            }
            return SDKReply(
                200,
                TypeAdapter(JsonObject).validate_python(
                    {"success": True, "data": public}
                ),
            )
        if request.method == "POST" and path == "/studio/tasks" and not query:
            return await self._submit(request)
        environment = await self._context()
        executions = TypeAdapter(list[_Execution]).validate_json(
            environment.get("PYROMIND_PROJECT_EXECUTIONS", "[]")
        )
        associations = TypeAdapter(list[_Association]).validate_json(
            environment.get("PYROMIND_TASK_ASSOCIATIONS", "[]")
        )
        if request.method != "GET" or request.body is not None:
            raise PermissionError("SDK operation is not authorized")
        if path == "/nodes" and set(query) <= {"names", "category"}:
            reply = await self._forward(request)
            if reply.status == 200:
                return SDKReply(reply.status, self._node_metadata(reply.body))
            return self._public(reply)
        task_ids = {
            *(item.task_id for item in associations),
            *(task for item in executions for task in item.platform_task_ids),
            *(item.task_id for item in await asyncio.to_thread(self._ledger.receipts)),
        }
        if path == "/studio/tasks" and not query:
            reply = await self._forward(request)
            if reply.status != 200:
                return self._public(reply)
            data = self._data(reply)
            rows = data.get("tasks", []) if isinstance(data, dict) else data
            if not isinstance(rows, list):
                raise ValueError("Platform returned an invalid task list")
            visible: list[JsonValue] = [
                self._task(row)
                for row in rows
                if isinstance(row, dict) and str(row.get("task_id")) in task_ids
            ]
            return SDKReply(200, {"success": True, "data": {"tasks": visible}})
        match = re.fullmatch(
            r"/studio/tasks/([A-Za-z0-9_-]+)"
            r"(?:/nodes/[A-Za-z0-9_-]+/(output|logs/scroll))?",
            path,
        )
        if match is None or match[1] not in task_ids:
            raise PermissionError("SDK resource is outside the conversation")
        if match[2] == "logs/scroll":
            if set(query) - {"timestamp", "expect_count"}:
                raise PermissionError("Unsupported SDK log parameters")
            count = query.get("expect_count", ["500"])
            if len(count) != 1 or not 1 <= int(count[0]) <= 5000:
                raise ValueError("SDK log count is outside its limit")
        elif query:
            raise PermissionError("Unsupported SDK resource parameters")
        reply = await self._forward(request)
        if match[2] is None and reply.status == 200:
            return SDKReply(
                200, {"success": True, "data": self._task(self._data(reply))}
            )
        return self._public(reply)

    async def _submit(self, request: SDKRequest) -> SDKReply:
        body = TrainingTaskCreateRequest.model_validate(request.body)
        payload = TypeAdapter(JsonObject).validate_python(body.model_dump(mode="json"))
        requires_wandb_credential(payload)
        correlation = parse_task_correlation(body.out_id)
        if (
            correlation is None
            or correlation.conversation_id != self._owner.conversation_id
            or platform_cluster_route(correlation.cluster) != self._owner.cluster
            or correlation.type != "main"
        ):
            raise PermissionError("Submission identity is outside this authorization")

        async def create(data: JsonObject) -> SubmissionReceipt:
            reply = await self._forward(request.model_copy(update={"body": data}))
            if reply.status in {400, 401, 403, 404, 422}:
                raise SubmissionRejected(reply.status)
            if reply.status not in {200, 201, 202}:
                raise SubmissionUncertain("Platform did not return a create receipt")
            return SubmissionReceipt.model_validate(self._data(reply))

        async with self._submit_lock:
            environment = await self._context()
            authorized = set(
                TypeAdapter(dict[str, str])
                .validate_json(environment.get("PYROMIND_TASK_CONTEXTS", "{}"))
                .values()
            )
            executions = TypeAdapter(list[_Execution]).validate_json(
                environment.get("PYROMIND_PROJECT_EXECUTIONS", "[]")
            )
            if executions:
                authorized.clear()
            for execution in executions:
                if (
                    execution.is_current_turn
                    and not execution.blocked_by
                    and not execution.waiting_for
                ):
                    authorized.update(execution.out_ids.values())
            associations = TypeAdapter(list[_Association]).validate_json(
                environment.get("PYROMIND_TASK_ASSOCIATIONS", "[]")
            )
            associated = {item.task_id for item in associations}
            receipt = await asyncio.to_thread(self._ledger.receipt_for, body.out_id)
            if body.out_id not in authorized:
                if receipt is None or receipt.task_id not in associated:
                    raise PermissionError(
                        "Submission identity is outside this authorization"
                    )
                reference = correlation.execution
                if reference is not None and not any(
                    (entry.project_id, entry.task_id, entry.attempt)
                    == (reference.project_id, reference.task_id, reference.attempt)
                    and receipt.task_id in entry.platform_task_ids
                    for entry in executions
                ):
                    raise PermissionError("Historical task attempts cannot be rebound")
                authorized.add(body.out_id)
            associated.update(
                task for entry in executions for task in entry.platform_task_ids
            )
            for saved in await asyncio.to_thread(self._ledger.receipts):
                if saved.task_id not in associated and saved != receipt:
                    raise SubmissionUncertain(
                        "Recover the earlier accepted receipt first"
                    )
            await self._guard(payload, correlation)
            receipt = await self._ledger.submit(
                payload, authorized_out_ids=authorized, create=create
            )
            await self._record(payload, receipt, correlation)
        return SDKReply(200, {"success": True, "data": receipt.model_dump(mode="json")})

    @staticmethod
    def _target(value: str) -> tuple[str, dict[str, list[str]]]:
        target = urlsplit(value)
        if (
            target.scheme
            or target.netloc
            or target.fragment
            or not target.path.startswith("/")
            or "%" in target.path
            or "//" in target.path
            or any(part in {".", ".."} for part in target.path.split("/"))
        ):
            raise PermissionError("SDK target must be an authorized platform path")
        return target.path, parse_qs(target.query, keep_blank_values=True)

    @staticmethod
    def _data(reply: SDKReply) -> Any:
        if not isinstance(reply.body, dict) or reply.body.get("success") is not True:
            raise ValueError("Platform returned an invalid SDK envelope")
        return reply.body.get("data")

    @staticmethod
    def _task(value: Any) -> JsonObject:
        task = TrainingTaskResponse.model_validate(value)
        return TypeAdapter(JsonObject).validate_python(task.model_dump(mode="json"))

    @staticmethod
    def _node_metadata(value: JsonValue) -> JsonValue:
        if isinstance(value, list):
            return [PlatformSDKGateway._node_metadata(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {
            key: PlatformSDKGateway._node_metadata(item) for key, item in value.items()
        }
        inputs = result.get("input")
        if isinstance(inputs, dict):
            for group in inputs.values():
                if not isinstance(group, dict):
                    continue
                for name, specification in group.items():
                    if (
                        is_secret_key(name)
                        and isinstance(specification, list)
                        and len(specification) == 2
                        and isinstance(options := specification[1], dict)
                        and isinstance(options.get("default"), str)
                    ):
                        # Schema names and numeric token limits are not secrets.
                        options.pop("default")
        return result

    @staticmethod
    def _public_content(value: JsonValue) -> JsonValue:
        if isinstance(value, dict):
            return sanitize_dict(
                {
                    key: PlatformSDKGateway._public_content(item)
                    for key, item in value.items()
                }
            )
        if isinstance(value, list):
            return [PlatformSDKGateway._public_content(item) for item in value]
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except ValueError:
                return redact_text_secrets(value)
            if isinstance(parsed, (dict, list)):
                return json.dumps(PlatformSDKGateway._public_content(parsed))
            return redact_text_secrets(value)
        return value

    @staticmethod
    def _public(reply: SDKReply) -> SDKReply:
        if not 200 <= reply.status < 300:
            return SDKReply(
                reply.status, {"error": "Platform rejected this SDK operation"}
            )
        return SDKReply(reply.status, PlatformSDKGateway._public_content(reply.body))
