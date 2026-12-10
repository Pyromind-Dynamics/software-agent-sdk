from __future__ import annotations

import asyncio
from collections.abc import Callable
from uuid import uuid4

from harness_adapter.codex_adapter.events import CodexEvents
from harness_adapter.codex_adapter.rpc import RpcObject
from harness_adapter.codex_adapter.state import CodexSessionStore, SessionRecord
from pyromind_runtime.application.user_input_coordinator import validate_answers
from pyromind_runtime.domain.commands import (
    InputResponseCommand,
    PermissionResponseCommand,
)
from pyromind_runtime.domain.events import HarnessEvent
from pyromind_runtime.domain.user_input import PendingUserInput, UserInputRequest


class CodexInteractions:
    def __init__(
        self,
        record: SessionRecord,
        store: CodexSessionStore,
        events: CodexEvents,
        emit: Callable[[HarnessEvent], None],
    ) -> None:
        self._record = record
        self._store = store
        self._events = events
        self._emit = emit
        self._inputs: dict[str, asyncio.Future[RpcObject]] = {}
        self._permissions: dict[str, asyncio.Future[bool]] = {}

    async def ask(
        self,
        arguments: RpcObject,
        operation_id: str,
        *,
        prepared_request_id: str | None = None,
    ) -> RpcObject:
        if not self._record.spec.user_input_enabled:
            raise PermissionError("User input is disabled for this conversation")
        request = UserInputRequest.model_validate(arguments)
        if prepared_request_id is None and (
            len(request.questions) > 3
            or any(
                question.evidence
                or question.review_fields
                or question.submit_if_all
                or question.review_revision
                or question.overall_score is not None
                for question in request.questions
            )
        ):
            raise ValueError("Only ordinary questions are accepted by ask_user")
        request_id = prepared_request_id or uuid4().hex
        if request_id in self._record.pending_inputs:
            raise ValueError("Input request is already waiting")
        pending = PendingUserInput(
            request_id=request_id,
            run_id=self._record.active_run,
            operation_id=operation_id,
            **request.model_dump(),
        )
        future = asyncio.get_running_loop().create_future()
        self._inputs[request_id] = future
        self._record.pending_inputs[request_id] = pending
        self._store.save(self._record)
        self._emit(
            self._events.event(
                "input.requested",
                pending.model_dump(mode="json"),
                f"input:{request_id}:requested",
            )
        )
        try:
            return await future
        finally:
            self._inputs.pop(request_id, None)
            self._record.pending_inputs.pop(request_id, None)
            self._store.save(self._record)

    def answer(self, command: InputResponseCommand) -> None:
        pending = self._record.pending_inputs.get(command.request_id)
        future = self._inputs.get(command.request_id)
        if pending is None or future is None or future.done():
            raise ValueError("User input request is no longer waiting")
        validate_answers(pending, command)
        if command.status == "cancelled":
            self._record.automatic_turns_suspended = True
            self._store.save(self._record)
        future.set_result(
            {
                "status": command.status,
                "answers": [
                    answer.model_dump(mode="json") for answer in command.answers
                ],
            }
        )

    async def approve(self, operation_id: str) -> RpcObject:
        permission_id = uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self._permissions[permission_id] = future
        self._record.pending_permissions[permission_id] = operation_id
        self._store.save(self._record)
        self._emit(
            self._events.event(
                "permission.requested",
                {
                    "permission_id": permission_id,
                    "operation_ids": [operation_id],
                    "description": "Allow the requested execution permissions once",
                    "choices": ["allow_once", "deny"],
                },
                f"permission:{permission_id}:requested",
            )
        )
        allow = False
        try:
            allow = await future
            return {"decision": "accept" if allow else "decline"}
        finally:
            self._permissions.pop(permission_id, None)
            self._record.pending_permissions.pop(permission_id, None)
            self._store.save(self._record)
            self._emit(
                self._events.event(
                    "permission.resolved",
                    {
                        "permission_id": permission_id,
                        "decision": "allow_once" if allow else "deny",
                    },
                    f"permission:{permission_id}:resolved",
                )
            )

    def decide(self, command: PermissionResponseCommand) -> None:
        future = self._permissions.get(command.permission_id)
        if future is None or future.done():
            raise ValueError("Permission request is no longer waiting")
        future.set_result(command.decision == "allow_once")

    def cancel_pending(self) -> None:
        for request_id, future in self._inputs.items():
            if not future.done():
                self._record.automatic_turns_suspended = True
                future.set_result({"status": "interrupted", "answers": []})
                self._emit(
                    self._events.event(
                        "input.resolved",
                        {
                            "request_id": request_id,
                            "status": "interrupted",
                            "answers": [],
                        },
                        f"input:{request_id}:interrupted",
                    )
                )
        for future in self._permissions.values():
            if not future.done():
                future.set_result(False)
        self._store.save(self._record)

    def recover(self) -> None:
        for request_id in self._record.pending_inputs:
            self._emit(
                self._events.event(
                    "input.resolved",
                    {"request_id": request_id, "status": "interrupted", "answers": []},
                    f"input:{request_id}:interrupted",
                )
            )
        for permission_id in self._record.pending_permissions:
            self._emit(
                self._events.event(
                    "permission.resolved",
                    {"permission_id": permission_id, "decision": "deny"},
                    f"permission:{permission_id}:resolved",
                )
            )
        self._record.pending_inputs.clear()
        self._record.pending_permissions.clear()
        self._store.save(self._record)
