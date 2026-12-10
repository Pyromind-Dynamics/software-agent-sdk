from __future__ import annotations

import asyncio
import json
import logging
import traceback
from collections.abc import Callable
from typing import Any

import jsonschema

from harness_adapter.codex_adapter.events import CodexEvents
from harness_adapter.codex_adapter.execution import ExecutionServices, PreparedExecution
from harness_adapter.codex_adapter.interactions import CodexInteractions
from harness_adapter.codex_adapter.product_tools import PreparedReview
from harness_adapter.codex_adapter.rpc import CodexRpcClient, CodexRpcError, RpcObject
from harness_adapter.codex_adapter.settings import CodexSettings
from harness_adapter.codex_adapter.state import CodexSessionStore, SessionRecord
from pyromind_common.tools.utils.workspace_files import (
    WorkspaceFileNotFoundError,
    read_workspace_text,
)
from pyromind_runtime.domain.content import ContentBlock, ImageContent, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import HarnessEvent


type RpcFactory = Callable[..., CodexRpcClient]

logger = logging.getLogger(__name__)


class CodexThread:
    """One native thread and its authenticated product execution binding."""

    def __init__(
        self,
        *,
        record: SessionRecord,
        store: CodexSessionStore,
        settings: CodexSettings,
        services: ExecutionServices,
        context: RequestContext,
        rpc_factory: RpcFactory = CodexRpcClient,
        public_reply_marker: str | None = None,
    ) -> None:
        record.authorize(context)
        self.record = record
        self.store = store
        self.settings = settings
        self.services = services
        self.context = context
        self.execution: PreparedExecution | None = None
        self.events: asyncio.Queue[HarnessEvent | None] = asyncio.Queue(maxsize=4096)
        self.translator = CodexEvents(
            record.spec.conversation_id,
            record.thread_id or "",
            record.active_run,
            record.active_turn,
            public_marker=public_reply_marker,
            public_field=(
                "preparation_reply"
                if "set_preparation_plan" in (record.spec.tool_allowlist or ())
                else "project_reply"
            ),
        )
        self.lock = asyncio.Lock()
        self.interactions = CodexInteractions(
            record, store, self.translator, lambda event: self.events.put_nowait(event)
        )
        self.completion_waiters: dict[str, asyncio.Future[HarnessEvent]] = {}
        self.initialization: asyncio.Task[None] | None = None
        self.startup_failed = False
        self._closing = False
        self.rpc = rpc_factory(
            command=settings.command(),
            home=store.home,
            environment=settings.process_environment(store.home),
            request_handler=self._request,
            notification_handler=self._notification,
            exit_handler=self._disconnected,
            timeout=settings.request_timeout,
        )

    @property
    def ready(self) -> bool:
        return (
            self.initialization is not None
            and self.initialization.done()
            and not self.startup_failed
            and not self._closing
            and self.execution is not None
        )

    def begin_start(self) -> None:
        if self.initialization is None:
            self.initialization = asyncio.create_task(self._initialize())

    async def wait_started(self) -> None:
        self.begin_start()
        assert self.initialization is not None
        await asyncio.shield(self.initialization)
        if self.startup_failed:
            raise CodexRpcError("Execution initialization failed")

    async def _initialize(self) -> None:
        try:
            async with asyncio.timeout(self.settings.startup_timeout):
                await self.start()
        except Exception as error:
            logger.warning(
                "Codex initialization failed conversation_id=%s error=%s frames=%s",
                self.record.spec.conversation_id,
                type(error).__name__,
                [
                    (frame.name, frame.lineno)
                    for frame in traceback.extract_tb(error.__traceback__)
                ],
            )
            self.startup_failed = True
            self.events.put_nowait(
                self.translator.event(
                    "notice.raised",
                    {
                        "severity": "error",
                        "code": "execution_initialization_failed",
                        "message": "Execution initialization failed; retry attachment.",
                    },
                )
            )
            self.events.put_nowait(
                self.translator.event("status.changed", {"status": "error"})
            )

    async def start(self) -> None:
        self.interactions.recover()
        try:
            await self.settings.initialize(self.rpc)
            self.execution = await self.services.prepare(self.record.spec, self.context)
            await self.execution.environment.connect(self.rpc)
            common = {
                "model": self.settings.model,
                "modelProvider": "product",
                "cwd": self.execution.environment.cwd,
                "approvalPolicy": "on-request",
                "sandbox": "workspace-write",
                "developerInstructions": "\n\n".join(
                    part
                    for part in (
                        self.record.spec.product_instructions,
                        self.execution.instructions,
                    )
                    if part
                ),
                "config": {
                    "shell_environment_policy": {
                        "inherit": "none",
                        "set": self.execution.environment_variables,
                    }
                },
            }
            if self.record.thread_id:
                result = await self.rpc.request(
                    "thread/resume", {**common, "threadId": self.record.thread_id}
                )
                await self.rpc.request(
                    "thread/settings/update",
                    {
                        "threadId": self.record.thread_id,
                        "environments": [self.execution.environment.selection()],
                    },
                )
            else:
                result = await self.rpc.request(
                    "thread/start",
                    {
                        **common,
                        "allowProviderModelFallback": False,
                        "environments": [self.execution.environment.selection()],
                        "dynamicTools": list(self.execution.tools),
                        "selectedCapabilityRoots": [],
                    },
                )
            if (
                result.get("model") != self.settings.model
                or result.get("modelProvider") != "product"
            ):
                raise CodexRpcError(
                    "Codex did not select the configured model provider"
                )
            self.record.thread_id = result["thread"]["id"]
            self.translator.thread_id = str(self.record.thread_id)
            self.store.save(self.record)
            if self.record.pending_completion:
                self.events.put_nowait(self.record.pending_completion)
            if self.record.active_run:
                await self._recover(result["thread"])
            self.events.put_nowait(self.translator.event("history.synced", {}))
        except BaseException:
            await self.close()
            raise

    async def run(
        self,
        run_id: str,
        content: tuple[ContentBlock, ...],
        context: RequestContext,
        *,
        visible_input: bool = True,
    ) -> RpcObject:
        async with self.lock:
            self.record.authorize(context)
            self.context = context
            if run_id in {self.record.active_run, self.record.last_run}:
                if visible_input and run_id == self.record.last_run:
                    self._user_message(run_id, content)
                return {"accepted": True}
            if self.record.active_run:
                raise CodexRpcError("Conversation already has an unresolved turn")
            if self.record.pending_completion is not None:
                raise CodexRpcError(
                    "The previous turn is awaiting product finalization"
                )
            if not self.execution:
                raise CodexRpcError("Execution environment is not connected")
            if self.record.pending_inputs:
                raise CodexRpcError("Answer the pending user input first")
            if self.execution.before_turn is not None:
                await self.execution.before_turn(context)
            if self.record.automatic_turns_suspended:
                self.record.automatic_turns_suspended = False
                self.events.put_nowait(
                    self.translator.event(
                        "execution.policy.updated", {"automatic_turns_suspended": False}
                    )
                )
            self.record.active_run = run_id
            self.record.active_turn = None
            self.record.active_user_input = content if visible_input else None
            self.translator.run_id = run_id
            self.translator.turn_id = None
            self.store.save(self.record)
            result = await self.rpc.request(
                "turn/start",
                {
                    "threadId": self.record.thread_id,
                    "clientUserMessageId": run_id,
                    "input": _input(
                        (
                            (TextContent(text=self.record.pending_context),)
                            if self.record.pending_context
                            else ()
                        )
                        + content
                    ),
                    "environments": [self.execution.environment.selection()],
                    **(
                        {"sandboxPolicy": self.execution.sandbox_policy}
                        if self.execution.sandbox_policy is not None
                        else {}
                    ),
                },
            )
            # Notifications can finish a fast turn before the request response.
            if self.record.active_run == run_id:
                self.record.active_turn = result["turn"]["id"]
                self.translator.turn_id = self.record.active_turn
                self.store.save(self.record)
            self.record.pending_context = ""
            self.store.save(self.record)
            if visible_input:
                self._user_message(run_id, content)
            return {"accepted": True}

    def _user_message(self, run_id: str, content: tuple[ContentBlock, ...]) -> None:
        self.events.put_nowait(
            self.translator.event(
                "message.completed",
                {
                    "message_id": run_id,
                    "command_id": run_id,
                    "role": "user",
                    "content": [block.model_dump(mode="json") for block in content],
                },
                f"user:{run_id}",
            ).model_copy(
                update={
                    "event_id": f"{self.record.spec.conversation_id}:user:{run_id}",
                    "run_id": run_id,
                }
            )
        )

    async def interrupt(self, context: RequestContext) -> RpcObject:
        self.record.authorize(context)
        if self.record.active_run and not self.record.active_turn:
            raise CodexRpcError(
                "Turn receipt is unknown; reconcile before interrupting"
            )
        if self.record.active_turn:
            await self.rpc.request(
                "turn/interrupt",
                {"threadId": self.record.thread_id, "turnId": self.record.active_turn},
            )
        return {"cancelled": True}

    async def close(self, *, keep_resources: bool = False) -> None:
        self._closing = True
        if (
            self.initialization is not None
            and not self.initialization.done()
            and self.initialization is not asyncio.current_task()
        ):
            await asyncio.shield(self.initialization)
        self.interactions.cancel_pending()
        for waiter in self.completion_waiters.values():
            if not waiter.done():
                waiter.set_exception(CodexRpcError("Execution session closed"))
        await self.rpc.close()
        if self.execution is not None:
            self.execution = None
            await self.services.release(
                self.record.spec, self.context, pause=not keep_resources
            )

    async def _request(self, method: str, params: RpcObject) -> RpcObject:
        async with self.lock:
            if (
                self._closing
                or params.get("threadId") != self.record.thread_id
                or not self.record.active_run
                or params.get("turnId") != self.record.active_turn
            ):
                raise PermissionError(
                    "Tool request belongs to an inactive thread or turn"
                )
        allowed = self.record.spec.tool_allowlist
        if method in {
            "item/commandExecution/requestApproval",
            "item/fileChange/requestApproval",
        }:
            tool_names = (
                {"terminal"} if "commandExecution" in method else {"write", "edit"}
            )
            if allowed is not None and not tool_names.intersection(allowed):
                return {"decision": "decline"}
            return await self.interactions.approve(str(params["itemId"]))
        if method == "tool/requestUserInput":
            if allowed is not None and "ask_user" not in allowed:
                raise PermissionError("User input is not authorized in this session")
            return await self._native_input(params)
        if method != "item/tool/call":
            raise PermissionError("Native request is not authorized")
        name = params.get("tool")
        execution = self.execution
        if execution is None or not isinstance(name, str):
            raise PermissionError("No authorized tool execution binding")
        definition = next(
            (tool for tool in execution.tools if tool.get("name") == name), None
        )
        allowed = self.record.spec.tool_allowlist
        if (
            definition is None
            or params.get("namespace") is not None
            or (allowed is not None and name not in allowed)
        ):
            raise PermissionError("Tool is not authorized in this session")
        arguments = params.get("arguments")
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object")
        jsonschema.validate(arguments, definition["inputSchema"])
        if name == "ask_user":
            result = await self.interactions.ask(arguments, str(params["callId"]))
        else:
            result = await self.services.execute_tool(
                self.record.spec, self.context, name, arguments, str(params["callId"])
            )
            if isinstance(result, PreparedReview):
                if self.record.automatic_turns_suspended or not self.record.active_run:
                    result = {"status": "interrupted"}
                elif result.review.request is None:
                    result = {"status": "approved", **result.review.accepted_result}
                else:
                    review = result.review
                    assert review.request is not None
                    outcome = await self.interactions.ask(
                        review.request.model_dump(mode="json"),
                        str(params["callId"]),
                        prepared_request_id=result.request_id,
                    )
                    if review.accept_option_id and any(
                        answer.get("option_id") == review.accept_option_id
                        for answer in outcome.get("answers", [])
                    ):
                        result = {"status": "approved", **review.accepted_result}
                    else:
                        result = outcome
        return {
            "success": not result.get("is_error", False),
            "contentItems": [
                {"type": "inputText", "text": json.dumps(result, ensure_ascii=False)}
            ],
        }

    async def _native_input(self, params: RpcObject) -> RpcObject:
        questions = []
        option_labels: dict[tuple[str, str], str] = {}
        for question in params["questions"]:
            options = []
            for index, option in enumerate(question.get("options") or []):
                option_id = f"option-{index}"
                option_labels[(question["id"], option_id)] = option["label"]
                options.append({"id": option_id, **option})
            questions.append(
                {
                    "id": question["id"],
                    "prompt": question["question"],
                    "options": options,
                }
            )
        result = await self.interactions.ask(
            {"questions": questions}, str(params["itemId"])
        )
        return {
            "answers": {
                answer["question_id"]: {
                    "answers": [
                        answer.get("text")
                        or option_labels[(answer["question_id"], answer["option_id"])]
                    ]
                }
                for answer in result.get("answers", [])
            }
        }

    async def _notification(self, method: str, params: RpcObject) -> None:
        if self._closing or params.get("threadId") != self.record.thread_id:
            return
        if method == "turn/started":
            self.record.active_turn = params["turn"]["id"]
            self.store.save(self.record)
        for event in self.translator.translate(method, params):
            self.events.put_nowait(event)
        if method == "turn/completed":
            await self._complete(params["turn"])
        if method == "thread/environment/disconnected":
            await self._disconnected()

    async def _complete(self, turn: RpcObject) -> None:
        if not self.record.active_run:
            return
        if self.record.active_turn and self.record.active_turn != turn["id"]:
            return
        self.translator.turn_id = str(turn["id"])
        status = {
            "completed": "idle",
            "interrupted": "paused",
            "failed": "error",
        }.get(str(turn.get("status")), "error")
        dsl: str | None = None
        snapshot_error = False
        if self.execution:
            try:
                dsl = await asyncio.to_thread(
                    read_workspace_text,
                    self.execution.workspace,
                    "public_data/workflow_canvas/workflow.py",
                    max_bytes=4 * 1024 * 1024,
                )
            except WorkspaceFileNotFoundError:
                pass
            except (OSError, ValueError):
                snapshot_error = True
        event = self.translator.event(
            "run.finished",
            {"status": status, "dsl": dsl, "snapshot_error": snapshot_error},
            f"{turn['id']}:finished",
        )
        self.record.last_run = self.record.active_run
        self.record.last_status = status
        self.record.active_run = None
        self.record.active_turn = None
        self.record.active_user_input = None
        self.record.pending_completion = event
        self.store.save(self.record)
        waiter = self.completion_waiters.get(str(event.run_id))
        if waiter is not None and not waiter.done():
            waiter.set_result(event)
        self.events.put_nowait(event)

    async def _recover(self, thread: RpcObject) -> None:
        for turn in reversed(thread.get("turns", [])):
            belongs = turn["id"] == self.record.active_turn or any(
                item.get("clientId") == self.record.active_run
                for item in turn.get("items", [])
                if item.get("type") == "userMessage"
            )
            if belongs:
                self.record.active_turn = turn["id"]
                self.translator.turn_id = turn["id"]
                self.store.save(self.record)
                if self.record.active_user_input is not None:
                    assert self.record.active_run is not None
                    self._user_message(
                        self.record.active_run, self.record.active_user_input
                    )
                if turn.get("status") != "inProgress":
                    for item in turn.get("items", []):
                        for event in self.translator.translate(
                            "item/completed",
                            {"threadId": self.record.thread_id, "item": item},
                        ):
                            self.events.put_nowait(event)
                    await self._complete(turn)
                return
        self.events.put_nowait(
            self.translator.event(
                "notice.raised",
                {
                    "severity": "error",
                    "code": "execution_receipt_unknown",
                    "message": "Check the previous turn receipt before resuming.",
                },
            )
        )

    async def _disconnected(self) -> None:
        if self._closing:
            return
        await self.close()
        self.events.put_nowait(
            self.translator.event(
                "notice.raised",
                {
                    "severity": "error",
                    "code": "execution_disconnected",
                    "message": "Execution disconnected. Check the turn receipt.",
                },
            )
        )
        self.events.put_nowait(
            self.translator.event("status.changed", {"status": "error"})
        )


def _input(content: tuple[ContentBlock, ...]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, TextContent):
            result.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageContent):
            result.extend({"type": "image", "url": url} for url in block.image_urls)
        else:
            result.append({"type": "image", "url": block.url})
    return result
