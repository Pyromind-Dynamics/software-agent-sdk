from __future__ import annotations

import ast
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import SecretStr

from harness_adapter.codex_adapter.adapter import CodexAdapter
from harness_adapter.codex_adapter.environment import CodexEnvironment
from harness_adapter.codex_adapter.execution import ExecutionServices, PreparedExecution
from harness_adapter.codex_adapter.rpc import CodexRpcClient, CodexRpcError
from harness_adapter.codex_adapter.settings import CodexSettings
from harness_adapter.codex_adapter.state import CodexSessionStore
from pyromind_common.sdk.workspace.local import LocalWorkspace
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.commands import (
    InputResponseCommand,
    PermissionResponseCommand,
    UserMessageCommand,
)
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.user_input import UserInputAnswer
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.harness import ExternalTaskNotification, SessionSpec


@pytest.fixture
def adapter_setup(tmp_path):
    workspace = tmp_path / "execution"
    workspace.mkdir()
    environment = CodexEnvironment(
        "remote-1", str(workspace), "ws://127.0.0.1:9876", SecretStr("executor-ticket")
    )
    context = RequestContext(
        user_id="123", profile_id="profile-a", x_cluster="cn-east-1#pre"
    )
    spec = SessionSpec(
        conversation_id="conversation1",
        workspace_root=str(tmp_path / "conversations" / "conversation1"),
        user_id=context.user_id,
        profile_id=context.profile_id,
        model_configuration={"model": "gpt-6.1-sol", "api_key": "request-model-secret"},
        extra={"authorization": "request-auth-secret"},
        product_instructions="Product task instructions",
        tool_allowlist=("business_tool",),
    )
    definition = {
        "type": "function",
        "name": "business_tool",
        "description": "A product operation",
        "inputSchema": {"type": "object", "properties": {}},
    }
    services = Mock(spec=ExecutionServices)
    services.prepare = AsyncMock(
        return_value=PreparedExecution(
            environment, LocalWorkspace(working_dir=str(workspace)), (definition,)
        )
    )
    services.release = AsyncMock()
    services.purge = AsyncMock()
    services.execute_tool = AsyncMock(return_value={"text": "tool-result"})
    clients = []

    def rpc_factory(**kwargs):
        rpc = Mock(spec=CodexRpcClient)
        thread_id = f"thread-{len(clients)}"
        rpc.start = AsyncMock(
            return_value={
                "userAgent": "pyromind_harness_adapter/0.171.0-alpha.13 (fixture)"
            }
        )
        rpc.close = AsyncMock()

        async def request(method, params):
            if method == "config/read":
                return {"config": {"mcp_servers": {}, "features": {}}}
            if method == "environment/status":
                return {"status": "ready"}
            if method in {"thread/start", "thread/resume"}:
                return {
                    "model": "gpt-6.1-sol",
                    "modelProvider": "product",
                    "thread": {"id": params.get("threadId", thread_id), "turns": []},
                }
            if method == "thread/read":
                return {"thread": {"turns": []}}
            if method == "turn/start":
                return {"turn": {"id": "turn-1"}}
            return {}

        rpc.request = AsyncMock(side_effect=request)
        clients.append((rpc, kwargs))
        return rpc

    adapter = CodexAdapter(
        tmp_path / "conversations",
        settings=CodexSettings(api_key=SecretStr("deployment-model-secret")),
        services=services,
        rpc_factory=rpc_factory,
    )
    return adapter, spec, context, services, clients


async def _ready_session(adapter, spec, context):
    await adapter.create_session(spec, context)
    session = adapter._sessions[spec.conversation_id]
    await session.wait_started()
    return adapter._handle(session)


async def test_initial_turn_waits_for_product_store_creation(adapter_setup):
    adapter, spec, context, services, clients = adapter_setup
    product_created = False

    async def before_turn(current):
        assert product_created

    services.prepare.return_value = replace(
        services.prepare.return_value, before_turn=before_turn
    )
    release = asyncio.Event()

    async def prepare(*args):
        await release.wait()
        return services.prepare.return_value

    services.prepare.side_effect = prepare
    handle = await asyncio.wait_for(
        adapter.create_session(
            spec.model_copy(
                update={"initial_message": (TextContent(text="初始请求"),)}
            ),
            context,
        ),
        1,
    )
    rpc = clients[-1][0]
    assert not any(c.args[0] == "turn/start" for c in rpc.request.call_args_list)
    product_created = True
    stream = adapter.subscribe(handle)
    try:
        assert (await anext(stream)).type == "history.synced"
        assert (await anext(stream)).payload == {"status": "running"}
        assert (await anext(stream)).payload["content"] == [
            {"type": "text", "text": "初始请求"}
        ]
        release.set()
        await adapter._sessions[handle.session_id].wait_started()
        while adapter._sessions[handle.session_id].record.queued_user_inputs:
            await anext(stream)
        assert not adapter._sessions[handle.session_id].record.queued_user_inputs
    finally:
        release.set()
        await stream.aclose()
        await adapter.close(handle)


async def test_runtime_and_native_adapter_share_the_existing_creation_contract(
    adapter_setup,
):
    adapter, spec, context, services, _ = adapter_setup
    started = asyncio.Event()

    async def before_turn(current):
        snapshot = FileProductStore(Path(spec.workspace_root)).load_snapshot()
        assert snapshot.conversation_id == spec.conversation_id
        started.set()

    services.prepare.return_value = replace(
        services.prepare.return_value, before_turn=before_turn
    )
    runtime = ConversationRuntime(
        adapter._root, {"codex": adapter}, default_harness_id="codex"
    )
    try:
        snapshot = await runtime.create_conversation(
            spec.model_copy(update={"initial_message": (TextContent(text="开始"),)}),
            context,
        )
        await asyncio.wait_for(started.wait(), 1)
        assert snapshot.conversation_id == spec.conversation_id
        for _ in range(10):
            snapshot = await runtime.get_snapshot(spec.conversation_id, context)
            if snapshot.timeline:
                break
            await asyncio.sleep(0.01)
        assert any(
            item.kind == "message" and item.role == "user" for item in snapshot.timeline
        )
    finally:
        await runtime.close()


@pytest.mark.parametrize("restart_at", [None, "before_send", "after_accept"])
async def test_first_message_is_durable_before_remote_startup(
    adapter_setup, restart_at
):
    adapter, spec, context, services, clients = adapter_setup
    release = asyncio.Event()

    async def prepare(*args):
        await release.wait()
        return services.prepare.return_value

    services.prepare.side_effect = prepare
    runtime = ConversationRuntime(
        adapter._root, {"codex": adapter}, default_harness_id="codex"
    )
    command = UserMessageCommand(
        command_id="first-cold-message", content=(TextContent(text="首次消息"),)
    )
    try:
        snapshot = await runtime.create_conversation(spec, context)
        clients[0][0].running = False
        if restart_at == "before_send":
            await runtime.close()
            runtime = ConversationRuntime(
                adapter._root, {"codex": adapter}, default_harness_id="codex"
            )
        receipt = await asyncio.wait_for(
            runtime.submit_command(spec.conversation_id, command, context), 0.5
        )
        assert receipt.status == "completed"
        assert receipt.response == {"accepted": True, "queued": True}
        if restart_at == "after_accept":
            initialization = adapter._sessions[spec.conversation_id].initialization
            assert initialization is not None
            initialization.cancel()
            await asyncio.gather(initialization, return_exceptions=True)
            await runtime.close()
            runtime = ConversationRuntime(
                adapter._root, {"codex": adapter}, default_harness_id="codex"
            )
            restored = await asyncio.wait_for(
                runtime.submit_command(spec.conversation_id, command, context), 0.5
            )
            assert restored == receipt
        session = adapter._sessions[spec.conversation_id]
        assert session.store.load(context).queued_user_inputs == {
            command.command_id: command.content
        }
        assert (
            await runtime.submit_command(spec.conversation_id, command, context)
            == receipt
        )
        messages = []
        for _ in range(20):
            snapshot = await runtime.get_snapshot(spec.conversation_id, context)
            messages = [
                item
                for item in snapshot.timeline
                if item.kind == "message" and item.role == "user"
            ]
            if messages:
                break
            await asyncio.sleep(0.01)
        assert len(messages) == 1
        assert snapshot.status == "running"
        assert not any(
            call.args[0] == "turn/start"
            for call in clients[-1][0].request.call_args_list
        )
        release.set()
        await session.wait_started()
        for _ in range(20):
            if not session.record.queued_user_inputs:
                break
            await asyncio.sleep(0.01)
        assert not session.record.queued_user_inputs
        assert (
            sum(
                call.args[0] == "turn/start"
                for call in clients[-1][0].request.call_args_list
            )
            == 1
        )
    finally:
        release.set()
        await runtime.close()


async def test_disconnected_session_reconnects_without_repeating_a_turn(adapter_setup):
    adapter, spec, context, services, clients = adapter_setup
    handle = await _ready_session(adapter, spec, context)
    await adapter.send(
        handle,
        UserMessageCommand(command_id="original", content=(TextContent(text="执行"),)),
        context,
    )
    original = clients[-1][0]
    original.running = False
    resumed = await adapter.attach_session(spec.conversation_id, context)
    assert resumed.adapter_session_ref == handle.adapter_session_ref
    assert len(clients) == 2
    assert any(
        c.args[0] == "thread/resume" for c in clients[-1][0].request.call_args_list
    )
    assert not any(
        c.args[0] == "turn/start" for c in clients[-1][0].request.call_args_list
    )
    services.release.assert_awaited_once_with(
        adapter._sessions[handle.session_id].record.spec, context, pause=False
    )
    await adapter.close(resumed)


async def test_intentional_close_does_not_publish_a_disconnection_error(adapter_setup):
    adapter, spec, context, services, clients = adapter_setup
    handle = await _ready_session(adapter, spec, context)
    session = adapter._sessions[handle.session_id]
    await adapter.close(handle)
    queued = session.events.qsize()
    await clients[0][1]["notification_handler"](
        "thread/environment/disconnected", {"threadId": handle.adapter_session_ref}
    )
    await clients[0][1]["exit_handler"]()
    assert session.events.qsize() == queued
    services.release.assert_awaited_once()


async def test_startup_timeout_preserves_input_without_starting_a_turn(adapter_setup):
    adapter, spec, context, services, clients = adapter_setup
    adapter._settings_value = replace(adapter._settings, startup_timeout=0.02)

    async def prepare(*args):
        await asyncio.Event().wait()

    services.prepare.side_effect = prepare
    handle = await adapter.create_session(
        spec.model_copy(update={"initial_message": (TextContent(text="待执行"),)}),
        context,
    )
    session = adapter._sessions[handle.session_id]
    with pytest.raises(CodexRpcError, match="initialization failed"):
        await asyncio.wait_for(session.wait_started(), 1)
    persisted = session.store.load(context)
    assert list(persisted.queued_user_inputs.values()) == [
        (TextContent(text="待执行"),)
    ]
    assert persisted.thread_id is None
    assert not any(
        call.args[0] == "turn/start" for call in clients[0][0].request.call_args_list
    )
    notices = []
    while not session.events.empty():
        notices.append(session.events.get_nowait())
    assert any(
        event is not None
        and event.payload.get("code") == "execution_initialization_failed"
        for event in notices
    )
    await adapter.close(handle)


async def test_configuration_metadata_does_not_restart_a_busy_or_released_session(
    adapter_setup,
):
    adapter, spec, context, services, clients = adapter_setup
    handle = await _ready_session(adapter, spec, context)
    await adapter.send(
        handle,
        UserMessageCommand(command_id="running", content=(TextContent(text="执行"),)),
        context,
    )
    policy = SessionPolicy(configuration_version=59)
    await adapter.update_session_policy(handle, policy, context)
    await adapter.close(handle)
    await adapter.update_session_policy(handle, policy, context)
    assert services.prepare.await_count == 1
    assert not any(
        c.args[0] == "thread/read" for c in clients[0][0].request.call_args_list
    )


async def test_user_input_queues_behind_current_turn_and_survives_finalization(
    adapter_setup,
):
    adapter, spec, context, _, clients = adapter_setup
    handle = await _ready_session(adapter, spec, context)
    await adapter.send(
        handle,
        UserMessageCommand(command_id="first", content=(TextContent(text="执行"),)),
        context,
    )
    receipt = await adapter.send(
        handle,
        UserMessageCommand(command_id="second", content=(TextContent(text="继续"),)),
        context,
    )
    assert receipt["queued"]
    record = CodexSessionStore(adapter._root, handle.session_id).load(context)
    assert "second" in record.queued_user_inputs
    await clients[-1][1]["notification_handler"](
        "turn/completed",
        {
            "threadId": handle.adapter_session_ref,
            "turn": {"id": "turn-1", "status": "completed"},
        },
    )
    completion = adapter._sessions[handle.session_id].record.pending_completion
    assert completion is not None
    await adapter.finalize_run(handle, completion, None)
    assert adapter._sessions[handle.session_id].record.active_run == "second"
    await adapter.close(handle)


async def test_native_thread_keeps_base_prompt_and_translates_product_events(
    adapter_setup,
):
    adapter, spec, context, services, clients = adapter_setup
    handle = await _ready_session(adapter, spec, context)
    rpc, callbacks = clients[-1]
    stream = adapter.subscribe(handle)
    try:
        assert (await anext(stream)).type == "history.synced"
        starts = [
            call.args[1]
            for call in rpc.request.call_args_list
            if call.args[0] == "thread/start"
        ]
        assert len(starts) == 1
        assert "baseInstructions" not in starts[0]
        assert starts[0]["developerInstructions"] == spec.product_instructions
        assert starts[0]["environments"][0]["environmentId"] == "remote-1"
        command = UserMessageCommand(
            command_id="message1", content=(TextContent(text="开始"),)
        )
        await adapter.send(handle, command, context)
        user_message = await anext(stream)
        assert user_message.type == "message.completed"
        assert user_message.payload["role"] == "user"
        assert user_message.payload["command_id"] == command.command_id
        assert user_message.payload["content"] == [{"type": "text", "text": "开始"}]
        notify = callbacks["notification_handler"]
        params = {"threadId": handle.adapter_session_ref, "turnId": "turn-1"}
        await notify("turn/started", {**params, "turn": {"id": "turn-1"}})
        assert (await anext(stream)).payload == {"status": "running"}
        item = {
            "id": "message-1",
            "type": "agentMessage",
            "phase": "final_answer",
            "text": "",
        }
        await notify("item/started", {**params, "item": item})
        assert (await anext(stream)).type == "message.started"
        await notify(
            "item/agentMessage/delta",
            {**params, "itemId": "message-1", "delta": "已完成"},
        )
        assert (await anext(stream)).payload["text"] == "已完成"
        await notify("item/completed", {**params, "item": {**item, "text": "已完成"}})
        assert (await anext(stream)).type == "message.completed"
        tool_result = await callbacks["request_handler"](
            "item/tool/call",
            {**params, "tool": "business_tool", "arguments": {}, "callId": "call-1"},
        )
        assert tool_result["success"]
        assert services.execute_tool.await_args.args[1] == context
        await notify(
            "turn/completed",
            {**params, "turn": {"id": "turn-1", "status": "completed"}},
        )
        completion = await anext(stream)
        assert completion.type == "run.finished"
        assert completion.run_id == "message1"
        assert completion.payload["status"] == "idle"
        await adapter.finalize_run(handle, completion, None)
        with pytest.raises(PermissionError, match="inactive"):
            await callbacks["request_handler"](
                "item/tool/call",
                {
                    **params,
                    "tool": "business_tool",
                    "arguments": {},
                    "callId": "old-call",
                },
            )
    finally:
        await adapter.close(handle)
        await stream.aclose()


@pytest.mark.parametrize(
    "change",
    [{"user_id": "456"}, {"profile_id": "profile-b"}, {"x_cluster": "other#pre"}],
)
async def test_execution_identity_is_checked_before_reusing_or_restoring(
    adapter_setup, change
):
    adapter, spec, context, services, clients = adapter_setup
    handle = await _ready_session(adapter, spec, context)
    foreign = replace(context, **change)
    try:
        with pytest.raises(PermissionError):
            await adapter.attach_session(spec.conversation_id, foreign)
        await adapter.close(handle)
        count = len(clients)
        with pytest.raises(PermissionError):
            await adapter.attach_session(spec.conversation_id, foreign)
        assert len(clients) == count
        services.prepare.assert_awaited_once()
    finally:
        await adapter.close(handle)


async def test_unknown_turn_receipt_is_not_submitted_again_after_attach(adapter_setup):
    adapter, spec, context, services, clients = adapter_setup
    handle = await _ready_session(adapter, spec, context)
    rpc = clients[-1][0]
    rpc.request.side_effect = CodexRpcError("Codex RPC timed out: turn/start")
    command = UserMessageCommand(
        command_id="submit1", content=(TextContent(text="submit"),)
    )
    with pytest.raises(CodexRpcError, match="timed out"):
        await adapter.send(handle, command, context)
    await adapter.close(handle)
    handle = await adapter.attach_session(spec.conversation_id, context)
    try:
        await adapter.send(handle, command, context)
        new_calls = [
            c
            for c in clients[-1][0].request.call_args_list
            if c.args[0] == "turn/start"
        ]
        assert not new_calls
        with pytest.raises(CodexRpcError, match="unresolved"):
            await adapter.send(
                handle, command.model_copy(update={"command_id": "submit2"}), context
            )
    finally:
        await adapter.close(handle)


async def test_pending_external_result_waits_for_product_finalization(adapter_setup):
    adapter, spec, context, services, clients = adapter_setup
    handle = await _ready_session(adapter, spec, context)
    rpc, callbacks = clients[-1]
    try:
        await adapter.send(
            handle,
            UserMessageCommand(command_id="run-1", content=(TextContent(text="run"),)),
            context,
        )
        result = ExternalTaskNotification(
            task_id="platform-1",
            kind="workflow",
            status="succeeded",
            hidden_text="Verified platform result",
        )
        await adapter.notify_external_task(handle, result, context)
        assert rpc.request.await_count >= 1
        before = sum(c.args[0] == "turn/start" for c in rpc.request.call_args_list)
        await callbacks["notification_handler"](
            "turn/completed",
            {
                "threadId": handle.adapter_session_ref,
                "turn": {"id": "turn-1", "status": "completed"},
            },
        )
        session = adapter._session(handle)
        assert (
            sum(c.args[0] == "turn/start" for c in rpc.request.call_args_list) == before
        )
        assert session.record.pending_completion is not None
        await adapter.finalize_run(handle, session.record.pending_completion, None)
        assert (
            sum(c.args[0] == "turn/start" for c in rpc.request.call_args_list)
            == before + 1
        )
        await adapter.notify_external_task(handle, result, context)
        assert (
            sum(c.args[0] == "turn/start" for c in rpc.request.call_args_list)
            == before + 1
        )
    finally:
        await adapter.close(handle)


async def test_policy_transition_creates_a_new_native_tool_binding(adapter_setup):
    adapter, spec, context, services, clients = adapter_setup
    handle = await _ready_session(adapter, spec, context)
    try:
        await adapter.update_session_policy(
            handle,
            SessionPolicy(
                product_instructions="Execute reviewed plan",
                tool_allowlist=("business_tool",),
            ),
            context,
        )
        assert len(clients) == 2
        clients[0][0].close.assert_awaited_once()
        assert (
            services.prepare.await_args.args[0].product_instructions
            == "Execute reviewed plan"
        )
        store = CodexSessionStore(adapter._root, spec.conversation_id)
        content = store.path.read_text()
        assert "request-model-secret" not in content
        assert "request-auth-secret" not in content
        assert "deployment-model-secret" not in content
        record = json.loads(content)
        assert record["previous_threads"] == [handle.adapter_session_ref]
    finally:
        await adapter.close(handle)


async def test_native_input_uses_the_scoped_product_answer_channel(adapter_setup):
    adapter, spec, context, services, clients = adapter_setup
    spec = spec.model_copy(
        update={"user_input_enabled": True, "tool_allowlist": ("ask_user",)}
    )
    handle = await _ready_session(adapter, spec, context)
    await adapter.send(
        handle,
        UserMessageCommand(command_id="ask", content=(TextContent(text="choose"),)),
        context,
    )
    callback = clients[-1][1]["request_handler"]
    task = asyncio.create_task(
        callback(
            "tool/requestUserInput",
            {
                "threadId": handle.adapter_session_ref,
                "turnId": "turn-1",
                "itemId": "question-1",
                "questions": [
                    {
                        "id": "q1",
                        "question": "Continue?",
                        "options": [
                            {
                                "label": "Yes",
                                "description": "Continue the approved work",
                            }
                        ],
                    }
                ],
            },
        )
    )
    stream = adapter.subscribe(handle)
    try:
        async with asyncio.timeout(3):
            while (event := await anext(stream)).type != "input.requested":
                pass
            command = InputResponseCommand(
                command_id="answer",
                request_id=str(event.payload["request_id"]),
                status="answered",
                answers=(UserInputAnswer(question_id="q1", option_id="option-0"),),
            )
            with pytest.raises(PermissionError):
                await adapter.send(
                    handle, command, replace(context, profile_id="other")
                )
            await adapter.send(handle, command, context)
            assert await task == {"answers": {"q1": {"answers": ["Yes"]}}}
            with pytest.raises(ValueError, match="no longer"):
                await adapter.send(handle, command, context)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await adapter.close(handle)
        await stream.aclose()


async def test_native_approval_is_single_use_and_profile_scoped(adapter_setup):
    adapter, spec, context, services, clients = adapter_setup
    spec = spec.model_copy(update={"tool_allowlist": ("terminal",)})
    handle = await _ready_session(adapter, spec, context)
    await adapter.send(
        handle,
        UserMessageCommand(command_id="run", content=(TextContent(text="run"),)),
        context,
    )
    callback = clients[-1][1]["request_handler"]
    task = asyncio.create_task(
        callback(
            "item/commandExecution/requestApproval",
            {
                "threadId": handle.adapter_session_ref,
                "turnId": "turn-1",
                "itemId": "command-1",
            },
        )
    )
    stream = adapter.subscribe(handle)
    try:
        async with asyncio.timeout(3):
            while (event := await anext(stream)).type != "permission.requested":
                pass
            command = PermissionResponseCommand(
                command_id="approve",
                permission_id=str(event.payload["permission_id"]),
                decision="allow_once",
            )
            with pytest.raises(PermissionError):
                await adapter.send(handle, command, replace(context, user_id="other"))
            await adapter.send(handle, command, context)
            assert await task == {"decision": "accept"}
            with pytest.raises(ValueError, match="no longer"):
                await adapter.send(handle, command, context)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await adapter.close(handle)
        await stream.aclose()


async def test_stage_waits_for_its_own_terminal_receipt(adapter_setup):
    adapter, spec, context, services, clients = adapter_setup
    handle = await _ready_session(adapter, spec, context)
    task = asyncio.create_task(
        adapter.execute_stage(
            handle,
            {"request_id": "stage1", "instruction": "Analyze the approved evidence"},
            context,
        )
    )
    try:
        async with asyncio.timeout(3):
            while adapter._session(handle).record.active_turn is None:
                await asyncio.sleep(0)
            assert not task.done()
            await clients[-1][1]["notification_handler"](
                "turn/completed",
                {
                    "threadId": handle.adapter_session_ref,
                    "turn": {"id": "unrelated", "status": "completed"},
                },
            )
            assert not task.done()
            await clients[-1][1]["notification_handler"](
                "turn/completed",
                {
                    "threadId": handle.adapter_session_ref,
                    "turn": {"id": "turn-1", "status": "completed"},
                },
            )
            assert await task == {"execution_id": "stage:stage1", "status": "completed"}
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await adapter.close(handle)


def test_codex_adapter_does_not_import_server_or_pi_private_implementation():
    root = Path(__file__).resolve().parents[2]
    files = (root / "harness-adapter/harness_adapter/codex_adapter").glob("*.py")
    for path in files:
        imports = []
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
            elif isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
        assert not any(
            module.startswith(
                ("harness_adapter.pi_adapter", "pyromind_agent_server", "fastapi")
            )
            for module in imports
        ), path
