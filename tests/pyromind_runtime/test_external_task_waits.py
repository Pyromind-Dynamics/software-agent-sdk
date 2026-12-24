import asyncio
from unittest.mock import AsyncMock

import pytest

from harness_adapter.pi_adapter.adapter import PiAdapter, _PiSession
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.commands import CancelCommand, UserMessageCommand
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.harness import SessionSpec

from .fake_adapter import FakeAdapter


@pytest.fixture
async def waiting_runtime(tmp_path):
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter)
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="waiting",
            user_id="42",
            workspace_root=str(tmp_path / "waiting"),
        ),
        context,
    )
    try:
        yield runtime, adapter, context
    finally:
        await runtime.close()


async def test_wait_uses_registered_work_for_the_current_main_run(waiting_runtime):
    runtime, _, context = waiting_runtime
    for task_id, overrides in (
        ("pending", {"status": "pending"}),
        ("running", {}),
        ("older-run", {"run_id": "previous"}),
        ("done", {"status": "succeeded"}),
        ("human-gate", {"status": "waiting"}),
        ("history", {"kind": "historical_experience"}),
        ("graph", {"graph_run_id": "graph-1"}),
        (
            "child",
            {
                "correlation": {
                    "conversation_id": "waiting",
                    "task_kind": "workflow_run",
                    "type": "subagent",
                    "subagent_id": "child-1",
                }
            },
        ),
    ):
        runtime.register_external_task(
            "waiting",
            {
                "task_id": task_id,
                "kind": "workflow_run",
                "run_id": "origin",
                "status": "running",
                "submitted_at": "2026-11-25T06:00:00Z",
                "updated_at": "2026-11-25T06:00:00Z",
                **overrides,
            },
        )
    assert await runtime.pending_external_tasks("waiting", "origin", context) == (
        "pending",
        "running",
    )
    assert await runtime.pending_external_tasks("waiting", "new-user", context) == ()
    assert await runtime.can_settle_turn("waiting", "origin", context)
    assert not await runtime.can_settle_turn("waiting", "new-user", context)
    with pytest.raises(PermissionError):
        await runtime.pending_external_tasks(
            "waiting", "origin", RequestContext(user_id="other")
        )


@pytest.mark.parametrize("status", ["pending", "running"])
async def test_init_wait_follows_only_preparation_continuations(
    waiting_runtime, status
):
    runtime, adapter, context = waiting_runtime
    for task_id, origin in (
        ("init", {}),
        ("other-cluster", {"cluster": "other"}),
        ("child", {"type": "subagent", "subagent_id": "child"}),
        ("ordinary", {"task_kind": "data_preparation"}),
        (
            "project",
            {
                "execution": {
                    "project_id": "p",
                    "plan_sequence": 1,
                    "task_id": "eval",
                    "attempt": 1,
                }
            },
        ),
    ):
        runtime.register_external_task(
            "waiting",
            {
                "task_id": task_id,
                "kind": "data_preparation",
                "run_id": "previous",
                "status": status,
                "correlation": {
                    "conversation_id": "waiting",
                    "task_kind": "evaluation",
                    **origin,
                },
            },
        )
    followups = (
        "callback:preparation-evidence:old:succeeded:turn",
        "preparation-continue:button",
    )
    for run_id in followups:
        assert await runtime.pending_external_tasks("waiting", run_id, context) == (
            "init",
        )
        assert await runtime.can_settle_turn("waiting", run_id, context)
    for run_id in (
        "user-progress",
        "callback:other:succeeded:turn",
        "callback:project-start:p:succeeded:turn",
    ):
        assert await runtime.pending_external_tasks("waiting", run_id, context) == ()
    await runtime.submit_command(
        "waiting",
        UserMessageCommand(
            command_id="user-progress", content=(TextContent(text="进度如何？"),)
        ),
        context,
    )
    await runtime.submit_command("waiting", CancelCommand(command_id="cancel"), context)
    assert [command.command_id for _, command, _ in adapter.sent] == [
        "user-progress",
        "cancel",
    ]
    await runtime.deliver_external_task_status(
        "waiting", task_id="init", status="Failed"
    )
    for run_id in followups:
        assert await runtime.pending_external_tasks("waiting", run_id, context) == ()
        assert not await runtime.can_settle_turn("waiting", run_id, context)


async def test_terminal_callback_releases_wait_without_suspending_resume(
    waiting_runtime, tmp_path
):
    runtime, adapter, context = waiting_runtime
    runtime.register_external_task(
        "waiting",
        {
            "task_id": "platform-1",
            "kind": "workflow_run",
            "run_id": "origin",
            "status": "running",
            "submitted_at": "2026-11-25T06:00:00Z",
            "updated_at": "2026-11-25T06:00:00Z",
        },
    )
    assert await runtime.pending_external_tasks("waiting", "origin", context) == (
        "platform-1",
    )
    await runtime.deliver_external_task_status(
        "waiting", task_id="platform-1", status="Succeeded"
    )
    assert await runtime.pending_external_tasks("waiting", "origin", context) == ()
    assert not await runtime.can_settle_turn("waiting", "origin", context)
    assert len(adapter.external_task_notifications) == 1
    assert adapter.external_task_notifications[0][1].trigger_turn is True
    snapshot = FileProductStore(tmp_path / "waiting").load_snapshot()
    assert snapshot.automatic_turns_suspended is False


@pytest.mark.parametrize("with_provider", [False, True])
async def test_prepare_waits_for_external_tasks_without_queuing_user_messages(
    tmp_path, monkeypatch, with_provider
):
    runner = AsyncMock()
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.adapter.PiRunnerProcess", lambda **_: runner
    )
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    if with_provider:
        adapter.set_external_wait_provider(AsyncMock(return_value=()))
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="prepare",
            user_id="42",
            profile_id="echomind",
            workspace_root=str(tmp_path / "prepare"),
            model_configuration={"model": "gpt-5", "api_key": "test-key"},
            command_allowlist=("enqueue_task",),
            tool_allowlist=("terminal", "set_preparation_plan"),
        ),
        RequestContext(user_id="42", profile_id="echomind"),
    )
    try:
        config = runner.start.await_args.args[0]
        assert config["preparation_dialogue"] is True
        assert config["await_external_tasks"] is with_provider
        assert config["queue_user_messages"] is False
        assert config["project_dialogue"] is False
    finally:
        await adapter.close(handle)


async def test_adapter_wait_query_uses_its_own_session_context(tmp_path):
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    context = RequestContext(user_id="42")
    session = _PiSession("waiting", tmp_path, PiSessionFiles(tmp_path), {}, context)
    calls = []

    async def waiting(conversation_id, run_id, request_context):
        calls.append((conversation_id, run_id, request_context))
        return ("platform-1",)

    adapter.set_external_wait_provider(waiting)
    assert await adapter._runner_request(
        session, "external_task.waiting", {"run_id": "origin"}
    ) == {"task_ids": ["platform-1"]}
    assert calls == [("waiting", "origin", context)]
    with pytest.raises(ValueError, match="run_id"):
        await adapter._runner_request(session, "external_task.waiting", {})


async def test_adapter_turn_settlement_uses_runtime_facts_and_session_context(tmp_path):
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    context = RequestContext(user_id="42")
    session = _PiSession("waiting", tmp_path, PiSessionFiles(tmp_path), {}, context)
    calls = []

    async def can_settle(conversation_id, run_id, request_context, task_id):
        calls.append((conversation_id, run_id, request_context, task_id))
        return True

    adapter.set_turn_settlement_provider(can_settle)
    assert await adapter._runner_request(
        session,
        "execution.can_settle_turn",
        {"run_id": "recovered", "task_id": "project-start:project"},
    ) == {"can_settle": True}
    assert calls == [("waiting", "recovered", context, "project-start:project")]
    with pytest.raises(ValueError, match="run_id"):
        await adapter._runner_request(session, "execution.can_settle_turn", {})


@pytest.mark.parametrize("kind", ["data_preparation", "workflow_run", "workflow_debug"])
async def test_iteration_submit_waits_for_local_registration_not_terminal_id(
    waiting_runtime,
    kind,
):
    runtime, _, context = waiting_runtime
    store = await runtime._ensure_active("waiting", context)
    active = runtime._active["waiting"]
    waiting = asyncio.Event()

    class Registration(asyncio.Event):
        async def wait(self):
            waiting.set()
            return await super().wait()

    active.iteration_registration = ("origin", Registration())
    for event_type in ("status.changed", "operation.started", "operation.completed"):
        store.append(
            ProductEvent(
                conversation_id="waiting",
                run_id="origin",
                type=event_type,
                payload={"status": "running"}
                if event_type == "status.changed"
                else {
                    "operation_id": "submit",
                    "name": "terminal",
                    "arguments": {"command": "submit"},
                    "details": {"execution_mode": "platform"},
                    "output": [
                        {
                            "type": "text",
                            "text": (
                                "Workflow submission: platform_create completed in 1s\n"
                                '{"task_id":"untrusted"}'
                            ),
                        }
                    ],
                },
            )
        )
    pending = asyncio.create_task(
        runtime.pending_external_tasks("waiting", "origin", context)
    )
    await asyncio.wait_for(waiting.wait(), timeout=1)
    runtime.register_external_task(
        "waiting",
        {
            "task_id": "from-ledger",
            "run_id": "origin",
            "kind": kind,
            "status": "running",
        },
    )
    assert await asyncio.wait_for(pending, timeout=1) == ("from-ledger",)
    assert active.iteration_registration is None
