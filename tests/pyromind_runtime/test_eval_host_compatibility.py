"""Exercise the default remote execution backend with the real Pi host."""

import asyncio
from contextlib import suppress
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from harness_adapter.pi_adapter import PiAdapter
from harness_adapter.pi_adapter.adapter import _PiSession
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from pyromind_agent_server.api.router import create_product_router
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.context import RequestContext

from .test_preparation import preparation_setup as preparation_setup
from .test_product_api import _app


async def test_checkpoint_scan_continues_while_first_eval_script_is_pending(
    tmp_path, monkeypatch
):
    adapter = PiAdapter(tmp_path / "conversations", terminal_backend="os-sandbox")
    ledger = Mock()
    ledger.watches.return_value = [{"project": "project"}]
    ledger.progress.return_value = []
    ledger.attempts.return_value = [
        {
            "id": "first",
            "training_run": "run",
            "node": "eval",
            "kind": "checkpoint",
            "checkpoint": "/workspace/checkpoint-30",
            "attempt": 1,
            "status": "waiting",
            "receipt": {},
            "config": {},
        }
    ]
    adapter.set_checkpoint_eval_storage(lambda _: Mock(), ledger)
    first_eval, another_scan = asyncio.Event(), asyncio.Event()

    async def generate_script(*_):
        first_eval.set()
        await asyncio.Future()

    async def scan(*_):
        if first_eval.is_set():
            another_scan.set()
        return []

    monkeypatch.setattr(adapter, "_checkpoint_eval", generate_script)
    monkeypatch.setattr(adapter, "_refresh_checkpoint_watch", scan)
    session = _PiSession(
        session_id="test",
        workspace_root=tmp_path,
        files=PiSessionFiles(tmp_path),
        config={"resource_scope": "project"},
        context=RequestContext(
            user_id="user", profile_id="echomind", x_cluster="cluster"
        ),
    )
    monitor = asyncio.create_task(adapter._monitor_evaluations(session))
    try:
        await asyncio.wait_for(first_eval.wait(), timeout=3)
        session.checkpoint_wakeup.set()
        await asyncio.wait_for(another_scan.wait(), timeout=3)
    finally:
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor


@pytest.mark.parametrize("backend", ["sandbox", "os-sandbox"])
async def test_main_host_creates_through_api_and_executes_tools_directly(
    tmp_path, monkeypatch, preparation_setup, backend
):
    store, _, _ = preparation_setup
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-without-model-request")
    adapter = PiAdapter(tmp_path / "conversations", terminal_backend=backend)
    runtime = ConversationRuntime(
        tmp_path / "conversations",
        {"pi": adapter},
        default_harness_id="pi",
        preparation_store=store,
    )
    adapter.set_preparation_handler(
        runtime.preparation_call,
        runtime.preparation_revision,
        runtime.preparation_review,
    )
    adapter.set_version_handler(runtime.version_call, AsyncMock())
    adapter.set_workflow_preparer(runtime.prepare_workflow_execution)
    adapter.set_plan_validation_handler(
        runtime.validate_plan_content,
        task_update=runtime.prepare_plan_task_update,
        assets=runtime.get_project_assets,
    )
    adapter.set_runtime_resource_proposer(AsyncMock())
    adapter.set_graph_repair_handler(runtime.graph_repair_proposal)
    adapter.set_project_reward_reader(runtime.project_reward)
    app = _app(tmp_path, runtime)
    app.include_router(create_product_router(ECHOMIND_PRODUCT_PROFILE))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"x-pyromind-debug-user-id": "42"},
        ) as client:
            created = await client.post(
                ECHOMIND_PRODUCT_PROFILE.route_prefix,
                json={
                    "llm": {
                        "model": "gpt-5",
                        "api_key": "test-key-without-model-request",
                    }
                },
            )
            assert created.status_code == 201, created.text
            assert created.json()["conversation_id"]
            session = adapter._sessions[created.json()["conversation_id"]]
            assert adapter._delegated_definitions(session) == [
                {
                    "name": "workflow_failure_diagnosis",
                    "tools": ["inspect_workflow_task"],
                    "skills": [],
                }
            ]
            assert created.json()["preparation"]["phase"] == "collecting"
            assert {"read", "find", "grep", "write", "edit", "terminal"} <= set(
                session.config["tool_allowlist"]
            )
            assert not {
                "ls",
                "propose_runtime_resources",
                "get_project_assets",
                "record_plan_task",
            }.intersection(session.config["tool_allowlist"])
            ensure = AsyncMock(return_value={"sandbox_id": "preparation-sandbox"})
            monkeypatch.setattr(adapter._sandbox_for(session), "ensure", ensure)
            assert await adapter._runner_request(session, "sandbox.ensure", {}) == {
                "sandbox_id": "preparation-sandbox"
            }
            ensure.assert_awaited_once()
            assert "request_experiment_task" not in {
                item["name"] for item in adapter._tool_specs(session)
            }
            await runtime._activate_development_policy(
                session.session_id,
                runtime._store(session.session_id),
                RequestContext(
                    user_id="42", profile_id=ECHOMIND_PRODUCT_PROFILE.profile_id
                ),
            )
            native = {
                "platform_agent",
                "inspect_inputs",
                "read",
                "find",
                "grep",
                "write",
                "edit",
                "terminal",
                "ask_user",
                "subagent",
            }
            assert set(session.config["tool_allowlist"]) == set(
                ECHOMIND_PRODUCT_PROFILE.development_tool_allowlist or ()
            )
            assert set(session.config["skill_allowlist"]) == set(
                ECHOMIND_PRODUCT_PROFILE.development_skill_allowlist or ()
            )
            # This test uses debug identity without the platform session
            # credential required to expose the EchoMind SDK tools.
            expected_tools = set(session.config["tool_allowlist"]) - native
            echo_sdk_tools = {
                "get_available_gpu",
                "run_checkpoint_eval",
                "sdk_query",
                "sdk_describe",
            }
            assert echo_sdk_tools <= expected_tools
            reviews = [
                spec["name"]
                for spec in adapter._tool_specs(session)
                if spec.get("interactive")
            ]
            assert reviews == ["review_iteration_reward"]
            assert {item["name"] for item in adapter._tool_specs(session)} == (
                expected_tools - echo_sdk_tools
            )
            with pytest.raises(PermissionError, match="No active Project"):
                await adapter._runner_request(
                    session,
                    "tool.execute",
                    {"tool_name": "get_project_assets", "arguments": {}},
                )
            assert (
                session.workspace_root
                / "pi"
                / "agent"
                / "agents"
                / "workflow_failure_diagnosis.md"
            ).is_file()

            execute = AsyncMock(
                return_value={
                    "is_error": False,
                    "content": [],
                    "details": {},
                    "signals": [],
                }
            )
            monkeypatch.setattr(adapter._business_tools, "execute", execute)
            from harness_adapter.pi_adapter.business_tool_host import (
                ToolExecutionContext,
            )

            monkeypatch.setattr(
                adapter,
                "_tool_context",
                AsyncMock(
                    return_value=ToolExecutionContext(
                        conversation_id=session.session_id,
                        workspace_root=session.workspace_root,
                        request_context=session.context,
                        model_configuration={},
                    )
                ),
            )
            for tool in (
                "df_submit_evaluation",
                "df_submit_pipeline",
                "submit_workflow",
                "training_analysis",
            ):
                await adapter._runner_request(
                    session, "tool.execute", {"tool_name": tool, "arguments": {}}
                )
                assert execute.call_args.args[0] == tool
                assert execute.call_args.args[2].request_context.task_origin is None
            assert execute.await_count == 4
            with pytest.raises(PermissionError):
                await adapter._runner_request(
                    session,
                    "role.tool.execute",
                    {
                        "role": "dataset",
                        "tool_name": "df_submit_evaluation",
                        "arguments": {},
                        "origin": {"type": "subagent", "subagent_id": "dataset"},
                    },
                )
            with pytest.raises(PermissionError):
                await adapter._runner_request(
                    session,
                    "tool.execute",
                    {
                        "tool_name": "subagent",
                        "arguments": {},
                    },
                )
            assert execute.await_count == 4

            bind = AsyncMock(return_value="1201")
            adapter.set_plan_submission_handler(bind)
            submission = {"plan_task_id": "prepare", "plan_attempt": 1}
            tool_call = {"tool_name": "df_submit_pipeline", "arguments": submission}
            duplicate = await adapter._runner_request(
                session, "tool.execute", tool_call
            )
            assert duplicate["details"] == {
                "task_id": "1201",
                "already_submitted": True,
            }
            assert execute.await_count == 4

            for number, batch in enumerate(["batch-a", "batch-b"], start=1202):
                sample = {"replay_of_task_id": "1201", "input_path": batch}
                execute.return_value = {
                    "is_error": False,
                    "content": [],
                    "details": {"task_id": str(number)},
                }
                replay = await adapter._runner_request(
                    session,
                    "tool.execute",
                    {**tool_call, "arguments": {**submission, **sample}},
                )
                assert replay["details"]["task_id"] == str(number)
                assert execute.call_args.args[1] == sample
            bind.assert_awaited_once()
    finally:
        await runtime.close()
