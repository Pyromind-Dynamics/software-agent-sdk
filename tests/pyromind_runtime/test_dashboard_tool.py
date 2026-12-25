import json
from pathlib import Path
from typing import Any

import pytest

from harness_adapter.pi_adapter.business_tool_host import (
    PyromindBusinessToolHost,
    ToolExecutionContext,
)
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_plans import ExperimentContext
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.versions import VersionToolRequest
from pyromind_runtime.ports.harness import SessionSpec

from .fake_adapter import FakeAdapter


@pytest.mark.parametrize("model", ["test", "deepseek/deepseek-v4.1-flash-1017"])
def test_dashboard_generation_available_in_each_execution_profile(model):
    profile = ECHOMIND_PRODUCT_PROFILE.for_model(model)
    assert profile.development_tool_allowlist
    assert "product_versions" in profile.development_tool_allowlist
    assert profile.development_skill_allowlist
    assert "stage-dashboard" in profile.development_skill_allowlist
    assert "RSI HTML dashboards" not in (profile.development_product_instructions or "")
    skill = Path(__file__).parents[2] / ".agents/skills/stage-dashboard/SKILL.md"
    assert "看板由 Stage Report Agent 负责" in skill.read_text()


@pytest.fixture
def dashboard_host():
    return PyromindBusinessToolHost(
        skill_roots=[],
        skills_directory=Path(__file__).parents[2] / ".agents" / "skills",
    )


@pytest.mark.parametrize("action", ["inspect_dashboard", "register_dashboard"])
async def test_dashboard_action_reaches_runtime_with_current_scope(
    tmp_path, action, dashboard_host
):
    calls: list[tuple[str, VersionToolRequest, str, RequestContext]] = []
    context = RequestContext(user_id="owner")

    async def callback(
        scope: str,
        request: VersionToolRequest,
        command_id: str,
        caller: RequestContext,
    ) -> dict[str, Any]:
        calls.append((scope, request, command_id, caller))
        return {"display_only": True, "project_node_id": "train"}

    host = dashboard_host
    host.version_call = callback
    arguments = {"project_node_id": "train"}
    tool_context = ToolExecutionContext(
        conversation_id="conversation",
        workspace_root=tmp_path,
        request_context=context,
        model_configuration={},
    )
    result = await host.execute(
        "product_versions",
        {"action": action, "command_id": "display-1", "arguments": arguments},
        tool_context,
    )
    assert not result["is_error"]
    assert result["details"] == {
        "display_only": True,
        "project_node_id": "train",
    }
    assert len(calls) == 1
    scope, request, command_id, caller = calls[0]
    assert (scope, request.action, request.arguments, command_id, caller) == (
        "conversation",
        action,
        arguments,
        "display-1",
        context,
    )
    spec = next(item for item in host.specs() if item["name"] == "product_versions")
    assert action in spec["input_schema"]["properties"]["action"]["enum"]
    assert "stage-dashboard" in spec["description"]


async def test_dashboard_registration_error_is_returned_to_agent(
    tmp_path, dashboard_host
):
    async def reject(
        scope: str,
        request: VersionToolRequest,
        command_id: str,
        context: RequestContext,
    ) -> dict[str, Any]:
        raise ValueError("Dashboard HTML must call the injected pyromind SDK")

    host = dashboard_host
    host.version_call = reject
    result = await host.execute(
        "product_versions",
        {
            "action": "register_dashboard",
            "command_id": "display-invalid",
            "arguments": {"project_node_id": "train", "html": "bad"},
        },
        ToolExecutionContext(
            conversation_id="conversation",
            workspace_root=tmp_path,
            request_context=RequestContext(user_id="owner"),
            model_configuration={},
        ),
    )
    assert result["is_error"]
    assert "injected pyromind SDK" in json.dumps(result["content"])


async def test_agent_registers_waiting_dashboard_without_report_or_version_service(
    tmp_path, monkeypatch, dashboard_host
):
    context = RequestContext(user_id="owner")
    runtime = ConversationRuntime(tmp_path / "conversations", FakeAdapter())
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id="dashboard-conversation",
                user_id="owner",
                workspace_root=str(
                    tmp_path / "conversations" / "dashboard-conversation"
                ),
            ),
            context,
        )
        snapshot = await runtime.get_snapshot("dashboard-conversation", context)
        project = ProjectView(
            project_id="dashboard-project",
            conversation_id="dashboard-conversation",
            plan_sequence=1,
            creation_command_id="create",
            plan=ExperimentContext.model_validate(
                {"stages": [{"id": "fit", "kind": "train", "name": "Fit"}]}
            ),
        )
        planned = snapshot.model_copy(update={"project": project})

        async def load_snapshot(
            conversation_id: str, caller: RequestContext
        ) -> ConversationSnapshot:
            assert conversation_id == "dashboard-conversation"
            assert caller.user_id == "owner"
            return planned

        monkeypatch.setattr(runtime, "get_snapshot", load_snapshot)
        monkeypatch.setattr(runtime, "_observation_snapshot", load_snapshot)
        dashboard_host.version_call = runtime.version_call
        tool_context = ToolExecutionContext(
            conversation_id="dashboard-conversation",
            workspace_root=tmp_path,
            request_context=context,
            model_configuration={},
        )
        inspected = await dashboard_host.execute(
            "product_versions",
            {
                "action": "inspect_dashboard",
                "command_id": "inspect-fit",
                "arguments": {"project_node_id": "fit"},
            },
            tool_context,
        )
        assert not inspected["is_error"]
        assert inspected["details"]["context"]["run_id"] is None
        assert inspected["details"]["catalog"]["namespace"] == "pyromind"
        html = (
            "<!doctype html><html><head><title>Training</title></head><body>"
            "<p id='state'>Waiting</p><script>pyromind.getTask().then(task => {"
            "document.getElementById('state').textContent=task.execution_status;"
            "});</script></body></html>"
        )
        operation = {
            "action": "register_dashboard",
            "command_id": "register-fit",
            "arguments": {
                "project_node_id": "fit",
                "sdk_version": "rsi-html-v1",
                "html": html,
            },
        }
        first = await dashboard_host.execute(
            "product_versions", operation, tool_context
        )
        retry = await dashboard_host.execute(
            "product_versions", operation, tool_context
        )
        assert not first["is_error"]
        assert not retry["is_error"]
        assert (
            first["details"]["template"]["id"] == (retry["details"]["template"]["id"])
        )
        assert first["details"]["validation"]["status"] == "static_passed"
        assert "html" not in first["details"]["template"]
        assert "html" not in retry["details"]["template"]
        assert first["details"]["template"]["sha256"]
        reread = await dashboard_host.execute(
            "product_versions",
            {
                "action": "inspect_dashboard",
                "command_id": "inspect-again",
                "arguments": {"project_node_id": "fit"},
            },
            tool_context,
        )
        assert reread["details"]["template"]["html"] == html
        assert runtime.versions is None
        stored = runtime._store("dashboard-conversation").load_snapshot()
        assert stored.through_seq == snapshot.through_seq
        assert not stored.experiment_executions
        assert not stored.external_tasks
        with pytest.raises(PermissionError):
            await runtime.version_call(
                "dashboard-conversation",
                VersionToolRequest(
                    action="inspect_dashboard",
                    arguments={"project_node_id": "fit"},
                ),
                "other-user",
                RequestContext(user_id="other"),
            )
    finally:
        await runtime.close()
