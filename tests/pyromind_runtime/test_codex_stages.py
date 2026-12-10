import json
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import SecretStr

from harness_adapter.codex_adapter.rpc import CodexRpcClient
from harness_adapter.codex_adapter.settings import CodexSettings
from harness_adapter.codex_adapter.stages import CodexStageRunner


@pytest.fixture
def stage_setup():
    calls = []
    actions = []
    responses = []
    callbacks = {}
    rpc = Mock(spec=CodexRpcClient)
    rpc.start = AsyncMock(
        return_value={
            "userAgent": "pyromind_harness_adapter/0.171.0-alpha.13 (fixture)"
        }
    )
    rpc.close = AsyncMock()

    async def request(method, params):
        if method == "config/read":
            return {"config": {"mcp_servers": {}, "features": {}}}
        calls.append((method, params))
        if method == "thread/start":
            return {
                "thread": {"id": "isolated-role"},
                "model": "gpt-6.1-sol",
                "modelProvider": "product",
            }
        if method == "turn/start":
            common = {"threadId": "isolated-role", "turnId": "role-turn"}
            notify = callbacks["notification_handler"]
            await notify("turn/started", {**common, "turn": {"id": "role-turn"}})
            for action in actions:
                responses.append(
                    await callbacks["request_handler"](
                        "item/tool/call", {**common, **action}
                    )
                )
            await notify(
                "item/completed",
                {
                    **common,
                    "item": {
                        "type": "agentMessage",
                        "phase": "final_answer",
                        "text": json.dumps({"summary": "已核对", "findings": []}),
                    },
                },
            )
            await notify("turn/completed", {**common, "turn": {"status": "completed"}})
            return {"turn": {"id": "role-turn"}}
        raise AssertionError(method)

    rpc.request = AsyncMock(side_effect=request)

    def factory(**kwargs):
        callbacks.update(kwargs)
        return rpc

    runner = CodexStageRunner(CodexSettings(api_key=SecretStr("model-key")), factory)
    return runner, rpc, calls, actions, responses, callbacks


async def test_analysis_has_no_execution_environment_or_business_callbacks(
    tmp_path, stage_setup
):
    runner, rpc, calls, _, _, callbacks = stage_setup
    result = await runner.run(tmp_path, "train_analysis", {"language": "zh-CN"})
    assert result["summary"] == "已核对"
    assert all(params["environments"] == [] for _, params in calls)
    start = calls[0][1]
    assert start["dynamicTools"] == []
    assert "baseInstructions" not in start
    assert start["ephemeral"]
    with pytest.raises(PermissionError):
        await callbacks["request_handler"](
            "item/tool/call",
            {
                "threadId": "isolated-role",
                "turnId": "role-turn",
                "tool": "read_evidence",
                "arguments": {"path": "/etc/passwd"},
            },
        )
    rpc.close.assert_awaited_once()


async def test_report_stops_host_tools_after_first_accepted_report(
    tmp_path, stage_setup
):
    runner, _, calls, actions, responses, callbacks = stage_setup
    actions.extend(
        [
            {"tool": "submit_report", "arguments": {"report": {"schema_version": 1}}},
            {"tool": "read_evidence", "arguments": {"path": "/workspace/other"}},
        ]
    )
    tool = AsyncMock(return_value={"accepted": True})
    await runner.run(tmp_path, "train_analysis", {"run_id": "attempt-a"}, tool)
    assert len(calls[0][1]["dynamicTools"]) == 3
    assert all(params["environments"] == [] for _, params in calls)
    tool.assert_awaited_once_with("submit_report", {"report": {"schema_version": 1}})
    assert not responses[-1]["success"]
    with pytest.raises(PermissionError):
        await callbacks["request_handler"](
            "item/commandExecution/requestApproval", {"threadId": "isolated-role"}
        )


async def test_report_bounds_repeated_validation_rejections(tmp_path, stage_setup):
    runner, _, _, actions, responses, _ = stage_setup
    actions.extend(
        {"tool": "submit_report", "arguments": {"report": {}}} for _ in range(6)
    )
    tool = AsyncMock(return_value={"error": "invalid_report", "field": "summary"})
    await runner.run(tmp_path, "train_analysis", {}, tool)
    assert tool.await_count == 3
    assert "Report delivery ended" in responses[-1]["contentItems"][0]["text"]
