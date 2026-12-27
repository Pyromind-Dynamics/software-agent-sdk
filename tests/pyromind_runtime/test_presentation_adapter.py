from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from harness_adapter.pi_adapter import adapter as pi
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboards import DashboardContext
from pyromind_runtime.ports.harness import (
    ProjectPresentationAgent,
    ProjectPresentationError,
    SessionHandle,
)


@pytest.mark.parametrize(
    ("stage_type", "result", "error_code"),
    [
        ("train", {"accepted": True}, None),
        ("init", {"accepted": True}, None),
        ("dataset", {"accepted": True}, None),
        ("eval", {"accepted": False, "errorCode": "invalid_html"}, "invalid_html"),
        (
            "eval",
            {"accepted": False, "errorCode": "presentation_deadline"},
            "presentation_deadline",
        ),
        (
            "eval",
            {"accepted": False, "errorCode": "Bearer private-value"},
            "presentation_incomplete",
        ),
        ("train", {"accepted": False}, "presentation_incomplete"),
    ],
)
async def test_presentation_uses_fixed_references_and_safe_runner_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage_type: str,
    result: JsonObject,
    error_code: str | None,
):
    skill_root = tmp_path / "skills"
    reference_root = skill_root / "stage-dashboard" / "references"
    reference_root.mkdir(parents=True)
    (reference_root.parent / "SKILL.md").write_text("trusted skill")
    (reference_root / "train.html").write_text("trusted training reference")
    (reference_root / "report.html").write_text("trusted report reference")
    adapter = pi.PiAdapter(tmp_path, terminal_backend="os-sandbox")
    monkeypatch.setattr(adapter, "_skills_directory", skill_root)
    assert isinstance(adapter, ProjectPresentationAgent)
    runner = AsyncMock(return_value=result)
    monkeypatch.setattr(adapter, "_stage_runner", runner)
    handle = SessionHandle(
        session_id="conversation",
        adapter_session_ref="conversation",
        capabilities=HarnessCapabilities(),
    )
    context = RequestContext(user_id="owner")
    scope = DashboardContext(
        conversation_id="conversation",
        project_id="project",
        project_node_id="stage",
        stage_type=stage_type,
        config_version="v1",
        execution_status="running",
    )
    evidence: JsonObject = {
        "context": scope.model_dump(mode="json"),
        "references": {"html": "untrusted override"},
        "user_direction": "Make the chart larger",
    }
    tool = AsyncMock()
    call = adapter.prepare_project_presentation(handle, evidence, context, tool)
    if error_code is None:
        assert await call is None
    else:
        with pytest.raises(ProjectPresentationError) as failure:
            await call
        assert failure.value.code == error_code
        assert str(failure.value) == error_code
    expected_evidence: JsonObject = {
        **evidence,
        "references": {
            "skill": "trusted skill",
            "html": "trusted training reference"
            if stage_type == "train"
            else "trusted report reference",
        },
    }
    runner.assert_awaited_once_with(
        "conversation",
        "stage_presentation",
        expected_evidence,
        context,
        tool,
        "stage_presentation",
    )
    assert evidence["references"] == {"html": "untrusted override"}


@pytest.mark.parametrize(
    "guidance_error",
    [
        None,
        ProjectPresentationError("presentation_reference_unavailable"),
        ValueError(),
    ],
)
async def test_report_injects_optional_trusted_presentation_without_blocking_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    guidance_error: Exception | None,
):
    adapter = pi.PiAdapter(tmp_path, terminal_backend="os-sandbox")
    presentation: JsonObject = {"context": {}, "references": "untrusted override"}
    evidence: JsonObject = {"task": "verified", "presentation": presentation}
    trusted: JsonObject = {"context": {}, "references": {"skill": "trusted skill"}}
    guidance = AsyncMock(return_value=trusted, side_effect=guidance_error)
    monkeypatch.setattr(adapter, "_with_presentation_references", guidance)
    runner = AsyncMock(return_value={"accepted": True})
    monkeypatch.setattr(adapter, "_stage_runner", runner)
    handle = SessionHandle(
        session_id="conversation",
        adapter_session_ref="conversation",
        capabilities=HarnessCapabilities(),
    )
    context = RequestContext(user_id="owner")
    tool = AsyncMock()

    await adapter.prepare_project_report(
        handle, "dataset_analysis", evidence, context, tool
    )

    guidance.assert_awaited_once_with(presentation)
    expected: JsonObject = {"task": "verified"}
    if guidance_error is None:
        expected["presentation"] = trusted
    runner.assert_awaited_once_with(
        "conversation", "dataset_analysis", expected, context, tool, "stage_delivery"
    )
    assert evidence["presentation"] == presentation
    assert presentation["references"] == "untrusted override"


async def test_presentation_runs_in_an_ungrouped_private_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    context = RequestContext(user_id="owner", profile_id="profile")
    adapter = pi.PiAdapter(tmp_path, terminal_backend="os-sandbox")
    session = Mock(
        context=context,
        config={"model": {}},
        model_configuration={"api_key": "test"},
    )
    monkeypatch.setattr(adapter, "_session", lambda _: session)
    runner = Mock()
    runner.start = AsyncMock(return_value={"accepted": True})
    runner.close = AsyncMock()
    factory = Mock(return_value=runner)
    monkeypatch.setattr(pi, "PiRunnerProcess", factory)
    report_group = Mock()
    monkeypatch.setattr(adapter._stage_report_observations, "begin", report_group)
    tool = AsyncMock()

    assert await adapter._stage_runner(
        "conversation", "stage_presentation", {}, context, tool, "stage_presentation"
    ) == {"accepted": True}

    config = runner.start.await_args.args[0]
    assert config["mode"] == "stage_presentation"
    assert config["stage_deadline_ms"] == 620_000
    assert config["stage_observation_grouped"] is False
    assert config["observation_job_id"] is None
    runner.close.assert_awaited_once()
    report_group.assert_not_called()
    tool.assert_not_awaited()
    assert session.runner.mock_calls == []
