from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from harness_adapter.pi_adapter import PiAdapter
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.ports.harness import ProjectReportError, SessionHandle


@pytest.mark.parametrize(
    ("result", "error_code"),
    [
        ({"accepted": True}, None),
        ({"accepted": False, "errorCode": "model_error"}, "model_error"),
        ({"accepted": False, "errorCode": "model_aborted"}, "model_aborted"),
        (
            {"accepted": False, "errorCode": "delivery_incomplete"},
            "delivery_incomplete",
        ),
        (
            {"accepted": False, "errorCode": "delivery_superseded"},
            "delivery_superseded",
        ),
        ({"accepted": False, "errorCode": "invalid_report"}, "invalid_report"),
        ({"accepted": False}, "delivery_incomplete"),
        (
            {"accepted": False, "errorCode": "Bearer private-value"},
            "delivery_incomplete",
        ),
    ],
)
async def test_report_delivery_preserves_safe_runner_failure_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    result: JsonObject,
    error_code: str | None,
):
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    runner = AsyncMock(return_value=result)
    monkeypatch.setattr(adapter, "_stage_runner", runner)
    handle = SessionHandle(
        session_id="conversation",
        adapter_session_ref="conversation",
        capabilities=HarnessCapabilities(),
    )
    context = RequestContext(user_id="owner")
    evidence: JsonObject = {"run_id": "attempt"}
    tool = AsyncMock()
    call = adapter.prepare_project_report(
        handle, "dataset_analysis", evidence, context, tool
    )

    if error_code is None:
        assert await call is None
    else:
        with pytest.raises(ProjectReportError) as failure:
            await call
        assert failure.value.code == error_code
        assert str(failure.value) == error_code
    runner.assert_awaited_once_with(
        "conversation", "dataset_analysis", evidence, context, tool, "stage_delivery"
    )


@pytest.mark.parametrize(
    ("results", "error_code"),
    [
        ([{"accepted": False, "errorCode": "model_error"}, {"accepted": True}], None),
        (
            [{"accepted": False, "errorCode": "model_error"}] * 2,
            "model_error",
        ),
        ([{"accepted": False, "errorCode": "invalid_report"}], "invalid_report"),
        ([{"accepted": True}], None),
    ],
)
async def test_optional_presentation_model_failure_retries_only_the_report_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    results: list[JsonObject],
    error_code: str | None,
):
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    presentation: JsonObject = {"context": {"stage_type": "train"}}
    monkeypatch.setattr(
        adapter,
        "_with_presentation_references",
        AsyncMock(return_value=presentation),
    )
    runner = AsyncMock(side_effect=results)
    monkeypatch.setattr(adapter, "_stage_runner", runner)
    handle = SessionHandle(
        session_id="conversation",
        adapter_session_ref="conversation",
        capabilities=HarnessCapabilities(),
    )
    context = RequestContext(user_id="owner")
    evidence: JsonObject = {
        "known_outputs": {"model": "/workspace/model"},
        "evidence_paths": ["/workspace/metrics.json"],
        "presentation": presentation,
    }
    tool = AsyncMock()
    call = adapter.prepare_project_report(
        handle, "train_analysis", evidence, context, tool
    )
    if error_code is None:
        assert await call is None
    else:
        with pytest.raises(ProjectReportError, match=error_code):
            await call

    assert runner.await_count == len(results)
    for index, invocation in enumerate(runner.await_args_list):
        actual = invocation.args[2]
        assert actual["known_outputs"] == evidence["known_outputs"]
        assert actual["evidence_paths"] == evidence["evidence_paths"]
        assert ("presentation" in actual) is (index == 0)
        assert invocation.args[4] is tool
    assert evidence["presentation"] == presentation
