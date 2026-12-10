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
