import asyncio

import pytest

from harness_adapter.pi_adapter import stage_report_observations as telemetry
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext


@pytest.mark.asyncio
async def test_stage_report_waits_for_active_attempts_and_exports_single_phase(
    monkeypatch,
):
    reports = telemetry.StageReportObservations()
    key = ("conversation", "project", 1, "data")
    started = asyncio.Event()
    exported = []

    async def export(group, report):
        assert group == key
        exported.append(report)
        started.set()

    monkeypatch.setattr(reports, "_export", export)
    monkeypatch.setattr(telemetry, "_DELIVERY_IDLE_SECONDS", 0)
    first = reports.begin(key, "Delivery", "dataset_analysis", start_ms=100)
    first_runner: JsonObject = {
        "start_ms": 100,
        "end_ms": 200,
        "outcome": "error",
        "timeout_source": "runner_deadline",
    }
    reports.finish(key, "Delivery", runner=first_runner)
    assert reports.begin(key, "Delivery", "dataset_analysis") == first
    await reports.close(key[0])
    assert exported == []

    reports.finish(key, "Delivery")
    await asyncio.wait_for(started.wait(), timeout=1)
    (report,) = exported
    (phase,) = report.phases.values()
    assert report.trace_id == first["traceId"]
    assert phase.span_id == first["spanId"]
    assert phase.start_ms == 100
    assert phase.end_ms >= 200
    assert phase.runners == [first_runner]
    await reports.close(key[0])
    assert len(exported) == 1


@pytest.mark.parametrize("scenario", ["deadline", "rpc_error", "superseded"])
async def test_stage_runner_retains_host_terminal_observation(
    monkeypatch, tmp_path, scenario
):
    from time import monotonic
    from types import SimpleNamespace

    from harness_adapter.pi_adapter import adapter as pi
    from harness_adapter.pi_adapter.runner import PiRunnerError

    context = RequestContext(user_id="owner", profile_id="profile")
    adapter = pi.PiAdapter(tmp_path, terminal_backend="os-sandbox")
    session = SimpleNamespace(
        context=context, config={"model": {}}, model_configuration={"api_key": "test"}
    )
    monkeypatch.setattr(adapter, "_session", lambda _: session)
    reports = []

    async def export(key, report):
        expected_scope = (
            (1, "data") if scenario == "superseded" else (None, "checkpoint")
        )
        assert key[:4] == ("conversation", "project", *expected_scope)
        reports.append(report)

    class Runner:
        start_response_at = None

        def __init__(self, *, request_handler, **kwargs):
            self.request = request_handler

        async def start(self, config):
            assert config["stage_observation_grouped"]
            if scenario == "deadline":
                await asyncio.Future()
            parent = await self.request("stage.observation.begin", {})
            assert parent["traceId"]
            outcome = "error" if scenario == "rpc_error" else "superseded"
            code = (
                "analysis_error" if scenario == "rpc_error" else "delivery_superseded"
            )
            await self.request(
                "stage.observation.end", {"outcome": outcome, "error_code": code}
            )
            self.start_response_at = monotonic()
            if scenario == "rpc_error":
                raise PiRunnerError("bad runner result")
            return {"accepted": False}

        async def close(self):
            pass

    async def deny(*args):
        raise AssertionError("No business tool expected")

    monkeypatch.setattr(pi, "PiRunnerProcess", Runner)
    monkeypatch.setattr(pi, "_stage_trace_env_enabled", lambda: True)
    monkeypatch.setattr(adapter._stage_report_observations, "_export", export)
    with monkeypatch.context() as patch:
        if scenario == "deadline":
            timeout = asyncio.timeout
            patch.setattr(asyncio, "timeout", lambda _: timeout(0.01))
        if scenario == "superseded":
            call = adapter._stage_runner(
                "conversation",
                "dataset_analysis",
                {
                    "project_id": "project",
                    "plan_sequence": 1,
                    "stage_id": "data",
                    "report_evidence_key": "evidence",
                },
                context,
                deny,
                "stage_delivery",
            )
        else:
            call = adapter._stage_runner(
                "conversation",
                "checkpoint_summary",
                {"reports": []},
                context,
                deny,
                "stage_analysis",
                observation_key="evidence",
                checkpoint_scope=("project", "checkpoint"),
            )
        if scenario == "deadline":
            with pytest.raises(TimeoutError):
                await call
        elif scenario == "rpc_error":
            with pytest.raises(PiRunnerError, match="bad runner result"):
                await call
        else:
            assert await call == {"accepted": False}
    await adapter._stage_report_observations.close("conversation")
    (report,) = reports
    phase = "Delivery" if scenario == "superseded" else "Analysis"
    (runner,) = report.phases[phase].runners
    assert runner["evidence_key"] == "evidence"
    assert runner["runner_attempt_id"]
    if scenario == "deadline":
        assert runner["timeout_source"] == "runner_deadline"
        assert runner["export_wait_ms"] is None
    else:
        assert runner["outcome"] == (
            "error" if scenario == "rpc_error" else "superseded"
        )
        assert runner["export_wait_ms"] is not None
        assert runner["error_code"] == (
            "analysis_error" if scenario == "rpc_error" else "delivery_superseded"
        )
