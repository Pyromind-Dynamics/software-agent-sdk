import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from pyromind_agent_server.api import echomind_observations as api
from pyromind_agent_server.dependencies import check_session_api_key
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.dashboards import DashboardQuery
from pyromind_runtime.ports.harness import (
    ProjectPresentationAgent,
    ProjectPresentationError,
    SessionHandle,
)

from .test_dashboards import dashboard_runtime as dashboard_runtime


HTML = (
    "<!doctype html><html><head></head><body>"
    '<section data-rsi-section="data">Metrics</section>'
    '<section data-rsi-section="report">Report</section>'
    "<script>async function read() {const t = await pyromind.getTask();"
    'if(t.capabilities.includes("getMetrics")) await pyromind.getMetrics({});}'
    "</script></body></html>"
)


async def test_display_revision_uses_background_worker_without_main_or_experiment_queue(
    dashboard_runtime,
    monkeypatch,
):
    runtime, context, _, original = dashboard_runtime
    adapter = Mock(spec=["prepare_project_presentation", "send"])
    adapter.prepare_project_presentation = AsyncMock()
    runtime.adapters["pi"] = adapter
    active = SimpleNamespace(
        adapter=adapter,
        handle=SessionHandle(
            session_id="c", adapter_session_ref="c", capabilities=HarnessCapabilities()
        ),
        inflight=0,
    )
    runtime._active["c"] = active
    monkeypatch.setattr(runtime, "_ensure_active", AsyncMock())
    executed = asyncio.Event()

    async def execute(handle, evidence, caller, tool):
        assert caller == context
        assert evidence["direction"] == "突出 Loss\n精简说明"
        assert evidence["context"]["project_node_id"] == "train"
        await tool("inspect_dashboard", {})
        result = await tool("register_dashboard", {"html": HTML})
        assert result["accepted"] is True
        executed.set()

    adapter.prepare_project_presentation.side_effect = execute
    try:
        job = await runtime.request_dashboard_authoring(
            "c",
            "p",
            DashboardQuery(project_node_id="train"),
            "突出 Loss\n精简说明",
            "request-1",
            context,
        )
        await asyncio.wait_for(executed.wait(), timeout=2)
        await runtime._dashboard_authoring.stop()
        finished = await runtime.get_dashboard_authoring_job(
            "c", "p", job.job_id, context
        )
        assert finished.status == "succeeded"
        assert finished.template_id
        snapshot = await runtime.get_snapshot("c", context)
        assert snapshot.experiment_executions == original.experiment_executions
        assert snapshot.experiment_queue == original.experiment_queue
        adapter.prepare_project_presentation.assert_awaited_once()
        adapter.send.assert_not_called()
        assert active.inflight == 0
    finally:
        await runtime._dashboard_authoring.stop()


async def test_authoring_http_returns_small_status_and_preserves_user_direction(
    dashboard_runtime,
    monkeypatch,
):
    runtime, context, _, _ = dashboard_runtime
    runtime.adapters["pi"] = Mock(spec=ProjectPresentationAgent)
    gate = asyncio.Event()

    async def execute(conversation_id, evidence, context, tool):
        await gate.wait()
        await tool("register_dashboard", {"html": "<p>sensitive-data</p>"})
        raise ProjectPresentationError("presentation_deadline")

    runtime._dashboard_authoring._execute = execute
    monkeypatch.setattr(api, "get_product_runtime", lambda request: runtime)
    monkeypatch.setattr(
        api,
        "_load_project",
        lambda *args, **kwargs: (
            context,
            SimpleNamespace(
                project=SimpleNamespace(
                    project_id="p",
                    conversation_id="c",
                )
            ),
            None,
        ),
    )
    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[check_session_api_key] = lambda: None
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            path = "/api/echomind/projects/p/observations/dashboard-authoring"
            payload = {
                "project_node_id": "train",
                "direction": "用表格\n保留原值",
                "request_id": "retry-1",
            }
            response = await client.post(path, json=payload)
            assert response.status_code == 202, response.text
            body = response.json()
            assert set(body) == {"job_id", "status", "template_id", "error_code"}
            repeated = await client.post(path, json=payload)
            assert repeated.json()["job_id"] == body["job_id"]
            status = await client.get(f"{path}/{body['job_id']}")
            assert status.status_code == 200
            assert "candidate" not in status.json()
            jobs = await runtime._dashboard_authoring.list_jobs("c")
            assert len(jobs) == 1 and jobs[0].direction == payload["direction"]
            blank = await client.post(path, json={**payload, "direction": "   "})
            assert blank.status_code == 422
            gate.set()
            await asyncio.gather(*runtime._dashboard_authoring._tasks.values())
            failed = await client.get(f"{path}/{body['job_id']}")
            result = failed.json()
            assert result["status"] == "failed"
            assert result["error_code"] == "presentation_deadline"
            assert result["presentation_issues"][0].startswith("invalid_html:")
            assert "sensitive-data" not in failed.text
            assert "direction" not in result
    finally:
        await runtime._dashboard_authoring.stop()
