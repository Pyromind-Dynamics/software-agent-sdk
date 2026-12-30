import asyncio

import httpx

from pyromind_agent_server.task_monitor_worker import run_worker


async def test_monitor_retries_transient_errors_and_exits_on_revoked_token(monkeypatch):
    responses = iter(
        [
            (503, {}),
            (403, {"detail": "gateway"}),
            (200, {"checked": 1}),
            (403, {"detail": "Invalid task monitor credential"}),
        ]
    )
    seen = []

    def respond(request):
        status, body = next(responses)
        seen.append(status)
        return httpx.Response(status, json=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    await asyncio.wait_for(run_worker("http://localhost", "dummy", idle_interval=0), 2)
    assert seen == [503, 403, 200, 403]
