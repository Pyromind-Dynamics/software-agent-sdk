import base64
import json

import httpx
import pytest

from harness_adapter.actor_workspace import ActorTransport
from harness_adapter.codex_adapter.actor_process import ActorProcess
from harness_adapter.codex_adapter.rpc import CodexRpcError


@pytest.fixture
async def actor_process():
    process = ActorProcess(
        ActorTransport("http://router.example", "owner/appv15"),
        "/workspace/session",
        ["codex", "exec-server"],
    )
    await process._client.aclose()
    calls = []

    def install(handler):
        def route(request):
            calls.append(request)
            assert request.headers["ate-target-actor"] == "owner/appv15"
            return handler(request)

        process._client = httpx.AsyncClient(
            base_url="http://router.example/",
            headers={"ate-target-actor": "owner/appv15"},
            transport=httpx.MockTransport(route),
        )
        return process, calls

    yield install
    await process.close()


def actor_output(data, *, offset=None, truncated=False):
    return httpx.Response(
        200,
        json={
            "status": "running",
            "stdout": base64.b64encode(data).decode(),
            "stderr": "",
            "stdout_offset": len(data) if offset is None else offset,
            "stderr_offset": 0,
            "stdout_truncated": truncated,
            "stderr_truncated": False,
        },
    )


async def test_actor_lost_launch_receipt_reconciles_without_replaying(actor_process):
    ready = b'{"actor_channel_ready":true}\n'
    message = json.dumps({"text": "就绪"}, ensure_ascii=False).encode() + b"\n"
    pages = iter(
        [
            httpx.Response(404),
            actor_output(ready),
            actor_output(message[:11], offset=len(ready) + 11),
            actor_output(message[11:], offset=len(ready) + len(message)),
        ]
    )

    def handler(request):
        if request.url.path == "/exec":
            raise httpx.ReadTimeout("launch receipt lost", request=request)
        if request.method == "GET":
            return next(pages)
        return httpx.Response(200, json={})

    process, calls = actor_process(handler)
    await process.start()
    assert await process.read() == {"text": "就绪"}
    await process.send({"id": 1, "method": "test"})
    await process.close()
    launches = [r for r in calls if r.url.path == "/exec"]
    assert len(launches) == 1
    run_id = json.loads(launches[0].content)["run_id"]
    assert all(run_id in r.url.path for r in calls if r.method == "GET")
    writes = [r for r in calls if r.method == "PUT"]
    assert len(writes) == 1
    assert writes[0].url.params["path"].endswith("/0.json")
    assert json.loads(writes[0].content) == {"id": 1, "method": "test"}
    assert calls[-1].url.path == f"/exec/{run_id}/cancel"


@pytest.mark.parametrize("offset,truncated", [(999, False), (None, True)])
async def test_actor_rejects_lost_output(actor_process, offset, truncated):
    def handler(request):
        if request.method == "GET":
            return actor_output(b"{}\n", offset=offset, truncated=truncated)
        return httpx.Response(200, json={})

    process, _ = actor_process(handler)
    with pytest.raises(CodexRpcError, match="output was lost"):
        await process.start()
