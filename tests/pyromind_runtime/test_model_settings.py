import asyncio
import json

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from harness_adapter.pi_adapter import PiAdapter
from harness_adapter.pi_adapter.adapter import _restored_model_configuration
from pyromind_agent_server.api.router import create_product_router
from pyromind_agent_server.api.schemas import AgentLLMConfig
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.commands import CancelCommand, UserMessageCommand
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_chat import CHAT_PREFIX, MANAGER_PROFILE
from pyromind_runtime.ports.harness import DelegatedRole, SessionSpec

from .test_native_preparation import stream
from .test_preparation import preparation_setup as preparation_setup
from .test_product_api import _app


@pytest.mark.parametrize("interrupt", [True, False])
async def test_settings_only_affect_new_sessions_even_after_reattach(
    tmp_path, monkeypatch, preparation_setup, interrupt
):
    requests = []
    release = asyncio.Event()

    async def reply(request):
        body = await request.json()
        requests.append(
            (request.path, body["model"], request.headers.get("Authorization"))
        )
        await asyncio.wait_for(release.wait(), 10)
        return stream()

    app = web.Application()
    app.router.add_post("/{gateway}/chat/completions", reply)
    root = tmp_path / "conversations"
    ctx = RequestContext(user_id="42", profile_id=MANAGER_PROFILE)
    adapter = PiAdapter(root, terminal_backend="os-sandbox")
    store, _, policy = preparation_setup
    runtime = ConversationRuntime(root, adapter, preparation_store=store)
    api = _app(tmp_path, runtime)
    api.include_router(create_product_router(ECHOMIND_PRODUCT_PROFILE))
    base = "/api/v2/echomind/conversations"
    endpoint = f"{base}/model-settings"

    async def wait_until(predicate):
        async with asyncio.timeout(15):
            while not predicate():
                await asyncio.sleep(0.05)

    try:
        async with (
            TestServer(app) as server,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api),
                base_url="http://test",
                headers={"x-pyromind-debug-user-id": "42"},
            ) as client,
        ):
            first, second = (
                str(server.make_url("/" + name)) for name in ("one", "two")
            )
            keys = tmp_path / "gateways.json"
            keys.write_text(json.dumps({second: "second-private"}))
            monkeypatch.setenv("ECHOMIND_LLM_GATEWAYS_FILE", str(keys))
            monkeypatch.setenv("OPENAI_API_KEY", "first-private")
            monkeypatch.setenv("LLM_BASE_URL", first)
            monkeypatch.setenv("LLM_MODEL", "first-model")
            monkeypatch.setenv("APP_ENV", "dev")
            changed = {"model": "second-model", "base_url": second}
            initial = AgentLLMConfig(base_url=None).echomind_configuration("42")
            assert initial["base_url"] == first
            assert initial["key_ref"] and "api_key" not in initial
            managed = AgentLLMConfig.model_validate(
                {**changed, "use_gateway": True}
            ).echomind_configuration("42")
            assert managed["managed_gateway"] and "api_key" not in managed
            with pytest.raises(ValueError):
                AgentLLMConfig(
                    model="test", base_url=second + "-other", use_gateway=True
                ).echomind_configuration("42")
            await runtime.create_conversation(
                SessionSpec(
                    conversation_id="main",
                    user_id="42",
                    workspace_root=str(root / "main"),
                    profile_id=MANAGER_PROFILE,
                    tool_allowlist=(),
                    preparation_policy=policy,
                    delegated_roles=(DelegatedRole(name="eval"),),
                    model_configuration=initial,
                ),
                ctx,
            )
            before = (root / "main/pi/session.json").read_bytes()
            locked = f"{base}/main/model-settings"
            expected = {
                "model": "first-model",
                "base_url": first,
                "api_key_configured": True,
            }
            assert (await client.get(locked)).json() == expected
            denied = await client.get(locked, headers={"x-pyromind-debug-user-id": "7"})
            assert denied.status_code == 404
            assert "first-model" not in denied.text
            response = await client.get(endpoint)
            token_plan = "https://token-plan-cn-east-1.pyromind-asia.cn/v1"
            assert token_plan in response.json()["gateways"]
            assert response.json()["requires_api_key"] == [token_plan]
            assert "private" not in response.text
            assert (
                await client.put(endpoint, json={**changed, "base_url": token_plan})
            ).status_code == 422
            assert (
                await client.put(f"{base}/main/model-settings", json=changed)
            ).status_code in (404, 405)
            assert (await client.put(endpoint, json=changed)).json() == changed
            manual = str(server.make_url("/manual"))
            for invalid in (
                "https://user:pwd@example.org/v1",
                "https://example.org/v1?key=x",
                "https://example.org/v1#token",
                "http://example.org/v1",
                "https://example.org:98765",
                "https://",
                "file:///tmp/model",
            ):
                bad = await client.put(
                    endpoint,
                    json={**changed, "base_url": invalid, "api_key": "custom-secret"},
                )
                assert bad.status_code == 422 and "custom-secret" not in bad.text
            assert (
                await client.put(endpoint, json={**changed, "base_url": manual})
            ).status_code == 422
            prepared = await client.put(
                f"{base}/model-settings",
                json={
                    **changed,
                    "base_url": manual + "/chat/completions/",
                    "api_key": "custom-secret",
                },
            )
            assert prepared.status_code == 200 and "custom-secret" not in prepared.text
            choice = prepared.json()
            assert choice["key_ref"] and choice["base_url"] == manual
            assert (
                manual
                not in (await client.get(f"{base}/model-settings")).json()["gateways"]
            )
            vault = tmp_path / "model-credentials"
            assert not any(
                b"custom-secret" in path.read_bytes() for path in vault.iterdir()
            )
            assert all(path.stat().st_mode & 0o077 == 0 for path in vault.iterdir())
            config = AgentLLMConfig.model_validate({**choice, "use_gateway": True})
            assert config.echomind_configuration("42")["key_ref"] == choice["key_ref"]
            with pytest.raises(ValueError):
                config.echomind_configuration("7")
            assert (
                await client.put(endpoint, json={**choice, "base_url": first})
            ).status_code == 422
            assert (await client.put(endpoint, json=choice)).json() == choice
            assert (root / "main/pi/session.json").read_bytes() == before

            async def send(command: str) -> None:
                await runtime.submit_command(
                    "main",
                    UserMessageCommand(
                        command_id=command, content=(TextContent(text="say OK"),)
                    ),
                    ctx,
                )

            await send("first")
            await wait_until(lambda: requests)
            assert (
                await client.put(f"{base}/main/model-settings", json=choice)
            ).status_code in (404, 405)
            monkeypatch.setenv("LLM_BASE_URL", second)
            monkeypatch.setenv("OPENAI_API_KEY", "rotated")
            monkeypatch.setenv("LLM_MODEL", "second-model")
            keys.write_text("{}")
            replacement = await client.put(
                endpoint, json={**changed, "api_key": "new-secret"}
            )
            assert (
                replacement.status_code == 200 and "new-secret" not in replacement.text
            )
            assert (await client.get(locked)).json() == expected
            if interrupt:
                await runtime.submit_command(
                    "main", CancelCommand(command_id="pause"), ctx
                )
            release.set()
            await wait_until(
                lambda: (
                    not adapter._sessions["main"].running
                    and not adapter._sessions["main"].files.load_inflight()
                )
            )
            # Reopen the chat after changing both browser and server defaults.
            await runtime.echomind_chat.open("main", managed, ctx)
            chat = adapter.session_model(CHAT_PREFIX + "main")
            assert (chat.model, chat.base_url, chat.key_ref) == (
                "first-model",
                first,
                initial["key_ref"],
            )
            assert b"first-private" not in before
            await runtime.close()
            adapter = PiAdapter(root, terminal_backend="os-sandbox")
            runtime = ConversationRuntime(root, adapter, preparation_store=store)
            assert len(requests) == 1
            await send("after-restart")
            await wait_until(lambda: len(requests) >= 2)
            assert (
                requests[:2]
                == [("/one/chat/completions", "first-model", "Bearer first-private")]
                * 2
            )
            latest = AgentLLMConfig.model_validate(
                replacement.json()
            ).echomind_configuration("42")
            assert latest["model"] == "second-model" and latest["base_url"] == second
            assert (
                _restored_model_configuration(json.loads(before))["api_key"]
                == "first-private"
            )
            (vault / f"{initial['key_ref']}.json").unlink()
            assert (await client.get(locked)).json() == {
                **expected,
                "api_key_configured": False,
            }
            with pytest.raises(ValueError):
                _restored_model_configuration(json.loads(before))
    finally:
        release.set()
        await runtime.close()


@pytest.mark.parametrize("profile", ["echomind", "echomind-chat"])
def test_legacy_session_never_uses_another_gateways_key(tmp_path, monkeypatch, profile):
    original = "https://original.example/v1"
    keys = tmp_path / "gateways.json"
    monkeypatch.setenv("ECHOMIND_LLM_GATEWAYS_FILE", str(keys))
    monkeypatch.setenv("LLM_BASE_URL", "https://different.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    config = {"model": {"id": "original", "base_url": original}, "profile_id": profile}
    keys.write_text("{}")
    with pytest.raises(ValueError):
        _restored_model_configuration(config)
    keys.write_text(json.dumps({original: "original-private"}))
    assert _restored_model_configuration(config)["api_key"] == "original-private"


def test_model_change_only_requeues_failed_model_analysis():
    from pyromind_runtime.domain.stage_analysis import StageAnalysisJob

    failed = StageAnalysisJob(
        job_id="id",
        project_id="project",
        plan_sequence=4,
        stage_id="train",
        role="train_analysis",
        run_ids=("run",),
        artifact_ids=("v1",),
        report_ids=("v2",),
        status="failed",
        failure_step="model",
    )
    assert failed.for_model_revision(None) == failed
    queued = failed.for_model_revision("gpt")
    assert queued.status == "queued" and queued.failure_step is None
    assert queued.job_id == failed.job_id
    assert queued.for_model_revision("next") == queued
    for state in (
        failed.model_copy(update={"model_revision": "gpt"}),
        failed.model_copy(update={"failure_step": "registration"}),
        queued.model_copy(update={"status": "ready"}),
    ):
        assert state.for_model_revision("gpt") == state


async def test_connection_probe_is_scoped_stateless_and_redacted(tmp_path, monkeypatch):
    requests = []

    async def handle(request):
        payload = await request.json()
        requests.append((request.headers.get("Authorization"), payload))
        model = payload["model"]
        if model == "redirect":
            raise web.HTTPTemporaryRedirect(location="/v1/chat/completions")
        if model == "broken":
            return web.Response(text="not a model response")
        if model == "denied":
            return web.json_response({"error": "echo-secret"}, status=401)
        return web.json_response(
            {"choices": [{"message": {"role": "assistant", "content": "echo-secret"}}]}
        )

    gateway = web.Application()
    gateway.router.add_post("/v1/chat/completions", handle)
    root = tmp_path / "conversations"
    runtime = ConversationRuntime(root, PiAdapter(root, terminal_backend="os-sandbox"))
    api = _app(tmp_path, runtime)
    api.include_router(create_product_router(ECHOMIND_PRODUCT_PROFILE))
    path = "/api/v2/echomind/conversations/model-settings"
    monkeypatch.setenv("APP_ENV", "dev")
    monkeypatch.setenv("ECHOMIND_LLM_GATEWAYS_FILE", str(tmp_path / "gateways.json"))
    (tmp_path / "gateways.json").write_text("{}")
    try:
        async with (
            TestServer(gateway) as server,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api),
                base_url="http://test",
                headers={"x-pyromind-debug-user-id": "42"},
            ) as client,
        ):
            base = str(server.make_url("/v1"))
            monkeypatch.setenv("LLM_BASE_URL", base)
            monkeypatch.setenv("OPENAI_API_KEY", "preset")
            draft = {"model": "test", "base_url": base}
            manual = {**draft, "api_key": "echo-secret"}

            async def check(selection, user="42"):
                result = await client.post(
                    path + "/test",
                    json=selection,
                    headers={"x-pyromind-debug-user-id": user},
                )
                assert result.status_code == 200
                assert "echo-secret" not in result.text
                assert result.json()["latency_ms"] >= 0
                return result.json()

            assert (await check(draft))["ok"]
            assert (await check(manual))["ok"]
            assert requests[0][0] == "Bearer preset"
            assert requests[1][0] == "Bearer echo-secret"
            assert requests[1][1] == {
                "model": "test",
                "messages": [{"role": "user", "content": "Reply OK."}],
                "max_tokens": 16,
                "stream": False,
            }
            assert not (tmp_path / "model-credentials").exists()
            assert not list(root.glob("*/pi/session.json"))
            for model in ("redirect", "broken", "denied"):
                failure = await check({**manual, "model": model})
                assert not failure["ok"]
            assert "401" in failure["message"]
            saved = (await client.put(path, json=manual)).json()
            assert (await check(saved))["ok"]
            assert requests[-1][0] == "Bearer echo-secret"
            assert not (await check(saved, "7"))["ok"]
            assert not (await check({**saved, "base_url": base + "/other"}))["ok"]
            assert not (await check({**saved, "api_key": "conflict"}))["ok"]
            monkeypatch.setenv("LLM_BASE_URL", "https://different.example/v1")
            assert not (await check(manual))["ok"]
            assert len(requests) == 6
    finally:
        await runtime.close()
