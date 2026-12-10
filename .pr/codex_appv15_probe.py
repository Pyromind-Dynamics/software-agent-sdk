"""Controlled native Codex/Actor experiment, without platform SDK credentials."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import secrets
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import psutil
from aiohttp import WSMsgType, web
from pydantic import SecretStr

from harness_adapter.actor_workspace import ActorTransport
from harness_adapter.codex_adapter.environment import CodexEnvironment
from harness_adapter.codex_adapter.rpc import CodexRpcClient, RpcObject
from harness_adapter.codex_adapter.settings import CodexSettings
from pyromind_common.sdk.conversation.secret_registry import SecretRegistry
from pyromind_common.sdk.secret import StaticSecret


ROOT = Path(".agent_tmp/codex-appv15-native")
BROKER = """
import json,os,subprocess,sys,time,threading,shutil
from pathlib import Path
control=Path(sys.argv[1]);control.mkdir(mode=0o700)
env={"PATH":"/usr/local/bin:/usr/bin:/bin","HOME":sys.argv[3],"LANG":"C.UTF-8"}
p=subprocess.Popen([sys.argv[2],"exec-server","--listen","stdio"],
                   stdin=subprocess.PIPE,env=env)
print(json.dumps({"actor_channel_ready":True}),flush=True)
def forward():
    seq=0
    while p.poll() is None:
        path=control/(str(seq)+".json")
        try:
            body=path.read_bytes()
            if not body.endswith(b"\\n"):
                time.sleep(.02);continue
            json.loads(body)
        except (FileNotFoundError,ValueError):
            time.sleep(.02);continue
        p.stdin.write(body);p.stdin.flush();path.unlink();seq+=1
threading.Thread(target=forward,daemon=True).start()
try:
    sys.exit(p.wait())
finally:
    if p.poll() is None:
        p.terminate();p.wait(timeout=5)
    shutil.rmtree(control)
"""


class ActorChannel:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.run_id = uuid4().hex
        self.control = state["workspace"] + "/channel-" + self.run_id
        self.client = httpx.AsyncClient(
            base_url=state["router"],
            headers={"ate-target-actor": state["actor_target"]},
            timeout=15,
        )
        self.offsets = {"stdout": 0, "stderr": 0}
        self.buffer = b""
        self.sequence = 0

    async def start(self) -> None:
        response = await self.client.post(
            "/exec",
            json={
                "run_id": self.run_id,
                "command": [
                    "python3",
                    "-I",
                    "-u",
                    "-c",
                    BROKER,
                    self.control,
                    self.state["identity"]["executable"],
                    self.state["identity"]["home"],
                ],
                "cwd": self.state["workspace"],
                "timeout_seconds": 600,
            },
        )
        response.raise_for_status()
        async with asyncio.timeout(30):
            assert await self.read() == {"actor_channel_ready": True}

    async def read(self) -> RpcObject:
        while True:
            if b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                return json.loads(line)
            if len(self.buffer) > 4 * 1024 * 1024:
                raise ValueError("Actor frame exceeded its limit")
            response = await self.client.get(
                "/exec/" + self.run_id,
                params={
                    name + "_offset": value for name, value in self.offsets.items()
                },
            )
            response.raise_for_status()
            view = response.json()
            for stream in self.offsets:
                chunk = base64.b64decode(view[stream], validate=True)
                if view[stream + "_offset"] != self.offsets[stream] + len(chunk):
                    raise ValueError("Actor process output was lost")
                self.offsets[stream] += len(chunk)
                if stream == "stdout":
                    self.buffer += chunk
            if view["status"] != "running" and not self.buffer:
                raise EOFError("Actor process ended")
            if not self.buffer:
                await asyncio.sleep(0.05)

    async def send(self, payload: RpcObject) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode() + b"\n"
        if len(body) > 4 * 1024 * 1024:
            raise ValueError("Actor frame exceeded its limit")
        response = await self.client.put(
            "/files",
            params={"path": self.control + "/" + str(self.sequence) + ".json"},
            content=body,
        )
        response.raise_for_status()
        self.sequence += 1

    async def close(self) -> None:
        try:
            response = await self.client.post("/exec/" + self.run_id + "/cancel")
            response.raise_for_status()
        finally:
            await self.client.aclose()


def server_environment() -> dict[str, str]:
    for process in psutil.process_iter(["cmdline", "cwd"]):
        try:
            if process.info["cwd"] == str(Path.cwd()) and "pyromind_agent_server" in (
                process.info["cmdline"] or []
            ):
                return process.environ()
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    raise RuntimeError("Configured development server is unavailable")


async def main() -> None:
    logging.disable(logging.CRITICAL)
    ROOT.mkdir(mode=0o700, exist_ok=True)
    state = json.loads(Path(".agent_tmp/codex-appv15-probe-state.json").read_text())
    env = server_environment()
    settings = CodexSettings(
        binary=env["PYROMIND_CODEX_BINARY"],
        base_url=env["LLM_BASE_URL"],
        api_key=SecretStr(env["OPENAI_API_KEY"]),
    )
    registry = SecretRegistry()
    registry.update_secrets({"MODEL_KEY": StaticSecret(value=settings.api_key)})
    registry.get_secret_value("MODEL_KEY")
    result: dict[str, Any] = {"actor_target": state["actor_target"]}
    done = asyncio.Event()
    channel = ActorChannel(state)
    token = secrets.token_urlsafe(32)

    async def connect(request: web.Request) -> web.StreamResponse:
        if not secrets.compare_digest(
            request.headers.get("Authorization", ""), "Bearer " + token
        ):
            raise web.HTTPUnauthorized()
        socket = web.WebSocketResponse(heartbeat=30, max_msg_size=4 * 1024 * 1024)
        await socket.prepare(request)

        async def to_actor() -> None:
            async for message in socket:
                if message.type != WSMsgType.TEXT:
                    return
                await channel.send(json.loads(message.data))

        async def to_host() -> None:
            while True:
                await socket.send_json(await channel.read())

        tasks = [asyncio.create_task(to_actor()), asyncio.create_task(to_host())]
        try:
            completed, _ = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
            for task in completed:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await socket.close()
        return socket

    async def native_request(method: str, _params: RpcObject) -> RpcObject:
        if method.endswith("/requestApproval"):
            return {"decision": "accept"}
        raise PermissionError("No business tools are authorized for this probe")

    async def notification(method: str, params: RpcObject) -> None:
        if method == "item/completed":
            item = params["item"]
            result.setdefault("items", []).append(item)
        elif method == "turn/completed":
            result["turn"] = params["turn"]
            done.set()
        elif method == "error":
            result.setdefault("errors", []).append(params)

    async def exited(error: Exception) -> None:
        result["rpc_exit"] = type(error).__name__
        done.set()

    app = web.Application()
    app.router.add_get("/", connect)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=3)
    home = ROOT.resolve() / "home"
    rpc = CodexRpcClient(
        command=settings.command(),
        home=home,
        environment=settings.process_environment(home),
        request_handler=native_request,
        notification_handler=notification,
        exit_handler=exited,
        timeout=60,
    )
    try:
        await channel.start()
        result["actor_process_started"] = True
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        url = f"ws://127.0.0.1:{runner.addresses[0][1]}/"
        environment = CodexEnvironment(
            state["actor_target"], state["workspace"], url, SecretStr(token)
        )
        await settings.initialize(rpc)
        await environment.connect(rpc)
        result["native_environment_ready"] = True
        print("Native Codex environment connected to appv15", flush=True)
        thread = await rpc.request(
            "thread/start",
            {
                "model": settings.model,
                "modelProvider": "product",
                "cwd": state["workspace"],
                "approvalPolicy": "on-request",
                "sandbox": "workspace-write",
                "developerInstructions": (
                    "Controlled connectivity probe. Use the selected remote Actor "
                    "environment. Only read/write files under the supplied cwd. "
                    "No training, platform calls, environment inspection or secrets."
                ),
                "config": {"shell_environment_policy": {"inherit": "none"}},
                "environments": [environment.selection()],
                "dynamicTools": [],
                "selectedCapabilityRoots": [],
                "allowProviderModelFallback": False,
            },
        )
        result["thread_id"] = thread["thread"]["id"]
        result["model"] = thread["model"]
        await rpc.request(
            "turn/start",
            {
                "threadId": result["thread_id"],
                "input": [
                    {
                        "type": "text",
                        "text": (
                            "请在当前远端工作目录实际执行 pwd，将 UTF-8 文本 "
                            "Codex 已连通 appv15\\n 写入 actor-native-proof.txt，"
                            "再读回它。用一句中文报告读回内容。不要提交训练任务。"
                        ),
                    }
                ],
                "sandboxPolicy": {
                    "type": "externalSandbox",
                    "networkAccess": "enabled",
                },
            },
        )
        await asyncio.wait_for(done.wait(), timeout=240)
        proof = await asyncio.to_thread(
            ActorTransport(state["router"], state["actor_target"]).read_file,
            state["workspace"] + "/actor-native-proof.txt",
        )
        result["independently_read_proof"] = proof.decode()
        result["passed"] = "Codex 已连通 appv15" in proof.decode()
    except Exception as error:
        result["passed"] = False
        result["error"] = registry.mask_secrets_in_output(str(error))
        result["error_type"] = type(error).__name__
    finally:
        await rpc.close()
        await runner.cleanup()
        await channel.close()
        result["owned_actor_process_cancelled"] = True
        (ROOT / "result.json").write_text(
            registry.mask_secrets_in_output(
                json.dumps(result, ensure_ascii=False, indent=2)
            )
        )
    print(json.dumps({k: v for k, v in result.items() if k not in {"items", "turn"}}))


if __name__ == "__main__":
    asyncio.run(main())
