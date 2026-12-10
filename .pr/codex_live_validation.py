"""Run against the configured real gateway and platform, without logging secrets."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import traceback
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv


logging.disable(logging.CRITICAL)
SOURCE = Path("/Users/huqingli/Desktop/projs/workflow-workspace/software-agent-sdk")
load_dotenv(SOURCE / ".env.test.local", override=True)
provider = re.search(
    r'^export LLM_BASE_URL="(https?://[^"$]+)"',
    (SOURCE / "start_inference.sh").read_text(),
    re.MULTILINE,
)
assert provider is not None
os.environ["PYROMIND_CODEX_BASE_URL"] = provider[1]
os.environ["PYROMIND_CODEX_API_KEY"] = os.environ["OPENAI_API_KEY"]
os.environ["PYROMIND_ECHOMIND_HARNESS_BACKEND"] = "codex"
os.environ.setdefault("APP_ENV", "prod")
os.environ.setdefault("PYROMIND_PI_TERMINAL_BACKEND", "sandbox")
os.environ["PYROMIND_TASK_MONITOR_ENABLED"] = "1"
os.environ["PYROMIND_TASK_MONITOR_FIRST_DELAY"] = "10"
os.environ["PYROMIND_TASK_MONITOR_INTERVAL"] = "30"
os.environ["PYROMIND_SANDBOX_DATAFLOW_WARMUP"] = "0"
os.environ["EXPERIMENT_DB_BACKEND"] = "sqlite"
ROOT = Path(
    os.getenv("PYROMIND_CODEX_TEST_ROOT")
    or Path(".agent_tmp") / ("codex-product-" + uuid4().hex[:10])
)
ROOT = ROOT.resolve()
assert ROOT.is_relative_to(Path(".agent_tmp").resolve())
ROOT.mkdir(exist_ok=True)
os.environ["EXPERIMENT_SQLITE_PATH"] = str(ROOT / "experiments.sqlite3")
os.environ["PYROMIND_VERSION_DB_PATH"] = str(ROOT / "versions.sqlite3")

import httpx  # noqa: E402
from pydantic import SecretStr  # noqa: E402

from harness_adapter.codex_adapter.adapter import CAPABILITIES  # noqa: E402
from harness_adapter.codex_adapter.rpc import CodexRpcClient  # noqa: E402
from harness_adapter.codex_adapter.sdk_gateway import PlatformSDKGateway  # noqa: E402
from harness_adapter.codex_adapter.state import SessionRecord  # noqa: E402
from harness_adapter.codex_adapter.terminal_channel import TerminalProcess  # noqa: E402
from harness_adapter.codex_adapter.thread import CodexThread  # noqa: E402
from harness_adapter.sandbox_runtime import SandboxExecutionManager  # noqa: E402
from pyromind_agent_server.app import create_app  # noqa: E402
from pyromind_agent_server.bootstrap import ensure_product_runtime  # noqa: E402
from pyromind_agent_server.config import Config  # noqa: E402
from pyromind_agent_server.plan_migrations.__main__ import main as migrate  # noqa: E402
from pyromind_agent_server.server_details_router import (  # noqa: E402
    mark_initialization_complete,
)
from pyromind_agent_server.service_context import ProductServiceContext  # noqa: E402
from pyromind_common.platform.auth import (  # noqa: E402
    get_current_login_user_from_token,
    parse_auth_token_from_cookie_header,
)
from pyromind_common.sdk.conversation.secret_registry import (  # noqa: E402
    SecretRegistry,
)
from pyromind_common.sdk.secret import StaticSecret  # noqa: E402
from pyromind_common.sdk.utils.redact import redact_text_secrets  # noqa: E402
from pyromind_common.tools.utils.platform_env import (  # noqa: E402
    platform_cluster_target,
)
from pyromind_common.tools.utils.pyromind_api_client import get_api_key  # noqa: E402
from pyromind_runtime.domain.context import RequestContext  # noqa: E402
from pyromind_runtime.ports.harness import SessionHandle  # noqa: E402


async def main() -> None:
    migrate()
    cookie = os.environ["PYROMIND_TEST_COOKIE"]
    token = parse_auth_token_from_cookie_header(cookie)
    user = get_current_login_user_from_token(token)
    assert user is not None
    cluster = os.environ["PYROMIND_TEST_X_CLUSTER"]
    config = Config(
        conversations_path=ROOT / "conversations",
        enable_pyromind_jwt_auth=True,
        enable_session_api_key_auth=False,
        static_files_path=None,
    )
    app = create_app(config)
    app.state.conversation_service = ProductServiceContext(config.conversations_path)
    mark_initialization_complete()
    runtime = ensure_product_runtime(app)
    assert runtime is not None
    result = {"phase": "creating", "model": "gpt-6.1-sol"}
    result_path = ROOT / "result.json"

    def save() -> None:
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))

    save()
    print(json.dumps({"artifact": str(result_path)}), flush=True)
    handle = None
    context = RequestContext(
        user_id=str(user.user_id),
        profile_id="echomind",
        cookie=cookie,
        x_cluster=cluster,
    )
    registry = SecretRegistry()
    for name, value in os.environ.items():
        if value and any(word in name for word in ("KEY", "SECRET", "COOKIE", "TOKEN")):
            registry.update_secrets({name: StaticSecret(value=SecretStr(value))})
            registry.get_secret_value(name)
    original_receive = CodexRpcClient._receive

    def receive(client, frame):
        if "error" in frame:
            error = registry.mask_secrets_in_output(json.dumps(frame["error"]))
            result.setdefault("rpc_errors", []).append(redact_text_secrets(error))
        if frame.get("method") in {"error", "thread/environment/disconnected"}:
            diagnostic = registry.mask_secrets_in_output(json.dumps(frame))
            result.setdefault("native_errors", []).append(
                redact_text_secrets(diagnostic)[:4000]
            )
        original_receive(client, frame)

    CodexRpcClient._receive = receive
    original_sdk_handle = PlatformSDKGateway.handle

    async def sdk_handle(gateway, request):
        try:
            return await original_sdk_handle(gateway, request)
        except Exception as error:
            result.setdefault("sdk_errors", []).append(
                {
                    "path": request.path,
                    "method": request.method,
                    "error_type": type(error).__name__,
                    "message": redact_text_secrets(
                        registry.mask_secrets_in_output(str(error))
                    )[:1500],
                    "frames": [
                        f"{frame.name}:{frame.lineno}"
                        for frame in traceback.extract_tb(error.__traceback__)
                    ],
                }
            )
            save()
            raise

    PlatformSDKGateway.handle = sdk_handle
    originals = []
    original_read = TerminalProcess.read

    async def read_terminal(channel):
        try:
            return await original_read(channel)
        except Exception as error:
            result.setdefault("terminal_errors", []).append(
                {
                    "channel": (
                        "executor" if "exec-server" in channel._command else "sdk"
                    ),
                    "error_type": type(error).__name__,
                    "close_code": (
                        channel._socket.close_code
                        if channel._socket is not None
                        else None
                    ),
                }
            )
            save()
            raise

    TerminalProcess.read = read_terminal

    def trace(owner, name):
        original = getattr(owner, name)
        originals.append((owner, name, original))

        async def traced(*args, **kwargs):
            span = {"stage": owner.__name__ + "." + name, "state": "running"}
            result.setdefault("startup_spans", []).append(span)
            started = time.monotonic()
            save()
            try:
                value = await original(*args, **kwargs)
                span["state"] = "completed"
                return value
            except BaseException as error:
                span["state"] = "failed"
                span["error_type"] = type(error).__name__
                span["error"] = redact_text_secrets(
                    registry.mask_secrets_in_output(str(error))
                )
                span["frames"] = [
                    f"{frame.name}:{frame.lineno}"
                    for frame in traceback.extract_tb(error.__traceback__)
                ]
                raise
            finally:
                span["seconds"] = round(time.monotonic() - started, 3)
                save()

        setattr(owner, name, traced)

    for owner, name in (
        (CodexThread, "start"),
        (SandboxExecutionManager, "ensure"),
        (SandboxExecutionManager, "stage_resources"),
        (SandboxExecutionManager, "sdk_python"),
    ):
        trace(owner, name)
    try:
        env, _ = platform_cluster_target(cluster)
        assert token is not None
        platform_key = await asyncio.to_thread(
            get_api_key, env, token, {"cookie": cookie, "x-cluster": cluster}
        )
        registry.update_secrets(
            {"PLATFORM_KEY": StaticSecret(value=SecretStr(platform_key))}
        )
        registry.get_secret_value("PLATFORM_KEY")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
            headers={"Cookie": cookie, "X-Cluster": cluster},
            timeout=900,
        ) as client:
            controlled = os.getenv("PYROMIND_CODEX_TEST_CONTROL") == "1"
            consumed = set()
            async with asyncio.timeout(3600 if controlled else 900):
                created_at = time.monotonic()
                resume_id = os.getenv("PYROMIND_CODEX_TEST_CONVERSATION")
                if resume_id:
                    result["mode"] = "restore_existing_conversation"
                    await runtime._ensure_active(resume_id, context)
                    response = await client.get(
                        f"/api/v2/echomind/conversations/{resume_id}/snapshot"
                    )
                else:
                    result["mode"] = "create_conversation"
                    response = await client.post(
                        "/api/v2/echomind/conversations",
                        json={
                            "llm": {},
                            "message": (
                                Path(
                                    os.environ["PYROMIND_CODEX_TEST_PROMPT_FILE"]
                                ).read_text()
                                if os.getenv("PYROMIND_CODEX_TEST_PROMPT_FILE")
                                else "这是集成测试会话。本轮不要提交平台任务。"
                                "请在终端实际执行 pwd，并用 PYROMIND_SDK_PYTHON "
                                "调用 PyroMindAPIClient(max_retries=0).studio."
                                "get_node_info"
                                "(names='ModelTrainSFTNode')。只确认节点存在，"
                                "不要输出环境变量或凭据。完成后中文简短告知已准备好。"
                            ),
                        },
                    )
                result["create_http_status"] = response.status_code
                result["create_seconds"] = round(time.monotonic() - created_at, 3)
                if response.is_error:
                    result["create_error"] = response.json()
                response.raise_for_status()
                snapshot = response.json()
                conversation_id = snapshot["conversation_id"]
                result["conversation_id"] = conversation_id
                handle = runtime._active[conversation_id].handle
                result["harness_id"] = handle.harness_id
                result["phase"] = "running"
                save()
                for _ in range(1200 if controlled else 300):
                    assert runtime.task_monitor is not None
                    await runtime.task_monitor.check_due(limit=3)
                    control_path = ROOT / "control.json"
                    if controlled and control_path.is_file():
                        control = json.loads(control_path.read_text())
                        if control["id"] not in consumed:
                            consumed.add(control["id"])
                            if control.get("finish"):
                                result["phase"] = control.get("outcome", "completed")
                                break
                            path = control.get("path", "/commands")
                            assert path.startswith("/") and ".." not in path
                            reply = await client.post(
                                f"/api/v2/echomind/conversations/{conversation_id}{path}",
                                json=control["body"],
                            )
                            (ROOT / "control-result.json").write_text(
                                json.dumps(
                                    {
                                        "id": control["id"],
                                        "status": reply.status_code,
                                        "body": reply.json(),
                                    },
                                    ensure_ascii=False,
                                    indent=2,
                                )
                            )
                    response = await client.get(
                        f"/api/v2/echomind/conversations/{conversation_id}/snapshot"
                    )
                    response.raise_for_status()
                    snapshot = response.json()
                    (ROOT / "snapshot.json").write_text(
                        json.dumps(snapshot, ensure_ascii=False, indent=2)
                    )
                    result["status"] = snapshot["status"]
                    result["event_seq"] = snapshot["through_seq"]
                    save()
                    items = snapshot.get("timeline", [])
                    if (
                        any(
                            item.get("role") == "assistant"
                            and item.get("status") == "completed"
                            for item in items
                        )
                        and snapshot["status"] != "running"
                    ):
                        result["phase"] = "ready" if controlled else "completed"
                        if not controlled:
                            break
                    if snapshot["status"] == "error":
                        result["phase"] = "needs_attention" if controlled else "failed"
                        if not controlled:
                            break
                    await asyncio.sleep(3)
    except Exception as error:
        result["error_type"] = type(error).__name__
        result["error_message"] = redact_text_secrets(str(error))
        result["error_frames"] = [
            f"{frame.name}:{frame.lineno}"
            for frame in traceback.extract_tb(error.__traceback__)
        ]
        result["phase"] = "failed"
    finally:
        try:
            await runtime.close()
            if handle is not None:
                await runtime.adapters["codex"].purge(handle, context)
            else:
                for path in config.conversations_path.glob("*/codex/session.json"):
                    record = SessionRecord.model_validate_json(path.read_text())
                    record.authorize(context)
                    await runtime.adapters["codex"].purge(
                        SessionHandle(
                            session_id=record.spec.conversation_id,
                            adapter_session_ref=record.thread_id or "unstarted",
                            harness_id="codex",
                            capabilities=CAPABILITIES,
                        ),
                        context,
                    )
            result["cleanup_requested"] = True
        except Exception as error:
            result["cleanup_error_type"] = type(error).__name__
        save()
        CodexRpcClient._receive = original_receive
        PlatformSDKGateway.handle = original_sdk_handle
        TerminalProcess.read = original_read
        for owner, name, original in originals:
            setattr(owner, name, original)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
