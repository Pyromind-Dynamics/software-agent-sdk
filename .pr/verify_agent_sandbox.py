"""Run with uv run --env-file .env.test.local python .pr/verify_agent_sandbox.py.

Set PYROMIND_TEST_USER_ID, PYROMIND_TEST_COOKIE (including auth_token),
PYROMIND_TEST_X_CLUSTER (cn-east-1 or cn-east-1#pre) and PYROMIND_SANDBOX_IMAGE
in the local environment file. Use an image meeting the README requirements.

The check requests two 1-CPU / 2-GiB instances, then tries to delete both.
Like normal conversations, probe workspaces persist in the account's Storage.
"""

import asyncio
import os
import secrets
import shlex
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from harness_adapter.pi_adapter.agent_sandbox import AgentSandboxExecutionManager
from harness_adapter.pi_adapter.business_tool_host import ToolExecutionContext
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from pyromind_runtime.domain.context import RequestContext


def setting(name: str) -> str:
    if value := os.getenv(name, "").strip():
        return value
    raise SystemExit(f"Missing {name}")


async def verify() -> None:
    request = RequestContext(
        user_id=setting("PYROMIND_TEST_USER_ID"),
        cookie=setting("PYROMIND_TEST_COOKIE"),
        x_cluster=setting("PYROMIND_TEST_X_CLUSTER"),
    )
    image = setting("PYROMIND_SANDBOX_IMAGE")
    manager = AgentSandboxExecutionManager()
    probe = secrets.token_hex(16)
    path = f"/tmp/pi-probe-{probe}"

    async def release(context: ToolExecutionContext, files: PiSessionFiles) -> None:
        try:
            await manager.delete(context, files)
        finally:
            if record := files.load_sandbox():
                print("Check cleanup", record.get("sandbox_id"), record["name"])

    with TemporaryDirectory() as tmp:
        async with AsyncExitStack() as cleanup:
            instances = []
            for suffix in ("a", "b"):
                cid = f"probe-{probe}-{suffix}"
                files = PiSessionFiles(Path(tmp) / cid)
                context = ToolExecutionContext(
                    conversation_id=cid,
                    workspace_root=Path(tmp) / cid,
                    request_context=request,
                    model_configuration={},
                    extra={"sandbox": {"image": image, "cpu": "1", "memory": "2Gi"}},
                )
                cleanup.push_async_callback(release, context, files)
                endpoint = await manager.ensure(context, files)
                print(cid, endpoint["sandbox_id"], "ready", flush=True)
                ws = await manager.workspace(context, files)
                instances.append((context, files, ws))
            first, files, a = instances[0]
            b = instances[1][2]
            if a.sandbox_id == b.sandbox_id or a.working_dir == b.working_dir:
                raise RuntimeError("Conversations share an execution workspace")
            await asyncio.to_thread(a.checked_command, f"printf %s {probe} > {path}")
            await asyncio.to_thread(b.checked_command, f"test ! -e {path}")
            marker = f"{a.working_dir}/probe.bin"
            payload = secrets.token_bytes(300_000)
            await asyncio.to_thread(a.write_file, marker, payload)
            await manager.pause(first, files)
            resumed = await manager.workspace(first, files)
            if resumed.sandbox_id != a.sandbox_id:
                raise RuntimeError("Resume returned a different sandbox")
            download = Path(tmp) / "verified.bin"
            result = await asyncio.to_thread(resumed.file_download, marker, download)
            if not result.success or download.read_bytes() != payload:
                raise RuntimeError("Storage round trip failed")
            await asyncio.to_thread(
                resumed.checked_command, "rm -- " + shlex.quote(marker)
            )
            python = await manager.sdk_python(first, files)
            await asyncio.to_thread(
                resumed.checked_command,
                shlex.join(
                    [python, "-c", "from pyromind_common.platform import workflows"]
                ),
            )
    print("Agent sandbox isolation, Storage, resume, SDK and cleanup passed")


if __name__ == "__main__":
    try:
        asyncio.run(verify())
    except Exception as error:
        raise SystemExit(f"Live verification failed ({type(error).__name__})") from None
