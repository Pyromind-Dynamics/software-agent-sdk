from __future__ import annotations

import asyncio
import hashlib
import json
import shlex
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, Field, SecretStr
from pyromind_sdk.terminal import (
    async_fetch_terminal_token,
    build_terminal_websocket_url,
)

from harness_adapter.codex_adapter.rpc import CodexRpcError
from harness_adapter.sandbox_runtime import SandboxExecutionManager
from harness_adapter.sandbox_workspace import SandboxWorkspace
from harness_adapter.session_files import SessionFiles
from harness_adapter.tool_context import ToolExecutionContext


class ExecutorIdentity(BaseModel):
    uid: int = Field(ge=0)
    gid: int = Field(ge=0)
    home: str
    executable: str


class SandboxEndpoint(BaseModel):
    base_url: str
    ws_base_url: str
    sandbox_id: str
    api_key: SecretStr
    workspace_path: str
    storage_path: str
    cluster: str

    async def terminal_connection(self) -> tuple[SecretStr, SecretStr]:
        token, base_url = await async_fetch_terminal_token(
            base_url=self.base_url,
            sandbox_id=self.sandbox_id,
            api_key=self.api_key.get_secret_value(),
            cluster=self.cluster,
        )
        return (
            SecretStr(
                build_terminal_websocket_url(
                    base_url=base_url,
                    sandbox_id=self.sandbox_id,
                    command=["/bin/bash", "--noprofile", "--norc"],
                    cwd=self.workspace_path,
                )
            ),
            SecretStr(token),
        )


@dataclass(slots=True)
class PlatformExecutor:
    manager: SandboxExecutionManager
    files: SessionFiles
    workspace: SandboxWorkspace
    endpoint: SandboxEndpoint = field(repr=False)
    identity: ExecutorIdentity

    @classmethod
    async def prepare(
        cls,
        manager: SandboxExecutionManager,
        files: SessionFiles,
        context: ToolExecutionContext,
    ) -> PlatformExecutor:
        endpoint = SandboxEndpoint.model_validate(await manager.ensure(context, files))
        workspace = await manager.workspace(context, files)
        bootstrap = Path(__file__).with_name("remote_bootstrap.py")
        digest = hashlib.sha256(bootstrap.read_bytes()).hexdigest()[:20]
        remote = f"/tmp/pyromind-codex-bootstrap-{digest}.py"
        await asyncio.to_thread(workspace.checked_file_upload, bootstrap, remote)
        result = await asyncio.to_thread(
            workspace.execute_command,
            shlex.join(
                ["python3", remote, endpoint.workspace_path, context.conversation_id]
            ),
            timeout=420,
        )
        if result.exit_code != 0 or result.timeout_occurred:
            raise CodexRpcError("Pinned remote executor bootstrap did not complete")
        records = [
            line.strip().partition("=")[2]
            for line in result.stdout.splitlines()
            if line.strip().startswith("PYROMIND_CODEX_READY=")
        ]
        if len(records) != 1:
            raise CodexRpcError("Remote executor did not return its verified identity")
        identity = ExecutorIdentity.model_validate_json(records[0])
        for value, prefix in (
            (identity.home, "/home/pyromind-codex-"),
            (identity.executable, "/tmp/pyromind-codex-"),
        ):
            if not value.startswith(prefix) or ".." in PurePosixPath(value).parts:
                raise CodexRpcError(
                    "Remote executor returned an invalid installation path"
                )
        return cls(manager, files, workspace, endpoint, identity)

    def command_prefix(self) -> tuple[str, ...]:
        return (
            "env",
            "-i",
            "PATH=/usr/local/bin:/usr/bin:/bin",
            "SHELL=/bin/bash",
            "HOME=" + self.identity.home,
            "LANG=C.UTF-8",
            "setpriv",
            "--reuid=" + str(self.identity.uid),
            "--regid=" + str(self.identity.gid),
            "--clear-groups",
            "--bounding-set=-all",
            "--inh-caps=-all",
            "--ambient-caps=-all",
            "--no-new-privs",
            "--",
        )

    async def write_private_text(
        self, path: str, text: str, *, executable: bool = False
    ) -> None:
        target = PurePosixPath(path)
        if not target.is_relative_to(self.identity.home) or ".." in target.parts:
            raise ValueError("Executor control files must stay in its private home")
        payload = json.dumps(
            {"path": path, "text": text, "mode": 0o700 if executable else 0o600}
        )
        script = (
            "import json,os,sys,tempfile;from pathlib import Path;"
            "v=json.loads(sys.argv[1]);p=Path(v['path']);"
            "f=tempfile.NamedTemporaryFile(dir=p.parent,delete=False);"
            "f.write(v['text'].encode());f.flush();os.fsync(f.fileno());"
            "os.chmod(f.name,v['mode']);f.close();os.replace(f.name,p)"
        )
        result = await asyncio.to_thread(
            self.workspace.execute_command,
            shlex.join(["python3", "-c", script, payload]),
            timeout=30,
        )
        if result.exit_code != 0 or result.timeout_occurred:
            raise CodexRpcError("Could not synchronize executor control state")
