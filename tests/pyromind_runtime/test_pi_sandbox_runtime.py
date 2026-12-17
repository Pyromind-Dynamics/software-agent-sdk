from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import subprocess
import tarfile
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.models import (
    ResourceConfig,
    SandboxRequest,
    SandboxResponse,
    SandboxType,
    VolumeMount,
)

from harness_adapter.pi_adapter.adapter import PiAdapter, _PiSession
from harness_adapter.pi_adapter.business_tool_host import (
    DEBUG_STATE_RELATIVE_PATH,
    PyromindBusinessToolHost,
    ToolExecutionContext,
)
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.sandbox_runtime import (
    _WORKSPACE_LAYOUT_VERSION,
    DEFAULT_CPU,
    DEFAULT_MEMORY,
    DEFAULT_MOUNT_PATH,
    LEGACY_STORAGE_ALIAS,
    PYROMIND_AGENT_RESOURCES_ROOT,
    PYROMIND_AGENT_STORAGE_ROOT,
    STORAGE_HOST_PATH,
    SandboxExecutionManager,
    SandboxSettings,
    _sandbox_client,
    _SandboxState,
)
from harness_adapter.pi_adapter.sandbox_workspace import SandboxWorkspace
from harness_adapter.pi_adapter.sdk_environment import (
    PLATFORM_SDK_SHA256,
    PLATFORM_SDK_WHEEL,
    SANDBOX_SDK_PYTHON,
)
from pyromind_common.platform.workflows import DebugBudget
from pyromind_runtime.domain.context import RequestContext


class _FakeSandboxClient:
    def __init__(
        self,
        *,
        status: str = "running",
        api_key: str = "access-key",
        existing: SandboxResponse | None = None,
        lookup_error: Exception | None = None,
        list_result: list[SandboxResponse] | None = None,
        create_error: Exception | None = None,
        files: dict[str, bytes] | None = None,
    ) -> None:
        self.base_url = "https://pre-api.pyromind.ai/api/v1"
        self.api_key = api_key
        self.cluster = "us-west-1"
        self.calls: list[str] = []
        self.requests: list[SandboxRequest] = []
        self.files: dict[str, bytes] = dict(files or {})
        self._status = status
        self._existing = existing
        self._lookup_error = lookup_error
        self._list_result = list(list_result or [])
        self._create_error = create_error

    @property
    def lifecycle_calls(self) -> list[str]:
        """Lifecycle calls only; script and file transfers are left out."""
        return [call for call in self.calls if not call.startswith(("read:", "write:"))]

    def _sandbox(self, status: str) -> SandboxResponse:
        return SandboxResponse(
            id="sbx-1",
            name="pi-conv-1",
            type=SandboxType.CUSTOM,
            status=status,
        )

    def get_sandbox(self, sandbox_id: str) -> SandboxResponse:
        self.calls.append(f"get:{sandbox_id}")
        if self._lookup_error is not None:
            raise self._lookup_error
        return self._existing or self._sandbox(self._status)

    def list(self) -> list[SandboxResponse]:
        self.calls.append("list")
        return list(self._list_result)

    def create_and_wait(
        self, request: SandboxRequest, *, target_status: str, timeout: int
    ) -> SandboxResponse:
        self.calls.append(f"create:{target_status}")
        self.requests.append(request)
        if self._create_error is not None:
            raise self._create_error
        return self._sandbox("running")

    def resume(self, sandbox_id: str) -> SandboxResponse:
        self.calls.append(f"resume:{sandbox_id}")
        return self._sandbox("running")

    def wait_for_sandbox_status(
        self,
        sandbox_id: str,
        target_status: str,
        timeout: int = 300,
        check_interval: int = 3,
        intermediate_statuses: list[str] | None = None,
    ) -> bool:
        self.calls.append(f"wait:{sandbox_id}:{target_status}")
        if self._status.strip().lower() in {"error", "failed"}:
            return False
        self._status = target_status
        return True

    def delete(self, sandbox_id: str) -> None:
        self.calls.append(f"delete:{sandbox_id}")

    def pause(self, sandbox_id: str) -> SandboxResponse:
        self.calls.append(f"pause:{sandbox_id}")
        return self._sandbox("paused")

    def read_file(self, sandbox_id: str, path: str) -> bytes:
        self.calls.append(f"read:{path}")
        try:
            return self.files[path]
        except KeyError as exc:
            raise RuntimeError(f"file not found: {path}") from exc

    def write_file(
        self, sandbox_id: str, path: str, source: object
    ) -> dict[str, object]:
        self.calls.append(f"write:{path}")
        content = (
            Path(source).read_bytes() if isinstance(source, (str, Path)) else source
        )
        assert isinstance(content, bytes)
        self.files[path] = content
        return {"path": path, "size": len(content)}


def _context(
    tmp_path: Path, extra: dict | None = None, *, conversation_id: str = "conv-1"
) -> ToolExecutionContext:
    return ToolExecutionContext(
        conversation_id=conversation_id,
        workspace_root=tmp_path / conversation_id,
        request_context=RequestContext(
            user_id="user-1",
            x_cluster="us-west-1#pre",
        ),
        model_configuration={},
        extra=extra or {},
    )


def test_default_sandbox_client_requires_platform_credentials(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="auth_token cookie or Bearer"):
        _sandbox_client(_context(tmp_path))


@pytest.mark.parametrize("exit_code", [0, 1])
async def test_platform_sdk_is_prepared_in_the_execution_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: PiSessionFiles,
    exit_code: int,
) -> None:
    client = _FakeSandboxClient()
    manager = SandboxExecutionManager(client_factory=lambda context: client)
    preparation = []

    def run(**kwargs):
        script = _uploaded_script(client)
        if "PYROMIND_SDK_BOOTSTRAP" in script:
            preparation.append((script, kwargs))
            return "", exit_code, False
        return _run_sandbox_command(client, kwargs["command"])

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command", run
    )
    if exit_code:
        with pytest.raises(RuntimeError, match="PI_PLATFORM_SDK_SETUP_FAILED"):
            await manager.sdk_python(_context(tmp_path), files)
    else:
        assert await manager.sdk_python(_context(tmp_path), files) == SANDBOX_SDK_PYTHON

    assert len(preparation) == 1
    script, request = preparation[0]
    assert client.api_key not in script
    assert request["sandbox_id"] == "sbx-1"
    assert request["timeout_seconds"] == 300
    wheels = {
        path.partition(".partial-")[0]: data
        for path, data in client.files.items()
        if "/.sdk-helpers/" in path
    }
    assert len(wheels) == 2
    sdk = f"/workspace/.pyromind-agent/conv-1/.sdk-helpers/{PLATFORM_SDK_WHEEL.name}"
    assert wheels[sdk] == PLATFORM_SDK_WHEEL.read_bytes()
    assert sha256(wheels[sdk]).hexdigest() == PLATFORM_SDK_SHA256
    assert f"file://{sdk}#sha256={PLATFORM_SDK_SHA256}" in script
    assert str(PLATFORM_SDK_WHEEL) not in script
    assert all(path in script for path in wheels)
    assert "version('pyromind-platform-helpers')" in script
    if not exit_code:
        before = [call for call in client.calls if "/.sdk-helpers/" in call]
        await manager.sdk_python(_context(tmp_path), files)
        assert [call for call in client.calls if "/.sdk-helpers/" in call] == before


async def test_remote_debug_budget_is_shared_and_resettable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: PiSessionFiles
) -> None:
    key = "pyromind_workflow_attempts"
    files.save_business_state({key: 2, "private_host_state": "not copied"})
    context = _context(tmp_path)
    client = _FakeSandboxClient()
    remote_root = tmp_path / "remote-workspace"
    state = _SandboxState(
        client=client,
        endpoint={
            "workspace_path": str(remote_root),
            "sandbox_id": "sbx-1",
            "ws_base_url": "wss://sandbox.example",
        },
        credential_fingerprint="test",
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)
    monkeypatch.setattr(manager, "_ensure_state", AsyncMock(return_value=state))

    def run(**kwargs):
        result = subprocess.run(
            ["sh"],
            input=_uploaded_script(client),
            text=True,
            capture_output=True,
            check=False,
        )
        return result.stdout + result.stderr, result.returncode, False

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command", run
    )
    remote = Path(await manager.debug_state_path(context, files))
    assert remote == remote_root / DEBUG_STATE_RELATIVE_PATH
    assert json.loads(remote.read_text()) == {key: 2}
    budget = DebugBudget.load(remote)
    budget.accepted = 3
    budget.save()
    remote_calls = list(client.calls)
    assert await manager.debug_state_path(context, files, initialize_only=True) == str(
        remote
    )
    assert client.calls == remote_calls
    assert files.load_business_state()[key] == 2
    await manager.debug_state_path(context, files)
    local = context.workspace_root / DEBUG_STATE_RELATIVE_PATH
    assert json.loads(local.read_text())[key] == 3
    assert files.load_business_state()[key] == 3

    budget.accepted = 0
    budget.save()
    await manager.debug_state_path(context, files)
    assert files.load_business_state()[key] == 0
    local.write_text(json.dumps({key: 4}))
    await manager.push_debug_budget(context, files)
    assert DebugBudget.load(remote).accepted == 4

    PyromindBusinessToolHost.reset_attempt_budget(context.workspace_root)
    await manager.push_debug_budget(context, files)
    assert DebugBudget.load(remote).accepted == 0
    assert files.load_business_state()[key] == 0
    remote.write_text("[]")
    with pytest.raises(RuntimeError, match="PI_DEBUG_STATE_SYNC_FAILED"):
        await manager.debug_state_path(context, files)
    assert files.load_business_state()[key] == 0


@pytest.mark.parametrize(
    "result", [("rejected", 1, False), ("", None, True), ("missing marker", 0, False)]
)
async def test_remote_debug_state_sync_errors_are_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: PiSessionFiles,
    result: tuple[str, int | None, bool],
) -> None:
    client = _FakeSandboxClient()
    state = _SandboxState(
        client=client,
        endpoint={
            "workspace_path": "/remote-workspace",
            "sandbox_id": "sbx-1",
            "ws_base_url": "wss://sandbox.example",
        },
        credential_fingerprint="test",
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)
    monkeypatch.setattr(manager, "_ensure_state", AsyncMock(return_value=state))
    monkeypatch.setattr(manager, "_run_script", AsyncMock(return_value=result))
    files.save_business_state({"pyromind_workflow_attempts": 2})
    with pytest.raises(RuntimeError, match="PI_DEBUG_STATE_SYNC_FAILED"):
        await manager.debug_state_path(_context(tmp_path), files)
    assert files.load_business_state()["pyromind_workflow_attempts"] == 2


def _uploaded_scripts(client: _FakeSandboxClient) -> list[str]:
    """Scripts this manager shipped into the sandbox, in upload order."""
    paths = [path for path in client.files if path.startswith("/tmp/pi-sandbox-")]
    return [client.files[path].decode("utf-8") for path in paths]


def _uploaded_script(client: _FakeSandboxClient) -> str:
    """Script this manager shipped into the sandbox for its last command."""
    scripts = _uploaded_scripts(client)
    assert scripts, "no sandbox script was uploaded"
    return scripts[-1]


_SCRIPT_COMMAND = re.compile(r"sh (/tmp/pi-sandbox-[0-9a-f]+\.sh)")
_MOVE_LINE = re.compile(r"^mv (\S+) (\S+)$", re.MULTILINE)
_TAR_LINE = re.compile(r"tar --unlink-first -xzf (\S+) -C (\S+)")
_PROBE_SCRIPT = re.compile(r"test -f (\S+)\n")


def _run_sandbox_script(
    client: _FakeSandboxClient, script: str
) -> tuple[str, int, bool]:
    """Apply one uploaded script the way the sandbox's own shell would.

    Only the shapes the resource staging uses are modelled: the cache probe,
    the rename that publishes an uploaded archive, and the unpack. Everything
    else is a success, which is all the tests assert about it.
    """
    probe = _PROBE_SCRIPT.fullmatch(script)
    if probe is not None:
        return ("", 0 if probe.group(1) in client.files else 1, False)
    for source, destination in _MOVE_LINE.findall(script):
        if source not in client.files:
            return (f"mv: cannot stat '{source}'", 1, False)
        client.files[destination] = client.files.pop(source)
    for archive, workspace in _TAR_LINE.findall(script):
        if archive not in client.files:
            return (f"tar: {archive}: Cannot open", 1, False)
        with tarfile.open(fileobj=io.BytesIO(client.files[archive])) as tar:
            for member in tar.getmembers():
                extracted = tar.extractfile(member) if member.isfile() else None
                if extracted is None:
                    continue
                client.files[f"{workspace}/{member.name}"] = extracted.read()
    return ("", 0, False)


def _run_sandbox_command(
    client: _FakeSandboxClient, command: str
) -> tuple[str, int, bool]:
    """Answer one manager command through the script it uploaded."""
    match = _SCRIPT_COMMAND.match(command)
    if match is None:
        return ("", 0, False)
    return _run_sandbox_script(client, client.files[match.group(1)].decode("utf-8"))


def _dataflow_skills(tmp_path: Path) -> Path:
    """Minimal skills tree the warm-up looks for."""
    skills = tmp_path / "skills"
    script = skills / "data-processing" / "scripts" / "preparation"
    script.mkdir(parents=True)
    (script / "sandbox_sample.py").write_text("", encoding="utf-8")
    return skills


def _warmup_command(commands: list[str]) -> str:
    """The DataFlow warm-up command among the sandbox commands."""
    warmups = [command for command in commands if "sandbox_sample.py" in command]
    assert len(warmups) == 1, commands
    return warmups[0]


@pytest.fixture
def files(tmp_path: Path) -> PiSessionFiles:
    session_files = PiSessionFiles(tmp_path / "conv-1")
    session_files.initialize({"session_id": "conv-1"})
    return session_files


@pytest.fixture(autouse=True)
def _terminal_file_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mirror terminal file writes into the fake client's file store.

    The manager writes scripts and staged files over the terminal WebSocket;
    the sandbox-runtime tests keep inspecting ``client.files``, so the write
    helper is redirected to the same store here. The terminal transport itself
    is covered by the sandbox tool tests.
    """

    def write(
        client: _FakeSandboxClient,
        *,
        ws_base_url: str,
        sandbox_id: str,
        path: str,
        source: bytes | str | Path,
        timeout_seconds: int = 60,
    ) -> None:
        content = (
            Path(source).read_bytes() if isinstance(source, (str, Path)) else source
        )
        client.files[path] = content
        client.calls.append(f"write:{path}")

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.write_sandbox_file", write
    )


def test_sandbox_settings_read_session_config_then_environment(monkeypatch) -> None:
    monkeypatch.setenv("PYROMIND_SANDBOX_CPU", "8")
    settings = SandboxSettings.from_extra(
        {"sandbox": {"memory": "16Gi", "gpu_card": "L40S"}}
    )
    assert settings.cpu == "8"
    assert settings.memory == "16Gi"
    assert settings.gpu_card == "L40S"
    assert DEFAULT_MOUNT_PATH == STORAGE_HOST_PATH == "/workspace"
    assert settings.mount_path == DEFAULT_MOUNT_PATH
    assert settings.host_path == STORAGE_HOST_PATH
    assert SandboxSettings.from_extra({}).mount_path == DEFAULT_MOUNT_PATH
    with pytest.raises(ValueError, match="mount_path is fixed to /workspace"):
        SandboxSettings.from_extra({"sandbox": {"mount_path": "/data"}})
    assert (
        SandboxSettings.from_extra({"sandbox": {"host_path": "/mnt"}}).host_path
        == "/mnt"
    )


def test_sandbox_settings_default_to_platform_resources(monkeypatch) -> None:
    for name in (
        "PYROMIND_SANDBOX_CPU",
        "PYROMIND_SANDBOX_MEMORY",
        "PYROMIND_SANDBOX_GPU",
        "PYROMIND_SANDBOX_GPU_CARD",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = SandboxSettings.from_extra({})

    assert settings.cpu == DEFAULT_CPU
    assert settings.memory == DEFAULT_MEMORY
    assert SandboxSettings.from_extra({"sandbox": {"cpu": "8"}}).memory == "16Gi"


@pytest.mark.parametrize("cluster", ["cn-east-1", "cn-east-1#pre", "us-west-1"])
@pytest.mark.parametrize("image", [None, "registry.test/custom:1"])
def test_create_uses_cluster_default_or_explicit_image(cluster: str, image: str | None):
    client = _FakeSandboxClient()
    client.cluster = cluster
    manager = SandboxExecutionManager(client_factory=lambda context: client)
    asyncio.run(manager._create(client, SandboxSettings(image=image), "conv-1"))
    expected = (
        "pyromind-registry-vpc.cn-shanghai.cr.aliyuncs.com/pyromind/"
        "sweb.eval.x86_64.astropy_1776_astropy-12907:latest"
        if cluster.startswith("cn-east-1")
        else "pyrominddynamics/jupyter-lab-with-ssh:v0.9"
    )
    assert client.requests[0].image == (image or expected)


@pytest.mark.parametrize(
    ("cluster", "image", "terminal_host"),
    [
        (
            "us-west-1",
            "pyrominddynamics/jupyter-lab-with-ssh:v0.9",
            "pre-api.pyromind.ai",
        ),
        (
            "cn-east-1",
            "pyromind-registry-vpc.cn-shanghai.cr.aliyuncs.com/pyromind/"
            "sweb.eval.x86_64.astropy_1776_astropy-12907:latest",
            "pre-api-cn-east-1.pyromind-asia.cn",
        ),
    ],
)
@pytest.mark.parametrize("configured_image", [None, "registry.test/configured:latest"])
def test_ensure_creates_and_prepares_a_sandbox(
    tmp_path: Path,
    files: PiSessionFiles,
    monkeypatch,
    cluster: str,
    image: str,
    terminal_host: str,
    configured_image: str | None,
) -> None:
    client = _FakeSandboxClient()
    client.cluster = cluster
    if configured_image:
        monkeypatch.setenv("PYROMIND_SANDBOX_IMAGE", configured_image)
    else:
        monkeypatch.delenv("PYROMIND_SANDBOX_IMAGE", raising=False)
    commands: list[str] = []
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: (commands.append(kwargs["command"]) or "", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    endpoint = asyncio.run(
        manager.ensure(
            _context(tmp_path, {"sandbox": {"cpu": "4", "memory": "8Gi"}}), files
        )
    )

    assert client.lifecycle_calls == ["create:running"]
    assert client.requests[0].sandbox_type is SandboxType.CUSTOM
    assert client.requests[0].image == (configured_image or image)
    assert client.requests[0].resources == ResourceConfig(cpu="4", memory="8Gi")
    assert client.requests[0].volume_mounts == [
        VolumeMount(
            host_path=STORAGE_HOST_PATH,
            mount_path=DEFAULT_MOUNT_PATH,
            read_only=False,
        ),
        VolumeMount(
            host_path=f"{STORAGE_HOST_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1/prepared",
            mount_path=f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1/prepared",
            read_only=True,
        ),
    ]
    assert endpoint == {
        "base_url": "https://pre-api.pyromind.ai/api/v1",
        "ws_base_url": f"https://{terminal_host}/api/v1",
        "sandbox_id": "sbx-1",
        "api_key": "access-key",
        "workspace_path": f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1",
        "storage_path": DEFAULT_MOUNT_PATH,
        "cluster": cluster,
    }
    # The TTY bridge echoes the command line, so the script must be shipped as a
    # file and the command itself must stay free of markers.
    assert commands[0].startswith("sh /tmp/pi-sandbox-")
    assert "__PM_" not in commands[0]
    script = _uploaded_script(client)
    assert f"mkdir -p {endpoint['workspace_path']}" in script
    assert f"mkdir -p {endpoint['workspace_path']}/public_data" in script
    # Storage is addressed by its mount path, so the old symlink must be gone:
    # the script only clears one an older runtime left behind.
    assert "ln -s" not in script
    assert (f"if [ -L {endpoint['workspace_path']}/{LEGACY_STORAGE_ALIAS} ]") in script
    record = files.load_sandbox()
    assert record is not None
    assert "api_key" not in json.dumps(record)
    assert record["workspace_path"] == endpoint["workspace_path"]
    assert record["workspace_version"] == _WORKSPACE_LAYOUT_VERSION
    assert record["storage_host_path"] == STORAGE_HOST_PATH


def test_ensure_requests_default_resources_without_session_overrides(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    for name in ("PYROMIND_SANDBOX_CPU", "PYROMIND_SANDBOX_MEMORY"):
        monkeypatch.delenv(name, raising=False)
    client = _FakeSandboxClient()
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    asyncio.run(manager.ensure(_context(tmp_path), files))

    assert client.requests[0].resources == ResourceConfig(
        cpu=DEFAULT_CPU, memory=DEFAULT_MEMORY
    )


def test_ensure_reuses_a_running_sandbox_without_repairing(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_path": f"{DEFAULT_MOUNT_PATH}/.pyromind-agent/conv-1",
            "mount_path": DEFAULT_MOUNT_PATH,
            "storage_host_path": STORAGE_HOST_PATH,
            "created_at": "2026-01-01T00:00:00+00:00",
            "workspace_version": _WORKSPACE_LAYOUT_VERSION,
        }
    )
    client = _FakeSandboxClient(status="running")
    probes: list[dict[str, object]] = []

    def terminal(**kwargs: object) -> tuple[str, int, bool]:
        probes.append(kwargs)
        return "", 0, False

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command", terminal
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    endpoint = asyncio.run(manager.ensure(_context(tmp_path), files))

    assert client.calls == ["get:sbx-1"]
    assert [probe["command"] for probe in probes] == ["true"]
    assert endpoint["sandbox_id"] == "sbx-1"
    record = files.load_sandbox()
    assert record is not None
    assert record["created_at"] == "2026-01-01T00:00:00+00:00"


def test_ensure_recreates_a_sandbox_using_the_former_pi_mount(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_path": "/target-workspace/.pyromind-agent/conv-1",
            "mount_path": "/target-workspace",
            "storage_host_path": STORAGE_HOST_PATH,
            "workspace_version": 4,
        }
    )
    client = _FakeSandboxClient(status="running")
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    endpoint = asyncio.run(manager.ensure(_context(tmp_path), files))

    assert client.lifecycle_calls == ["get:sbx-1", "delete:sbx-1", "create:running"]
    assert endpoint["workspace_path"] == "/workspace/.pyromind-agent/conv-1"


def test_ensure_rebuilds_a_running_sandbox_whose_terminal_is_dead(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    """The control plane can report "running" for a container whose data plane
    stopped answering; reusing it turns every later call into a hung connect."""
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_path": f"{DEFAULT_MOUNT_PATH}/.pyromind-agent/conv-1",
            "mount_path": DEFAULT_MOUNT_PATH,
            "storage_host_path": STORAGE_HOST_PATH,
            "created_at": "2026-01-01T00:00:00+00:00",
            "workspace_version": _WORKSPACE_LAYOUT_VERSION,
        }
    )
    client = _FakeSandboxClient(status="running")

    def terminal(**kwargs: object) -> tuple[str, int, bool]:
        # The probe never reaches the container; the prepare script does.
        if kwargs["command"] == "true":
            raise TimeoutError("connect timed out")
        return "", 0, False

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command", terminal
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    asyncio.run(manager.ensure(_context(tmp_path), files))

    assert "delete:sbx-1" in client.calls
    assert "create:running" in client.calls


async def test_business_tool_workspace_follows_sandbox_replacement(
    tmp_path: Path, files: PiSessionFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeSandboxClient()
    initial = client._sandbox("running")
    sandboxes = iter([initial, initial.model_copy(update={"id": "sbx-2"})])
    monkeypatch.setattr(
        client, "create_and_wait", lambda *args, **kwargs: next(sandboxes)
    )
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    report = AsyncMock()
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox", resource_reporter=report)
    adapter._sandbox = SandboxExecutionManager(client_factory=lambda context: client)
    context = _context(tmp_path)
    session = _PiSession(
        context.conversation_id,
        context.workspace_root,
        files,
        {"resource_scope": "scope"},
        context.request_context,
    )

    before = (await adapter._tool_context(session)).workspace
    endpoint = await adapter._runner_request(
        session, "sandbox.ensure", {"replace": True}
    )
    after = (await adapter._tool_context(session)).workspace

    assert isinstance(before, SandboxWorkspace) and isinstance(after, SandboxWorkspace)
    assert before._sandbox_id == "sbx-1"
    assert after._sandbox_id == endpoint["sandbox_id"] == "sbx-2"

    assert [call.args[3].resource_id for call in report.await_args_list] == [
        "sbx-1",
        "sbx-2",
    ]


def test_prewarm_logs_why_the_sandbox_could_not_be_prepared(
    tmp_path: Path, files: PiSessionFiles, caplog
) -> None:
    """The warning used to name only the exception type, which hid the reason."""
    client = _FakeSandboxClient(
        create_error=RuntimeError("quota exceeded for us-west-1")
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    with caplog.at_level("WARNING"):
        asyncio.run(manager._prewarm(_context(tmp_path), files))

    assert "quota exceeded for us-west-1" in caplog.text


@pytest.mark.parametrize(
    "changed_request",
    [
        None,
        {"authorization": "Bearer rotated-token"},
        {"x_cluster": "us-east-1#pre"},
        {"profile_id": "other-profile"},
    ],
    ids=["explicit-refresh", "rotated-token", "different-cluster", "different-profile"],
)
def test_ensure_refreshes_a_cached_endpoint_bundle(
    tmp_path: Path, files: PiSessionFiles, monkeypatch, changed_request
) -> None:
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_path": f"{DEFAULT_MOUNT_PATH}/.pyromind-agent/conv-1",
            "mount_path": DEFAULT_MOUNT_PATH,
            "storage_host_path": STORAGE_HOST_PATH,
            "created_at": "2026-01-01T00:00:00+00:00",
            "workspace_version": _WORKSPACE_LAYOUT_VERSION,
        }
    )
    clients: list[_FakeSandboxClient] = []

    def factory(context: ToolExecutionContext) -> _FakeSandboxClient:
        client = _FakeSandboxClient(status="running", api_key=f"key-{len(clients)}")
        clients.append(client)
        return client

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=factory)
    context = _context(tmp_path)

    first = asyncio.run(manager.ensure(context, files))
    cached = asyncio.run(manager.ensure(context, files))
    if changed_request is None:
        refreshed = asyncio.run(manager.ensure(context, files, refresh=True))
    else:
        changed_context = replace(
            context, request_context=replace(context.request_context, **changed_request)
        )
        refreshed = asyncio.run(manager.ensure(changed_context, files))

    # The new request gets a freshly authenticated endpoint for the same sandbox.
    assert len(clients) == 2
    assert clients[1].lifecycle_calls == ["get:sbx-1"]
    assert first["api_key"] == cached["api_key"] == "key-0"
    assert refreshed["api_key"] == "key-1"
    assert refreshed["sandbox_id"] == first["sandbox_id"] == "sbx-1"


def test_ensure_clears_the_legacy_storage_alias_from_a_running_sandbox(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_path": f"{DEFAULT_MOUNT_PATH}/.pyromind-agent/conv-1",
            "mount_path": DEFAULT_MOUNT_PATH,
            "storage_host_path": STORAGE_HOST_PATH,
        }
    )
    client = _FakeSandboxClient(status="running")
    commands: list[str] = []
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: (commands.append(kwargs["command"]) or "", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    endpoint = asyncio.run(manager.ensure(_context(tmp_path), files))

    assert endpoint["storage_path"] == DEFAULT_MOUNT_PATH
    assert len(commands) == 1
    script = _uploaded_script(client)
    assert "ln -s" not in script
    assert (f"if [ -L {endpoint['workspace_path']}/{LEGACY_STORAGE_ALIAS} ]") in script
    record = files.load_sandbox()
    assert record is not None
    assert record["workspace_version"] == _WORKSPACE_LAYOUT_VERSION


def test_ensure_resumes_a_paused_sandbox(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "mount_path": DEFAULT_MOUNT_PATH,
            "storage_host_path": STORAGE_HOST_PATH,
        }
    )
    client = _FakeSandboxClient(status="paused")
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    endpoint = asyncio.run(manager.ensure(_context(tmp_path), files))

    # resume() only accepts the request, so the manager polls until the pod is
    # running before it touches the workspace.
    assert client.lifecycle_calls == [
        "get:sbx-1",
        "resume:sbx-1",
        "wait:sbx-1:running",
        "get:sbx-1",
    ]
    assert endpoint["sandbox_id"] == "sbx-1"


def test_ensure_waits_for_a_sandbox_that_is_still_starting(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "mount_path": DEFAULT_MOUNT_PATH,
            "storage_host_path": STORAGE_HOST_PATH,
        }
    )

    client = _FakeSandboxClient(status="Pending")
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    endpoint = asyncio.run(manager.ensure(_context(tmp_path), files))

    # A pod that is still coming up must not be torn down and recreated.
    assert client.lifecycle_calls == [
        "get:sbx-1",
        "wait:sbx-1:running",
        "get:sbx-1",
    ]
    assert endpoint["sandbox_id"] == "sbx-1"


def test_ensure_recreates_a_sandbox_that_failed(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "mount_path": DEFAULT_MOUNT_PATH,
            "storage_host_path": STORAGE_HOST_PATH,
        }
    )
    client = _FakeSandboxClient(status="error")
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    asyncio.run(manager.ensure(_context(tmp_path), files))

    assert client.lifecycle_calls == ["get:sbx-1", "delete:sbx-1", "create:running"]


def test_ensure_recreates_a_sandbox_recorded_without_the_storage_mount(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    # Records written before the mount moved into the create request describe a
    # container that can never expose the configured Storage root.
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_path": f"{DEFAULT_MOUNT_PATH}/.pyromind-agent/conv-1",
            "mount_path": DEFAULT_MOUNT_PATH,
        }
    )
    client = _FakeSandboxClient(status="running")
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    asyncio.run(manager.ensure(_context(tmp_path), files))

    assert client.lifecycle_calls == ["get:sbx-1", "delete:sbx-1", "create:running"]
    assert client.requests[0].volume_mounts == [
        VolumeMount(
            host_path=STORAGE_HOST_PATH,
            mount_path=DEFAULT_MOUNT_PATH,
            read_only=False,
        ),
        VolumeMount(
            host_path=f"{STORAGE_HOST_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1/prepared",
            mount_path=f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1/prepared",
            read_only=True,
        ),
    ]


@pytest.mark.parametrize("read_only", [False, True])
def test_v6_sandbox_reuse_checks_the_actual_prepared_mount(
    tmp_path: Path, files: PiSessionFiles, monkeypatch, read_only: bool
) -> None:
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_version": 6,
            "mount_path": DEFAULT_MOUNT_PATH,
            "storage_host_path": STORAGE_HOST_PATH,
        }
    )
    prepared_dir = f"{PYROMIND_AGENT_STORAGE_ROOT}/conv-1/prepared"
    sandbox = SandboxResponse(
        id="sbx-1",
        name="pi-conv-1",
        type=SandboxType.CUSTOM,
        status="running",
        volume_mounts=[
            VolumeMount(
                host_path=STORAGE_HOST_PATH + prepared_dir,
                mount_path=DEFAULT_MOUNT_PATH + prepared_dir,
                read_only=read_only,
            )
        ],
    )
    client = _FakeSandboxClient(existing=sandbox)
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)
    asyncio.run(manager.ensure(_context(tmp_path), files))
    assert ("delete:sbx-1" in client.lifecycle_calls) == (not read_only)
    record = files.load_sandbox()
    assert (
        record is not None and record["workspace_version"] == _WORKSPACE_LAYOUT_VERSION
    )


def test_ensure_fails_fast_when_storage_is_not_mounted(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    client = _FakeSandboxClient(lookup_error=RuntimeError("not found"))
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 3, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    with pytest.raises(RuntimeError, match="PI_SANDBOX_MOUNT_MISSING.*exit_code=3"):
        asyncio.run(manager.ensure(_context(tmp_path), files))


def test_ensure_keeps_the_container_when_prepare_fails(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    client = _FakeSandboxClient()
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 3, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    with pytest.raises(RuntimeError, match="PI_SANDBOX_MOUNT_MISSING"):
        asyncio.run(manager.ensure(_context(tmp_path), files))

    # The container stays recorded but unprepared, so the next attempt repairs
    # it instead of creating a second sandbox with the same name.
    assert client.lifecycle_calls == ["create:running"]
    record = files.load_sandbox()
    assert record is not None
    assert record["sandbox_id"] == "sbx-1"
    assert "workspace_version" not in record


def test_ensure_adopts_the_container_left_behind_by_a_failed_create(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    orphan = SandboxResponse(
        id="sbx-orphan",
        name="pi-conv-1",
        type=SandboxType.CUSTOM,
        status="running",
    )
    client = _FakeSandboxClient(
        list_result=[orphan],
        create_error=RuntimeError("INSTANCE_EXIST: instance pi-conv-1 already exists"),
    )
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    endpoint = asyncio.run(manager.ensure(_context(tmp_path), files))

    assert endpoint["sandbox_id"] == "sbx-orphan"
    assert client.lifecycle_calls == ["create:running", "list"]
    record = files.load_sandbox()
    assert record is not None
    assert record["sandbox_id"] == "sbx-orphan"
    assert record["workspace_version"] == _WORKSPACE_LAYOUT_VERSION


def test_ensure_unpacks_resources_from_one_archive(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    # The skills tree is hundreds of files, so it travels as one archive the
    # sandbox unpacks, which also carries the empty __init__.py files the
    # chunked upload API cannot write. The archive is cached in the Storage
    # mount, so the next conversation of this user does not upload it again.
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "__init__.py").write_bytes(b"")
    (knowledge / "notes.md").write_bytes(b"hello\n")
    cache = knowledge / "__pycache__"
    cache.mkdir()
    (cache / "notes.cpython-313.pyc").write_bytes(b"\x00")
    client = _FakeSandboxClient()
    commands: list[str] = []

    def run_terminal_command(**kwargs: object) -> tuple[str, int, bool]:
        command = str(kwargs["command"])
        commands.append(command)
        return _run_sandbox_command(client, command)

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        run_terminal_command,
    )
    manager = SandboxExecutionManager(
        client_factory=lambda context: client,
        resource_roots=[("knowledge", knowledge)],
    )

    asyncio.run(manager.ensure(_context(tmp_path), files))

    workspace = f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1"
    assert client.files[f"{workspace}/knowledge/notes.md"] == b"hello\n"
    assert client.files[f"{workspace}/knowledge/__init__.py"] == b""
    # Bytecode cached next to host scripts is not part of the sandbox tree.
    assert (
        f"{workspace}/knowledge/__pycache__/notes.cpython-313.pyc" not in client.files
    )
    # Reinstallation must replace packaged files without replacing their
    # directories (which may contain additional project-owned files).
    assert any(b"tar --unlink-first -xzf " in body for body in client.files.values())
    # The tree arrives in one archive: nothing is written file by file.
    assert [
        call for call in client.calls if call.startswith(f"write:{workspace}/")
    ] == []
    cached = [
        call
        for call in client.calls
        if call.startswith(
            f"write:{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_RESOURCES_ROOT}/"
        )
    ]
    assert len(cached) == 1
    assert ".tgz.partial-" in cached[0]
    published = [
        name
        for name in client.files
        if name.startswith(f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_RESOURCES_ROOT}/")
    ]
    assert len(published) == 1
    assert published[0].endswith("/pi-session-resources.tgz")


def test_ensure_reuses_the_cached_resource_archive(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    # The archive is named after the content of the resource tree, so a second
    # conversation of the same user unpacks it from Storage instead of paying
    # the upload again.
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "notes.md").write_bytes(b"hello\n")
    client = _FakeSandboxClient()

    def run_terminal_command(**kwargs: object) -> tuple[str, int, bool]:
        return _run_sandbox_command(client, str(kwargs["command"]))

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        run_terminal_command,
    )
    manager = SandboxExecutionManager(
        client_factory=lambda context: client,
        resource_roots=[("knowledge", knowledge)],
    )

    async def exercise() -> None:
        await manager.ensure(_context(tmp_path), files)
        second = PiSessionFiles(tmp_path / "conv-2")
        second.initialize({"session_id": "conv-2"})
        await manager.ensure(_context(tmp_path, conversation_id="conv-2"), second)

    asyncio.run(exercise())

    uploads = [
        call
        for call in client.calls
        if call.startswith(
            f"write:{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_RESOURCES_ROOT}/"
        )
    ]
    assert len(uploads) == 1
    workspace = f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-2"
    assert client.files[f"{workspace}/knowledge/notes.md"] == b"hello\n"


def test_prewarm_starts_the_sandbox_before_the_first_touch(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    # The container and its workspace are prepared while the model reads the
    # first message, so the first tool call reuses them instead of waiting.
    client = _FakeSandboxClient()
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: _run_sandbox_command(client, str(kwargs["command"])),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    async def exercise() -> dict:
        manager.prewarm(_context(tmp_path), files)
        # A second request while the first one is in flight is not a second
        # start.
        manager.prewarm(_context(tmp_path), files)
        await asyncio.sleep(0.1)
        return await manager.ensure(_context(tmp_path), files)

    endpoint = asyncio.run(exercise())

    assert endpoint["sandbox_id"] == "sbx-1"
    assert client.calls.count("create:running") == 1
    assert manager._prewarms == {}


async def test_shutdown_reclaims_paused_custom_only_from_latest_worker(
    tmp_path, files, monkeypatch
):
    client = _FakeSandboxClient()
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    first = SandboxExecutionManager(client_factory=lambda _: client)
    second = SandboxExecutionManager(client_factory=lambda _: client)
    context = _context(tmp_path)
    await first.ensure(context, files)
    await second.ensure(context, files)
    await first.shutdown()
    assert "delete:sbx-1" not in client.calls
    await second.pause(context, files)
    assert files.load_sandbox()
    await second.shutdown()
    assert client.calls[-2:] == ["get:sbx-1", "delete:sbx-1"]
    assert files.load_sandbox() is None


async def test_shutdown_waits_for_prewarm_and_retains_failed_cleanup(
    tmp_path, files, monkeypatch
):
    monkeypatch.setenv("PYROMIND_SANDBOX_PREWARM", "1")
    error = PyroMindAPIError("unavailable", status_code=503)
    client = _FakeSandboxClient(lookup_error=error)
    manager = SandboxExecutionManager(client_factory=lambda _: client)
    started, finish = asyncio.Event(), asyncio.Event()

    async def prepare(*args):
        started.set()
        await finish.wait()

    monkeypatch.setattr(manager, "_prepare_workspace", prepare)
    manager.prewarm(_context(tmp_path), files)
    await asyncio.wait_for(started.wait(), 3)
    shutdown = asyncio.create_task(manager.shutdown())
    await asyncio.sleep(0)
    finish.set()
    await shutdown
    assert client.lifecycle_calls == ["create:running", "get:sbx-1"]
    assert files.load_sandbox()
    restarted = SandboxExecutionManager()
    missing = PyroMindAPIError("gone", status_code=404)
    await restarted.cleanup_recorded(_FakeSandboxClient(lookup_error=missing), files)
    assert files.load_sandbox() is None


@pytest.mark.parametrize(
    "change", [{"id": "foreign"}, {"name": "pi-other"}, {"type": SandboxType.AGENT}]
)
async def test_restart_cleanup_verifies_legacy_custom_record(files, change):
    files.save_sandbox({"sandbox_id": "sbx-1"})
    current = _FakeSandboxClient()._sandbox("stopped")
    client = _FakeSandboxClient(existing=current.model_copy(update=change))
    manager = SandboxExecutionManager()
    with pytest.raises(ValueError, match="does not match"):
        await manager.cleanup_recorded(client, files)
    assert client.calls == ["get:sbx-1"]
    assert files.load_sandbox() == {"sandbox_id": "sbx-1"}
    owner = _FakeSandboxClient(existing=current)
    await manager.cleanup_recorded(owner, files)
    assert owner.calls == ["get:sbx-1", "delete:sbx-1"]
    assert files.load_sandbox() is None


def test_prewarm_can_be_switched_off(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    monkeypatch.setenv("PYROMIND_SANDBOX_PREWARM", "0")
    client = _FakeSandboxClient()
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    async def exercise() -> None:
        manager.prewarm(_context(tmp_path), files)
        await asyncio.sleep(0.05)

    asyncio.run(exercise())

    assert manager._prewarms == {}
    assert client.lifecycle_calls == []
    assert files.load_sandbox() is None


@pytest.mark.parametrize("cluster", ["us-west-1", "cn-east-1#pre"])
def test_ensure_warms_the_dataflow_runtime_after_resources(
    tmp_path: Path, files: PiSessionFiles, monkeypatch, cluster: str
) -> None:
    # The sandbox image ships without open-dataflow, so preparing the cached
    # venv at sandbox start keeps the first data-processing run from paying for
    # the install. The warm-up runs the same entry point a run would use.
    monkeypatch.setenv("PYROMIND_SANDBOX_SYSTEM_PYTHON", "python3.12")
    monkeypatch.setenv("PYROMIND_SANDBOX_DATAFLOW_VENV", "/tmp/dataflow-venv")
    monkeypatch.delenv("PYROMIND_SANDBOX_DATAFLOW_PYTHON", raising=False)
    monkeypatch.delenv("PYROMIND_SANDBOX_DATAFLOW_PIP_INDEX_URL", raising=False)
    client = _FakeSandboxClient()
    client.cluster = cluster
    commands: list[str] = []

    def run_terminal_command(**kwargs: object) -> tuple[str, int, bool]:
        command = str(kwargs["command"])
        commands.append(command)
        if "sandbox_sample.py" in command:
            return ('{"ready": true, "source": "installed"}', 0, False)
        return _run_sandbox_command(client, command)

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        run_terminal_command,
    )
    skills = _dataflow_skills(tmp_path)
    manager = SandboxExecutionManager(
        client_factory=lambda context: client,
        resource_roots=[(".agents/skills", skills)],
    )

    async def exercise() -> None:
        await manager.ensure(_context(tmp_path), files)
        # The warm-up is a background task; let it finish before asserting.
        await asyncio.sleep(0.1)

    asyncio.run(exercise())

    workspace = f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1"
    command = _warmup_command(commands)
    assert "--prepare" in command
    assert (
        f"{workspace}/.agents/skills/data-processing/scripts/preparation/"
        "sandbox_sample.py"
    ) in command
    assert "env PYROMIND_SANDBOX_DATAFLOW_VENV=/tmp/dataflow-venv" in command
    assert "PYROMIND_SANDBOX_SYSTEM_PYTHON=python3.12" in command
    assert (
        "PYROMIND_SANDBOX_DATAFLOW_PIP_INDEX_URL=" in command
    ) == cluster.startswith("cn-east-1")
    # The install yields CPU and disk to the interactive session instead of
    # competing with the first command.
    assert "nice -n 19" in command
    assert "ionice -c 3 -n 7" in command
    # The install is silent for minutes; the heartbeat keeps the TTY alive.
    assert "sleep 20" in command
    assert manager._warmups == {}


def test_ensure_skips_the_dataflow_warmup_when_disabled(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    monkeypatch.setenv("PYROMIND_SANDBOX_DATAFLOW_WARMUP", "0")
    client = _FakeSandboxClient()
    commands: list[str] = []
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: (commands.append(kwargs["command"]) or "", 0, False),
    )
    manager = SandboxExecutionManager(
        client_factory=lambda context: client,
        resource_roots=[(".agents/skills", _dataflow_skills(tmp_path))],
    )

    asyncio.run(manager.ensure(_context(tmp_path), files))

    assert "sandbox_sample.py" not in "\n".join(commands)
    assert manager._warmups == {}


def test_ensure_survives_a_failed_dataflow_warmup(
    tmp_path: Path, files: PiSessionFiles, monkeypatch, caplog
) -> None:
    # A warm-up failure is not fatal: the run path still installs on demand.
    client = _FakeSandboxClient()

    def run_terminal_command(**kwargs: object) -> tuple[str, int, bool]:
        if "sandbox_sample.py" in str(kwargs["command"]):
            return ("could not install", 1, False)
        return ("", 0, False)

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        run_terminal_command,
    )
    manager = SandboxExecutionManager(
        client_factory=lambda context: client,
        resource_roots=[(".agents/skills", _dataflow_skills(tmp_path))],
    )

    async def exercise() -> dict:
        endpoint = await manager.ensure(_context(tmp_path), files)
        await asyncio.sleep(0.1)
        return endpoint

    with caplog.at_level(logging.WARNING):
        endpoint = asyncio.run(exercise())

    assert endpoint["sandbox_id"] == "sbx-1"
    assert "Pi DataFlow warm-up did not finish" in caplog.text
    assert manager._warmups == {}


def test_ensure_reports_prepare_failures_that_are_not_a_missing_mount(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    client = _FakeSandboxClient()
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("mkdir: permission denied", 1, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    with pytest.raises(RuntimeError, match="PI_SANDBOX_PREPARE_FAILED"):
        asyncio.run(manager.ensure(_context(tmp_path), files))

    record = files.load_sandbox()
    assert record is not None
    assert record["sandbox_id"] == "sbx-1"


def test_ensure_applies_pending_fork_from_materialized_source(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    files.save_pending_sandbox_staging(
        source_conversation_id="conv-source", workflow_dsl="nodes: []\n"
    )
    client = _FakeSandboxClient()
    commands: list[str] = []

    def run_terminal_command(**kwargs: object) -> tuple[str, int, bool]:
        commands.append(str(kwargs["command"]))
        return ("", 0, False)

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        run_terminal_command,
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    asyncio.run(manager.ensure(_context(tmp_path), files))

    scripts = _uploaded_scripts(client)
    assert any("cp -a" in script for script in scripts)
    assert "ln -s" not in scripts[-1]
    assert (
        client.files[
            f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1"
            "/public_data/workflow_canvas/workflow.py"
        ]
        == b"nodes: []\n"
    )
    assert files.load_pending_sandbox_staging() is None


def test_ensure_skips_copy_when_fork_source_never_materialized(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    files.save_pending_sandbox_staging(
        source_conversation_id=None, workflow_dsl="nodes: []\n"
    )
    client = _FakeSandboxClient()
    commands: list[str] = []

    def run_terminal_command(**kwargs: object) -> tuple[str, int, bool]:
        commands.append(str(kwargs["command"]))
        return ("", 0, False)

    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        run_terminal_command,
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    asyncio.run(manager.ensure(_context(tmp_path), files))

    assert not any("cp -a" in script for script in _uploaded_scripts(client))
    assert all(command.startswith("sh /tmp/pi-sandbox-") for command in commands)
    assert (
        client.files[
            f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1"
            "/public_data/workflow_canvas/workflow.py"
        ]
        == b"nodes: []\n"
    )
    assert files.load_pending_sandbox_staging() is None


def test_ensure_flushes_staged_workflow_into_a_running_sandbox(
    tmp_path: Path, files: PiSessionFiles, monkeypatch
) -> None:
    client = _FakeSandboxClient()
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_path": (
                f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1"
            ),
            "mount_path": DEFAULT_MOUNT_PATH,
            "storage_host_path": STORAGE_HOST_PATH,
            "workspace_version": _WORKSPACE_LAYOUT_VERSION,
        }
    )
    files.save_pending_sandbox_staging(
        source_conversation_id=None, workflow_dsl="nodes: []\n"
    )
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_runtime.run_terminal_command",
        lambda **kwargs: ("", 0, False),
    )
    manager = SandboxExecutionManager(client_factory=lambda context: client)

    asyncio.run(manager.ensure(_context(tmp_path), files))

    assert "create:running" not in client.calls
    assert (
        client.files[
            f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1"
            "/public_data/workflow_canvas/workflow.py"
        ]
        == b"nodes: []\n"
    )
    assert files.load_pending_sandbox_staging() is None


def test_sandbox_workspace_maps_paths_for_upload_download_and_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeSandboxClient()
    workspace_root = f"{DEFAULT_MOUNT_PATH}{PYROMIND_AGENT_STORAGE_ROOT}/conv-1"
    workspace = SandboxWorkspace(
        working_dir=workspace_root,
        storage_path=DEFAULT_MOUNT_PATH,
        sandbox_id="sbx-1",
        ws_base_url="https://pre-api.pyromind.ai/api/v1",
        client=client,
    )
    assert workspace.storage_path == DEFAULT_MOUNT_PATH
    commands: list[str] = []
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_workspace.run_terminal_command",
        lambda **kwargs: (commands.append(kwargs["command"]) or "ok", 0, False),
    )
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.sandbox_workspace.write_sandbox_file",
        lambda client, **kwargs: client.files.__setitem__(
            kwargs["path"], Path(kwargs["source"]).read_bytes()
        ),
    )
    source = tmp_path / "script.py"
    source.write_text("print('hi')\n", encoding="utf-8")
    upload = workspace.file_upload(source, "scripts/script.py")
    assert upload.success
    assert client.files[f"{workspace_root}/scripts/script.py"] == b"print('hi')\n"

    download = workspace.file_download("scripts/script.py", tmp_path / "out.py")
    assert download.success
    assert (tmp_path / "out.py").read_bytes() == b"print('hi')\n"

    result = workspace.execute_command("python script.py", cwd="scripts")
    assert result.exit_code == 0
    assert commands[-1] == f"cd {workspace_root}/scripts && python script.py"
