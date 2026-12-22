"""Completed reports remain readable after the Sandbox record is reclaimed."""

import pytest

from harness_adapter.pi_adapter import PiAdapter, adapter as adapter_module
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.ports.harness import SessionHandle


@pytest.fixture
def archived(tmp_path, monkeypatch):
    root = tmp_path / "conversations"
    files = PiSessionFiles(root / "conversation")
    files.initialize({"session_id": "conversation", "model": {"id": "test"}})
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    adapter = PiAdapter(root, terminal_backend="sandbox")
    handle = SessionHandle(
        session_id="conversation",
        adapter_session_ref="conversation",
        harness_id="pi",
        capabilities=adapter_module.PI_CAPABILITIES,
    )
    return adapter, handle, files


async def test_archived_report_reads_storage_with_current_request_credentials(
    archived,
    monkeypatch,
):
    adapter, handle, files = archived
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return b"# Verified report\n"

    monkeypatch.setattr(adapter_module, "download_file_from_pyromind", download)
    for cookie in ("auth_token=first", "auth_token=renewed"):
        context = RequestContext(user_id="42", cookie=cookie, x_cluster="cluster#pre")
        assert (
            await adapter.read_workspace_text(
                handle,
                "public_data/run/report.md",
                context,
                max_bytes=2048,
            )
            == "# Verified report\n"
        )
        assert calls[-1]["headers"]["cookie"] == cookie
    assert calls[-1]["storage_path"] == (
        "/.pyromind-agent/conversation/public_data/run/report.md"
    )
    assert calls[-1]["headers"]["x-cluster"] == "cluster#pre"
    assert calls[-1]["max_bytes"] == 2048
    assert not adapter._sessions
    assert files.load_sandbox() is None
    assert "auth_token" not in files.session_path.read_text()


async def test_development_storage_uses_only_registered_mount(archived):
    adapter, handle, files = archived
    assert await adapter.development_storage_proxy(handle.session_id) is None
    record = {
        "sandbox_id": "sb-owner",
        "mount_path": "/data",
        "storage_host_path": "/other",
        "workspace_path": "/data/private",
    }
    files.save_sandbox(record)
    assert await adapter.development_storage_proxy(handle.session_id) is None
    files.save_sandbox({**record, "storage_host_path": "/workspace", "mount_path": "/"})
    assert await adapter.development_storage_proxy(handle.session_id) is None
    files.save_sandbox({**record, "storage_host_path": "/workspace"})
    result = await adapter.development_storage_proxy(handle.session_id)
    assert result is not None
    assert result.model_dump() == {"sandbox_id": "sb-owner", "mount_root": "/data"}
    assert not adapter._sessions


async def test_persisted_workspace_read_skips_recorded_sandbox(archived, monkeypatch):
    adapter, handle, files = archived
    files.save_sandbox({"sandbox_id": "existing-sandbox"})

    async def sandbox_workspace(*args, **kwargs):
        pytest.fail("persisted reads must not acquire the sandbox")

    def download(**kwargs):
        assert kwargs["storage_path"] == (
            "/.pyromind-agent/conversation/public_data/graph-repairs/proposal.json"
        )
        assert kwargs["headers"]["cookie"] == "auth_token=current"
        assert kwargs["timeout"] == 3
        return b'{"node_id":"eval"}'

    monkeypatch.setattr(adapter._sandbox, "workspace", sandbox_workspace)
    monkeypatch.setattr(adapter_module, "download_file_from_pyromind", download)
    assert (
        await adapter.read_persisted_workspace_text(
            handle,
            "public_data/graph-repairs/proposal.json",
            RequestContext(user_id="42", cookie="auth_token=current"),
            max_bytes=2048,
        )
        == '{"node_id":"eval"}'
    )
    assert not adapter._sessions


@pytest.mark.parametrize(
    "path",
    [
        "../other/report.md",
        "/other/report.md",
        "public_data/../../other",
        "public_data\\report.md",
    ],
)
async def test_archived_report_rejects_workspace_escape(archived, monkeypatch, path):
    adapter, handle, _ = archived

    def download(**kwargs):
        pytest.fail("invalid paths must not access Storage")

    monkeypatch.setattr(adapter_module, "download_file_from_pyromind", download)
    with pytest.raises(ValueError, match="workspace"):
        await adapter.read_workspace_text(
            handle, path, RequestContext(user_id="42", cookie="secret")
        )


@pytest.mark.parametrize("missing", [True, False])
async def test_storage_failure_is_not_misreported_as_a_missing_report(
    archived,
    monkeypatch,
    missing,
):
    adapter, handle, _ = archived

    def download(**kwargs):
        if missing:
            raise adapter_module.StorageFileNotFoundError("not found")
        raise ValueError("transport detail including sensitive URL")

    monkeypatch.setattr(adapter_module, "download_file_from_pyromind", download)
    context = RequestContext(user_id="42", cookie="secret")
    if missing:
        assert (
            await adapter.read_workspace_text(handle, "public_data/report.md", context)
            is None
        )
    else:
        with pytest.raises(ProductRuntimeError, match="check access") as error:
            await adapter.read_workspace_text(handle, "public_data/report.md", context)
        assert "sensitive" not in str(error.value)


async def test_plan_reads_use_live_agent_and_recheck_attachment(archived, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    adapter, handle, files = archived
    files.save_sandbox({"sandbox_type": "agent", "workspace_ready": True})
    context = RequestContext(
        user_id="42", cookie="auth_token=current", x_cluster="cn-east-1#pre2"
    )
    workspace = SimpleNamespace(
        working_dir="/workspace/.pyromind-agent/conversation", storage_path="/workspace"
    )
    bound = Mock(return_value=workspace)
    monkeypatch.setattr(adapter._agent_sandbox, "recorded_workspace", bound)
    read = Mock(
        side_effect=[
            b"one",
            b"two",
            b"detached",
            adapter_module.EvaluationStorageUnavailableError("offline"),
            adapter_module.binascii.Error("truncated frame"),
        ]
    )
    monkeypatch.setattr(
        adapter_module.RecordedActorReplayReader, "read_mounted_file", read
    )
    download = Mock(return_value=b"storage")
    monkeypatch.setattr(adapter_module, "download_file_from_pyromind", download)
    path = "public_data/workflowPLAN.json"

    async def plan():
        return await adapter.read_workspace_text(handle, path, context, max_bytes=1024)

    assert await plan() == "one"
    assert await plan() == "two"
    download.assert_not_called()
    read.assert_called_with(workspace.working_dir + "/" + path)
    assert bound.call_args.args[0].request_context == context
    bound.side_effect = [workspace, None, workspace, workspace, None]
    assert await plan() == "storage"
    assert await plan() == "storage"
    assert await plan() == "storage"
    assert await plan() == "storage"
    assert download.call_count == 4
    assert download.call_args.kwargs["max_bytes"] == 1024
    assert read.call_count == 5
