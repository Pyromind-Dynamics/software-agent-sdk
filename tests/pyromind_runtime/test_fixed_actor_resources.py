import subprocess
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from harness_adapter.pi_adapter import fixed_actor_resources
from harness_adapter.pi_adapter.actor_workspace import ActorTransport, ActorWorkspace
from harness_adapter.pi_adapter.fixed_actor_resources import prepare_actor_resources
from harness_adapter.pi_adapter.sandbox_runtime import resource_files
from pyromind_common.sdk.workspace.models import CommandResult


def test_actor_sdk_supplies_portable_protobuf(tmp_path, monkeypatch):
    def unpack(workspace, remote, content, command, *, cached_archive):
        assert cached_archive is None
        with ZipFile(BytesIO(content())) as archive:
            assert not any(
                name.endswith((".so", ".pyd", ".dylib")) for name in archive.namelist()
            )
            archive.extractall(tmp_path)

    workspace = ActorWorkspace(
        working_dir="/workspace/test",
        transport=ActorTransport("http://localhost", "test"),
    )
    monkeypatch.setattr(fixed_actor_resources, "_prepare_cached_file", unpack)
    fixed_actor_resources.prepare_actor_sdk(workspace)
    image = tmp_path / "image"
    upb = image / "google/_upb"
    upb.mkdir(parents=True)
    (upb / "_message.py").write_text(
        "raise AttributeError('incompatible image protobuf')"
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
from pathlib import Path
import sys
sys.path.insert(1, str(Path("image").resolve()))
import google.protobuf
from google.protobuf.internal import api_implementation
import pyromind_sdk
from pyromind_sdk.rift.pb import rift_pb2
assert api_implementation.Type() == "python"
from pyromind_sdk import PyroMindAPIClient
assert Path(google.protobuf.__file__).is_relative_to(Path.cwd())
assert Path(pyromind_sdk.__file__).is_relative_to(Path.cwd())
""",
        ],
        cwd=tmp_path,
        env={},
        check=True,
    )


def test_actor_sdk_prefers_image_protobuf_with_its_native_extension(tmp_path):
    bundle = tmp_path / "bundle.zip"
    with ZipFile(bundle, "w") as archive:
        archive.writestr("google/protobuf/__init__.py", "raise ImportError('shadowed')")
        archive.writestr("google/_upb/__init__.py", "raise ImportError('shadowed')")
        archive.writestr("pyromind_sdk/__init__.py", "PyroMindAPIClient = object")
        archive.writestr(
            "pyromind_common/platform/__init__.py",
            "from google.protobuf import descriptor_pb2\n"
            "import sys\n"
            "assert not any(p.endswith('portable-protobuf') for p in sys.path)\n"
            "workflows = preparation = evaluation = inspection = progress = None",
        )
        for name in ("pyromind_sdk", "pyromind_platform_helpers"):
            archive.writestr(
                f"{name}-1.dist-info/METADATA", f"Name: {name}\nVersion: 1\n"
            )
    script = fixed_actor_resources._PREPARE_SDK.replace(
        '"/opt/pyromind/" + env', "sys.prefix"
    )
    subprocess.run(
        [sys.executable, "-I", "-c", script, tmp_path / "sdk", bundle, "1", "1"],
        check=True,
    )


def test_actor_resources_follow_working_tree_and_reuse_mount_cache(
    tmp_path, monkeypatch
):
    mount = tmp_path / "mount"
    source = tmp_path / "knowledge"
    source.mkdir()
    obsolete = source / "old.md"
    obsolete.write_text("legacy tool")
    document = source / "sdk.md"
    document.write_text("first")
    writes = []

    def write_file(self, path, content):
        writes.append(path)
        Path(path).write_bytes(content)

    def execute_command(self, command, cwd=None, timeout=30):
        result = subprocess.run(
            ["/bin/sh", "-c", command],
            cwd=cwd or self.working_dir,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return CommandResult(
            command=command,
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            timeout_occurred=False,
        )

    monkeypatch.setattr(ActorWorkspace, "storage_path", property(lambda _: str(mount)))
    monkeypatch.setattr(ActorWorkspace, "execute_command", execute_command)
    monkeypatch.setattr(ActorTransport, "write_file", write_file)
    image = tmp_path / "image"
    monkeypatch.setattr(fixed_actor_resources, "_IMAGE_RESOURCES", str(image))

    def prepare(session, local=source):
        root = mount / session
        root.mkdir(parents=True, exist_ok=True)
        workspace = ActorWorkspace(
            working_dir=str(root), transport=ActorTransport("http://localhost", "test")
        )
        prepare_actor_resources(
            workspace, resource_files([("knowledge", local)], str(root))
        )
        return root

    first = prepare("first")
    (first / "user-script.py").write_text("pass")
    second_checkout = tmp_path / "second-checkout"
    second_checkout.mkdir()
    for file in source.iterdir():
        (second_checkout / file.name).write_bytes(file.read_bytes())
    second = prepare("second", second_checkout)
    assert len(writes) == 1
    assert (second / "knowledge/sdk.md").read_text() == "first"

    Path(writes[0]).write_bytes(b"broken archive")
    prepare("third")
    assert writes == [writes[0], writes[0]]

    obsolete.unlink()
    document.write_text("current SDK helper")
    prepare("first")
    assert len(writes) == 3
    assert (first / "knowledge/sdk.md").read_text() == "current SDK helper"
    assert not (first / "knowledge/old.md").exists()
    assert (first / "user-script.py").read_text() == "pass"
    assert (second / "knowledge/old.md").is_file()

    document.write_text("shipped in the new image")
    (image / "knowledge").mkdir(parents=True)
    (image / "knowledge/sdk.md").write_bytes(document.read_bytes())
    fourth = prepare("fourth")
    assert (fourth / "knowledge/sdk.md").read_bytes() == document.read_bytes()
    assert len(writes) == 3


def test_actor_sdk_activation_failure_reports_only_safe_metadata(monkeypatch):
    from unittest.mock import Mock

    import pytest

    from harness_adapter.pi_adapter.sdk_environment import PlatformSDKSetupError

    workspace = ActorWorkspace(
        working_dir="/workspace/test",
        transport=ActorTransport("http://localhost", "test"),
    )
    result = CommandResult(
        command="private",
        exit_code=7,
        stdout="",
        stderr="secret",
        timeout_occurred=False,
    )
    monkeypatch.setattr(ActorWorkspace, "execute_command", Mock(return_value=result))
    with pytest.raises(PlatformSDKSetupError) as failure:
        fixed_actor_resources.prepare_actor_sdk(workspace)
    assert failure.value.stage == "actor_sdk_activation"
    assert failure.value.exit_code == 7
    assert "secret" not in str(failure.value)


def test_retries_only_versioned_resource_activation_after_upload(tmp_path):
    from unittest.mock import Mock

    import pytest

    from harness_adapter.pi_adapter.agent_workspace import AgentSetupCommandError

    upload = fixed_actor_resources._prepare_cached_file
    remote = tmp_path / "resource.tgz"
    error = AgentSetupCommandError(1)
    workspace = Mock()
    workspace.checked_command.side_effect = ["", error, ""]
    upload(workspace, remote, lambda: b"data", ["unpack"], ["seed"])
    workspace.write_file.assert_called_once_with(str(remote), b"data")
    assert [c.args[0] for c in workspace.checked_command.call_args_list[1:]] == [
        "unpack",
        "unpack",
    ]
    for seed, failure in [
        (None, error),
        (["seed"], AgentSetupCommandError(1, stderr="Disk quota exceeded")),
        (["seed"], AgentSetupCommandError(2)),
    ]:
        workspace = Mock()
        workspace.checked_command.side_effect = ["", failure]
        with pytest.raises(AgentSetupCommandError):
            upload(workspace, remote, lambda: b"data", ["activate"], seed)
        assert workspace.checked_command.call_count == 2
