from __future__ import annotations

import base64
import hashlib
import io
import tarfile

import pytest

from harness_adapter.codex_adapter import remote_bootstrap


@pytest.fixture
def executor_archive(tmp_path, monkeypatch):
    directory = tmp_path / "executor"
    directory.mkdir()
    monkeypatch.setattr(remote_bootstrap.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(remote_bootstrap.platform, "system", lambda: "Linux")

    def write(name="package/vendor/test-linux/bin/codex", *, symlink=False):
        payload = (
            f"#!/bin/sh\nprintf 'codex-cli {remote_bootstrap.VERSION}\\n'\n".encode()
        )
        path = directory / "package.tgz"
        with tarfile.open(path, "w:gz") as archive:
            member = tarfile.TarInfo(name)
            member.mode = 0o755
            if symlink:
                member.type = tarfile.SYMTYPE
                member.linkname = "/etc/passwd"
                archive.addfile(member)
            else:
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
        digest = base64.b64encode(hashlib.sha512(path.read_bytes()).digest()).decode()
        monkeypatch.setattr(remote_bootstrap, "_INTEGRITY", {"x86_64": digest})
        return directory

    return write


def test_executor_install_uses_verified_artifact_layout(executor_archive):
    directory = executor_archive()
    executable = remote_bootstrap.install_executor(directory)
    assert executable == directory / "package/vendor/test-linux/bin/codex"
    assert executable.stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize(
    "name,symlink",
    [("../escape", False), ("package/vendor/test-linux/bin/codex", True)],
)
def test_executor_archive_cannot_escape_or_install_links(
    executor_archive, name, symlink
):
    directory = executor_archive(name, symlink=symlink)
    with pytest.raises(RuntimeError, match="archive"):
        remote_bootstrap.install_executor(directory)
    assert not (directory.parent / "escape").exists()


def test_executor_corrupt_cache_is_never_extracted(executor_archive, monkeypatch):
    directory = executor_archive()
    with (directory / "package.tgz").open("ab") as file:
        file.write(b"tampered")

    def blocked_download(*args, **kwargs):
        raise OSError("download unavailable")

    monkeypatch.setattr(remote_bootstrap.urllib.request, "urlopen", blocked_download)
    with pytest.raises(OSError, match="download unavailable"):
        remote_bootstrap.install_executor(directory)
    assert not (directory / "package").exists()
