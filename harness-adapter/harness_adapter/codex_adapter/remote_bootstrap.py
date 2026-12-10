"""Standalone, Python 3.9 compatible bootstrap executed by the trusted host."""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path


VERSION = "0.171.0-alpha.13"
_INTEGRITY = {
    "x86_64": (
        "XJzxIb7fne875B7AuQPOoBS0Fltmc1CqEudZld4+hRQgSjofmpWdNdsfbFhAdTP4m/"
        "00il7df5c42MqyOfGDwg=="
    ),
    "aarch64": (
        "SgY5yDT6bCSIOSX1cV1p4Exq27nRRd7XKa+aHUh5p1DypcV6ZEygUvin326OQmgyM1g"
        "GCchpAEjDz9V3wmMZCQ=="
    ),
}
_PACKAGE_ARCH = {"x86_64": "x64", "aarch64": "arm64"}
_ARCHIVE_LIMIT = 512 * 1024 * 1024


def install_executor(directory: Path) -> Path:
    machine = platform.machine()
    if platform.system() != "Linux" or machine not in _INTEGRITY:
        raise RuntimeError("Unsupported Codex execution platform")
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_uid != os.geteuid():
        raise RuntimeError("Codex installation directory has an unexpected owner")
    lock = directory / ".install.lock"
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        archive = directory / "package.tgz"
        integrity = base64.b64decode(_INTEGRITY[machine])
        if not archive.is_file() or _digest(archive) != integrity:
            url = (
                "https://registry.npmjs.org/@openai/codex/-/codex-"
                + VERSION
                + "-linux-"
                + _PACKAGE_ARCH[machine]
                + ".tgz"
            )
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as staged:
                temporary = Path(staged.name)
                try:
                    with urllib.request.urlopen(url, timeout=60) as response:
                        total = 0
                        while data := response.read(1024 * 1024):
                            total += len(data)
                            if total > _ARCHIVE_LIMIT:
                                raise RuntimeError("Codex archive exceeds its limit")
                            staged.write(data)
                    staged.flush()
                    if _digest(temporary) != integrity:
                        raise RuntimeError("Codex archive integrity check failed")
                    temporary.replace(archive)
                finally:
                    temporary.unlink(missing_ok=True)
        with tarfile.open(archive, "r:gz") as package:
            for member in package:
                target = directory / member.name
                if not target.resolve().is_relative_to(directory.resolve()):
                    raise RuntimeError("Codex archive path is outside its directory")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    source = package.extractfile(member)
                    if source is None:
                        raise RuntimeError("Codex archive file is missing")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with (
                        source,
                        tempfile.NamedTemporaryFile(
                            dir=target.parent, delete=False
                        ) as destination,
                    ):
                        staged_file = Path(destination.name)
                        try:
                            shutil.copyfileobj(source, destination)
                            destination.flush()
                            staged_file.chmod(0o755 if member.mode & 0o111 else 0o644)
                            staged_file.replace(target)
                        finally:
                            staged_file.unlink(missing_ok=True)
                else:
                    raise RuntimeError("Codex archive contains a non-regular entry")
        executables = list(directory.glob("package/vendor/*/bin/codex"))
        if len(executables) != 1:
            raise RuntimeError("Codex executable is missing or ambiguous")
        executable = executables[0]
        version = subprocess.check_output([str(executable), "--version"], timeout=10)
        if version.decode().strip() != "codex-cli " + VERSION:
            raise RuntimeError("Codex execution version does not match")
        return executable


def _digest(path: Path) -> bytes:
    digest = hashlib.sha512()
    with path.open("rb") as source:
        while data := source.read(1024 * 1024):
            digest.update(data)
    return digest.digest()


def prepare_identity(workspace: Path, identity: str) -> dict[str, str | int]:
    """Keep the image identity that owns the private platform Storage mount."""
    if os.geteuid() != 0 or shutil.which("setpriv") is None:
        raise RuntimeError("Codex sandbox requires a privilege-dropping launcher")
    uid, gid = os.geteuid(), os.getegid()
    if workspace.is_symlink() or workspace.stat().st_uid != uid:
        raise RuntimeError("Codex workspace must belong to the platform image user")
    home = Path("/home") / (
        "pyromind-codex-" + hashlib.sha256(identity.encode()).hexdigest()[:16]
    )
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if home.is_symlink() or home.stat().st_uid != uid:
        raise RuntimeError("Codex execution home has an unexpected owner")
    workspace.chmod(0o700)
    return {"uid": uid, "gid": gid, "home": str(home)}


if __name__ == "__main__":
    executable = install_executor(Path("/tmp") / ("pyromind-codex-" + VERSION))
    result = prepare_identity(Path(sys.argv[1]), sys.argv[2])
    result["executable"] = str(executable)
    print("PYROMIND_CODEX_READY=" + json.dumps(result), flush=True)
