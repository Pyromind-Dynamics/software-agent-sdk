"""Prepare the Agent's current resources using an existing Actor image and mount."""

from __future__ import annotations

import logging
import shlex
import tempfile
from collections.abc import Callable, Sequence
from importlib.metadata import distribution
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from harness_adapter.pi_adapter.actor_workspace import (
    ActorCommandFailed,
    ActorWorkspace,
)
from harness_adapter.pi_adapter.agent_workspace import (
    AgentSetupCommandError,
    AgentWorkspace,
)
from harness_adapter.pi_adapter.platform_helper_bundle import (
    build_platform_helper_wheel,
)
from harness_adapter.pi_adapter.sandbox_runtime import (
    PYROMIND_AGENT_RESOURCES_ROOT,
    _resource_archive,
    _resource_digest,
)
from harness_adapter.pi_adapter.sdk_environment import (
    PLATFORM_SDK_VERSION,
    PlatformSDKSetupError,
)


logger = logging.getLogger(__name__)
_IMAGE_RESOURCES = "/opt/pyromind/resources"


def _prepare_cached_file(
    workspace: ActorWorkspace | AgentWorkspace,
    remote: PurePosixPath,
    content: Callable[[], bytes],
    command: list[str],
    seed: list[str] | None = None,
    *,
    cached_archive: PurePosixPath | None = None,
) -> None:
    # The sandbox readiness probe may have already found the exact SDK
    # archive. A newer helper revision still needs its own existence check.
    cached = cached_archive == remote
    if not cached:
        parent = shlex.quote(str(remote.parent))
        path = shlex.quote(str(remote))
        on_miss = shlex.join(seed) if seed else ":"
        output = workspace.checked_command(
            f"mkdir -p -- {parent} && if test -f {path}; then echo cached; "
            f"else {on_miss}; fi",
            timeout=120,
        )
        cached = output.strip() == "cached"
    activate = shlex.join(command)
    if cached:
        try:
            workspace.checked_command(activate, timeout=120)
            return
        except (ActorCommandFailed, AgentSetupCommandError) as error:
            if isinstance(error, ActorCommandFailed) and error.timed_out:
                raise
            if isinstance(error, AgentSetupCommandError) and error.storage_error:
                raise
    workspace.write_file(str(remote), content())
    try:
        workspace.checked_command(activate, timeout=120)
    except AgentSetupCommandError as error:
        # Only the versioned resource unpack is idempotent. An initial mount
        # error after upload must not replay a fork, SDK setup or a user tool.
        if not seed or error.exit_code != 1 or error.storage_error:
            raise
        logger.warning("Retrying versioned workspace resource activation once")
        workspace.checked_command(activate, timeout=120)


_ACTOR_RESOURCES = """\
import fcntl
import hashlib
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

cache, version = sys.argv[1:3]
archive = Path(cache) / (version + ".tgz")
marker = Path(".pyromind-actor-resource-version")

def hash_file(checksum, name, source):
    checksum.update(name.encode() + b"\\0")
    with source:
        for block in iter(lambda: source.read(1 << 20), b""):
            checksum.update(block)
    checksum.update(b"\\0")

if len(sys.argv) == 4:
    image = Path(sys.argv[3])
    paths = sorted(
        path.relative_to(image).as_posix()
        for root in (image / ".agents/skills", image / "knowledge")
        for path in root.rglob("*")
        if not path.is_symlink() and path.is_file() and "__pycache__" not in path.parts
    )
    digest = hashlib.sha256()
    for name in paths:
        hash_file(digest, name, (image / name).open("rb"))
    if digest.hexdigest()[:32] == version:
        with tempfile.TemporaryDirectory(dir=cache) as staging:
            staged = Path(staging) / "resources.tgz"
            with tarfile.open(staged, "w:gz", dereference=True) as bundle:
                for name in paths:
                    bundle.add(image / name, arcname=name)
            staged.replace(archive)
        print("cached")
    sys.exit(0)

def resource_names(path, digest):
    result = set()
    checksum = hashlib.sha256()
    with tarfile.open(path) as bundle:
        for entry in bundle:
            dest = Path(entry.name)
            if not dest.resolve().is_relative_to(Path.cwd()):
                raise ValueError("Resource must be inside the conversation workspace")
            if not (entry.isfile() or entry.islnk()):
                raise ValueError("Resource must be a regular file")
            result.add(entry.name)
            hash_file(checksum, entry.name, bundle.extractfile(entry))
    if checksum.hexdigest()[:32] != digest:
        raise ValueError("Resource archive checksum mismatch")
    return result

with open(str(marker) + ".lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    previous = marker.read_text(errors="replace").strip() if marker.is_file() else ""
    if previous != version:
        current = resource_names(archive, version)
        versions = {v for v in previous.split() if re.fullmatch("[0-9a-f]{32}", v)}
        marker.write_text("updating " + " ".join(versions | {version}))
        for digest in versions - {version}:
            try:
                old = resource_names(archive.with_name(digest + ".tgz"), digest)
            except (OSError, EOFError, tarfile.TarError, ValueError):
                continue
            for name in old - current:
                Path(name).unlink(missing_ok=True)
        subprocess.run(["tar", "--unlink-first", "--no-same-owner",
                        "--no-same-permissions", "-xzf", archive], check=True)
        marker.write_text(version)
"""


def prepare_actor_resources(
    workspace: ActorWorkspace | AgentWorkspace,
    resource_files: Sequence[tuple[str, str]],
) -> None:
    if not resource_files:
        return
    files = sorted(dict(resource_files).items())
    version = _resource_digest(files, workspace.working_dir)
    cache = PurePosixPath(workspace.storage_path + PYROMIND_AGENT_RESOURCES_ROOT)
    archive = cache / (version + ".tgz")

    def content() -> bytes:
        with _resource_archive(files, workspace.working_dir) as local:
            return local.read_bytes()

    command = ["python3", "-I", "-c", _ACTOR_RESOURCES, str(cache), version]
    _prepare_cached_file(
        workspace, archive, content, command, [*command, _IMAGE_RESOURCES]
    )


_PREPARE_SDK = """\
import fcntl
import os
import site
import subprocess
import sys
import venv
import zipfile
from pathlib import Path

directory, wheel, sdk_version, helper_version = sys.argv[1:]
root = Path(directory)
python = root / "bin/python"
with open(directory + ".lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    ready = root / ".ready"
    if not (ready.is_file() and python.is_file() and os.access(python, os.X_OK)):
        ready.unlink(missing_ok=True)
        venv.EnvBuilder(symlinks=True, with_pip=False).create(root)
        packages = Path(site.getsitepackages([directory])[0])
        # Keep the image's protobuf and its native upb extension together.
        fallback = root / "portable-protobuf"
        with zipfile.ZipFile(wheel) as bundle:
            portable = ("google/protobuf/", "google/_upb/", "protobuf-")
            for name in bundle.namelist():
                dest = fallback if name.startswith(portable) else packages
                bundle.extract(name, dest)
        paths = [site.getsitepackages(["/opt/pyromind/" + env])[0]
                 for env in ("sdk-venv", "dataflow-venv")]
        # Even a trailing regular google._upb package masks the native namespace.
        if not any((Path(p) / "google/protobuf/__init__.py").is_file()
                   for p in paths):
            paths.append(str(fallback))
        (packages / "actor-image.pth").write_text("\\n".join(paths) + "\\n")
        check = (
            "import sys; from importlib.metadata import version; "
            "from pyromind_sdk import PyroMindAPIClient; "
            "from pyromind_common.platform import workflows, preparation, "
            "evaluation, inspection, progress; "
            "assert version('pyromind-sdk') == sys.argv[1]; "
            "assert version('pyromind-platform-helpers') == sys.argv[2]"
        )
        subprocess.run([python, "-I", "-c", check, sdk_version, helper_version],
                       check=True)
        ready.touch()
"""


def actor_sdk_version(helper_version: str, protobuf_version: str) -> str:
    return f"{PLATFORM_SDK_VERSION}-{helper_version}-{protobuf_version}-purepb1"


def actor_sdk_directory(version: str) -> str:
    return f"/tmp/pyromind-actor-sdk-bundle-v3-{version}"


def actor_sdk_archive(storage_path: str, version: str) -> PurePosixPath:
    return (
        PurePosixPath(storage_path + PYROMIND_AGENT_RESOURCES_ROOT)
        / f"actor-sdk-{version}.zip"
    )


def prepare_actor_sdk(
    workspace: ActorWorkspace | AgentWorkspace,
    *,
    cached_archive: PurePosixPath | None = None,
) -> str:
    with tempfile.TemporaryDirectory() as directory:
        bundle = build_platform_helper_wheel(Path(directory))
        sdk = distribution("pyromind-sdk")
        if sdk.version != PLATFORM_SDK_VERSION or not sdk.files:
            raise RuntimeError("Host SDK does not match the Actor SDK version")
        protobuf = distribution("protobuf")
        protobuf_files = protobuf.files
        if not protobuf_files:
            raise RuntimeError("Missing protobuf sources for the Actor SDK")
        version = actor_sdk_version(bundle.version, protobuf.version)
        archive = Path(directory) / f"actor-sdk-{version}.zip"

        def content() -> bytes:
            with ZipFile(archive, "w", ZIP_DEFLATED) as target:
                with ZipFile(bundle.path) as helper:
                    for name in helper.namelist():
                        target.writestr(name, helper.read(name))
                for entry in sdk.files or ():
                    if (
                        entry.parts[0]
                        in {
                            "pyromind_sdk",
                            f"pyromind_sdk-{sdk.version}.dist-info",
                        }
                        and "__pycache__" not in entry.parts
                        and entry.name not in {"direct_url.json", "uv_cache.json"}
                    ):
                        target.write(str(sdk.locate_file(entry)), str(entry))
                # The Actor can run on a different architecture from the host.
                # Select pure Python before protobuf probes the image's native upb.
                target.writestr(
                    "google/protobuf/internal/_api_implementation.py",
                    "api_version = 0\n",
                )
                # A regular package shadows the image's google._upb namespace.
                # Protobuf probes native modules before reading its Python override.
                target.writestr("google/_upb/__init__.py", b"")
                for entry in protobuf_files:
                    if (
                        entry.parts[:2] == ("google", "protobuf")
                        and entry.suffix == ".py"
                    ) or (
                        entry.parts[0] == f"protobuf-{protobuf.version}.dist-info"
                        and entry.name in {"METADATA", "LICENSE"}
                    ):
                        target.write(str(protobuf.locate_file(entry)), str(entry))
            return archive.read_bytes()

        remote = actor_sdk_archive(workspace.storage_path, version)
        sdk_dir = actor_sdk_directory(version)
        try:
            _prepare_cached_file(
                workspace,
                remote,
                content,
                [
                    "/opt/pyromind/sdk-venv/bin/python",
                    "-I",
                    "-c",
                    _PREPARE_SDK,
                    sdk_dir,
                    str(remote),
                    PLATFORM_SDK_VERSION,
                    bundle.version,
                ],
                cached_archive=cached_archive,
            )
        except ActorCommandFailed as error:
            raise PlatformSDKSetupError(
                "actor_sdk_activation", error.exit_code, error.timed_out
            ) from None
    return sdk_dir + "/bin/python"
