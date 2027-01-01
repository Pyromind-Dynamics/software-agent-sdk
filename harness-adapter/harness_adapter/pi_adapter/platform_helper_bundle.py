"""Package the terminal's pure platform helpers without the Host dependency tree."""

from __future__ import annotations

import ast
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from threading import Lock
from zipfile import ZipInfo

from wheel.wheelfile import WheelFile

from harness_adapter.pi_adapter.sdk_environment import (
    PLATFORM_SDK_VERSION,
    platform_sdk_bootstrap_source,
)
from pyromind_common.platform.paths import platform_skills_root
from pyromind_common.platform.training_data import VERIFIER


HELPER_DISTRIBUTION = "pyromind-platform-helpers"
HELPER_SOURCE_FILES = (
    "__init__.py",
    "platform/__init__.py",
    "platform/paths.py",
    "platform/dataset_scan.py",
    "platform/credentials.py",
    "platform/llm_config.py",
    "platform/reward_worker.py",
    "platform/rule_reward.py",
    "platform/evaluation_dataset_loader.py",
    "platform/inspection.py",
    "platform/progress.py",
    "platform/workflows.py",
    "platform/training_data.py",
    "platform/token_budget.py",
    "platform/checkpoint_graph.py",
    "platform/workflow_paths.py",
    "platform/workflow_replay.py",
    "platform/training_replay.py",
    "platform/scene_options.py",
    "platform/scene_core.py",
    "platform/recipe.py",
    "platform/preparation.py",
    "platform/environment.py",
    "platform/evaluation_core.py",
    "platform/evaluation_html.py",
    "platform/evaluation.py",
)
_REQUIREMENTS = (
    f"pyromind-sdk=={PLATFORM_SDK_VERSION}",
    "httpx>=0.27.0",
    "pydantic>=2.0.0",
    "requests>=2.28.0",
    "filelock>=3.20.1",
    "PyYAML>=6.0",
    "Pillow>=12.1.1",
)


@dataclass(frozen=True)
class PlatformHelperWheel:
    path: Path
    version: str


_wheel_lock = Lock()


def _helper_sources() -> tuple[str, dict[str, bytes]]:
    # Read content on every call so edits also invalidate an in-process cache.
    root = files("pyromind_common")
    sources = {
        "pyromind_common/" + relative: root.joinpath(relative).read_bytes()
        for relative in HELPER_SOURCE_FILES
    }
    sources["pyromind_common/platform/_training_verifier.py"] = VERIFIER.read_bytes()
    reader = (
        platform_skills_root() / "inference-evaluation/scripts/evaluate_inference.py"
    )
    sources["pyromind_common/platform/_inference_reader.py"] = reader.read_bytes()
    digest = hashlib.sha256("\n".join(_REQUIREMENTS).encode())
    for name, source in sources.items():
        digest.update(name.encode() + b"\0" + source + b"\0")
    return "0.1.0+" + digest.hexdigest()[:16], sources


def platform_helper_version() -> str:
    return _helper_sources()[0]


def build_platform_helper_wheel(directory: Path) -> PlatformHelperWheel:
    version, sources = _helper_sources()
    # Only cache public helper bytes, never the caller's directory or credentials.
    with _wheel_lock:
        name, payload = _wheel_bytes(version, tuple(sources.items()))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(payload)
    return PlatformHelperWheel(path=path, version=version)


@lru_cache(maxsize=1)
def _wheel_bytes(
    version: str, inputs: tuple[tuple[str, bytes], ...]
) -> tuple[str, bytes]:
    sources = dict(inputs)
    for name, source in inputs:
        ast.parse(source, filename=name, feature_version=(3, 10))
    distribution = HELPER_DISTRIBUTION.replace("-", "_")
    metadata_root = f"{distribution}-{version}.dist-info"
    metadata = (
        "Metadata-Version: 2.4\n"
        f"Name: {HELPER_DISTRIBUTION}\n"
        f"Version: {version}\n"
        "Summary: Pure platform preparation helpers for Agent terminals\n"
        "Requires-Python: >=3.10\n"
        + "".join(f"Requires-Dist: {requirement}\n" for requirement in _REQUIREMENTS)
        + "\n"
    )
    sources[f"{metadata_root}/METADATA"] = metadata.encode()
    sources[f"{metadata_root}/WHEEL"] = (
        b"Wheel-Version: 1.0\n"
        b"Generator: pyromind-platform-helper-bundle\n"
        b"Root-Is-Purelib: true\n"
        b"Tag: py3-none-any\n"
    )
    with tempfile.TemporaryDirectory() as staging:
        path = Path(staging) / f"{distribution}-{version}-py3-none-any.whl"
        with WheelFile(path, "w") as wheel:
            for name, data in sorted(sources.items()):
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o644 << 16
                wheel.writestr(info, data)
        return path.name, path.read_bytes()


def prepare_host_sdk() -> str:
    """Install the same pure helper wheel in an interpreter outside Host source."""
    executable = shutil.which("python3") if vars(sys).get("frozen") else sys.executable
    if not executable:
        raise RuntimeError("A real Python interpreter is required for platform SDK use")
    with tempfile.TemporaryDirectory(prefix="pyromind-platform-helpers-") as staging:
        bundle = build_platform_helper_wheel(Path(staging))
        # A venv built from an alias can traverse a denied sibling symlink under
        # the macOS filesystem policy. Use the same canonical interpreter root
        # the sandbox authorizes and keep separate caches for different Pythons.
        interpreter = str(Path(executable).resolve(strict=True))
        interpreter_key = hashlib.sha256(interpreter.encode()).hexdigest()[:12]
        directory = Path(tempfile.gettempdir()) / (
            f"pyromind-platform-sdk-{PLATFORM_SDK_VERSION}-"
            + bundle.version.partition("+")[2]
            + "-"
            + interpreter_key
        )
        source = platform_sdk_bootstrap_source(
            helper_wheel=str(bundle.path),
            helper_version=bundle.version,
            sdk_directory=str(directory),
            system_python=interpreter,
        )
        environment = {
            name: value
            for name, value in os.environ.items()
            if name
            in {
                "PATH",
                "HOME",
                "TMPDIR",
                "LANG",
                "LC_ALL",
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "NO_PROXY",
                "http_proxy",
                "https_proxy",
                "no_proxy",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
                "PIP_INDEX_URL",
                "PIP_EXTRA_INDEX_URL",
                "PIP_TRUSTED_HOST",
            }
        }
        result = subprocess.run(
            [executable, "-c", source],
            env=environment,
            capture_output=True,
            text=True,
            timeout=360,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(
                "Platform SDK interpreter preparation failed "
                f"(exit_code={result.returncode})"
            )
    return str(directory / "bin" / "python")
