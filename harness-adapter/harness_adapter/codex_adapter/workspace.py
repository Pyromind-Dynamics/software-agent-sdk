from __future__ import annotations

import asyncio
import base64
import shlex
from pathlib import PurePosixPath

from pyromind_common.sdk.workspace.base import BaseWorkspace
from pyromind_common.tools.pyromind_dataset.definition import (
    StorageFileNotFoundError,
    StorageReadError,
    _default_storage_base_url,
    download_file_from_pyromind,
)
from pyromind_common.tools.utils.platform_env import platform_cluster_route
from pyromind_runtime.domain.context import RequestContext


def relative_path(path: str) -> PurePosixPath:
    relative = PurePosixPath(path)
    if relative.is_absolute() or ".." in relative.parts or "\\" in path:
        raise ValueError("Path must stay inside the conversation workspace")
    return relative


async def read_persisted(
    conversation_id: str,
    path: str,
    context: RequestContext,
    max_bytes: int | None,
) -> str | None:
    relative = relative_path(path)
    if not context.cookie and not context.authorization:
        return None
    headers = {
        name: value
        for name, value in (
            ("cookie", context.cookie),
            ("authorization", context.authorization),
            ("x-cluster", platform_cluster_route(context.x_cluster)),
        )
        if value
    }
    try:
        body = await asyncio.to_thread(
            download_file_from_pyromind,
            storage_path=f"/.pyromind-agent/{conversation_id}/{relative}",
            storage_base_url=_default_storage_base_url(),
            headers=headers,
            timeout=3,
            max_bytes=max_bytes if max_bytes is not None else 2 * 1024 * 1024,
            attempts=1,
        )
        return body.decode("utf-8")
    except StorageFileNotFoundError:
        return None
    except (StorageReadError, UnicodeDecodeError):
        raise OSError("Stored workspace file is unavailable") from None


_INITIALIZE = """
import base64, os, pathlib, sys
root = pathlib.Path.cwd().resolve()
target = root / sys.argv[1]
target.parent.mkdir(parents=True, exist_ok=True)
if not target.parent.resolve().is_relative_to(root):
    raise ValueError("Initialization path escaped the workspace")
try:
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
except FileExistsError:
    sys.exit(0)
with os.fdopen(fd, "wb") as stream:
    stream.write(base64.b64decode(sys.argv[2]))
"""


async def initialize(workspace: BaseWorkspace, path: str, text: str) -> None:
    relative = relative_path(path)
    if not relative.is_relative_to("public_data") or relative == PurePosixPath(
        "public_data"
    ):
        raise ValueError("Workspace initialization requires a public_data file")
    command = shlex.join(
        [
            "python3",
            "-I",
            "-c",
            _INITIALIZE,
            str(relative),
            base64.b64encode(text.encode()).decode(),
        ]
    )
    result = await asyncio.to_thread(workspace.execute_command, command, timeout=30)
    if result.exit_code != 0 or result.timeout_occurred:
        raise OSError("Workspace initialization did not complete")
