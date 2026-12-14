from __future__ import annotations

import argparse
import os

import uvicorn

from pyromind_agent_server.logging_config import LOGGING_CONFIG
from pyromind_agent_server.storage_quota import enforce_storage_quota_preflight
from pyromind_common.sdk.logger import DEBUG


RELOAD_DIRS = [
    "pyromind-common",
    "harness-adapter",
    "pyromind-agent-server",
    "pyromind-runtime",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Pyromind Agent Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    internal_host = args.host
    if internal_host in {"0.0.0.0", "::"}:
        internal_host = "127.0.0.1"
    elif ":" in internal_host:
        internal_host = f"[{internal_host}]"
    os.environ.setdefault(
        "OH_INTERNAL_SERVER_URL", f"http://{internal_host}:{args.port}"
    )
    enforce_storage_quota_preflight()
    uvicorn.run(
        "pyromind_agent_server.app:api",
        host=args.host,
        port=args.port,
        reload=args.reload,
        reload_dirs=RELOAD_DIRS if args.reload else None,
        reload_includes=["*.py"] if args.reload else None,
        # Event streams can outlive a reload; bound connection draining so the
        # replacement worker can start even while clients remain connected.
        timeout_graceful_shutdown=10 if args.reload else None,
        log_level="debug" if DEBUG else "info",
        log_config=LOGGING_CONFIG,
        ws="wsproto",
    )


if __name__ == "__main__":
    main()
