"""Standalone entry point refreshing SDK scope immediately before execution."""

from __future__ import annotations

import json
import os
import shlex
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit


_CONTEXT_NAMES = (
    "PYROMIND_TASK_CONTEXTS",
    "PYROMIND_PROJECT_EXECUTIONS",
    "PYROMIND_TASK_ASSOCIATIONS",
)


def environment(config: dict) -> dict[str, str]:
    values = dict(config["environment"])
    target = urlsplit(values["PYROMIND_BASE_URL"])
    if (
        target.scheme != "http"
        or target.hostname != "127.0.0.1"
        or target.username
        or target.password
        or target.path
        or target.query
        or target.fragment
    ):
        raise ValueError("SDK context requires the local session proxy")
    request = urllib.request.Request(
        values["PYROMIND_BASE_URL"] + "/__context",
        headers={
            "Authorization": "Bearer " + values["PYROMIND_API_KEY"],
            "X-Cluster": values["PYROMIND_CLUSTER"],
        },
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        body = json.load(response)
    if body.get("success") is not True or not isinstance(body.get("data"), dict):
        raise ValueError("SDK scope is unavailable")
    for name in _CONTEXT_NAMES:
        value = body["data"].get(name)
        if not isinstance(value, str):
            raise ValueError("SDK scope is invalid")
        values[name] = value
    if any(not isinstance(v, str) or "\0" in v for v in values.values()):
        raise ValueError("SDK environment is invalid")
    return values


def main() -> None:
    mode, path = sys.argv[1:3]
    config = json.loads(Path(path).read_text())
    values = environment(config)
    if mode == "--shell":
        for name, value in values.items():
            print("export " + name + "=" + shlex.quote(value))
    elif mode == "--python":
        executable = config["python"]
        os.environ.update(values)
        os.execv(executable, [executable, *sys.argv[3:]])
    else:
        raise ValueError("Unknown SDK entry point")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(
            "Platform SDK context is unavailable; refresh session access.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
