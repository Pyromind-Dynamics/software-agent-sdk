"""Exercise the independent Actor supervisor over a local HTTP router."""

import os
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from harness_adapter.pi_adapter.actor_workspace import ActorTransport
from scripts import actor_forward_supervisor


_ROOT = Path(__file__).parents[1]
_SUPERVISOR = _ROOT / "scripts" / "actor_forward_supervisor.py"


def _wait_for(predicate: Callable[[], bool], timeout: float = 6) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for the Actor test process")


def test_supervisor_recovers_the_same_actor_run(tmp_path, monkeypatch):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(
        f"#!{sys.executable}\n"
        r"""
import base64
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

root = Path(os.environ["ACTOR_TEST_ROOT"])
launches = root / "forwards"
assert sys.argv[1:3] == ["--kubeconfig", "/dev/stdin"]
assert "KUBECONFIG" not in os.environ
assert sys.stdin.read() == "apiVersion: v1\nkind: Config\n"
assert sys.argv[-2] == "svc/atenet-router"
first = not launches.exists()

class Router(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, payload=None):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        if payload is not None:
            self.wfile.write(json.dumps(payload).encode())

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/healthz":
            if first and (root / "run").exists():
                time.sleep(60)
                return
            self.reply(404)
        elif path == "/readyz":
            assert self.headers["ate-target-actor"] == "test/actor"
            self.reply(200 if (root / "actor-ready").exists() else 502)
            (root / "readiness-checked").touch()
        else:
            run = (root / "run").read_text()
            assert self.headers["ate-target-actor"] == "test/actor"
            assert path == "/exec/" + run
            if first:
                time.sleep(60)
                return
            stdout = b"original command\n"
            self.reply(200, {
                "run_id": run,
                "status": "exited",
                "exit_code": 0,
                "stdout": base64.b64encode(stdout).decode(),
                "stderr": "",
                "stdout_offset": len(stdout),
                "stderr_offset": 0,
                "stdout_truncated": False,
                "stderr_truncated": False,
            })

    def do_POST(self):
        assert self.path == "/exec"
        assert self.headers["ate-target-actor"] == "test/actor"
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with (root / "posts").open("a") as posts:
            posts.write(payload["run_id"] + "\n")
        with (root / "run").open("x") as run:
            run.write(payload["run_id"])
        time.sleep(60)

address = ("127.0.0.1", int(sys.argv[-1].split(":")[0]))
with ThreadingHTTPServer(address, Router) as server:
    with launches.open("a") as log:
        log.write(str(os.getpid()) + "\n")
    server.serve_forever()
"""
    )
    kubectl.chmod(0o700)
    launcher = tmp_path / "start_actor_dev.sh"
    shutil.copyfile(_ROOT / "start_actor_dev.sh", launcher)
    (tmp_path / "start_inference.sh").write_text(
        "set -e\n"
        'test "$PYROMIND_PI_TERMINAL_BACKEND" = sandbox\n'
        'test "$PYROMIND_SANDBOX_ACTOR_TARGET" = test/actor\n'
        "touch launched\n"
    )
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "XDG_CACHE_HOME": str(tmp_path),
        "KUBECONFIG": "apiVersion: v1\nkind: Config\n",
        "ACTOR_TEST_ROOT": str(tmp_path),
        "PYROMIND_SANDBOX_ACTOR_URL": f"http://127.0.0.1:{port}",
        "PYROMIND_SANDBOX_ACTOR_TARGET": "test/actor",
    }
    command = [sys.executable, str(_SUPERVISOR), "--port", str(port)]
    forwards = tmp_path / "forwards"
    supervisor = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True)
    app: subprocess.Popen[bytes] | None = None
    try:
        _wait_for(forwards.exists)
        duplicate = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=5
        )
        assert duplicate.returncode == 1
        assert "already owns port" in duplicate.stderr

        app = subprocess.Popen(["bash", str(launcher)], env=env)
        _wait_for((tmp_path / "readiness-checked").exists)
        assert app.poll() is None
        assert not (tmp_path / "launched").exists()
        time.sleep(2.1)
        assert len(forwards.read_text().splitlines()) == 1
        (tmp_path / "actor-ready").touch()
        assert app.wait(timeout=5) == 0
        assert (tmp_path / "launched").exists()
        assert supervisor.poll() is None

        started = time.monotonic()
        result = ActorTransport(
            env["PYROMIND_SANDBOX_ACTOR_URL"], "test/actor"
        ).execute("echo original command", "/workspace", timeout=20)
        assert time.monotonic() - started < 30
        assert result.exit_code == 0
        assert result.stdout == "original command\n"
        assert (tmp_path / "posts").read_text().splitlines() == [
            (tmp_path / "run").read_text()
        ]
        assert len(forwards.read_text().splitlines()) == 2
    finally:
        if app is not None and app.poll() is None:
            app.terminate()
            app.wait(timeout=5)
        supervisor.terminate()
        log, _ = supervisor.communicate(timeout=8)
    assert supervisor.returncode == 0
    assert "Actor router did not respond to 3 probes" in log
    with socket.socket() as listener:
        assert listener.connect_ex(("127.0.0.1", port)) != 0


def test_supervisor_leaves_an_existing_listener_alone(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        result = subprocess.run(
            [sys.executable, str(_SUPERVISOR), "--port", str(port)],
            env={**os.environ, "XDG_CACHE_HOME": str(tmp_path)},
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert result.returncode == 1
        assert "already in use" in result.stderr
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            pass


def test_supervisor_reaps_forward_if_startup_logging_fails(monkeypatch):
    def fail_to_log(*_args, **_kwargs):
        raise BrokenPipeError

    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    monkeypatch.setattr(actor_forward_supervisor, "start_forward", lambda _: process)
    monkeypatch.setattr(actor_forward_supervisor, "print", fail_to_log, raising=False)
    try:
        with pytest.raises(BrokenPipeError):
            actor_forward_supervisor.supervise(8081, lambda: False)
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
