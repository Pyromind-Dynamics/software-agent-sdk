"""Supervise the local development tunnel to the Actor router."""

import argparse
import fcntl
import http.client
import os
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path


PROBE_INTERVAL = 2.0
PROBE_TIMEOUT = 1.0
FAILED_PROBES = 3
STOP_TIMEOUT = 2.0
MAX_RESTART_DELAY = 5.0


def router_responds(port: int) -> bool:
    # A router may return 404 without an Actor target. Only a transport failure
    # counts here. Actor readiness is checked separately by the launcher.
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=PROBE_TIMEOUT)
    try:
        connection.request("GET", "/healthz")
        connection.getresponse().close()
        return True
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def port_is_listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=PROBE_TIMEOUT):
            return True
    except OSError:
        return False


def stop_forward(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=STOP_TIMEOUT)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def monitor_forward(
    process: subprocess.Popen[bytes], port: int, stopping: Callable[[], bool]
) -> bool:
    failures = 0
    saw_response = False
    while not stopping():
        try:
            process.wait(timeout=PROBE_INTERVAL)
            break
        except subprocess.TimeoutExpired:
            pass
        if stopping():
            break
        if router_responds(port):
            failures = 0
            saw_response = True
        else:
            failures += 1
            if failures >= FAILED_PROBES:
                print(f"Actor router did not respond to {failures} probes.", flush=True)
                break
    return saw_response


def start_forward(arguments: list[str]) -> subprocess.Popen[bytes]:
    config = os.environ.get("KUBECONFIG", "")
    if "\n" not in config:
        return subprocess.Popen(["kubectl", *arguments], stdin=subprocess.DEVNULL)

    environment = os.environ.copy()
    del environment["KUBECONFIG"]
    with tempfile.TemporaryFile() as kubeconfig:
        kubeconfig.write(config.encode())
        kubeconfig.seek(0)
        return subprocess.Popen(
            ["kubectl", "--kubeconfig", "/dev/stdin", *arguments],
            stdin=kubeconfig,
            env=environment,
        )


def supervise(port: int, stopping: Callable[[], bool]) -> None:
    arguments = [
        "-n",
        "ate-system",
        "port-forward",
        "--address",
        "127.0.0.1",
        "svc/atenet-router",
        f"{port}:80",
    ]
    restart_delay = 1.0
    while not stopping():
        process = start_forward(arguments)
        try:
            print(f"Actor port-forward started (PID {process.pid}).", flush=True)
            saw_response = monitor_forward(process, port, stopping)
        finally:
            stop_forward(process)
        if stopping():
            break
        if saw_response:
            restart_delay = 1.0
        print(
            f"Actor port-forward exited ({process.returncode}). "
            f"Reconnecting in {restart_delay:g}s.",
            flush=True,
        )
        time.sleep(restart_delay)
        restart_delay = min(restart_delay * 2, MAX_RESTART_DELAY)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, default=8081, help="loopback port (default: 8081)"
    )
    args = parser.parse_args()
    port = args.port
    if not 1 <= port <= 65535:
        parser.error("--port must be between 1 and 65535")

    cache_dir = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    lock_dir = cache_dir / "pyromind"
    lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (lock_dir / f"actor-forward-{port}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"An Actor supervisor already owns port {port}.\n")
        if port_is_listening(port):
            parser.exit(1, f"Port 127.0.0.1:{port} is already in use.\n")

        stopped = False

        def handle_stop(_signum: int, _frame: object) -> None:
            nonlocal stopped
            stopped = True

        signal.signal(signal.SIGINT, handle_stop)
        signal.signal(signal.SIGTERM, handle_stop)
        try:
            supervise(port, lambda: stopped)
        except FileNotFoundError:
            parser.exit(1, "kubectl is required to start the Actor port-forward.\n")


if __name__ == "__main__":
    main()
