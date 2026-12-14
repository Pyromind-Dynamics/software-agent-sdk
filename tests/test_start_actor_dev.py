"""Exercise the development forwarder's recovery without cluster access."""

import os
import signal
import subprocess
import time
from pathlib import Path

import pytest


@pytest.mark.parametrize("health_mode", ["down", "recovering", "http_404"])
def test_actor_forwarder_recovers_only_after_persistent_failure(tmp_path, health_mode):
    script = Path(__file__).parents[1] / "start_actor_dev.sh"
    # Source only this function: the launcher's configuration is intentionally
    # neither executed nor copied into the test's subprocess environment.
    body = script.read_text().split("forward_actor() {", 1)[1].split("\n}\n", 1)[0]
    bindir = tmp_path / "bin"
    bindir.mkdir()
    launches = tmp_path / "launches"
    checks = tmp_path / "checks"
    (bindir / "kubectl").write_text(
        "#!/usr/bin/env python3\n"
        "import os,time\n"
        f"with open({str(launches)!r}, 'a') as f: f.write(str(os.getpid())+'\\n')\n"
        "while True: time.sleep(1)\n"
    )
    (bindir / "curl").write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        "import sys\n"
        f"p=Path({str(checks)!r})\n"
        "n=int(p.read_text())+1 if p.exists() else 1\n"
        "staged=p.with_suffix('.tmp')\n"
        "staged.write_text(str(n)); staged.replace(p)\n"
        f"mode={health_mode!r}\n"
        "if mode=='http_404':\n"
        " fail_http=any(a.startswith('-') and not a.startswith('--') "
        "and 'f' in a for a in sys.argv[1:])\n"
        " raise SystemExit(22 if fail_http or "
        "not sys.argv[-1].endswith('/healthz') else 0)\n"
        "raise SystemExit(0 if mode=='recovering' and n % 3 == 0 else 1)\n"
    )
    for executable in bindir.iterdir():
        executable.chmod(0o700)
    env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"}
    command = (
        'actor_url="http://127.0.0.1:8081"\n'
        'PYROMIND_SANDBOX_ACTOR_TARGET="test/actor"\n'
        "sleep() { command sleep 0.01; }\n"
        "forward_actor() {" + body + "\n}\nforward_actor\n"
    )
    process = subprocess.Popen(
        ["bash", "-c", command],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            count = len(launches.read_text().splitlines()) if launches.exists() else 0
            checked = int(checks.read_text()) if checks.exists() else 0
            if (health_mode != "down" and checked >= 9) or (
                health_mode == "down" and count >= 2
            ):
                break
            assert process.poll() is None
            time.sleep(0.02)
        else:
            pytest.fail("The forwarder did not make progress")
        if health_mode != "down":
            assert count == 1
        else:
            assert count >= 2
    finally:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=2)
        finally:
            # Cover cleanup even if an assertion interrupts the shell's trap.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
