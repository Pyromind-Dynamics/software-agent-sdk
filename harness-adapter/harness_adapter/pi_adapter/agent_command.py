"""Execution receipts for long terminal commands on an Agent sandbox."""

from __future__ import annotations

from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field


class CommandStatus(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    pid: int = Field(gt=0)
    output_bytes: int = Field(ge=0)
    progress: dict[str, int] = Field(max_length=16)
    exit_code: int | None = Field(ge=0, le=255)
    running: bool = False

    def summary(self) -> str:
        counters = " ".join(
            f"{key} {value}" for key, value in self.progress.items() if key in METRICS
        )
        return counters or f"output_bytes {self.output_bytes}"


METRICS = (
    "unique_files",
    "unique",
    "checked",
    "decoded_images",
    "processed",
    "total",
    "errors",
    "bad",
    "invalid",
    "invalid_count",
    "records",
)


def command_directory(workspace: str, execution_id: str) -> str:
    return str(PurePosixPath(workspace, ".agent_tmp", "terminal", execution_id))


# Runs in the sandbox's system Python. Only counters and the exit receipt go
# to Storage. Raw terminal output must pass through the runner's secret filter.
COMMAND = r"""
import fcntl, hashlib, json, os, re, subprocess, sys, time, uuid
from pathlib import Path

directory = Path(sys.argv[1])
root = directory.parent
if not root.resolve().is_relative_to(root.parent.parent.resolve()):
    raise ValueError("Invalid terminal receipt directory")
root.mkdir(mode=0o700, parents=True, exist_ok=True)
status = directory / "status.json"

def save():
    temporary = directory / "status.tmp"
    with temporary.open("x") as stream:
        json.dump(state, stream)
    temporary.replace(status)

def observe():
    state = json.loads(status.read_text())
    if state["exit_code"] is None:
        with (directory / "running").open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                state = json.loads(status.read_text())
            except BlockingIOError:
                try:
                    os.kill(state["pid"], 0)
                    state["running"] = True
                except ProcessLookupError:
                    state = json.loads(status.read_text())
    print(json.dumps(state))

if len(sys.argv) == 2:
    observe()
    sys.exit()

command, metrics = sys.argv[2:]
identity = os.fsencode(os.getcwd()) + b"\0" + os.fsencode(command)
key = hashlib.sha256(identity).hexdigest()
flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
# Publish the owner ID before another caller can inspect a contended lock.
with os.fdopen(os.open(root / "launch", flags, 0o600), "r+b") as launch:
    fcntl.flock(launch, fcntl.LOCK_EX)
    lock = os.open(root / key, flags, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        original = str(uuid.UUID(os.read(lock, 36).decode()))
        print("Already running. Do not repeat. Check", root / original / "status.json")
        sys.exit(75)
    directory.mkdir(mode=0o700)
    os.write(lock, directory.name.encode())
    running = (directory / "running").open("xb")
    fcntl.flock(running, fcntl.LOCK_EX)
process = subprocess.Popen(["/bin/bash", "-c", command], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, pass_fds=(lock, running.fileno()))
state = dict(pid=process.pid, output_bytes=0, progress={}, exit_code=None)
save()
pattern = re.compile(rb"\b(" + metrics.encode() + rb")[=: \t]+(\d{1,15})\b")
last = 0
pending = b""
def record(line):
    for name, number in pattern.findall(line):
        state["progress"][name.decode()] = int(number)

while data := process.stdout.read1(65536):
    state["output_bytes"] += len(data)
    lines = (pending + data).split(b"\n")
    pending = lines.pop()[-1024:]
    for line in lines:
        record(line)
    if time.monotonic() - last >= 2:
        save()
        last = time.monotonic()
    try:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    except (BrokenPipeError, ConnectionResetError):
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 1)
record(pending)
code = process.wait()
state["exit_code"] = code if code >= 0 else 128 - code
save()
sys.exit(state["exit_code"])
"""
