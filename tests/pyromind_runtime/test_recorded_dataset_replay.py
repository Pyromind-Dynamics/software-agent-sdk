from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from starlette.requests import Request

from harness_adapter.pi_adapter.actor_replay import RecordedActorReplayReader
from harness_adapter.pi_adapter.actor_workspace import (
    ActorStartupUnconfirmed,
    ActorTransport,
    ActorWorkspace,
)
from harness_adapter.pi_adapter.adapter import PiAdapter
from harness_adapter.pi_adapter.agent_workspace import AgentWorkspace
from harness_adapter.pi_adapter.fixed_actor import FixedActorExecutionManager
from harness_adapter.pi_adapter.persistence import PiSessionFiles, _atomic_json
from pyromind_agent_server.api import echomind_projects as api
from pyromind_common.platform.dataset_replay import (
    MAX_DECODE_BYTES,
    MAX_DECODE_IMAGES,
    VERIFIER,
    DatasetReplayPaths,
)
from pyromind_common.platform.recipe import RecipeReceipt
from pyromind_common.sdk.workspace.models import CommandResult
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.workflow_execution import DatasetRecipeReceipt
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.storage import (
    DatasetReplayReader,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


def test_dataset_verifier_reads_native_sft_image_blocks_in_media_order(tmp_path):
    read_message_row = run_path(str(VERIFIER))["read_message_row"]
    images = ["inspection.jpg", "reference.jpg"]
    for name in images:
        (tmp_path / name).write_bytes(name.encode())
    messages = [
        {
            "role": "user",
            "content": [
                *({"type": "image", "path": name} for name in images),
                {"type": "text", "text": "Inspect the first image."},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "There is one defect."}],
        },
    ]
    row = {"messages": messages, "images": images}
    assert read_message_row(row, tmp_path, None, lambda path: path.name)
    with pytest.raises(ValueError, match="training media order"):
        read_message_row(
            {**row, "images": list(reversed(images))},
            tmp_path,
            None,
            lambda path: path.name,
        )


async def test_replay_reader_requires_owner_cluster_and_recorded_workspace(
    tmp_path, monkeypatch
):
    cid = "sample"
    root = tmp_path / cid
    root.mkdir()
    store = FileProductStore(root)
    store.create(
        ConversationSnapshot(conversation_id=cid, capabilities=HarnessCapabilities()),
        user_id="a",
    )
    store.save_x_cluster("east")
    monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_URL", "https://router.test")
    monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_TARGET", "user/actor")
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    runtime = ConversationRuntime(tmp_path, adapter)
    ctx = RequestContext(user_id="a", x_cluster="east")
    assert await runtime.dataset_replay_reader(cid, ctx) is None
    assert runtime.recorded_workflow_storage(cid, ctx) is None
    sandbox = adapter._sandbox
    assert isinstance(sandbox, FixedActorExecutionManager)
    files = PiSessionFiles(root)
    workspace = sandbox._workspace(cid)

    _atomic_json(files.directory / "actor-workspace.json", sandbox._endpoint(workspace))
    reader = await runtime.dataset_replay_reader(cid, ctx)
    assert isinstance(reader, RecordedActorReplayReader)
    assert isinstance(
        runtime.recorded_workflow_storage(cid, ctx), RecordedActorReplayReader
    )
    with pytest.raises(PermissionError):
        runtime.recorded_workflow_storage(cid, replace(ctx, user_id="other"))
    assert (
        runtime.recorded_workflow_storage(cid, replace(ctx, x_cluster="west")) is None
    )
    assert sandbox.execution_workspace_path(cid) is None
    with pytest.raises(PermissionError):
        await runtime.dataset_replay_reader(cid, replace(ctx, user_id="b"))
    assert (
        await runtime.dataset_replay_reader(cid, replace(ctx, x_cluster="west")) is None
    )
    changed = sandbox._endpoint(workspace) | {"base_url": "https://other.test"}
    _atomic_json(files.directory / "actor-workspace.json", changed)
    assert await runtime.dataset_replay_reader(cid, ctx) is None
    assert runtime.recorded_workflow_storage(cid, ctx) is None


def test_recorded_replay_restricts_paths_and_checks_file_identity(monkeypatch):
    workspace = ActorWorkspace(
        working_dir="/workspace/.pyromind-agent/self",
        transport=ActorTransport("https://router.test", "owner/actor"),
    )
    storage = RecordedActorReplayReader(workspace)
    execute = Mock(
        return_value=SimpleNamespace(exit_code=0, stdout=sha256(b"ok").hexdigest())
    )
    read = Mock(return_value=b"changed")
    monkeypatch.setattr(ActorTransport, "execute", execute)
    monkeypatch.setattr(ActorTransport, "read_file", read)
    monkeypatch.setattr(
        RecordedActorReplayReader, "read_mounted_file", lambda *args: b"changed"
    )
    with pytest.raises(ValueError):
        storage.read("/.pyromind-agent/other/asset")
    valid = DatasetReplayPaths(
        "/datasets/approved", "/datasets/b", "/.pyromind-agent/self/out"
    )
    with pytest.raises(ValueError):
        storage.verify_splits(
            replace(valid, fixed_validation="/.pyromind-agent/other/val")
        )
    execute.assert_not_called()
    read.assert_not_called()
    with pytest.raises(EvaluationStorageUnavailableError, match="changed"):
        storage.read("/.pyromind-agent/self/asset")
    read.assert_called_once_with(
        "/workspace/.pyromind-agent/self/asset", max_bytes=8 * 1024 * 1024
    )


@pytest.fixture
def replay_actor(tmp_path, monkeypatch):
    workspace = ActorWorkspace(
        working_dir="/workspace/.pyromind-agent/self",
        transport=ActorTransport("https://router.test", "owner/actor"),
    )
    permissions = []

    def run(command, cwd, timeout):
        mapped = command.replace(
            "/tmp/pyromind-dataset-verification-",
            f"{tmp_path.resolve()}/pyromind-dataset-verification-",
        ).replace("/workspace/.pyromind-agent/self/", f"{tmp_path.resolve()}/")
        result = subprocess.run(
            ["/bin/bash", "-c", mapped],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if command.startswith("umask"):
            permissions.extend(p.stat().st_mode & 0o777 for p in tmp_path.iterdir())
        output = result.stdout
        if len(output) > 256 * 1024:
            output = "[Actor output truncated]\n" + output[-256 * 1024 :]
        return CommandResult(
            command=command,
            exit_code=result.returncode,
            stdout=output,
            stderr=result.stderr,
            timeout_occurred=False,
        )

    execute = Mock(side_effect=run)
    monkeypatch.setattr(ActorTransport, "execute", execute)
    return RecordedActorReplayReader(workspace), execute, run, permissions


@pytest.mark.parametrize("failure", ["transport", 408, 429, 500, 502, "mismatch"])
def test_actor_file_read_recovers_from_transient_api_errors_or_stale_bytes(
    failure, replay_actor, tmp_path, monkeypatch
):
    reader, execute, _, _ = replay_actor
    content = b"verified script"
    (tmp_path / "script.py").write_bytes(content)
    request = httpx.Request("GET", "https://router.test/files")
    if failure == "mismatch":
        read = Mock(return_value=b"stale prefix")
    elif failure == "transport":
        read = Mock(side_effect=httpx.ConnectError("connection reset", request=request))
    else:
        read = Mock(
            side_effect=httpx.HTTPStatusError(
                "temporary failure",
                request=request,
                response=httpx.Response(failure, request=request),
            )
        )
    monkeypatch.setattr(ActorTransport, "read_file", read)
    assert reader.read("/.pyromind-agent/self/script.py") == content
    read.assert_called_once()
    assert execute.call_count == 2


@pytest.mark.parametrize("status", [401, 403, 404])
def test_actor_file_read_does_not_fall_back_after_permission_or_missing_errors(
    status, replay_actor, tmp_path, monkeypatch
):
    reader, execute, _, _ = replay_actor
    (tmp_path / "script.py").write_bytes(b"verified script")
    request = httpx.Request("GET", "https://router.test/files")
    read = Mock(
        side_effect=httpx.HTTPStatusError(
            "rejected",
            request=request,
            response=httpx.Response(status, request=request),
        )
    )
    monkeypatch.setattr(ActorTransport, "read_file", read)
    error = (
        EvaluationStorageMissingError
        if status == 404
        else EvaluationStorageUnavailableError
    )
    with pytest.raises(error):
        reader.read("/.pyromind-agent/self/script.py")
    assert execute.call_count == 1


def test_actor_file_fallback_rejects_changes_since_the_initial_digest(
    replay_actor, tmp_path, monkeypatch
):
    reader, execute, _, _ = replay_actor
    path = tmp_path / "script.py"
    path.write_bytes(b"original script")

    def read(*args, **kwargs):
        path.write_bytes(b"changed script")
        raise httpx.ReadTimeout("response lost")

    monkeypatch.setattr(ActorTransport, "read_file", read)
    with pytest.raises(EvaluationStorageUnavailableError, match="changed"):
        reader.read("/.pyromind-agent/self/script.py")
    assert execute.call_count == 2


@pytest.mark.parametrize(
    ("failure", "recovers"),
    [
        ("transport", True),
        ("timeout", True),
        ("unconfirmed", False),
        (502, True),
        ("exec404", True),
        (401, False),
        (403, False),
        ("ready404", False),
        ("post404", False),
        ("persistent", False),
    ],
)
def test_actor_inspection_retries_only_recoverable_read_only_execution_failures(
    failure, recovers, replay_actor, tmp_path, monkeypatch
):
    reader, execute, run, _ = replay_actor
    content = b"verified script"
    (tmp_path / "script.py").write_bytes(content)
    read = Mock(return_value=content)
    monkeypatch.setattr(ActorTransport, "read_file", read)
    if failure == "transport":
        error = httpx.ConnectError("connection reset")
    elif failure == "timeout":
        error = TimeoutError("response timed out")
    elif failure == "unconfirmed":
        error = ActorStartupUnconfirmed("a" * 32, httpx.ReadTimeout("response lost"))
    else:
        status = failure if isinstance(failure, int) else 404
        if failure == "persistent":
            status = 502
        route = "/exec/" + "a" * 32
        if failure == "ready404":
            route = "/readyz"
        elif failure == "post404":
            route = "/exec"
        method = "POST" if failure == "post404" else "GET"
        request = httpx.Request(method, "https://router.test" + route)
        error = httpx.HTTPStatusError(
            "rejected",
            request=request,
            response=httpx.Response(status, request=request),
        )
    attempts = 0

    def inspect(command, cwd, timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1 or failure == "persistent":
            raise error
        return run(command, cwd, timeout)

    execute.side_effect = inspect
    if recovers:
        assert reader.read("/.pyromind-agent/self/script.py") == content
    else:
        with pytest.raises(EvaluationStorageUnavailableError) as caught:
            reader.read("/.pyromind-agent/self/script.py")
        assert caught.value.__cause__ is error
        read.assert_not_called()
    assert attempts == (2 if recovers or failure == "persistent" else 1)


@pytest.mark.parametrize("operation", ["materialize", "pcb"])
def test_actor_batch_commands_do_not_retry_unconfirmed_startup(operation, replay_actor):
    reader, execute, _, _ = replay_actor
    error = ActorStartupUnconfirmed("a" * 32, httpx.ReadTimeout("response lost"))
    execute.side_effect = error
    with pytest.raises(EvaluationStorageUnavailableError) as caught:
        if operation == "materialize":
            reader.materialize_sample_batch(
                source_path="/datasets/source",
                output_root="/.pyromind-agent/self/project-batches/batch",
                offset=0,
                limit=5,
            )
        else:
            reader.select_pcb_groups("/datasets/images", "/datasets/val.jsonl", 0)
    assert caught.value.__cause__ is error
    execute.assert_called_once()


@pytest.mark.parametrize("code", [44, 2])
def test_actor_inspection_does_not_retry_remote_missing_or_rejected_files(
    code, replay_actor
):
    reader, execute, _, _ = replay_actor
    execute.side_effect = None
    execute.return_value = CommandResult(
        command="inspect",
        exit_code=code,
        stdout="",
        stderr="unreadable file",
        timeout_occurred=False,
    )
    error = (
        EvaluationStorageMissingError
        if code == 44
        else EvaluationStorageUnavailableError
    )
    with pytest.raises(error):
        reader.read("/.pyromind-agent/self/script.py")
    execute.assert_called_once()


def test_actor_verification_pages_large_output_and_cleans_private_spool(
    replay_actor, tmp_path, monkeypatch
):
    reader, execute, _, permissions = replay_actor
    monkeypatch.setattr(
        DatasetReplayPaths,
        "verification_command",
        lambda *args: [
            sys.executable,
            "-I",
            "-c",
            "import json, sys; "
            "print(json.dumps({'payload': 'x' * (9 * 1024 * 1024)})); "
            "print('diagnostic', file=sys.stderr)",
        ],
    )
    paths = DatasetReplayPaths(
        "/datasets/approved", "/datasets/b", "/.pyromind-agent/self/out"
    )
    code, output, error = reader.verify_splits(paths)
    assert code == 0
    assert len(json.loads(output)["payload"]) == 9 * 1024 * 1024
    assert error == "diagnostic\n"
    assert permissions == [0o600]
    assert execute.call_count > 2
    assert execute.call_args.args[0].startswith("rm -f -- /tmp/")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure", ["exit", "timeout", "transport", "unconfirmed"])
def test_actor_verification_preserves_failures_and_always_cleans_spool(
    failure, replay_actor, tmp_path, monkeypatch
):
    reader, execute, run, _ = replay_actor
    monkeypatch.setattr(
        DatasetReplayPaths,
        "verification_command",
        lambda *args: [
            sys.executable,
            "-I",
            "-c",
            "import sys; print('partial'); "
            "print('verification failed', file=sys.stderr); "
            f"sys.exit({7 if failure == 'exit' else 0})",
        ],
    )

    def fail(command, cwd, timeout):
        result = run(command, cwd, timeout)
        if command.startswith("umask"):
            if failure == "transport":
                raise httpx.ReadTimeout("response lost")
            if failure == "timeout":
                return result.model_copy(update={"timeout_occurred": True})
            if failure == "unconfirmed":
                raise ActorStartupUnconfirmed(
                    "a" * 32, httpx.ReadTimeout("response lost")
                )
        elif failure == "transport":
            raise ValueError("Invalid cleanup response")
        elif failure == "unconfirmed":
            raise ActorStartupUnconfirmed(
                "b" * 32, httpx.ReadTimeout("cleanup response lost")
            )
        return result

    execute.side_effect = fail
    paths = DatasetReplayPaths(
        "/datasets/approved", "/datasets/b", "/.pyromind-agent/self/out"
    )
    if failure == "exit":
        assert reader.verify_splits(paths) == (7, "", "verification failed\n")
    else:
        with pytest.raises(EvaluationStorageUnavailableError) as caught:
            reader.verify_splits(paths)
        if failure == "unconfirmed":
            assert isinstance(caught.value.__cause__, ActorStartupUnconfirmed)
            assert caught.value.__cause__.run_id == "a" * 32
    assert execute.call_count == 2
    assert execute.call_args.args[0].startswith("rm -f -- /tmp/")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("code", [0, 7])
def test_actor_verification_keeps_result_when_cleanup_startup_is_unconfirmed(
    code, replay_actor, monkeypatch
):
    reader, execute, _, _ = replay_actor
    execute.side_effect = [
        CommandResult(
            command="verify",
            exit_code=code,
            stdout="",
            stderr="verification detail",
            timeout_occurred=False,
        ),
        ActorStartupUnconfirmed("a" * 32, httpx.ReadTimeout("cleanup response lost")),
    ]
    read = Mock(return_value=b"verified output")
    monkeypatch.setattr(RecordedActorReplayReader, "_read_mounted_bytes", read)
    paths = DatasetReplayPaths(
        "/datasets/approved", "/datasets/b", "/.pyromind-agent/self/out"
    )
    assert reader.verify_splits(paths) == (
        code,
        "verified output" if code == 0 else "",
        "verification detail",
    )
    assert execute.call_count == 2
    assert read.call_count == (1 if code == 0 else 0)


def test_actor_verification_rejects_oversized_output_and_cleans_spool(
    replay_actor, tmp_path, monkeypatch
):
    reader, execute, _, _ = replay_actor
    limit = 4 * MAX_DECODE_BYTES // 3 + MAX_DECODE_IMAGES * 8192
    monkeypatch.setattr(
        DatasetReplayPaths,
        "verification_command",
        lambda *args: [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.stdout.write('x' * {limit + 1})",
        ],
    )
    paths = DatasetReplayPaths(
        "/datasets/approved", "/datasets/b", "/.pyromind-agent/self/out"
    )
    with pytest.raises(EvaluationStorageUnavailableError, match="unreadable"):
        reader.verify_splits(paths)
    assert execute.call_count == 3
    assert execute.call_args.args[0].startswith("rm -f -- /tmp/")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("entry", ["compile", "generate"])
@pytest.mark.parametrize(
    "train_fields",
    [
        {"messages_field": "messages"},
        {
            "image_field": "images",
            "user_prompt_field": "user_prompt",
            "assistant_response_field": "gt",
        },
    ],
)
async def test_replay_reader_reaches_each_workbench_compiler(
    entry, train_fields, tmp_path, monkeypatch, train_reader_probe
):
    ctx = RequestContext(user_id="a", x_cluster="east")
    reader = Mock(spec=DatasetReplayReader)
    split = b'{"text":"first"}\n{"text":"second"}\n'
    reader.read.side_effect = lambda path: (
        split if path.endswith("/train_messages.jsonl") else b"verified-file"
    )
    payload = {
        "source_path": "/workspace/source/b",
        "output_directory": "/workspace/.pyromind-agent/self/output",
        "command_template": "prepare {source_batch} {output_uri}",
        "assets": [],
        "uses_labeling_gateway": False,
    }
    payload["train_fields"] = train_fields
    recipe = DatasetRecipeReceipt.model_validate_json(json.dumps(payload))
    prepared = RecipeReceipt.model_validate_json(json.dumps(payload))
    assert recipe.train_fields == prepared.train_fields == train_fields
    assert "train_fields" in prepared.model_dump()
    snapshot = ConversationSnapshot(
        conversation_id="self", capabilities=HarnessCapabilities()
    )
    runtime = SimpleNamespace(
        versions=None,
        dataset_replay_reader=AsyncMock(return_value=reader),
        development_storage_proxy=AsyncMock(return_value=None),
        consolidation_command_state=AsyncMock(return_value=((), snapshot)),
    )
    consolidation = SimpleNamespace(
        source_batch="/workspace/data/approved",
        evidence=SimpleNamespace(conversation_id="self"),
        evidence_sha256="digest",
    )
    project, store = Mock(), SimpleNamespace(root=tmp_path)
    monkeypatch.setattr(api, "_load_project", lambda *a, **kw: (ctx, project, store))
    monkeypatch.setattr(
        api, "_load_consolidation_context", AsyncMock(return_value=consolidation)
    )
    monkeypatch.setattr(api, "get_product_runtime", lambda req: runtime)
    monkeypatch.setattr(
        api,
        "get_conversation_service",
        lambda req: SimpleNamespace(conversations_dir=tmp_path),
    )
    monkeypatch.setattr(api, "load_script_compilation", lambda *a: None)
    monkeypatch.setattr(
        api, "_read_repair_recipes", AsyncMock(return_value=(None, [], {}))
    )
    monkeypatch.setattr(api, "build_runtime_credential_store", lambda *args: None)
    monkeypatch.setattr(api, "build_bound_evaluation_storage", lambda **kw: None)
    approved = json.dumps(
        {
            "schema_version": 1,
            "source_kind": "jsonl",
            **{
                field: "a" * 64
                for field in (
                    "source_sha256",
                    "train_sha256",
                    "train_identity_sha256",
                    "val_sha256",
                )
            },
            "train_rows": 2,
            "train_sha256": sha256(split).hexdigest(),
            "val_rows": 0,
            "approved_source_member": True,
            "train_reader_probe": train_reader_probe.model_dump(),
        }
    )
    reader.verify_splits.return_value = (0, approved, "")

    def compile_inputs(*args, read_replay_file, check_replay, **kwargs):
        assert (
            read_replay_file("/workspace/.pyromind-agent/self/asset")
            == b"verified-file"
        )
        assert b'"approved_source_member":true' in check_replay(recipe)
        raise RuntimeError("verified compiler inputs")

    monkeypatch.setattr(api, "build_script_compilation", compile_inputs)
    req = Request(
        {"type": "http", "app": SimpleNamespace(state=SimpleNamespace(config=None))}
    )
    with pytest.raises(RuntimeError, match="verified compiler inputs"):
        if entry == "compile":
            await api.compile_echomind_script_plan(
                "project", api.CompileConsolidation(), req
            )
        else:
            await api.generate_echomind_consolidation(
                "project", api.GenerateConsolidation(), req
            )
    runtime.dataset_replay_reader.assert_awaited_once_with("self", ctx)
    reader.verify_splits.assert_called_once_with(
        DatasetReplayPaths(
            "/data/approved",
            "/source/b",
            "/.pyromind-agent/self/output",
            probe_train_reader=False,
            train_fields=train_fields,
        )
    )
    paths = reader.verify_splits.call_args.args[0]
    command = paths.verification_command("/workspace")
    assert json.loads(command[command.index("--train-fields") + 1]) == train_fields


@pytest.mark.parametrize("backend", [ActorWorkspace, AgentWorkspace])
def test_recorded_training_verification_runs_server_owned_script_read_only(
    tmp_path, monkeypatch, backend
):
    from PIL import Image

    from pyromind_common.platform.training_data import TrainingDataSpec

    root = tmp_path / "storage"
    root.mkdir()
    Image.new("RGB", (2, 2)).save(root / "image.png")
    (root / "train.jsonl").write_text(
        json.dumps(
            {"images": ["image.png"], "question": "Is it red?", "answer": "False"}
        )
        + "\n"
    )
    workdir = str(root / ".pyromind-agent" / "session")
    workspace = (
        AgentWorkspace(working_dir=workdir, client=Mock(), sdk=Mock())
        if backend is AgentWorkspace
        else ActorWorkspace(
            working_dir=workdir,
            transport=ActorTransport("http://router.test", "dev/actor"),
        )
    )
    monkeypatch.setattr(backend, "storage_path", property(lambda self: str(root)))
    commands = []

    def execute(_workspace, command, **kwargs):
        commands.append(command)
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            env={
                "PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin",
                "PYROMIND_SDK_PYTHON": sys.executable,
            },
        )
        return CommandResult(
            command=command,
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            timeout_occurred=False,
        )

    monkeypatch.setattr(backend, "execute_command", execute)
    spec = TrainingDataSpec(
        splits={"train": "/workspace/train.jsonl"},
        train_fields={
            "image_field": "images",
            "user_prompt_field": "question",
            "assistant_response_field": "answer",
        },
        split_unit="record",
    )
    receipt = RecordedActorReplayReader(workspace).verify_training_data(spec)
    assert receipt["splits"]["train"]["n_records"] == 1
    assert receipt["image_validation"] == "decoded"
    assert len(commands) == 1
    assert sorted(path.name for path in root.iterdir()) == ["image.png", "train.jsonl"]


@pytest.mark.parametrize("payload", ["not json", "{}", '{"splits":{"train":{}}}'])
def test_agent_training_verification_rejects_partial_receipts(payload):
    from pyromind_common.platform.training_data import TrainingDataSpec

    workspace = Mock(
        spec=AgentWorkspace,
        working_dir="/workspace/.pyromind-agent/session",
        storage_path="/workspace",
    )
    workspace.execute_command.return_value = CommandResult(
        command="check", exit_code=0, timeout_occurred=False, stdout=payload, stderr=""
    )
    spec = TrainingDataSpec(
        splits={"train": "/workspace/train.jsonl"},
        train_fields={
            "user_prompt_field": "prompt",
            "assistant_response_field": "answer",
        },
    )
    with pytest.raises(EvaluationStorageUnavailableError, match="receipt"):
        RecordedActorReplayReader(workspace).verify_training_data(spec)
    workspace.execute_command.assert_called_once()
