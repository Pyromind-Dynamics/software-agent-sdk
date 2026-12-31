from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast
from uuid import uuid4

import httpx
import pytest
from pydantic import BaseModel, ValidationError
from pyromind_sdk.client.models import SandboxResponse, SandboxType

import harness_adapter.pi_adapter.adapter as pi_adapter_module
import harness_adapter.pi_adapter.business_tool_host as business_tool_host_module
import harness_adapter.pi_adapter.sandbox_workspace as sandbox_workspace_module
from harness_adapter.pi_adapter import PiAdapter, resolve_pi_terminal_backend
from harness_adapter.pi_adapter.adapter import (
    _copy_business_tool_outputs_for_fork,
    _is_workflow_mutation,
    _resolve_model,
    _session_config,
)
from harness_adapter.pi_adapter.business_tool_host import (
    BusinessToolResult,
    PyromindBusinessToolHost,
    ToolExecutionContext,
)
from harness_adapter.pi_adapter.business_tools import (
    execute_validation_tool,
    validation_tool_spec,
)
from harness_adapter.pi_adapter.permissions import TerminalPermissionPolicy
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.protocol import MAX_FRAME_BYTES, encode_frame
from harness_adapter.pi_adapter.runner import PiRunnerExit, PlannedPiRunnerExitReason
from harness_adapter.pi_adapter.sandbox_runtime import (
    DEFAULT_MOUNT_PATH,
    STORAGE_HOST_PATH,
)
from harness_adapter.pi_adapter.sandbox_workspace import SandboxWorkspace
from pyromind_agent_server.api.schemas import AgentLLMConfig
from pyromind_common.sdk.workspace.local import LocalWorkspace
from pyromind_common.tools.workflow.validate_workflow_dsl import (
    ValidateWorkflowDslAction,
)
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.commands import UserMessageCommand
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.snapshot import WorkflowState
from pyromind_runtime.ports.harness import (
    AttachRecovery,
    ExternalTaskNotification,
    ForkSpec,
    ProductCheckpoint,
    RestoreWorkflowSpec,
    SessionHandle,
    SessionSpec,
)


class _LifecycleFakeRunner:
    instances: ClassVar[list[_LifecycleFakeRunner]] = []

    def __init__(self, **kwargs) -> None:
        self.exit_handler = kwargs["exit_handler"]
        self.running = True
        self.pid = 7000 + len(self.instances)
        self.requests: list[str] = []
        self.instances.append(self)

    async def start(self, config) -> None:
        self.deferred = config["defer_automatic_turns"]

    async def request(self, method, _params):
        self.requests.append(method)
        if method == "turn.recover":
            return "accepted"
        return {"accepted": True}

    async def close(self, *, reason: PlannedPiRunnerExitReason = "shutdown") -> None:
        if not self.running:
            return
        self.running = False
        await self.exit_handler(PiRunnerExit(returncode=0, reason=reason))


def test_validation_schema_is_generated_and_only_exposes_dsl_path() -> None:
    schema = validation_tool_spec()["input_schema"]
    assert "dsl_path" in schema["properties"]
    assert "dsl" not in schema["properties"]
    assert "dsl_path" not in schema.get("required", [])


async def test_validation_reads_conversation_file_and_forwards_request_context(
    tmp_path, monkeypatch
) -> None:
    workflow = tmp_path / "public_data" / "workflow_canvas" / "workflow.py"
    workflow.parent.mkdir(parents=True)
    workflow.write_text("workflow = InputNode()")
    captured = []
    validated_workflow = {"id": "w1", "nodes": [], "edges": []}

    def fake_post(url, *, headers, json, timeout):
        captured.append({"url": url, "headers": headers, "json": json})
        return SimpleNamespace(
            status_code=200,
            text="ok",
            json=lambda: {
                "success": True,
                "data": {
                    "valid": True,
                    "workflow_id": "w1",
                    "workflow": validated_workflow,
                    "errors": [],
                    "warnings": [],
                },
            },
        )

    monkeypatch.setattr(httpx.Client, "post", staticmethod(fake_post))
    result = await execute_validation_tool(
        LocalWorkspace(working_dir=tmp_path),
        {},
        RequestContext(
            user_id="42",
            cookie="auth=secret",
            authorization="Bearer secret",
            x_cluster="cluster-a",
            accept_language="zh-CN",
        ),
    )

    assert result["is_error"] is False
    assert len(captured) == 2
    assert captured[0]["json"]["dsl"] == "workflow = InputNode()"
    assert captured[1]["json"] == {"workflow": validated_workflow}
    for call in captured:
        assert call["headers"]["cookie"] == "auth=secret"
        assert call["headers"]["authorization"] == "Bearer secret"
        assert call["headers"]["x-cluster"] == "cluster-a"
        assert call["headers"]["accept-language"] == "zh-CN"


async def test_validation_projects_401_without_retry(tmp_path, monkeypatch) -> None:
    workflow = tmp_path / "workflow.py"
    workflow.write_text("workflow = InputNode()")
    calls = 0

    def fake_post(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(status_code=401, text="unauthorized")

    monkeypatch.setattr(httpx.Client, "post", staticmethod(fake_post))
    result = await execute_validation_tool(
        LocalWorkspace(working_dir=tmp_path),
        {"dsl_path": "workflow.py"},
        RequestContext(user_id="42", cookie="auth=secret"),
    )
    assert result["is_error"] is True
    assert calls == 1
    assert "401" in json.dumps(result)


async def test_validation_path_errors_are_returned_as_tool_results(tmp_path) -> None:
    result = await execute_validation_tool(
        LocalWorkspace(working_dir=tmp_path),
        {"dsl_path": "../workflow.py"},
        RequestContext(user_id="42"),
    )

    assert result["is_error"] is True
    assert "must stay inside the workspace" in json.dumps(result)


def test_terminal_only_confirms_high_risk_commands() -> None:
    policy = TerminalPermissionPolicy()
    assert not policy.requires_confirmation("safe", {"command": "pwd"})
    assert policy.requires_confirmation("danger", {"command": "rm -rf /tmp/example"})


def test_pi_terminal_backend_accepts_local_and_sandbox_execution(monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "dev")
    monkeypatch.setenv("PYROMIND_PI_TERMINAL_BACKEND", "os-sandbox")
    assert resolve_pi_terminal_backend() == "os-sandbox"
    monkeypatch.setenv("PYROMIND_PI_TERMINAL_BACKEND", "sandbox")
    assert resolve_pi_terminal_backend() == "sandbox"
    with pytest.raises(RuntimeError, match="expected one of: os-sandbox, sandbox"):
        resolve_pi_terminal_backend(terminal_backend="remote")
    with pytest.raises(RuntimeError, match="expected one of: os-sandbox"):
        resolve_pi_terminal_backend(terminal_backend="local")


def test_session_metadata_is_non_secret_and_uses_pi_jsonl(tmp_path) -> None:
    files = PiSessionFiles(tmp_path)
    files.initialize({"model": {"provider": "openai", "id": "gpt-5"}})
    files.save_inflight({"run_id": "run-1", "operation_id": "op-1"})
    assert files.session_log_path == tmp_path / "pi" / "session.jsonl"
    assert files.load_inflight() == {"run_id": "run-1", "operation_id": "op-1"}
    assert "api_key" not in files.session_path.read_text()
    files.clear_inflight()
    assert files.load_inflight() is None


def test_adapter_resolves_available_knowledge_root(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("PYROMIND_KNOWLEDGE_BASE_PATH", raising=False)
    explicit = tmp_path / "knowledge"
    explicit.mkdir()
    assert PiAdapter(
        tmp_path / "explicit", terminal_backend="os-sandbox", knowledge_root=explicit
    )._knowledge_root == (explicit.resolve())
    assert (
        PiAdapter(
            tmp_path / "missing-adapter",
            terminal_backend="os-sandbox",
            knowledge_root=tmp_path / "missing-knowledge",
        )._knowledge_root
        is None
    )

    repository = Path(pi_adapter_module.__file__).parents[3]
    assert (
        PiAdapter(tmp_path / "default", terminal_backend="os-sandbox")._knowledge_root
        == (repository / "knowledge").resolve()
    )


@pytest.fixture
def configured_skills_directory(tmp_path) -> Path:
    skills = tmp_path / "skills"
    for resource in (
        "data-processing/scripts/cleaning",
        "data-processing/scripts/preparation",
        "data-processing/scripts/edp",
        "training-analysis/scripts",
    ):
        (skills / resource).mkdir(parents=True)
    return skills


def test_adapter_resolves_skill_roots_from_env(
    tmp_path, monkeypatch, configured_skills_directory
) -> None:
    skills = configured_skills_directory
    monkeypatch.setenv("PYROMIND_SKILLS_PATH", str(skills))
    adapter = PiAdapter(tmp_path / "conversations", terminal_backend="os-sandbox")
    assert adapter._skills_directory == skills.resolve()
    assert adapter._skill_roots == []
    assert adapter._business_tools._cleaning_runtime == (
        skills / "data-processing/scripts/cleaning"
    )


def test_adapter_preserves_explicit_business_resource_override(tmp_path) -> None:
    override = tmp_path / "training-analysis"
    (override / "scripts").mkdir(parents=True)
    extra = tmp_path / "extra-skill"
    extra.mkdir()
    adapter = PiAdapter(
        tmp_path / "conversations",
        terminal_backend="os-sandbox",
        skill_root=override,
        skill_roots=[extra],
    )
    assert adapter._skill_roots == [override.resolve(), extra.resolve()]
    assert adapter._business_tools._training_runtime == override.resolve() / "scripts"


def test_adapter_reports_missing_business_resources(tmp_path, monkeypatch) -> None:
    skills = tmp_path / "skills"
    skills.mkdir()
    monkeypatch.setenv("PYROMIND_SKILLS_PATH", str(skills))
    with pytest.raises(ValueError, match="business tool resource directory missing"):
        PiAdapter(tmp_path / "conversations", terminal_backend="os-sandbox")


async def test_runner_resources_remain_deployment_config_across_session_restore(
    tmp_path, monkeypatch, configured_skills_directory
) -> None:
    captured = {}

    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, config) -> None:
            workspace = Path(config["workspace_root"])
            assert (workspace / "public_data").is_dir()
            assert (workspace / "pi" / "terminal-output").is_dir()
            captured.update(config)

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    adapter = PiAdapter(
        conversations, terminal_backend="os-sandbox", knowledge_root=knowledge
    )
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "old-key")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="conversation-1",
            user_id="42",
            workspace_root=str(conversations / "conversation-1"),
            model_configuration={
                "model": "gpt-5",
                "base_url": "https://client.example/v1",
                "api_key": "client-key",
            },
        ),
        RequestContext(user_id="42"),
    )
    try:
        assert captured["model"]["base_url"] == "https://openrouter.ai/api/v1"
        assert captured["model"]["provider"] == "openrouter"
        assert captured["model"]["api_key"] == "old-key"
        assert captured["knowledge_root"] == str(knowledge.resolve())
        assert captured["skills_directory"] == str(adapter._skills_directory)
    finally:
        await adapter.close(handle)

    files = PiSessionFiles(conversations / handle.session_id)
    persisted = files.load_session()
    assert persisted["model"]["base_url"] == "https://openrouter.ai/api/v1"
    assert {"skills_directory", "skill_roots", "knowledge_root"}.isdisjoint(persisted)
    monkeypatch.setenv("PYROMIND_SKILLS_PATH", str(configured_skills_directory))
    monkeypatch.setenv("LLM_BASE_URL", "https://new.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "new-key")
    monkeypatch.setenv("LLM_API_KEY", "stale-key")
    restarted = PiAdapter(conversations, terminal_backend="os-sandbox")
    restored = await restarted.attach_session(
        handle.session_id, RequestContext(user_id="42")
    )
    try:
        assert captured["skills_directory"] == str(
            configured_skills_directory.resolve()
        )
        assert captured["skill_roots"] == []
        assert captured["model"]["base_url"] == "https://new.example/v1"
        assert captured["model"]["provider"] == "openai"
        assert captured["model"]["api_key"] == "new-key"
        tool_model = restarted._session(restored.session_id).model_configuration
        assert tool_model["base_url"] == captured["model"]["base_url"]
        assert tool_model["api_key"] == captured["model"]["api_key"]
        assert files.load_session() == persisted
    finally:
        await restarted.close(restored)


async def test_create_session_applies_workspace_quota_hook(
    tmp_path, monkeypatch
) -> None:
    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, config) -> None:
            pass

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    calls: list[tuple[Path, str]] = []

    def quota_hook(root: Path, conversation_id: str) -> None:
        assert (root / "public_data").is_dir()
        calls.append((root, conversation_id))

    adapter = PiAdapter(
        conversations,
        terminal_backend="os-sandbox",
        apply_workspace_quota=quota_hook,
    )
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="af3258e46542408aba431c6f8ee37821",
            user_id="42",
            workspace_root=str(conversations / "af3258e46542408aba431c6f8ee37821"),
            model_configuration={"model": "gpt-5", "api_key": "test-key"},
        ),
        RequestContext(user_id="42"),
    )
    try:
        assert calls == [
            (
                conversations / "af3258e46542408aba431c6f8ee37821",
                "af3258e46542408aba431c6f8ee37821",
            )
        ]
    finally:
        await adapter.close(handle)


async def test_create_session_quota_hook_failure_aborts_session(
    tmp_path, monkeypatch
) -> None:
    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, config) -> None:
            pass

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    conversation_id = "af3258e46542408aba431c6f8ee37821"
    adapter = PiAdapter(
        conversations,
        terminal_backend="os-sandbox",
        apply_workspace_quota=lambda root, _id: (_ for _ in ()).throw(
            RuntimeError("quota unavailable")
        ),
    )
    with pytest.raises(RuntimeError, match="quota unavailable"):
        await adapter.create_session(
            SessionSpec(
                conversation_id=conversation_id,
                user_id="42",
                workspace_root=str(conversations / conversation_id),
                model_configuration={"model": "gpt-5", "api_key": "test-key"},
            ),
            RequestContext(user_id="42"),
        )
    assert not (conversations / conversation_id).exists()


async def test_native_role_tools_require_an_allowed_tool_and_child_origin(
    tmp_path: Path,
) -> None:
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    files = PiSessionFiles(tmp_path)
    config = {
        "tool_allowlist": ["subagent"],
        "delegated_roles": [
            {"name": "eval", "tools": ["get_storage_url"]},
            {"name": "train", "tools": ["validate_workflow_dsl"]},
        ],
    }
    session = pi_adapter_module._PiSession(
        "conversation", tmp_path, files, config, RequestContext(user_id="42")
    )
    with pytest.raises(PermissionError, match="native role tool is not authorized"):
        await adapter._runner_request(
            session,
            "role.tool.execute",
            {"role": "eval", "tool_name": "validate_workflow_dsl"},
        )
    with pytest.raises(PermissionError, match="requires a child origin"):
        await adapter._runner_request(
            session,
            "role.tool.execute",
            {"role": "eval", "tool_name": "get_storage_url"},
        )


@pytest.mark.parametrize("method", ["tool.execute", "role.tool.execute"])
async def test_validation_reads_the_dsl_at_the_adapter_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    files = PiSessionFiles(tmp_path)
    config = (
        {"tool_allowlist": ["validate_workflow_dsl"]}
        if method == "tool.execute"
        else {
            "tool_allowlist": ["subagent"],
            "delegated_roles": [{"name": "train", "tools": ["validate_workflow_dsl"]}],
        }
    )
    session = pi_adapter_module._PiSession(
        "conversation",
        tmp_path,
        files,
        config,
        RequestContext(user_id="42"),
    )
    captured: dict[str, Any] = {}

    async def read_session_workspace_text(
        _session,
        path: str,
        *,
        max_bytes: int | None = None,
    ) -> str:
        captured["read"] = {"path": path, "max_bytes": max_bytes}
        return "workflow = InputNode()"

    async def execute(
        name: str,
        arguments: dict[str, Any],
        _context: ToolExecutionContext,
        **_kwargs,
    ) -> dict[str, Any]:
        captured["execute"] = name, ValidateWorkflowDslAction.model_validate(arguments)
        return {
            "is_error": False,
            "content": [],
            "details": {},
            "signals": [],
        }

    async def tool_context(_session):
        return _tool_context(tmp_path, "conversation")

    monkeypatch.setattr(
        adapter,
        "_read_session_workspace_text",
        read_session_workspace_text,
    )
    monkeypatch.setattr(adapter, "_tool_context", tool_context)
    monkeypatch.setattr(adapter._business_tools, "execute", execute)

    arguments = {
        "dsl_path": "public_data/subagents/task/workflow_canvas/workflow.py",
        "name": "pipeline",
        "test_mode": True,
    }
    params: dict[str, Any] = {
        "tool_name": "validate_workflow_dsl",
        "arguments": arguments,
    }
    if method == "role.tool.execute":
        params.update(
            {
                "role": "train",
                "origin": {"type": "subagent", "subagent_id": "child-1"},
            }
        )

    await adapter._runner_request(session, method, params)

    assert captured["read"] == {
        "path": arguments["dsl_path"],
        "max_bytes": 2 * 1024 * 1024,
    }
    assert captured["execute"] == (
        "validate_workflow_dsl",
        ValidateWorkflowDslAction(
            dsl="workflow = InputNode()", name="pipeline", test_mode=True
        ),
    )

    del captured["read"]
    with pytest.raises(ValidationError, match="pass at most one"):
        await adapter._runner_request(
            session, method, {**params, "arguments": {**arguments, "dsl": "other"}}
        )
    assert "read" not in captured


async def test_idle_unexpected_runner_exit_is_silent_and_restarts_lazily(
    tmp_path, monkeypatch
) -> None:
    _LifecycleFakeRunner.instances.clear()
    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", _LifecycleFakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="idle-exit",
            user_id="42",
            workspace_root=str(conversations / "idle-exit"),
            model_configuration={"model": "gpt-5", "api_key": "test-key"},
        ),
        RequestContext(user_id="42"),
    )
    session = adapter._session(handle.session_id)
    original = _LifecycleFakeRunner.instances[0]
    history = await session.queue.get()
    assert history is not None
    assert history.type == "history.synced"

    original.running = False
    await original.exit_handler(PiRunnerExit(returncode=-2, reason="unexpected"))

    assert session.runner is None
    assert session.queue.empty()
    assert session.files.load_inflight() is None

    await adapter._ensure_runner(session)
    assert len(_LifecycleFakeRunner.instances) == 2
    assert session.runner is _LifecycleFakeRunner.instances[1]
    await adapter.close(handle)


async def test_busy_unexpected_runner_exit_fails_original_run_once(
    tmp_path, monkeypatch
) -> None:
    _LifecycleFakeRunner.instances.clear()
    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", _LifecycleFakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="busy-exit",
            user_id="42",
            workspace_root=str(conversations / "busy-exit"),
            model_configuration={"model": "gpt-5", "api_key": "test-key"},
        ),
        RequestContext(user_id="42"),
    )
    session = adapter._session(handle.session_id)
    runner = _LifecycleFakeRunner.instances[0]
    history = await session.queue.get()
    assert history is not None
    assert history.type == "history.synced"
    session.files.save_inflight({"run_id": "run-active"})

    runner.running = False
    exit_result = PiRunnerExit(returncode=-9, reason="unexpected")
    await runner.exit_handler(exit_result)
    await runner.exit_handler(exit_result)

    events = []
    while not session.queue.empty():
        events.append(session.queue.get_nowait())
    completions = [event for event in events if event.type == "run.finished"]
    assert len(completions) == 1
    assert completions[0].run_id == "run-active"
    assert completions[0].payload["error"]["code"] == "pi_runner_exited"
    await adapter.finalize_run(handle, completions[0], None)
    assert session.files.load_inflight() is None
    await adapter.close(handle)


@pytest.mark.parametrize("reattach", [False, True], ids=["runner-exit", "reattach"])
async def test_recovery_defers_only_the_runner_awaiting_dispatch(
    tmp_path, monkeypatch, reattach
) -> None:
    _LifecycleFakeRunner.instances.clear()
    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", _LifecycleFakeRunner)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    context = RequestContext(user_id="42")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="recover",
            user_id=context.user_id,
            workspace_root=str(tmp_path / "recover"),
            model_configuration={"model": "gpt-5"},
        ),
        context,
    )
    original = _LifecycleFakeRunner.instances[0]
    assert not original.deferred
    if reattach:
        await adapter.close(handle)
        handle = await adapter.attach_session(
            handle.session_id,
            context,
            recovery=AttachRecovery(defer_automatic_turns=True),
        )
        await adapter.resume_scheduling(handle)
    else:
        original.running = False
        await original.exit_handler(PiRunnerExit(returncode=-9, reason="unexpected"))
        result = await adapter.resume_turn(handle, {}, context, lambda: True)
        assert result == "accepted"

    replacement = _LifecycleFakeRunner.instances[1]
    assert replacement.deferred
    assert replacement.requests == ["turn.release" if reattach else "turn.recover"]
    session = adapter._session(handle.session_id)
    session.runner_restart_pending = True
    await adapter._ensure_runner(session)
    assert not _LifecycleFakeRunner.instances[2].deferred
    await adapter.close(handle)


async def test_stale_runner_exit_does_not_clear_replacement_or_emit_error(
    tmp_path, monkeypatch
) -> None:
    _LifecycleFakeRunner.instances.clear()
    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", _LifecycleFakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="stale-exit",
            user_id="42",
            workspace_root=str(conversations / "stale-exit"),
            model_configuration={"model": "gpt-5", "api_key": "test-key"},
        ),
        RequestContext(user_id="42"),
    )
    session = adapter._session(handle.session_id)
    original = _LifecycleFakeRunner.instances[0]
    history = await session.queue.get()
    assert history is not None
    assert history.type == "history.synced"

    await adapter._start_runner(session, "test-key")
    replacement = _LifecycleFakeRunner.instances[1]
    original.running = False
    await original.exit_handler(PiRunnerExit(returncode=-2, reason="unexpected"))

    assert session.runner is replacement
    assert session.queue.empty()
    await adapter.close(handle)


@pytest.mark.parametrize("reader", ["snapshot", "stream"])
async def test_read_recovers_running_turn_with_empty_queue_after_restart(
    tmp_path, monkeypatch, reader
):
    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", _LifecycleFakeRunner)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    root = tmp_path / "conversations"
    root.mkdir()
    cid = "interrupted-preparation"
    ctx = RequestContext(user_id="42")
    adapter = PiAdapter(root, terminal_backend="os-sandbox")
    runtime = ConversationRuntime(root, adapter)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id=ctx.user_id,
                workspace_root=str(root / cid),
                model_configuration={"model": "gpt-5", "api_key": "test-key"},
            ),
            ctx,
        )
        task = "requirement:prepare"
        run = "callback:prepare:1"
        runtime._store(cid).append(
            ProductEvent(
                conversation_id=cid,
                run_id=run,
                task_id=task,
                type="status.changed",
                payload={"status": "running"},
            )
        )
        adapter._session(cid).files.save_inflight(
            {"run_id": run, "task_id": task, "operations": {}}
        )
    finally:
        await runtime.close()

    restored = PiAdapter(root, terminal_backend="os-sandbox")
    runtime = ConversationRuntime(root, restored)
    try:
        if reader == "snapshot":
            await runtime.get_snapshot(cid, ctx)
        else:
            events = runtime.stream_events(cid, 0, ctx)
            try:
                await anext(events)
            finally:
                await events.aclose()
        async with asyncio.timeout(5):
            while runtime._store(cid).load_snapshot().status != "paused":
                await asyncio.sleep(0.01)
        snapshot = await runtime.get_snapshot(cid, ctx)
        assert snapshot.active_run_id is None
        assert not snapshot.external_tasks and not snapshot.experiment_queue
        assert [
            event.run_id
            for event in runtime._store(cid).replay()
            if event.type == "status.changed"
            and event.payload.get("status") == "paused"
        ] == [run]
    finally:
        await runtime.close()


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "parallel-owned"])
async def test_planned_shutdown_preserves_inflight_for_attach_recovery(
    tmp_path, monkeypatch, legacy
) -> None:
    _LifecycleFakeRunner.instances.clear()
    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", _LifecycleFakeRunner)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="shutdown-recovery",
            user_id="42",
            workspace_root=str(conversations / "shutdown-recovery"),
            model_configuration={"model": "gpt-5", "api_key": "test-key"},
        ),
        RequestContext(user_id="42"),
    )
    session = adapter._session(handle.session_id)
    runner = _LifecycleFakeRunner.instances[0]
    history = await session.queue.get()
    assert history is not None
    assert history.type == "history.synced"
    if legacy:
        expected = {"tool-interrupted": None}
        interrupted = {"run_id": "run-interrupted", "operation_id": "tool-interrupted"}
        task_id = None
        turn_id = None
    else:
        expected = {"first-tool": "first-turn", "second-tool": "second-turn"}
        task_id = "original-task"
        turn_id = "second-turn"
        interrupted = {
            "run_id": "run-interrupted",
            "operations": expected,
            "task_id": task_id,
            "turn_id": turn_id,
        }
    session.files.save_inflight(interrupted)

    runner.running = False
    await runner.exit_handler(PiRunnerExit(returncode=0, reason="shutdown"))

    assert session.runner is None
    assert session.queue.empty()
    assert session.files.load_inflight() == interrupted
    await adapter.close(handle)

    restarted = PiAdapter(conversations, terminal_backend="os-sandbox")
    restarted_handle = await restarted.attach_session(
        "shutdown-recovery", RequestContext(user_id="42")
    )
    restarted_session = restarted._session(restarted_handle.session_id)
    recovered = []
    while not restarted_session.queue.empty():
        recovered.append(restarted_session.queue.get_nowait())

    failures = [event for event in recovered if event.type == "operation.failed"]
    assert {
        event.payload["operation_id"]: event.turn_id for event in failures
    } == expected
    assert all(event.run_id == "run-interrupted" for event in failures)
    assert all(event.task_id == task_id for event in failures)
    assert all(event.payload["error_code"] == "runner_restarted" for event in failures)
    completion = next(event for event in recovered if event.type == "run.finished")
    assert completion.payload["status"] == "paused"
    assert completion.task_id == task_id
    assert completion.turn_id == turn_id
    inflight = restarted_session.files.load_inflight()
    assert inflight is not None and inflight["completion"]
    await restarted.finalize_run(restarted_handle, completion, None)
    assert restarted_session.files.load_inflight() is None
    await restarted.close(restarted_handle)


async def test_create_stages_public_data_and_workflow_before_runner(
    tmp_path, monkeypatch
) -> None:
    expected_dsl = "workflow = InputNode()"

    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, config) -> None:
            workflow = (
                Path(config["workspace_root"])
                / "public_data"
                / "workflow_canvas"
                / "workflow.py"
            )
            assert workflow.read_text(encoding="utf-8") == expected_dsl

        async def request(self, method, _params):
            assert method == "context.append"
            return {"checkpoint_entry_id": "initial-workflow"}

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    monkeypatch.setattr(
        pi_adapter_module, "convert_xyflow_to_dsl", lambda _canvas: expected_dsl
    )
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="workflow-first",
            user_id="42",
            workspace_root=str(conversations / "workflow-first"),
            workflow_xyflow={"nodes": [], "edges": []},
            model_configuration={"model": "gpt-5", "api_key": "test-key"},
        ),
        RequestContext(user_id="42"),
    )
    try:
        root = conversations / "workflow-first"
        assert (root / "public_data").is_dir()
        assert (root / "pi" / "terminal-output").is_dir()
    finally:
        await adapter.close(handle)


async def test_sync_xyflow_dedupes_unchanged_workflow(tmp_path, monkeypatch) -> None:
    class FakeRunner:
        context_appends: ClassVar[int] = 0

        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, _config) -> None:
            return None

        async def request(self, method, _params):
            if method == "context.append":
                FakeRunner.context_appends += 1
                return {
                    "checkpoint_entry_id": f"checkpoint-{FakeRunner.context_appends}"
                }
            return {"accepted": True}

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    monkeypatch.setattr(
        pi_adapter_module,
        "convert_xyflow_to_dsl",
        lambda canvas: f"workflow = {canvas['name']}()",
    )
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="workflow-dedupe",
            user_id="42",
            workspace_root=str(conversations / "workflow-dedupe"),
            workflow_xyflow={"name": "Alpha", "nodes": [{"id": "n1"}], "edges": []},
            model_configuration={"model": "gpt-5", "api_key": "test-key"},
        ),
        RequestContext(user_id="42"),
    )
    try:
        session = adapter._sessions["workflow-dedupe"]

        def workflow_events() -> list[Any]:
            drained = []
            while not session.queue.empty():
                drained.append(session.queue.get_nowait())
            return [
                event
                for event in drained
                if getattr(event, "type", None) == "workflow.updated"
            ]

        assert len(workflow_events()) == 0
        assert FakeRunner.context_appends == 1

        for _ in range(2):
            await adapter.send(
                handle,
                UserMessageCommand(
                    command_id=uuid4().hex,
                    content=(TextContent(text="hi"),),
                    workflow_xyflow={
                        "name": "Alpha",
                        "nodes": [{"id": "n1"}],
                        "edges": [],
                    },
                ),
                RequestContext(user_id="42"),
            )
        assert len(workflow_events()) == 0
        assert FakeRunner.context_appends == 1

        await adapter.send(
            handle,
            UserMessageCommand(
                command_id=uuid4().hex,
                content=(TextContent(text="hi"),),
                workflow_xyflow={"name": "Beta", "nodes": [{"id": "n1"}], "edges": []},
            ),
            RequestContext(user_id="42"),
        )
        events = workflow_events()
        assert len(events) == 0
        assert (
            session.workspace_root / "public_data/workflow_canvas/workflow.py"
        ).read_text() == "workflow = Beta()"
        assert FakeRunner.context_appends == 2
    finally:
        await adapter.close(handle)


async def test_sync_xyflow_skips_empty_canvas_until_content_exists(
    tmp_path, monkeypatch
) -> None:
    class FakeRunner:
        context_appends: ClassVar[int] = 0

        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, _config) -> None:
            return None

        async def request(self, method, _params):
            if method == "context.append":
                FakeRunner.context_appends += 1
                return {
                    "checkpoint_entry_id": f"checkpoint-{FakeRunner.context_appends}"
                }
            return {"accepted": True}

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    monkeypatch.setattr(
        pi_adapter_module,
        "convert_xyflow_to_dsl",
        lambda canvas: f"workflow = {canvas['name']}()",
    )
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="workflow-empty",
            user_id="42",
            workspace_root=str(conversations / "workflow-empty"),
            workflow_xyflow={"name": "Draft", "nodes": [], "edges": []},
            model_configuration={"model": "gpt-5", "api_key": "test-key"},
        ),
        RequestContext(user_id="42"),
    )
    try:
        session = adapter._sessions["workflow-empty"]

        def workflow_events() -> list[Any]:
            drained = []
            while not session.queue.empty():
                drained.append(session.queue.get_nowait())
            return [
                event
                for event in drained
                if getattr(event, "type", None) == "workflow.updated"
            ]

        async def send_canvas(canvas: dict[str, Any]) -> None:
            await adapter.send(
                handle,
                UserMessageCommand(
                    command_id=uuid4().hex,
                    content=(TextContent(text="hi"),),
                    workflow_xyflow=canvas,
                ),
                RequestContext(user_id="42"),
            )

        # Empty canvas handshake: file is staged, but no event is broadcast.
        assert len(workflow_events()) == 0
        assert FakeRunner.context_appends == 0
        assert (
            conversations
            / "workflow-empty"
            / "public_data"
            / "workflow_canvas"
            / "workflow.py"
        ).is_file()

        await send_canvas({"name": "Draft", "nodes": [], "edges": []})
        assert len(workflow_events()) == 0

        await send_canvas({"name": "Draft", "nodes": [{"id": "n1"}], "edges": []})
        events = workflow_events()
        assert len(events) == 0
        assert (
            session.workspace_root / "public_data/workflow_canvas/workflow.py"
        ).read_text() == "workflow = Draft()"

        # Input snapshots and context updates never generate agent outputs.
        await send_canvas({"name": "Draft", "nodes": [], "edges": []})
        assert len(workflow_events()) == 0
    finally:
        await adapter.close(handle)


async def test_create_failure_removes_only_new_workspace(tmp_path, monkeypatch) -> None:
    class FailingRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, _config) -> None:
            raise RuntimeError("sandbox unavailable")

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FailingRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")

    with pytest.raises(RuntimeError, match="sandbox unavailable"):
        await adapter.create_session(
            SessionSpec(
                conversation_id="failed-create",
                user_id="42",
                workspace_root=str(conversations / "failed-create"),
                model_configuration={"model": "gpt-5", "api_key": "test-key"},
            ),
            RequestContext(user_id="42"),
        )

    assert not (conversations / "failed-create").exists()


async def test_attach_repairs_missing_public_data_before_runner(
    tmp_path, monkeypatch
) -> None:
    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, config) -> None:
            assert (Path(config["workspace_root"]) / "public_data").is_dir()

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    conversations = tmp_path / "conversations"
    root = conversations / "attach-source"
    root.mkdir(parents=True)
    PiSessionFiles(root).initialize(
        {
            "session_id": "attach-source",
            "model": {"provider": "openai", "id": "gpt-5"},
        }
    )
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    handle = await adapter.attach_session("attach-source", RequestContext(user_id="42"))
    try:
        assert (root / "public_data").is_dir()
    finally:
        await adapter.close(handle)


async def test_attach_rejects_symlinked_public_data(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    root = conversations / "unsafe-attach"
    outside = tmp_path / "outside"
    root.mkdir(parents=True)
    outside.mkdir()
    (root / "public_data").symlink_to(outside, target_is_directory=True)
    PiSessionFiles(root).initialize(
        {
            "session_id": "unsafe-attach",
            "model": {"provider": "openai", "id": "gpt-5"},
        }
    )
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")

    with pytest.raises(RuntimeError, match="public_data must not be a symbolic link"):
        await adapter.attach_session("unsafe-attach", RequestContext(user_id="42"))


async def test_attach_rejects_symlinked_conversation_root(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    outside = tmp_path / "outside-conversation"
    conversations.mkdir()
    outside.mkdir()
    (conversations / "unsafe-root").symlink_to(outside, target_is_directory=True)
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")

    with pytest.raises(RuntimeError, match="conversation root must not be"):
        await adapter.attach_session("unsafe-root", RequestContext(user_id="42"))


async def test_attach_rejects_symlinked_pi_before_loading_state(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    root = conversations / "unsafe-pi"
    outside = tmp_path / "outside-pi"
    root.mkdir(parents=True)
    (root / "public_data").mkdir()
    outside.mkdir()
    (outside / "session.json").write_text(
        '{"session_id":"unsafe-pi","model":{"provider":"openai","id":"gpt-5"}}',
        encoding="utf-8",
    )
    (outside / "session.jsonl").write_text("", encoding="utf-8")
    (root / "pi").symlink_to(outside, target_is_directory=True)
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")

    with pytest.raises(RuntimeError, match="pi must not be a symbolic link"):
        await adapter.attach_session("unsafe-pi", RequestContext(user_id="42"))


@pytest.mark.parametrize(
    ("model_name", "uses_gpt_prompt"),
    [
        ("gpt-5", True),
        ("openai/gpt-5.5", True),
        ("openrouter/OpenAI/GPT-5.5", True),
        ("deepseek-chat", False),
        ("DeepSeek/custom-model", False),
        ("other-model", False),
    ],
)
async def test_runner_loads_sandbox_skills_and_business_tools(
    tmp_path, monkeypatch, model_name: str, uses_gpt_prompt: bool
) -> None:
    captured = {}

    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, config) -> None:
            captured.update(config)

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="conversation-skills",
            user_id="42",
            workspace_root=str(conversations / "conversation-skills"),
            model_configuration=AgentLLMConfig(
                model=model_name, api_key="test-key", thinking_level="medium"
            ).model_dump(mode="json"),
            product_instructions="Follow the session's product instructions.",
        ),
        RequestContext(user_id="42"),
    )
    try:
        assert captured["skills_directory"] == str(adapter._skills_directory)
        assert captured["skill_roots"] == []
        assert {item["name"] for item in captured["tools"]} == {
            "validate_workflow_dsl",
            "upload_file_to_pyromind",
            "get_storage_url",
            "run_dataset_cleaning",
            "df_submit_pipeline",
            "df_submit_evaluation",
            "df_check_progress",
            "df_stop_task",
            "edp_render",
            "edp_submit",
            "edp_aggregate",
            "sandbox_create",
            "sandbox_delete",
            "sandbox_read_file",
            "sandbox_write_file",
            "sandbox_delete_file",
            "sandbox_terminal",
            "sandbox_upload",
            "sandbox_download",
            "workflow_debug",
            "inspect_workflow_task",
            "training_analysis",
            "label_studio_project",
            "label_studio_create_project",
            "label_studio_get_project",
            "label_studio_project_status",
            "label_studio_update_config",
            "label_studio_export_annotations",
            "label_studio_refresh_media",
            "update_plan",
        }
        assert (
            "Use update_plan for complex, multi-step work." in captured["system_prompt"]
        )
        assert "/workspace/<path> does not resolve" not in captured["system_prompt"]
        prompt = captured["system_prompt"]
        assert ("# Working on tasks" in prompt) is uses_gpt_prompt
        assert "Prefer read for ordinary file inspection" in prompt
        assert "Follow the session's product instructions." in prompt
    finally:
        await adapter.close(handle)

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "deepseek-chat" if uses_gpt_prompt else "gpt-5.5")
    captured.clear()
    restarted = PiAdapter(conversations, terminal_backend="os-sandbox")
    restored = await restarted.attach_session(
        "conversation-skills", RequestContext(user_id="42")
    )
    try:
        assert captured["system_prompt"] == prompt
        assert captured["model"]["thinking_level"] == "medium"
    finally:
        await restarted.close(restored)


async def test_sandbox_session_prompt_steers_storage_reads(
    tmp_path, monkeypatch
) -> None:
    captured = {}

    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, config) -> None:
            captured.update(config)

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="sandbox")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="sandbox-prompt",
            user_id="42",
            workspace_root=str(conversations / "sandbox-prompt"),
            model_configuration={"model": "gpt-5", "api_key": "test-key"},
        ),
        RequestContext(user_id="42"),
    )
    try:
        prompt = captured["system_prompt"]
        assert "upload_file_to_pyromind" not in {
            item["name"] for item in captured["tools"]
        }
        assert "df_run_pipeline" not in prompt
        assert "Prefer read for ordinary file inspection" in prompt
        assert "Storage is writable" in prompt
        assert "Every dataset this session" in prompt
        assert (
            "Platform task state comes from platform APIs, never from this workspace"
            in prompt
        )
        assert "get_storage_url" in prompt
        assert "complete signed URL" in prompt
        assert "inspect_workflow_task tool" not in prompt
        assert "submit_validated_workflow" not in prompt
        assert f"Use {DEFAULT_MOUNT_PATH}/<path> for Storage files everywhere" in prompt
        assert "remove or replace that prefix" in prompt
        # The removed alias must not come back through the prompt.
        assert "storage/ is" not in prompt
        assert "storage/<path>" not in prompt
        assert "/target-workspace" not in prompt
        assert DEFAULT_MOUNT_PATH in prompt
        workspace = f"{DEFAULT_MOUNT_PATH}/.pyromind-agent/sandbox-prompt"
        assert f"Conversation root: {workspace}\n" in prompt
        assert f"Storage root: {DEFAULT_MOUNT_PATH}\n" in prompt
        assert f"Every terminal call starts at {workspace}." in prompt
        assert (
            f"{DEFAULT_MOUNT_PATH}/.pyromind-agent/sandbox-prompt/.agents/skills"
            in prompt
        )
        assert ".agents/skills/<skill>/..." in prompt
        assert "Never run find /" in prompt
    finally:
        await adapter.close(handle)


async def test_purge_deletes_the_paused_sandbox_and_clears_the_record(
    tmp_path, monkeypatch
) -> None:
    calls: list[str] = []

    class FakeClient:
        base_url = "https://pre-api.pyromind.ai/api/v1"
        api_key = "access-key"
        cluster = "us-west-1"

        def get_sandbox(self, sandbox_id: str) -> SandboxResponse:
            calls.append(f"get:{sandbox_id}")
            return SandboxResponse(
                id=sandbox_id,
                name="pi-conversation-purge",
                type=SandboxType.CUSTOM,
                status="stopped",
            )

        def delete(self, sandbox_id: str) -> None:
            calls.append(f"delete:{sandbox_id}")

    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="sandbox")
    monkeypatch.setattr(
        adapter._sandbox, "_client_factory", lambda context: FakeClient()
    )
    files = PiSessionFiles(conversations / "conversation-purge")
    files.initialize({"session_id": "conversation-purge"})
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_path": f"{DEFAULT_MOUNT_PATH}/.pyromind-agent/conv",
            "mount_path": DEFAULT_MOUNT_PATH,
            "storage_host_path": STORAGE_HOST_PATH,
        }
    )
    handle = SessionHandle(
        session_id="conversation-purge",
        adapter_session_ref="conversation-purge",
        harness_id="pi",
        capabilities=pi_adapter_module.PI_CAPABILITIES,
    )

    await adapter.purge(handle, RequestContext(user_id="42"))

    assert calls == ["get:sbx-1", "delete:sbx-1"]
    assert files.load_sandbox() is None


def test_business_tool_specs_are_generated_from_registered_tools() -> None:
    repository = Path(pi_adapter_module.__file__).parents[3]
    roots = [
        repository / ".agents" / "skills" / "data-processing",
        repository / ".agents" / "skills" / "training-analysis",
    ]
    host = PyromindBusinessToolHost(roots)
    specs = host.specs()
    assert len(specs) == 30
    assert {
        "edp_render",
        "edp_submit",
        "edp_aggregate",
        "update_plan",
        "label_studio_project",
    } <= {spec["name"] for spec in specs}
    assert all(spec["input_schema"].get("type") == "object" for spec in specs)

    sandbox_specs = host.specs(sandbox=True)
    assert len(sandbox_specs) == len(specs) - 1
    assert "upload_file_to_pyromind" not in {spec["name"] for spec in sandbox_specs}


async def test_pi_host_bridges_update_plan_and_persists_snapshot(tmp_path) -> None:
    host = PyromindBusinessToolHost(
        [
            Path(pi_adapter_module.__file__).parents[3]
            / ".agents"
            / "skills"
            / "data-processing",
            Path(pi_adapter_module.__file__).parents[3]
            / ".agents"
            / "skills"
            / "training-analysis",
        ]
    )
    result = await host.execute(
        "update_plan",
        {
            "explanation": "Continue",
            "plan": [
                {"step": "Inspect input", "status": "completed"},
                {"step": "Build output", "status": "in_progress"},
            ],
        },
        ToolExecutionContext(
            conversation_id="conversation-plan",
            workspace_root=tmp_path,
            request_context=RequestContext(user_id="42"),
            model_configuration={"model": "gpt-5"},
        ),
    )

    assert result["is_error"] is False
    assert result["details"] == {
        "kind": "UpdatePlanObservation",
        "explanation": "Continue",
        "plan": [
            {"step": "Inspect input", "status": "completed"},
            {"step": "Build output", "status": "in_progress"},
        ],
    }
    assert json.loads((tmp_path / "pi" / "PLAN.json").read_text()) == {
        "explanation": "Continue",
        "plan": [
            {"step": "Inspect input", "status": "completed"},
            {"step": "Build output", "status": "in_progress"},
        ],
    }


@pytest.mark.parametrize(
    ("app_env", "x_cluster", "expected_env", "expected_cluster", "expected_route"),
    [
        ("prod", "us-west-1#pre", "pre", "us-west-1", "us-west-1#pre"),
        ("pre2", "us-west-2#pre", "pre", "us-west-2", "us-west-2#pre"),
        ("pre", "us-east-1", "prod", "us-east-1", "us-east-1"),
    ],
)
def test_pi_tool_params_parse_request_cluster_route(
    tmp_path,
    monkeypatch,
    app_env,
    x_cluster,
    expected_env,
    expected_cluster,
    expected_route,
) -> None:
    monkeypatch.setenv("APP_ENV", app_env)
    repository = Path(pi_adapter_module.__file__).parents[3]
    host = PyromindBusinessToolHost(
        [
            repository / ".agents" / "skills" / "data-processing",
            repository / ".agents" / "skills" / "training-analysis",
        ]
    )
    context = ToolExecutionContext(
        conversation_id="conversation-routing",
        workspace_root=tmp_path,
        request_context=RequestContext(user_id="42", x_cluster=x_cluster),
        model_configuration={"model": "gpt-5"},
    )

    for params in (host._execution_params(context), host._sandbox_params(context)):
        assert params["env"] == expected_env
        assert params["cluster"] == expected_cluster
        assert params["headers"]["x-cluster"] == expected_route

    debug_params = host._workflow_debug_params(context)
    assert debug_params["env"] == expected_env
    assert debug_params["cluster"] == expected_cluster

    assert host._label_studio_params(context)["headers"]["x-cluster"] == x_cluster


def test_pi_tool_params_fall_back_to_default_cluster(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "pre")
    monkeypatch.setenv("PYROMIND_CLUSTER", "us-west-2")
    repository = Path(pi_adapter_module.__file__).parents[3]
    host = PyromindBusinessToolHost(
        [
            repository / ".agents" / "skills" / "data-processing",
            repository / ".agents" / "skills" / "training-analysis",
        ]
    )
    context = ToolExecutionContext(
        conversation_id="conversation-deployment-routing",
        workspace_root=tmp_path,
        request_context=RequestContext(user_id="42"),
        model_configuration={"model": "gpt-5"},
    )

    params = host._sandbox_params(context)

    assert params["env"] == "prod"
    assert params["cluster"] == "us-west-1"
    assert params["headers"]["x-cluster"] == "us-west-1"


async def test_pi_host_synthesizes_debug_task_and_persists_only_attempt_budget(
    tmp_path,
) -> None:
    repository = Path(pi_adapter_module.__file__).parents[3]
    host = PyromindBusinessToolHost(
        [
            repository / ".agents" / "skills" / "data-processing",
            repository / ".agents" / "skills" / "training-analysis",
        ]
    )

    class FakeAction(BaseModel):
        pass

    class FakeObservation:
        is_error = False
        to_llm_content = ()

        @staticmethod
        def model_dump(*_args, **_kwargs):
            return {
                "task_id": "debug-task",
                "status": "Pending",
                "attempt": 4,
                "max_attempts": 10,
                "keep_ui_lock": True,
            }

    class FakeTool:
        action_type = FakeAction
        executor = None
        meta = None

        def __call__(self, _action, facade):
            facade.state.agent_state["pyromind_workflow_attempts"] = 4
            facade.state.agent_state["must_not_persist"] = "secret"
            return FakeObservation()

    host._factories["workflow_debug"] = cast(Any, lambda _context: FakeTool())
    result = await host.execute(
        "workflow_debug",
        {},
        ToolExecutionContext(
            conversation_id="conversation-1",
            workspace_root=tmp_path,
            request_context=RequestContext(
                user_id="42",
                cookie="auth=request-secret",
                authorization="Bearer request-secret",
            ),
            model_configuration={"model": "gpt-5", "api_key": "request-secret"},
        ),
    )

    assert result["signals"] == [
        {
            "type": "external_task.submitted",
            "task": {
                "task_id": "debug-task",
                "kind": "workflow_debug",
                "status": "Pending",
            },
        }
    ]
    persisted = PiSessionFiles(tmp_path).business_state_path.read_text()
    assert json.loads(persisted) == {"pyromind_workflow_attempts": 4}
    assert "request-secret" not in persisted
    assert "must_not_persist" not in persisted


def _business_tool_host() -> PyromindBusinessToolHost:
    repository = Path(pi_adapter_module.__file__).parents[3]
    return PyromindBusinessToolHost(
        [
            repository / ".agents" / "skills" / "data-processing",
            repository / ".agents" / "skills" / "training-analysis",
        ]
    )


def _tool_context(tmp_path: Path, conversation_id: str) -> ToolExecutionContext:
    return ToolExecutionContext(
        conversation_id=conversation_id,
        workspace_root=tmp_path,
        request_context=RequestContext(user_id="42"),
        model_configuration={"model": "gpt-5"},
    )


def test_business_tool_cancel_only_interrupts_the_matching_call() -> None:
    host = _business_tool_host()
    interrupted: list[str] = []
    host._active_executors[("conversation-1", "call-1")] = SimpleNamespace(
        interrupt=lambda: interrupted.append("call-1") or True
    )
    host._active_executors[("conversation-1", "call-2")] = SimpleNamespace(
        interrupt=lambda: interrupted.append("call-2") or True
    )
    host._active_executors[("conversation-2", "call-1")] = SimpleNamespace(
        interrupt=lambda: interrupted.append("other-conversation") or True
    )

    result = host.cancel_call("conversation-1", "call-1")
    assert result["requested"] is True
    assert result["confirmed"] is True
    assert interrupted == ["call-1"]

    host._active_executors[("conversation-1", "call-1")] = SimpleNamespace(
        interrupt=lambda: interrupted.append("unconfirmed") or None
    )
    result = host.cancel_call("conversation-1", "call-1")
    assert result["requested"] is True
    assert result["confirmed"] is False
    assert result["detail"] == (
        "tool call interrupt requested; termination is unconfirmed"
    )
    assert interrupted == ["call-1", "unconfirmed"]

    missing = host.cancel_call("conversation-2", "call-2")
    assert missing["requested"] is False
    assert missing["confirmed"] is False


async def test_business_tool_finalizer_preserves_blocks_at_transport_limit(
    tmp_path: Path,
) -> None:
    body = "x" * (50 * 1024 - 3)
    image = {"type": "image", "mimeType": "image/png", "data": "AA=="}
    response = await _business_tool_host()._finalize_result(
        BusinessToolResult(
            is_error=False,
            content=[
                {"type": "text", "text": "\ud800"},
                image,
                {"type": "text", "text": body},
            ],
            details={"count": 2},
        ),
        context=_tool_context(tmp_path, "conversation-inline"),
        tool_name="inline_output",
        tool_call_id="call-inline",
    )

    assert response["content"] == [
        {"type": "text", "text": "�"},
        image,
        {"type": "text", "text": body},
    ]
    assert response["details"] == {"count": 2}
    assert not (tmp_path / "pi/terminal-output").exists()


async def test_business_tool_finalizer_persists_output_and_fits_runner_frame(
    tmp_path: Path,
) -> None:
    text = "你" * 100_000 + "\nend\n"
    image = {"type": "image", "mimeType": "image/png", "data": "AA=="}
    response = await _business_tool_host()._finalize_result(
        BusinessToolResult(
            is_error=False,
            content=[
                {"type": "text", "text": text[:-5]},
                image,
                {"type": "text", "text": text[-5:]},
            ],
            details={"listing": "x" * 250_000},
            signals=[{"type": "test.signal"}],
        ),
        context=_tool_context(tmp_path, "conversation-large-output"),
        tool_name="large_output",
        tool_call_id="call-1",
    )

    metadata = response["details"]["output_truncation"]
    assert metadata["truncated"] is True
    assert metadata["original_bytes"] == len(text.encode())
    assert metadata["original_lines"] == 2
    assert response["signals"] == [{"type": "test.signal"}]
    assert response["content"][1] == image
    visible = response["content"][0]["text"]
    assert visible.startswith("你") and visible.endswith("\nend\n")
    assert "�" not in visible
    assert metadata["retained_bytes"] == len(visible.encode())
    assert metadata["retained_bytes"] <= 50 * 1024
    assert metadata["persistence_failed"] is False
    output_path = tmp_path / metadata["path"]
    assert output_path.read_text(encoding="utf-8") == text

    frame = {
        "protocolVersion": 2,
        "type": "response",
        "requestId": "request-1",
        "result": response,
    }
    assert len(encode_frame(frame)) - 1 <= MAX_FRAME_BYTES


@pytest.mark.parametrize("failure_mode", ["raise", "hash_mismatch"])
async def test_business_tool_finalizer_truncates_when_persistence_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    def fail_to_save(_files: PiSessionFiles, _text: str):
        if failure_mode == "raise":
            raise OSError("disk unavailable")
        return SimpleNamespace(
            sha256="0" * 64,
            relative_path="pi/terminal-output/invalid.txt",
        )

    monkeypatch.setattr(PiSessionFiles, "save_business_tool_output", fail_to_save)
    response = await _business_tool_host()._finalize_result(
        BusinessToolResult(
            is_error=False,
            content=[{"type": "text", "text": "x" * (50 * 1024 + 1)}],
            details={},
        ),
        context=_tool_context(tmp_path, "conversation-persistence-failure"),
        tool_name="large_output",
        tool_call_id="call-2",
    )

    metadata = response["details"]["output_truncation"]
    visible_text = "".join(block.get("text", "") for block in response["content"])
    assert metadata["persistence_failed"] is True
    assert metadata["path"] is None
    assert metadata["retained_bytes"] <= 50 * 1024
    assert "Full output unavailable" in visible_text
    assert "pi/terminal-output" not in visible_text


def _sandbox_workspace(conversation_id: str) -> SandboxWorkspace:
    return SandboxWorkspace(
        working_dir=f"/target-workspace/.pyromind-agent/{conversation_id}",
        storage_path="/target-workspace",
        sandbox_id="sandbox-1",
        ws_base_url="ws://sandbox.invalid",
        client=cast(Any, SimpleNamespace(api_key="test-key")),
    )


async def test_business_tool_finalizer_keeps_spill_on_runner_with_remote_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uploads: list[tuple[str, str, bytes]] = []

    def fake_write_sandbox_file(
        client: Any, *, ws_base_url: str, sandbox_id: str, path: str, source: Path
    ) -> None:
        uploads.append((sandbox_id, str(path), Path(source).read_bytes()))

    monkeypatch.setattr(
        sandbox_workspace_module, "write_sandbox_file", fake_write_sandbox_file
    )
    conversation_id = "conversation-sandbox-publish"
    context = ToolExecutionContext(
        conversation_id=conversation_id,
        workspace_root=tmp_path,
        request_context=RequestContext(user_id="42"),
        model_configuration={"model": "gpt-5"},
        workspace=_sandbox_workspace(conversation_id),
    )
    text = "y" * 300_000

    response = await _business_tool_host()._finalize_result(
        BusinessToolResult(
            is_error=False,
            content=[{"type": "text", "text": text}],
            details={},
        ),
        context=context,
        tool_name="large_output",
        tool_call_id="call-3",
    )

    metadata = response["details"]["output_truncation"]
    assert metadata["persistence_failed"] is False
    assert not uploads
    assert (tmp_path / metadata["path"]).read_text(encoding="utf-8") == text


async def test_business_tool_error_retains_diagnostics_and_archive(
    tmp_path: Path,
) -> None:
    text = "first" + "e" * 100_000 + "last"

    class FakeAction(BaseModel):
        pass

    class FakeBlock:
        @staticmethod
        def model_dump(**_kwargs):
            return {"type": "text", "text": text}

    class FakeObservation:
        is_error = True
        to_llm_content = (FakeBlock(),)

        @staticmethod
        def model_dump(*_args, **_kwargs):
            return {"reason": "tool failed"}

    class FakeTool:
        action_type = FakeAction
        executor = None

        def __call__(self, _action, _facade):
            return FakeObservation()

    host = _business_tool_host()
    host._factories["large_error"] = cast(Any, lambda _context: FakeTool())
    response = await host.execute(
        "large_error",
        {},
        _tool_context(tmp_path, "conversation-large-error"),
        tool_call_id="call-3",
    )

    metadata = response["details"]["output_truncation"]
    assert response["is_error"] is True
    visible = response["content"][0]["text"]
    assert visible.startswith("first") and visible.endswith("last")
    assert metadata["retained_bytes"] <= 50 * 1024
    assert (tmp_path / metadata["path"]).read_text(encoding="utf-8") == text


async def test_validation_result_uses_the_same_finalizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_validation(*_args, **_kwargs):
        return {
            "is_error": True,
            "content": [{"type": "text", "text": "v" * 260_000}],
            "details": {"reason": "invalid workflow"},
        }

    monkeypatch.setattr(
        business_tool_host_module,
        "execute_validation_tool",
        fake_validation,
    )
    response = await _business_tool_host().execute(
        "validate_workflow_dsl",
        {},
        _tool_context(tmp_path, "conversation-large-validation"),
        tool_call_id="call-4",
    )

    metadata = response["details"]["output_truncation"]
    assert response["is_error"] is True
    assert metadata["original_bytes"] == 260_000
    assert metadata["retained_bytes"] <= 50 * 1024
    assert (tmp_path / metadata["path"]).is_file()


def test_workflow_debug_params_fall_back_to_default_cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APP_ENV", "pre2")
    monkeypatch.delenv("PYROMIND_ENV", raising=False)
    monkeypatch.delenv("PYROMIND_CLUSTER", raising=False)
    host = _business_tool_host()
    params = host._workflow_debug_params(
        ToolExecutionContext(
            conversation_id="conversation-env-fallback",
            workspace_root=tmp_path,
            request_context=RequestContext(user_id="42"),
            model_configuration={"model": "gpt-5"},
            extra={},
        )
    )
    assert params["env"] == "prod"
    assert params["cluster"] == "us-west-1"


def test_workflow_debug_params_use_session_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APP_ENV", "pre2")
    monkeypatch.setenv("PYROMIND_CLUSTER", "sdk-cluster")
    host = _business_tool_host()
    params = host._workflow_debug_params(
        ToolExecutionContext(
            conversation_id="conversation-env-context",
            workspace_root=tmp_path,
            request_context=RequestContext(user_id="42", x_cluster="req-cluster"),
            model_configuration={"model": "gpt-5"},
            extra={"env": "pre"},
        )
    )
    assert params["env"] == "prod"
    assert params["cluster"] == "req-cluster"


def test_model_resolution_rules() -> None:
    assert _resolve_model("deepseek/deepseek-chat", "https://openrouter.ai/api/v1") == (
        "openrouter",
        "deepseek/deepseek-chat",
    )
    assert _resolve_model("anthropic/claude-sonnet", None) == (
        "anthropic",
        "claude-sonnet",
    )
    assert _resolve_model("gpt-5", "http://localhost:8000/v1") == (
        "openai",
        "gpt-5",
    )
    assert _resolve_model("deepseek/deepseek-chat", "http://localhost:8000/v1") == (
        "openai",
        "deepseek/deepseek-chat",
    )


def test_session_config_persists_model_api_resolution() -> None:
    def model_config(configuration):
        return _session_config(
            SessionSpec(
                conversation_id="conversation-1",
                user_id="42",
                workspace_root="/tmp/conversation-1",
                model_configuration=configuration,
            )
        )["model"]

    assert (
        model_config({"model": "custom-model", "base_url": "http://localhost:8000/v1"})[
            "api"
        ]
        == "openai-completions"
    )
    assert (
        model_config(
            {
                "model": "deepseek-v4-flash-0731",
                "base_url": "http://localhost:8000/v1",
            }
        )["context_window"]
        == 1_000_000
    )
    assert (
        model_config(
            {
                "model": "deepseek-v4-flash-0731",
                "base_url": "http://localhost:8000/v1",
                "context_window": 196_608,
            }
        )["context_window"]
        == 196_608
    )
    assert (
        model_config({"model": "custom-model", "base_url": "http://localhost:8000/v1"})[
            "context_window"
        ]
        == 128_000
    )
    assert (
        model_config(
            {
                "model": "deepseek/deepseek-chat",
                "base_url": "https://openrouter.ai/api/v1",
            }
        )["api"]
        == "openai-completions"
    )
    assert (
        model_config(
            {
                "model": "custom-model",
                "base_url": "http://localhost:8000/v1",
                "api": "openai-responses",
            }
        )["api"]
        == "openai-responses"
    )
    assert "thinking_level" not in model_config({"model": "gpt-5"})
    assert (
        model_config({"model": "gpt-5", "thinking_level": "off"})["thinking_level"]
        == "off"
    )
    assert "api" not in model_config({"model": "gpt-5"})
    assert "context_window" not in model_config({"model": "gpt-5"})
    assert "api" not in model_config(
        {"model": "gpt-5", "base_url": "https://api.openai.com/v1"}
    )

    config = _session_config(
        SessionSpec(
            conversation_id="conversation-extra",
            user_id="42",
            workspace_root="/tmp/conversation-extra",
            model_configuration={"model": "gpt-5"},
            extra={
                "training_analysis_timeout_seconds": 45,
                "untrusted_extra": "ignored",
            },
        )
    )
    assert config["extra"] == {"training_analysis_timeout_seconds": 45}


def test_pyromind_llm_config_rejects_unknown_model_api() -> None:
    with pytest.raises(ValidationError):
        AgentLLMConfig(model="gpt-5", api=cast(Any, "other"))


def test_pyromind_llm_config_rejects_invalid_context_window() -> None:
    with pytest.raises(ValidationError):
        AgentLLMConfig(model="gpt-5", context_window=0)


async def test_adapter_ignores_duplicate_run_finished(tmp_path) -> None:
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    files = PiSessionFiles(tmp_path / "conversation-1")
    files.initialize({"model": {"provider": "openai", "id": "gpt-5"}})
    session = pi_adapter_module._PiSession(
        session_id="conversation-1",
        workspace_root=tmp_path / "conversation-1",
        files=files,
        config=files.load_session(),
        context=RequestContext(user_id="42"),
        running=True,
    )
    frame = {
        "protocolVersion": 2,
        "type": "pi.event",
        "eventId": "e1",
        "sessionId": "conversation-1",
        "runId": "run-1",
        "occurredAt": "2026-08-20T00:00:00Z",
        "kind": "run.finished",
        "payload": {"outcome": {"status": "completed", "stop_reason": "stop"}},
    }

    await adapter._runner_event(session, frame)
    await adapter._runner_event(session, {**frame, "eventId": "e2"})

    assert session.queue.qsize() == 1
    completed = await session.queue.get()
    assert completed is not None
    assert completed.payload["status"] == "idle"


@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("snapshot_error", [False, True])
async def test_heartbeat_during_pi_completion(
    tmp_path, timeout, snapshot_error
) -> None:
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    files = PiSessionFiles(tmp_path / "conversation-1")
    files.initialize({"model": {"provider": "openai", "id": "gpt-5"}})
    probing, release = asyncio.Event(), asyncio.Event()

    async def terminate(**kwargs):
        pytest.fail("A late probe terminated a runner with a queued completion")

    async def probe(method, _params):
        assert method == "turn.probe"
        probing.set()
        await release.wait()
        if timeout:
            raise TimeoutError
        return None

    session = pi_adapter_module._PiSession(
        session_id="conversation-1",
        workspace_root=tmp_path / "conversation-1",
        files=files,
        config=files.load_session(),
        context=RequestContext(user_id="42"),
        runner=cast(
            Any, SimpleNamespace(running=True, request=probe, terminate=terminate)
        ),
        running=True,
    )
    adapter._sessions[session.session_id] = session
    handle = adapter._handle(session)
    run_id = "callback:report-handoff:v1:succeeded:1"
    check = asyncio.create_task(adapter.check_execution(handle, run_id))
    await asyncio.wait_for(probing.wait(), timeout=2)
    await adapter._runner_event(
        session,
        {
            "eventId": "final",
            "sessionId": session.session_id,
            "runId": run_id,
            "kind": "run.finished",
            "payload": {
                "outcome": {"status": "completed"},
                "workflow_snapshot_error": snapshot_error,
                "workflow_dsl": "",
            },
        },
    )
    completion = session.queue.get_nowait()
    assert completion and completion.payload["status"] == "idle"
    # The runner is idle while the event pump persists project state. A stale
    # negative probe must neither kill it nor start a second recovery turn.
    release.set()
    assert await check
    session.runner = None
    assert await adapter.check_execution(handle, run_id)
    assert not await adapter.check_execution(handle, "another-run")
    if snapshot_error:
        with pytest.raises(OSError, match="workflow file"):
            await adapter.finalize_run(handle, completion, "workflow")
    else:
        await adapter.finalize_run(handle, completion, None)
        assert not files.load_pending_completions()
    assert not await adapter.check_execution(handle, run_id)


async def test_run_failure_is_delivered_when_sandbox_snapshot_is_unavailable(
    tmp_path, monkeypatch
) -> None:
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    files = PiSessionFiles(tmp_path / "conversation-1")
    files.initialize({"model": {"provider": "openai", "id": "gpt-5"}})
    session = pi_adapter_module._PiSession(
        session_id="conversation-1",
        workspace_root=tmp_path / "conversation-1",
        files=files,
        config=files.load_session(),
        context=RequestContext(user_id="42"),
        running=True,
    )

    async def unavailable(_session):
        raise RuntimeError("PI_SANDBOX_NOT_RUNNING")

    monkeypatch.setattr(adapter, "_read_workflow", unavailable)
    await adapter._runner_event(
        session,
        {
            "eventId": "completion-1",
            "sessionId": "conversation-1",
            "runId": "run-1",
            "kind": "run.finished",
            "payload": {
                "outcome": {"status": "failed", "error_code": "model_error"},
            },
        },
    )

    completion = session.queue.get_nowait()
    assert completion is not None
    assert completion.payload["status"] == "error"
    error = completion.payload["error"]
    assert isinstance(error, dict) and error["code"] == "model_error"
    assert completion.payload["snapshot_error"] is True
    assert "run-1" in files.load_pending_completions()


async def test_adapter_projects_generic_write_completion_to_workflow(tmp_path) -> None:
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    workspace = tmp_path / "conversation-1"
    files = PiSessionFiles(workspace)
    files.initialize({"model": {"provider": "openai", "id": "gpt-5"}})
    session = pi_adapter_module._PiSession(
        session_id="conversation-1",
        workspace_root=workspace,
        files=files,
        config=files.load_session(),
        context=RequestContext(user_id="42"),
        running=True,
    )
    frame = {
        "protocolVersion": 2,
        "type": "pi.event",
        "eventId": "write-event",
        "sessionId": "conversation-1",
        "runId": "run-1",
        "occurredAt": "2026-08-20T00:00:00Z",
        "kind": "tool.completed",
        "payload": {
            "tool_call_id": "call-write",
            "tool_name": "write",
            "arguments": {
                "path": "public_data/workflow_canvas/workflow.py",
                "content": "workflow = SFTWorkflow()",
            },
            "content": [],
            "details": None,
        },
    }

    await adapter._runner_event(session, frame)

    completed = await session.queue.get()
    assert completed is not None
    assert completed.type == "operation.completed"
    modified = await session.queue.get()
    assert modified is not None
    assert modified.type == "workflow.modified"
    assert modified.run_id == "run-1"
    inflight = session.files.load_inflight()
    assert inflight is not None
    assert inflight["workflow_modified"] is True
    assert session.queue.empty()
    assert not _is_workflow_mutation(
        workspace,
        {
            "tool_name": "write",
            "arguments": {"path": "other.py"},
        },
    )


async def test_runner_start_does_not_persist_request_api_key(
    tmp_path, monkeypatch
) -> None:
    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, _config) -> None:
            return None

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="conversation-1",
            user_id="42",
            workspace_root=str(conversations / "conversation-1"),
            model_configuration={"model": "gpt-4o", "api_key": "request-secret"},
        ),
        RequestContext(user_id="42", cookie="cookie-secret"),
    )
    try:
        persisted = (
            conversations / "conversation-1" / "pi" / "session.json"
        ).read_text()
        assert "request-secret" not in persisted
        assert "cookie-secret" not in persisted
        event = await anext(adapter.subscribe(handle))
        assert event.type == "history.synced"
    finally:
        await adapter.close(handle)


async def test_pi_adapter_forks_native_session_and_sanitizes_workspace(
    tmp_path, monkeypatch
) -> None:
    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, _config) -> None:
            return None

        async def request(self, method, params):
            assert method == "fork"
            target = Path(params["target_session_dir"]) / "branched.jsonl"
            target.write_text('{"type":"session"}\n', encoding="utf-8")
            return {"session_path": str(target)}

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    context = RequestContext(user_id="42")
    source_handle = await adapter.create_session(
        SessionSpec(
            conversation_id="source",
            user_id="42",
            workspace_root=str(conversations / "source"),
            model_configuration={"model": "gpt-5", "api_key": "request-secret"},
        ),
        context,
    )
    source = conversations / "source"
    (source / "public_data" / "artifact.txt").write_text("safe", encoding="utf-8")
    current_workflow = source / "public_data" / "workflow_canvas" / "workflow.py"
    current_workflow.parent.mkdir()
    current_workflow.write_text("workflow = OutputNode()", encoding="utf-8")
    (source / "product").mkdir()
    (source / "product" / "snapshot.json").write_text("private", encoding="utf-8")
    (source / ".env").write_text("TOKEN=secret", encoding="utf-8")
    (source / "public_data" / "secret-link").symlink_to(source / ".env")
    source_files = PiSessionFiles(source)
    saved_output = source_files.save_business_tool_output("full tool output\n😀")
    (source_files.terminal_output_directory / "pi-native-output.txt").write_text(
        "do not copy",
        encoding="utf-8",
    )
    source_files.save_checkpoint_index({"workflow-v1": "leaf-1"})
    checkpoint = ProductCheckpoint(
        event_id="workflow-v1",
        through_seq=2,
        workflow=WorkflowState(
            resource_id="pyromind_workflow",
            version="v1",
            dsl="workflow = InputNode()",
            canvas=None,
        ),
    )

    target_handle = await adapter.fork(
        source_handle,
        ForkSpec(
            source_conversation_id="source",
            target_conversation_id="target",
            event_id="workflow-v1",
        ),
        checkpoint,
        context,
    )

    target = conversations / "target"
    assert target_handle.session_id == "target"
    assert (target / "public_data" / "artifact.txt").read_text() == "safe"
    assert (target / "public_data" / "workflow_canvas" / "workflow.py").read_text() == (
        "workflow = InputNode()"
    )
    assert not (target / "product").exists()
    assert not (target / ".env").exists()
    assert not (target / "public_data" / "secret-link").exists()
    assert (target / "pi" / "session.jsonl").is_file()
    assert (target / saved_output.relative_path).read_text(encoding="utf-8") == (
        "full tool output\n😀"
    )
    assert not (target / "pi" / "terminal-output" / "pi-native-output.txt").exists()
    assert "request-secret" not in (target / "pi" / "session.json").read_text()
    await adapter.close(target_handle)
    await adapter.close(source_handle)


def test_execution_workspace_root_falls_back_to_persisted_record(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="sandbox")
    root = conversations / "conversation-1"
    root.mkdir()
    files = PiSessionFiles(root)
    files.initialize({"session_id": "conversation-1"})
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_path": "/target-workspace/.pyromind-agent/conversation-1",
            "mount_path": "/target-workspace",
        }
    )
    session = pi_adapter_module._PiSession(
        "conversation-1",
        root,
        files,
        {},
        RequestContext(user_id="42"),
    )

    assert (
        adapter._execution_workspace_root(session)
        == "/target-workspace/.pyromind-agent/conversation-1"
    )


async def test_sandbox_fork_marks_pending_when_source_never_materialized(
    tmp_path, monkeypatch
) -> None:
    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, _config) -> None:
            return None

        async def request(self, method, params):
            assert method == "fork"
            target = Path(params["target_session_dir"]) / "branched.jsonl"
            target.write_text('{"type":"session"}\n', encoding="utf-8")
            return {"session_path": str(target)}

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="sandbox")
    context = RequestContext(user_id="42")
    source_handle = await adapter.create_session(
        SessionSpec(
            conversation_id="source",
            user_id="42",
            workspace_root=str(conversations / "source"),
            model_configuration={"model": "gpt-5", "api_key": "request-secret"},
        ),
        context,
    )
    PiSessionFiles(conversations / "source").save_checkpoint_index(
        {"workflow-v1": "leaf-1"}
    )
    checkpoint = ProductCheckpoint(
        event_id="workflow-v1",
        through_seq=2,
        workflow=WorkflowState(
            resource_id="pyromind_workflow",
            version="v1",
            dsl="workflow = InputNode()",
            canvas=None,
        ),
    )

    target_handle = await adapter.fork(
        source_handle,
        ForkSpec(
            source_conversation_id="source",
            target_conversation_id="target",
            event_id="workflow-v1",
        ),
        checkpoint,
        context,
    )

    pending = PiSessionFiles(conversations / "target").load_pending_sandbox_staging()
    assert pending is not None
    assert pending["source_conversation_id"] is None
    assert pending["workflow_dsl"] == "workflow = InputNode()"
    await adapter.close(target_handle)
    await adapter.close(source_handle)


async def test_sandbox_canvas_stage_does_not_create_the_container(
    tmp_path, monkeypatch
) -> None:
    class RecordingManager:
        def __init__(self) -> None:
            self.workspace_calls: list[str] = []
            self.paused: list[str] = []

        async def workspace(self, context, _files):
            self.workspace_calls.append(context.conversation_id)
            raise AssertionError("staging a canvas must not create a sandbox")

        async def ensure(self, context, _files, *, refresh: bool = False):
            self.workspace_calls.append(context.conversation_id)
            raise AssertionError("staging a canvas must not create a sandbox")

        async def pause(self, context, _files) -> None:
            self.paused.append(context.conversation_id)

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", _LifecycleFakeRunner)
    monkeypatch.setattr(
        pi_adapter_module,
        "convert_xyflow_to_dsl",
        lambda _xyflow: "workflow = InputNode()",
    )
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    monkeypatch.setenv("PYROMIND_SANDBOX_TYPE", "custom")
    adapter = PiAdapter(conversations, terminal_backend="sandbox")
    manager = RecordingManager()
    adapter._sandbox = cast(Any, manager)
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="conversation-1",
            user_id="42",
            workspace_root=str(conversations / "conversation-1"),
            workflow_xyflow={"name": "demo", "nodes": [{"id": "n1"}], "edges": []},
            model_configuration={"model": "gpt-5", "api_key": "request-secret"},
        ),
        RequestContext(user_id="42"),
    )

    files = PiSessionFiles(conversations / "conversation-1")
    staging = files.load_pending_sandbox_staging()
    assert manager.workspace_calls == []
    assert files.load_sandbox() is None
    assert staging is not None
    assert staging["workflow_dsl"] == "workflow = InputNode()"
    await adapter.close(handle)


async def test_sandbox_session_prewarms_the_execution_plane(
    tmp_path, monkeypatch
) -> None:
    # A conversation which already carries its first message starts the
    # container while the model reads that message, so the first tool call
    # finds a prepared execution plane.
    class RecordingManager:
        def __init__(self) -> None:
            self.prewarmed: list[str] = []

        def prewarm(self, context, _files) -> None:
            self.prewarmed.append(context.conversation_id)

        async def pause(self, context, _files) -> None:
            return None

        async def delete(self, context, _files) -> None:
            return None

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", _LifecycleFakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    monkeypatch.setenv("PYROMIND_SANDBOX_TYPE", "custom")
    adapter = PiAdapter(conversations, terminal_backend="sandbox")
    manager = RecordingManager()
    adapter._sandbox = cast(Any, manager)
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="conversation-1",
            user_id="42",
            workspace_root=str(conversations / "conversation-1"),
            initial_message=(TextContent(text="预打标这批数据"),),
            model_configuration={"model": "gpt-5", "api_key": "request-secret"},
        ),
        RequestContext(user_id="42"),
    )

    await adapter.close(handle)

    assert manager.prewarmed == ["conversation-1"]


async def test_sandbox_reads_staged_workflow_before_container_exists(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="sandbox")
    root = conversations / "conversation-1"
    files = PiSessionFiles(root)
    files.initialize({"session_id": "conversation-1"})
    files.save_pending_sandbox_staging(
        source_conversation_id=None, workflow_dsl="workflow = InputNode()"
    )
    session = pi_adapter_module._PiSession(
        "conversation-1", root, files, {}, RequestContext(user_id="42")
    )

    assert files.load_sandbox() is None
    assert await adapter._read_workflow(session) == "workflow = InputNode()"


async def test_project_plan_initialization_is_isolated_and_preserves_progress(
    tmp_path, monkeypatch
) -> None:
    conversations = tmp_path / "conversations"
    adapter = PiAdapter(conversations, terminal_backend="sandbox")
    storage = tmp_path / "storage"
    shared_plan = storage / "public_data/workflowPLAN.json"
    shared_plan.parent.mkdir(parents=True)
    shared_plan.write_text("historical plan")
    context = RequestContext(user_id="42")

    async def local_workspace(_context, files):
        return LocalWorkspace(working_dir=str(files.directory.parent))

    monkeypatch.setattr(adapter._sandbox, "workspace", local_workspace)
    for name in ("first", "second"):
        root = conversations / name
        (root / "public_data").mkdir(parents=True)
        files = PiSessionFiles(root)
        files.initialize({"session_id": name})
        files.save_sandbox({"sandbox_id": name})
        session = pi_adapter_module._PiSession(name, root, files, {}, context)
        await adapter._register(session)
        handle = adapter._handle(session)
        path = "public_data/workflowPLAN.json"
        await adapter.initialize_workspace_text(handle, path, name, context)
        assert (root / path).read_text() == name
        (root / path).write_text(f"{name} progressed")
        await adapter.initialize_workspace_text(handle, path, "initial", context)

    assert (conversations / "first" / path).read_text() == "first progressed"
    assert (conversations / "second" / path).read_text() == "second progressed"
    assert shared_plan.read_text() == "historical plan"


async def test_sandbox_reads_project_request_through_workspace_port(
    tmp_path, monkeypatch
) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="sandbox")
    root = conversations / "conversation-1"
    request_path = root / "public_data" / "project_request.json"
    request_path.parent.mkdir(parents=True)
    request_path.write_text('{"name":"AVI"}', encoding="utf-8")
    files = PiSessionFiles(root)
    files.initialize({"session_id": "conversation-1"})
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_path": "/target-workspace/.pyromind-agent/conversation-1",
            "mount_path": "/target-workspace",
        }
    )

    async def local_workspace(_context, _files):
        return LocalWorkspace(working_dir=str(root))

    monkeypatch.setattr(adapter._sandbox, "workspace", local_workspace)
    session = pi_adapter_module._PiSession(
        "conversation-1", root, files, {}, RequestContext(user_id="42")
    )
    await adapter._register(session)

    assert (
        await adapter.read_workspace_text(
            adapter._handle(session),
            "public_data/project_request.json",
            RequestContext(user_id="42"),
        )
        == '{"name":"AVI"}'
    )
    assert (
        await adapter.read_workspace_text(
            adapter._handle(session),
            "public_data/missing.json",
            RequestContext(user_id="42"),
        )
        is None
    )

    # The sandbox API can expose an earlier byte count, splitting multibyte text.
    plan_path = "public_data/workflowPLAN.json"
    (root / plan_path).write_bytes('{"阶段":"完成"}'.encode()[:-3])

    def download(**kwargs):
        assert kwargs["storage_path"] == f"/.pyromind-agent/conversation-1/{plan_path}"
        assert kwargs["max_bytes"] == 2048
        return '{"阶段":"完成"}'.encode()

    monkeypatch.setattr(pi_adapter_module, "download_file_from_pyromind", download)
    assert (
        await adapter.read_workspace_text(
            adapter._handle(session),
            plan_path,
            RequestContext(user_id="42", cookie="auth_token=fixture"),
            max_bytes=2048,
        )
        == '{"阶段":"完成"}'
    )


async def test_sandbox_project_request_read_does_not_start_an_idle_runner(
    tmp_path, monkeypatch
) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="sandbox")
    root = conversations / "conversation-1"
    request_path = root / "public_data" / "project_request.json"
    request_path.parent.mkdir(parents=True)
    request_path.write_text('{"name":"AVI"}', encoding="utf-8")
    files = PiSessionFiles(root)
    files.initialize({"session_id": "conversation-1", "model": {"id": "test"}})
    files.save_sandbox(
        {
            "sandbox_id": "sbx-1",
            "workspace_path": "/target-workspace/.pyromind-agent/conversation-1",
            "mount_path": "/target-workspace",
        }
    )

    async def local_workspace(_session):
        return LocalWorkspace(working_dir=str(root))

    monkeypatch.setattr(adapter, "_workspace", local_workspace)
    handle = SessionHandle(
        session_id="conversation-1",
        adapter_session_ref="conversation-1",
        harness_id="pi",
        capabilities=pi_adapter_module.PI_CAPABILITIES,
    )

    assert (
        await adapter.read_workspace_text(
            handle,
            "public_data/project_request.json",
            RequestContext(user_id="42"),
        )
        == '{"name":"AVI"}'
    )
    assert "conversation-1" not in adapter._sessions


async def test_sandbox_close_pauses_instead_of_deleting_the_container(
    tmp_path, monkeypatch
) -> None:
    class FakeManager:
        def __init__(self) -> None:
            self.paused: list[str] = []
            self.deleted: list[str] = []

        async def pause(self, context, _files) -> None:
            self.paused.append(context.conversation_id)

        async def delete(self, context, _files) -> None:
            self.deleted.append(context.conversation_id)

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", _LifecycleFakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    monkeypatch.setenv("PYROMIND_SANDBOX_TYPE", "custom")
    adapter = PiAdapter(conversations, terminal_backend="sandbox")
    manager = FakeManager()
    adapter._sandbox = cast(Any, manager)
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="conversation-1",
            user_id="42",
            workspace_root=str(conversations / "conversation-1"),
            model_configuration={"model": "gpt-5", "api_key": "request-secret"},
        ),
        RequestContext(user_id="42"),
    )

    await adapter.close(handle)

    assert manager.paused == ["conversation-1"]
    assert manager.deleted == []


def test_copy_business_tool_outputs_for_fork_rejects_symbolic_links(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    source_files = PiSessionFiles(source_root)
    target_files = PiSessionFiles(target_root)
    saved = source_files.save_business_tool_output("tool output")
    outside = tmp_path / "outside.txt"
    outside.write_text("tool output", encoding="utf-8")
    saved.path.unlink()
    saved.path.symlink_to(outside)

    with pytest.raises(RuntimeError, match="must not be a symbolic link"):
        _copy_business_tool_outputs_for_fork(source_files, target_files)

    assert not (target_root / saved.relative_path).exists()


async def test_pi_adapter_restores_workflow_and_resets_debug_budget(
    tmp_path, monkeypatch
) -> None:
    requests = []

    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, _config) -> None:
            return None

        async def request(self, method, params):
            requests.append((method, params))
            return {"accepted": True, "checkpoint_entry_id": "leaf-restored"}

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    context = RequestContext(user_id="42")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="restore-source",
            user_id="42",
            workspace_root=str(conversations / "restore-source"),
            model_configuration={"model": "gpt-5", "api_key": "request-secret"},
        ),
        context,
    )
    root = conversations / "restore-source"
    files = PiSessionFiles(root)
    files.save_business_state({"pyromind_workflow_attempts": 7})
    checkpoint = ProductCheckpoint(
        event_id="workflow-v1",
        through_seq=2,
        workflow=WorkflowState(
            resource_id="pyromind_workflow",
            version="v1",
            dsl="workflow = InputNode()",
            canvas=None,
        ),
    )

    restored = await adapter.restore_workflow(
        handle,
        RestoreWorkflowSpec(command_id="rollback-1", checkpoint=checkpoint),
        context,
    )
    await adapter.notify_external_task(
        handle,
        ExternalTaskNotification(
            task_id="debug-task",
            kind="workflow_debug",
            run_id="debug-task",
            status="succeeded",
            hidden_text="<system_reminder>done</system_reminder>",
            reset_attempt_budget=True,
        ),
        context,
    )

    workflow = root / "public_data" / "workflow_canvas" / "workflow.py"
    assert restored.workflow_file_action == "updated"
    assert workflow.read_text() == "workflow = InputNode()"
    assert files.load_checkpoint_index()["rollback:rollback-1:workflow"] == (
        "leaf-restored"
    )
    assert files.load_business_state() == {"pyromind_workflow_attempts": 0}
    assert [method for method, _params in requests] == ["context.append", "notify"]
    await adapter.close(handle)


async def test_idle_runner_exit_terminates_subagent_operations(tmp_path, monkeypatch):
    _LifecycleFakeRunner.instances.clear()
    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", _LifecycleFakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = PiAdapter(conversations, terminal_backend="os-sandbox")
    handle = await adapter.create_session(
        SessionSpec(
            conversation_id="child-exit",
            user_id="42",
            workspace_root=str(conversations / "child-exit"),
            model_configuration={"model": "gpt-5", "api_key": "test-key"},
        ),
        RequestContext(user_id="42"),
    )
    session = adapter._session(handle.session_id)
    await session.queue.get()
    await adapter._runner_event(
        session,
        {
            "eventId": "child-start",
            "sessionId": handle.session_id,
            "runId": "child-1",
            "kind": "subagent.started",
            "payload": {"label": "search"},
        },
    )
    started = await session.queue.get()
    assert started is not None
    assert started.type == "operation.started"
    assert session.files.load_inflight() is None
    runner = _LifecycleFakeRunner.instances[0]
    runner.running = False
    await runner.exit_handler(PiRunnerExit(returncode=-9, reason="unexpected"))
    terminal = await session.queue.get()
    assert terminal is not None
    assert terminal.type == "operation.failed"
    assert terminal.payload["error_code"] == "subagent_interrupted"
    assert session.active_subagents == set()
    assert session.files.load_inflight() is None
    await adapter.close(handle)


async def test_terminal_approval_is_single_slot_with_independent_queued_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    files = PiSessionFiles(tmp_path)
    files.initialize({})
    files.save_inflight({"run_id": "parent-before"})
    session = pi_adapter_module._PiSession(
        "conversation", tmp_path, files, {}, RequestContext(user_id="42")
    )
    monkeypatch.setattr(
        adapter._permissions,
        "requires_confirmation",
        lambda _tool_id, args: args["command"] == "risky",
    )

    first = asyncio.create_task(
        adapter._check_permission(session, "child-a", {"command": "risky"})
    )
    requested = await asyncio.wait_for(session.queue.get(), 1)
    assert requested and requested.type == "permission.requested"
    second = asyncio.create_task(
        adapter._check_permission(session, "child-b", {"command": "risky"})
    )
    third = asyncio.create_task(
        adapter._check_permission(session, "parent", {"command": "risky"})
    )
    await asyncio.sleep(0)
    assert session.queue.empty()
    assert await adapter._check_permission(session, "safe", {"command": "pwd"}) == {
        "allow": True
    }
    await adapter._runner_request(
        session, "permission.cancel", {"tool_call_id": "child-b"}
    )
    assert (await asyncio.wait_for(second, 1))["allow"] is False
    assert not first.done()
    assert not third.done()

    # Parent progress and permission recovery have separate lifecycles.
    files.save_inflight({"run_id": "parent-after", "operation_id": "parent-tool"})
    assert session.pending_permission is not None
    session.pending_permission.future.set_result((True, None))
    assert (await asyncio.wait_for(first, 1))["allow"] is True
    resolved = await asyncio.wait_for(session.queue.get(), 1)
    requested_next = await asyncio.wait_for(session.queue.get(), 1)
    assert resolved and resolved.type == "permission.resolved"
    assert requested_next and requested_next.type == "permission.requested"
    assert requested_next.payload["operation_ids"] == ["parent"]
    assert files.load_inflight() == {
        "run_id": "parent-after",
        "operation_id": "parent-tool",
    }
    await adapter._runner_request(
        session, "permission.cancel", {"tool_call_id": "parent"}
    )
    assert (await asyncio.wait_for(third, 1))["allow"] is False
    assert files.load_pending_permission() is None


async def test_terminal_permission_recovery_survives_missing_parent_run(
    tmp_path: Path,
) -> None:
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    files = PiSessionFiles(tmp_path)
    files.initialize({})
    files.save_pending_permission(
        {
            "permission_id": "recover-me",
            "operation_id": "child-terminal",
            "run_id": "previous",
        }
    )
    session = pi_adapter_module._PiSession(
        "conversation", tmp_path, files, {}, RequestContext(user_id="42")
    )
    await adapter._recover_inflight(session)
    event = session.queue.get_nowait()
    assert event and event.type == "permission.resolved"
    assert event.run_id == "previous"
    assert event.payload == {"permission_id": "recover-me", "decision": "deny"}
    assert files.load_pending_permission() is None


@pytest.mark.parametrize("register_fails", [False, True])
async def test_training_analysis_artifact_hook_is_best_effort(tmp_path, register_fails):
    from pyromind_common.tools.training_analysis import (
        TrainingAnalysisAction,
        TrainingAnalysisObservation,
    )

    host = _business_tool_host()
    nodes = [{"training_node_id": "training"}]

    # The adapter must consume the structured observation, before output clipping.
    class Tool:
        action_type = TrainingAnalysisAction
        meta = None
        executor = None

        def __call__(self, action, _facade):
            return TrainingAnalysisObservation.from_text(
                "training inspection",
                operation=action.operation,
                result={"task_id": action.task_id, "training_nodes": nodes},
            )

    host._factories["training_analysis"] = cast(Any, lambda _: Tool())

    async def register(scope, task_id, result, _context):
        assert (scope, task_id, result) == ("c", "10348", nodes)
        if register_fails:
            raise OSError("storage unavailable")
        return 1

    host.training_artifact_hook = register
    result = await host.execute(
        "training_analysis",
        {"operation": "artifacts", "task_id": "10348"},
        _tool_context(tmp_path, "c"),
    )
    assert not result["is_error"]
    assert result["details"]["lineage"]["status"] == (
        "pending" if register_fails else "registered"
    )


async def test_exit_can_settle_cancelled_snapshot_read(tmp_path, monkeypatch) -> None:
    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    files = PiSessionFiles(tmp_path / "conversation-1")
    files.initialize({"model": {"provider": "openai", "id": "gpt-5"}})
    session = pi_adapter_module._PiSession(
        session_id="conversation-1",
        workspace_root=tmp_path / "conversation-1",
        files=files,
        config=files.load_session(),
        context=RequestContext(user_id="42"),
        running=True,
    )

    async def interrupted(_session):
        raise asyncio.CancelledError

    monkeypatch.setattr(adapter, "_read_workflow", interrupted)
    frame = {
        "eventId": "finish",
        "sessionId": session.session_id,
        "runId": "run",
        "kind": "run.finished",
        "payload": {"outcome": {"status": "cancelled"}},
    }
    with pytest.raises(asyncio.CancelledError):
        await adapter._runner_event(session, frame)
    frame["payload"] = {
        "outcome": {"status": "failed", "error_code": "pi_runner_exited"},
        "workflow_snapshot_error": True,
    }
    await adapter._runner_event(session, frame)
    await adapter._runner_event(session, frame)
    assert session.queue.qsize() == 1
    assert "run" in files.load_pending_completions()
