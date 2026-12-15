"""Tests for the DataFlow platform submission tool."""

import subprocess
import uuid
from pathlib import Path
from typing import Any, Literal
from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr

from pyromind_common.platform.llm_config import LLMConfigOptions, dataflow_command_node
from pyromind_common.sdk.workspace.workspace import LocalWorkspace
from pyromind_common.tools.data_preparation.platform_submit import (
    RUNTIME_FILENAMES,
    DataPreparationTaskAssociation,
    DataPreparationTaskStore,
    DfSubmitPipelineAction,
    DfSubmitPipelineExecutor,
    DfSubmitPipelineTool,
    ReuseAssessment,
    _build_dataflow_command,
    _build_dataflow_workflow,
    _build_llm_env,
    _file_sha256,
    _model_fingerprint,
    _normalize_storage_path,
    _pod_path,
    _validate_pipeline,
    create_pipeline_runner,
)
from pyromind_common.tools.data_preparation.runner import LabelingModelGateway
from pyromind_common.tools.data_preparation.submission import (
    SubmissionFiles as _SubmissionFiles,
)
from pyromind_common.tools.workflow.task_submission import (
    WorkflowResourceValidationError,
)


# ---------------------------------------------------------------------------
# _normalize_storage_path
# ---------------------------------------------------------------------------


def test_normalize_storage_path_basic() -> None:
    assert _normalize_storage_path("/foo/bar", "x") == "/foo/bar"
    assert _normalize_storage_path("/foo//bar/", "x") == "/foo/bar"
    assert _normalize_storage_path("/./foo/./bar", "x") == "/foo/bar"


def test_normalize_storage_path_errors() -> None:
    with pytest.raises(ValueError, match="must be absolute"):
        _normalize_storage_path("foo/bar", "field")
    with pytest.raises(ValueError, match="must not be empty"):
        _normalize_storage_path("", "field")
    with pytest.raises(ValueError, match="must not be empty"):
        _normalize_storage_path("   ", "field")
    with pytest.raises(ValueError, match="control characters"):
        _normalize_storage_path("/foo\x00bar", "field")
    with pytest.raises(ValueError, match="'\\.\\.'"):
        _normalize_storage_path("/foo/../bar", "field")
    with pytest.raises(ValueError, match="root"):
        _normalize_storage_path("/", "field")


# ---------------------------------------------------------------------------
# _pod_path
# ---------------------------------------------------------------------------


def test_pod_path() -> None:
    assert _pod_path("/agentTest/data/file.py") == (
        "/target-workspace/agentTest/data/file.py"
    )


# ---------------------------------------------------------------------------
# _build_dataflow_command
# ---------------------------------------------------------------------------


def test_build_dataflow_command_structure() -> None:
    cmd = _build_dataflow_command(
        input_path="/data/input.jsonl",
        output_dir="/output/run1",
        llm_env={
            "DF_API_KEY": "sk-test",
            "DF_API_URL": "http://localhost/v1/chat/completions",
            "DF_MODEL_NAME": "gpt-4o",
        },
        convert_format="none",
        runtime_dir_name="runtime-r1",
        runtime_fingerprint="runtime-sha",
        image_utils_api_version="1",
    )
    assert "python3 -m venv /tmp/df-venv" in cmd
    assert (
        "/tmp/df-venv/bin/pip install -r "
        "/target-workspace/output/run1/runtime-r1/requirements-cpu.txt"
    ) in cmd
    assert "/tmp/df-venv/bin/pip install --no-deps open-dataflow==1.0.13" in cmd
    assert "--use-deprecated=legacy-resolver" not in cmd
    assert "source_fingerprint.py" in cmd
    assert "mkdir -p" in cmd
    assert "/target-workspace/data/input.jsonl" in cmd
    assert "/target-workspace/output/run1/pipeline.py" in cmd
    assert "DF_API_KEY=" in cmd
    assert "DF_API_URL=" in cmd
    assert "DF_MODEL_NAME=" in cmd
    assert "DF_LOG_DIR=" in cmd
    assert "generate_report.py" in cmd
    assert "runtime-r1/image_utils.py" in cmd
    assert "PYTHONPATH=" in cmd
    assert "DF_RUNTIME_FINGERPRINT=runtime-sha" in cmd
    assert "--image-utils-api-version 1" in cmd
    assert "> /target-workspace/output/run1/pipeline.log 2>&1" in cmd
    assert "tail -n 40 /target-workspace/output/run1/pipeline.log" in cmd
    assert "Data preparation completed: " in cmd
    assert " && " in cmd
    assert "cp " not in cmd


def test_none_profile_is_public_and_command_has_no_model_credentials() -> None:
    action = DfSubmitPipelineAction(
        script_path="pipeline.py",
        input_path="/data/input.jsonl",
        model_profile="none",
        output_schema="artifacts",
    )
    command = _build_dataflow_command(
        input_path="/data/input.jsonl",
        output_dir="/output/run-none",
        llm_env={},
        convert_format="none",
        runtime_dir_name="runtime-r1",
        output_schema="artifacts",
    )

    assert action.model_profile == "none"
    assert "DF_API_KEY=" not in command
    assert "processed.jsonl --schema artifacts" in command


def test_resume_command_rejects_a_changed_source_fingerprint() -> None:
    command = _build_dataflow_command(
        input_path="/data/input.jsonl",
        output_dir="/output/run-resume",
        llm_env={},
        convert_format="none",
        runtime_dir_name="runtime-r1",
        resumed=True,
        reuse_runtime=True,
    )

    assert "--expected-report" in command
    assert "/output/run-resume/source_integrity.json" in command
    assert "resume_source_guard_rc" in command
    assert (
        "if [ -f "
        "/target-workspace/output/run-resume/runtime-r1/requirements-cpu.txt ]; then"
    ) in command
    assert "else python3 -c" in command
    assert command.count("install --no-deps open-dataflow==1.0.13") == 2
    syntax = subprocess.run(
        ["bash", "-n"], input=command, text=True, capture_output=True, check=False
    )
    assert syntax.returncode == 0, syntax.stderr


def test_build_dataflow_command_validates_dpo_schema() -> None:
    cmd = _build_dataflow_command(
        input_path="/data/input.jsonl",
        output_dir="/output/run1",
        llm_env={
            "DF_API_KEY": "sk-test",
            "DF_API_URL": "http://localhost/v1/chat/completions",
            "DF_MODEL_NAME": "gpt-4o",
        },
        convert_format="none",
        runtime_dir_name="runtime-r1",
        image_utils_api_version="1",
        output_schema="dpo",
    )

    assert "validate_prepared_data.py" in cmd
    assert "--schema dpo" in cmd
    assert "--image-root" not in cmd


def test_build_dataflow_command_uses_shared_runtime_cache() -> None:
    cmd = _build_dataflow_command(
        input_path="/data/input.jsonl",
        output_dir="/output/run1",
        llm_env={},
        convert_format="none",
        runtime_dir_name="runtime-r1",
        runtime_storage_dir=(
            "/.pyromind-agent/conv/data_preparation/runtime-cache/runtime-sha"
        ),
    )

    assert (
        "/target-workspace/.pyromind-agent/conv/data_preparation/"
        "runtime-cache/runtime-sha/image_utils.py"
    ) in cmd
    assert "/target-workspace/output/run1/runtime-r1/image_utils.py" not in cmd


# ---------------------------------------------------------------------------
# _build_dataflow_workflow
# ---------------------------------------------------------------------------


def test_build_dataflow_workflow() -> None:
    run_id = uuid.uuid4()
    action = DfSubmitPipelineAction(
        script_path="/scripts/pipeline.py",
        input_path="/data/input.jsonl",
        cpu=8,
        memory=64,
    )
    wf = _build_dataflow_workflow(action, run_id, "echo hello")
    assert wf["id"] == str(run_id)
    assert wf["name"].startswith("agent-data-prep-")
    assert len(wf["nodes"]) == 1
    node_data = wf["nodes"][0]["data"]
    assert node_data["nodeType"] == "CustomCommandCPUNode"
    config = node_data["config"]
    assert config["command"] == "echo hello"
    assert config["cpu"] == 8
    assert config["memory"] == 64


# ---------------------------------------------------------------------------
# _build_llm_env
# ---------------------------------------------------------------------------


def _make_conversation_with_llm(
    api_key: str | SecretStr | None = "sk-123",
    base_url: str | None = "http://my-llm/v1",
    model: str = "openai/gpt-4o",
    workspace_dir: Path | None = None,
) -> Any:
    llm = MagicMock()
    llm.api_key = api_key
    llm.base_url = base_url
    llm.model = model

    state = MagicMock()
    state.agent.llm = llm
    state.active_long_tasks = []

    conv = MagicMock()
    conv.state = state
    if workspace_dir is not None:
        conv.workspace = LocalWorkspace(working_dir=str(workspace_dir))

    def _register_task(task: Any) -> None:
        state.active_long_tasks = [*state.active_long_tasks, task]

    conv.register_active_long_task.side_effect = _register_task
    return conv


def test_build_llm_env_secret_str() -> None:
    conv = _make_conversation_with_llm(api_key=SecretStr("sk-secret"))
    env = _build_llm_env(conv)
    assert env["DF_API_KEY"] == "sk-secret"
    assert env["DF_API_URL"] == "http://my-llm/v1/chat/completions"
    assert env["DF_MODEL_NAME"] == "gpt-4o"


def test_build_llm_env_plain_str() -> None:
    conv = _make_conversation_with_llm(api_key="sk-plain")
    env = _build_llm_env(conv)
    assert env["DF_API_KEY"] == "sk-plain"


def test_build_llm_env_no_key() -> None:
    conv = _make_conversation_with_llm(api_key=None)
    env = _build_llm_env(conv)
    assert "DF_API_KEY" not in env


def test_build_llm_env_no_base_url() -> None:
    conv = _make_conversation_with_llm(base_url=None)
    env = _build_llm_env(conv)
    assert env["DF_API_URL"] == ("https://api.openai.com/v1/chat/completions")


def test_build_llm_env_model_no_prefix() -> None:
    conv = _make_conversation_with_llm(model="gpt-4o-mini")
    env = _build_llm_env(conv)
    assert env["DF_MODEL_NAME"] == "gpt-4o-mini"


def test_build_llm_env_uses_the_user_labeling_gateway() -> None:
    conv = _make_conversation_with_llm()
    env = _build_llm_env(
        conv,
        "vision",
        LabelingModelGateway(
            api_url="https://gw.example.cn/inference/inf-1/v1/chat/completions",
            model="pcb_avi_sft_merge_v10",
            api_key="sk-user",
        ),
    )

    assert env["DF_MODEL_NAME"] == "pcb_avi_sft_merge_v10"
    assert env["DF_API_BASE_URL"] == "https://gw.example.cn/inference/inf-1/v1"
    assert env["DF_API_URL"] == (
        "https://gw.example.cn/inference/inf-1/v1/chat/completions"
    )
    assert env["DF_API_KEY"] == "sk-user"


def test_model_fingerprint_follows_the_gateway_model() -> None:
    """Reusing a run across two labeling models would serve the wrong one."""
    conv = _make_conversation_with_llm()
    first = _build_llm_env(
        conv, "vision", LabelingModelGateway(base_url="https://gw/v1", model="m1")
    )
    second = _build_llm_env(
        conv, "vision", LabelingModelGateway(base_url="https://gw/v1", model="m2")
    )

    assert _model_fingerprint(first) != _model_fingerprint(second)


def test_submit_action_accepts_a_labeling_gateway() -> None:
    action = DfSubmitPipelineAction(
        input_path="/data/in.jsonl",
        script_path="public_data/data-preparation/pipeline.py",
        model_profile="vision",
        output_schema="structured",
        labeling_gateway=LabelingModelGateway(
            api_url="https://gw.example.cn/inference/inf-1/v1/chat/completions",
            model="pcb_avi_sft_merge_v10",
            api_key="sk-user",
        ),
    )

    assert action.labeling_gateway is not None
    assert action.labeling_gateway.model == "pcb_avi_sft_merge_v10"


# ---------------------------------------------------------------------------
# DataPreparationTaskStore
# ---------------------------------------------------------------------------


def test_task_store_roundtrip(tmp_path: Path) -> None:
    store = DataPreparationTaskStore(tmp_path / "tasks")
    assoc = DataPreparationTaskAssociation(
        task_id="task-1",
        conversation_id="conv-1",
        run_id="run-1",
        output_dir="/out/run-1",
        input_path="/data/in.jsonl",
        script_path="/scripts/p.py",
        runtime_fingerprint="runtime-sha",
        runtime_dir_name="runtime-r1",
        runtime_storage_dir="/.pyromind-agent/conv-1/runtime-cache/runtime-sha",
        image_utils_api_version="1",
        status="Running",
    )
    store.save(assoc)

    loaded = store.get("task-1")
    assert loaded is not None
    assert loaded.task_id == "task-1"
    assert loaded.conversation_id == "conv-1"
    assert loaded.run_id == "run-1"
    assert loaded.output_dir == "/out/run-1"
    assert loaded.runtime_fingerprint == "runtime-sha"
    assert loaded.runtime_dir_name == "runtime-r1"
    assert loaded.runtime_storage_dir == (
        "/.pyromind-agent/conv-1/runtime-cache/runtime-sha"
    )
    assert loaded.image_utils_api_version == "1"
    assert loaded.schema_version == 4
    assert loaded.status == "Running"


def test_task_store_get_by_run_id(tmp_path: Path) -> None:
    store = DataPreparationTaskStore(tmp_path / "tasks")
    assoc = DataPreparationTaskAssociation(
        task_id="task-2",
        conversation_id="conv-2",
        run_id="run-abc",
        output_dir="/out/run-abc",
        input_path="/data/in.jsonl",
        script_path="/scripts/p.py",
    )
    store.save(assoc)
    found = store.get_by_run_id("run-abc")
    assert found is not None
    assert found.task_id == "task-2"
    assert store.get_by_run_id("nonexistent") is None


def test_task_store_get_by_output_dir(tmp_path: Path) -> None:
    store = DataPreparationTaskStore(tmp_path / "tasks")
    assoc = DataPreparationTaskAssociation(
        task_id="task-3",
        conversation_id="conv-3",
        run_id="run-xyz",
        output_dir="/out/run-xyz",
        input_path="/data/in.jsonl",
        script_path="/scripts/p.py",
    )
    store.save(assoc)
    found = store.get_by_output_dir("/out/run-xyz/")
    assert found is not None
    assert found.task_id == "task-3"
    assert store.get_by_output_dir("/out/missing") is None


def test_task_store_get_missing(tmp_path: Path) -> None:
    store = DataPreparationTaskStore(tmp_path / "tasks")
    assert store.get("nonexistent") is None


def test_task_association_reads_legacy_runtime_location() -> None:
    loaded = DataPreparationTaskAssociation.from_dict(
        {
            "schema_version": 2,
            "task_id": "legacy-task",
            "conversation_id": "conv",
            "run_id": "run",
            "output_dir": "/out/run",
            "input_path": "/data/in.jsonl",
            "script_path": "/scripts/pipeline.py",
        }
    )

    assert loaded.runtime_dir_name == ""
    assert loaded.runtime_storage_dir is None
    assert loaded.runtime_fingerprint is None
    assert loaded.image_utils_api_version is None


# ---------------------------------------------------------------------------
# DfSubmitPipelineExecutor — validation errors
# ---------------------------------------------------------------------------


def _pipeline_runner_params(tmp_path: Path, **kwargs: Any) -> dict[str, Any]:
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(exist_ok=True)
    for filename in RUNTIME_FILENAMES:
        content = (
            "__all__ = ['ImagePipelineConfig', "
            "'MultiImageSemanticLabelOperator', 'run_image_pipeline', "
            "'run_image_pipeline_from_cli']\n"
            if filename == "image_utils.py"
            else "# runtime\n"
        )
        (runtime_dir / filename).write_text(content)
    defaults: dict[str, Any] = {
        "runtime_dir": str(runtime_dir),
        "storage_base_url": "http://storage.test",
        "task_store_dir": str(tmp_path / "tasks"),
    }
    defaults.update(kwargs)
    return defaults


def _make_executor(
    tmp_path: Path, *, from_tool: bool = False, **kwargs: Any
) -> DfSubmitPipelineExecutor:
    defaults = _pipeline_runner_params(tmp_path, **kwargs)
    if from_tool:
        executor = DfSubmitPipelineTool.create(**defaults)[0].executor
        assert isinstance(executor, DfSubmitPipelineExecutor)
        return executor
    return DfSubmitPipelineExecutor(**defaults)


def test_executor_no_conversation(tmp_path: Path) -> None:
    executor = _make_executor(tmp_path)
    action = DfSubmitPipelineAction(
        script_path="/scripts/p.py",
        input_path="/data/in.jsonl",
    )
    obs = executor(action, conversation=None)
    assert obs.status == "Failed"
    assert obs.is_error


def test_executor_invalid_script_ext(tmp_path: Path) -> None:
    executor = _make_executor(tmp_path)
    script = tmp_path / "pipeline.txt"
    script.write_text("print('hi')")
    action = DfSubmitPipelineAction(
        script_path=str(script),
        input_path="/data/in.jsonl",
    )
    conv = _make_conversation_with_llm(workspace_dir=tmp_path)
    conv.id = "conv-1"
    obs = executor(action, conversation=conv)
    assert obs.status == "Failed"
    assert ".py" in obs.text
    assert obs.failure_stage == "pipeline_resolution"
    assert obs.retryable is False


def test_executor_missing_runtime_dir(tmp_path: Path) -> None:
    executor = _make_executor(tmp_path, runtime_dir=None)
    script = tmp_path / "p.py"
    script.write_text("print('hi')")
    action = DfSubmitPipelineAction(
        script_path=str(script),
        input_path="/data/in.jsonl",
    )
    conv = _make_conversation_with_llm(workspace_dir=tmp_path)
    conv.id = "conv-1"
    obs = executor(action, conversation=conv)
    assert obs.status == "Failed"
    assert "runtime_dir" in obs.text


@pytest.mark.parametrize("resource_error", [False, True])
@pytest.mark.parametrize("guarded", [False, True])
def test_executor_submit_failure_omits_progress_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    resource_error: bool,
    guarded: bool,
) -> None:
    """失败不能产生任务进度；资源拒绝属于确定未提交。"""
    executor = _make_executor(
        tmp_path, submission_guard=(lambda: None) if guarded else None
    )
    script = tmp_path / "pipeline.py"
    script.write_text("print('hi')")
    conversation = _make_conversation_with_llm(workspace_dir=tmp_path)
    conversation.id = "conv-1"

    monkeypatch.setattr(
        executor,
        "_stage_runtime_files",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        executor,
        "_stage_script",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.submission.create_workflow_api_client",
        lambda **kwargs: object(),
    )

    def _fail_submit(**kwargs: Any) -> None:
        raise (
            WorkflowResourceValidationError("boom")
            if resource_error
            else RuntimeError("boom")
        )

    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.platform_submit.submit_workflow_task",
        _fail_submit,
    )

    observation = executor(
        DfSubmitPipelineAction(
            script_path=str(script),
            input_path="/data/in.jsonl",
            output_schema="text",
        ),
        conversation=conversation,
    )

    assert observation.is_error
    assert observation.status == "Failed"
    assert observation.task_id is None
    assert observation.run_id is None
    assert observation.output_dir is None
    assert "boom" in observation.text
    assert ("uncertain" in observation.text) is (guarded and not resource_error)
    assert observation.failure_stage == ("resources" if resource_error else None)


def test_executor_missing_node_fails_before_upload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    executor = _make_executor(tmp_path)
    script = tmp_path / "pipeline.py"
    script.write_text("print('hi')")
    conversation = _make_conversation_with_llm(workspace_dir=tmp_path)
    conversation.id = "conv-1"
    stage_runtime = MagicMock()
    stage_script = MagicMock()
    monkeypatch.setattr(executor, "_stage_runtime_files", stage_runtime)
    monkeypatch.setattr(executor, "_stage_script", stage_script)
    client = MagicMock()
    client.studio.get_node_info.return_value = {}
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.submission.create_workflow_api_client",
        lambda **kwargs: client,
    )
    submit = MagicMock()
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.platform_submit.submit_workflow_task",
        submit,
    )

    observation = executor(
        DfSubmitPipelineAction(
            script_path=str(script),
            input_path="/data/in.jsonl",
            output_schema="text",
        ),
        conversation=conversation,
    )

    assert observation.is_error
    assert observation.failure_stage == "capability_preflight"
    assert observation.retryable is True
    assert observation.run_id is None
    stage_runtime.assert_not_called()
    stage_script.assert_not_called()
    submit.assert_not_called()
    assert not list((tmp_path / "tasks").glob("*.json"))


def test_stage_runtime_files_uses_revision_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    executor = _make_executor(tmp_path)
    uploads: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.platform_submit."
        "upload_local_file_to_pyromind",
        lambda *, local_path, target_dir, **kwargs: uploads.append(
            (Path(local_path).name, target_dir)
        ),
    )
    monkeypatch.setattr(executor, "_storage_file_names", lambda *args: set())

    executor._stage_runtime_files(
        "/agentTest/data_preparation/runtime-cache/runtime-sha",
        _make_conversation_with_llm(),
    )

    assert {name for name, _ in uploads} == set(RUNTIME_FILENAMES)
    assert {target for _, target in uploads} == {
        "/agentTest/data_preparation/runtime-cache/runtime-sha"
    }


def test_stage_runtime_files_reuses_complete_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    executor = _make_executor(tmp_path)
    upload = MagicMock()
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.platform_submit."
        "upload_local_file_to_pyromind",
        upload,
    )
    monkeypatch.setattr(
        executor, "_storage_file_names", lambda *args: set(RUNTIME_FILENAMES)
    )

    executor._stage_runtime_files(
        "/agentTest/data_preparation/runtime-cache/runtime-sha",
        _make_conversation_with_llm(),
    )

    upload.assert_not_called()


def _saved_prior_run(
    tmp_path: Path,
    *,
    conversation: Any,
    script: Path,
) -> DataPreparationTaskAssociation:
    llm_env = _build_llm_env(conversation, "text")
    association = DataPreparationTaskAssociation(
        task_id="task-prior",
        conversation_id="conv-1",
        run_id="11111111-1111-1111-1111-111111111111",
        output_dir=("/agentTest/data_preparation/11111111-1111-1111-1111-111111111111"),
        input_path="/data/in.jsonl",
        script_path=str(script),
        pipeline_fingerprint=_file_sha256(script),
        model_fingerprint=_model_fingerprint(llm_env),
        model_profile="text",
        output_schema="text",
    )
    DataPreparationTaskStore(tmp_path / "tasks").save(association)
    return association


def test_resume_changed_pipeline_requires_reuse_assessment(
    tmp_path: Path,
) -> None:
    executor = _make_executor(tmp_path)
    original = tmp_path / "original.py"
    original.write_text("print('old')")
    changed = tmp_path / "changed.py"
    changed.write_text("print('new')")
    conversation = _make_conversation_with_llm(workspace_dir=tmp_path)
    conversation.id = "conv-1"
    _saved_prior_run(tmp_path, conversation=conversation, script=original)

    observation = executor(
        DfSubmitPipelineAction(
            mode="resume",
            resume_run_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
            input_path="/data/in.jsonl",
            script_path=str(changed),
        ),
        conversation=conversation,
    )

    assert observation.is_error
    assert "Provide reuse_assessment" in observation.text


def test_strict_resume_reuses_legacy_absolute_script_path(
    monkeypatch,
    tmp_path: Path,
) -> None:
    executor = _make_executor(tmp_path)
    original = tmp_path / "original.py"
    original.write_text("print('old')")
    conversation = _make_conversation_with_llm(workspace_dir=tmp_path)
    conversation.id = "conv-1"
    prior = _saved_prior_run(tmp_path, conversation=conversation, script=original)
    stage_script = MagicMock()
    monkeypatch.setattr(executor, "_stage_script", stage_script)
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.submission.create_workflow_api_client",
        lambda **kwargs: object(),
    )
    response = MagicMock()
    response.task_id = "task-strict-resume"
    response.status = "Pending"
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.platform_submit.submit_workflow_task",
        lambda **kwargs: response,
    )

    observation = executor(
        DfSubmitPipelineAction(
            mode="resume",
            resume_run_id=uuid.UUID(prior.run_id),
            input_path=prior.input_path,
        ),
        conversation=conversation,
    )

    assert not observation.is_error
    stage_script.assert_not_called()
    saved = DataPreparationTaskStore(tmp_path / "tasks").get("task-strict-resume")
    assert saved is not None
    assert saved.script_path == str(original)


def test_compatible_resume_accepts_agent_assessment(
    monkeypatch,
    tmp_path: Path,
) -> None:
    executor = _make_executor(tmp_path)
    original = tmp_path / "original.py"
    original.write_text("print('old')")
    changed = tmp_path / "changed.py"
    changed.write_text("print('new')")
    conversation = _make_conversation_with_llm(workspace_dir=tmp_path)
    conversation.id = "conv-1"
    _saved_prior_run(tmp_path, conversation=conversation, script=original)

    staged: list[str] = []
    monkeypatch.setattr(
        executor,
        "_stage_runtime_files",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        executor,
        "_stage_script",
        lambda *args, **kwargs: staged.append(kwargs["frozen_script_name"]),
    )
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.submission.create_workflow_api_client",
        lambda **kwargs: object(),
    )
    response = MagicMock()
    response.task_id = "task-resume"
    response.status = "Pending"
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.platform_submit.submit_workflow_task",
        lambda **kwargs: response,
    )

    observation = executor(
        DfSubmitPipelineAction(
            mode="resume",
            resume_run_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
            input_path="/data/in.jsonl",
            script_path=str(changed),
            reuse_assessment=ReuseAssessment(
                changed_dimensions=["pipeline", "runtime"],
                change_summary="Only fixes the corrupt-image branch.",
                reason="Committed rows do not execute the changed branch.",
                verification_samples=["failed", "previous", "same-kind"],
                verification_result="passed",
            ),
        ),
        conversation=conversation,
    )

    assert not observation.is_error
    assert observation.resumed is True
    assert observation.execution_revision == 2
    assert staged == ["pipeline-r2.py"]
    saved = DataPreparationTaskStore(tmp_path / "tasks").get("task-resume")
    assert saved is not None
    assert saved.reuse_assessment is not None
    assert saved.reuse_assessment["decision"] == "compatible_resume"


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("direct_runner", [False, True])
@pytest.mark.parametrize(
    "profile,config,gateway",
    [
        ("text", None, None),
        (
            "text",
            LLMConfigOptions(
                source="Custom",
                endpoint="https://custom.example/v1",
                model="custom-model",
            ),
            None,
        ),
        (
            "vision",
            None,
            LabelingModelGateway(
                base_url="https://label.example/v1",
                model="label-model",
                api_key="label-test-key",
            ),
        ),
        ("none", None, None),
    ],
)
def test_new_full_run_uses_conversation_scoped_output_root(
    monkeypatch,
    tmp_path: Path,
    managed: bool,
    direct_runner: bool,
    profile: Literal["none", "text", "vision"],
    config: LLMConfigOptions | None,
    gateway: LabelingModelGateway | None,
) -> None:
    guarded = []
    params = (
        {
            "managed_run_id": "a8d15e82-1290-46ba-a264-be02242162a4",
            "submission_guard": lambda: guarded.append(True),
        }
        if managed
        else {}
    )
    executor = (
        create_pipeline_runner(**_pipeline_runner_params(tmp_path, **params))
        if direct_runner
        else _make_executor(tmp_path, from_tool=True, **params)
    )
    script = tmp_path / "public_data" / "data-preparation" / "pipeline.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('hi')")
    conversation = _make_conversation_with_llm(workspace_dir=tmp_path)
    conversation.id = "conv-1"

    monkeypatch.setattr(
        executor,
        "_stage_runtime_files",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        executor,
        "_stage_script",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.submission.create_workflow_api_client",
        lambda **kwargs: object(),
    )
    response = MagicMock()
    response.task_id = "task-new"
    response.status = "Pending"

    def submit(**kwargs):
        assert kwargs["retry_create"] is False
        assert guarded == ([True] if managed else [])
        workflow = kwargs["workflow"]
        kinds = {node["data"]["nodeType"]: node for node in workflow["nodes"]}
        command = kinds["CustomCommandCPUNode"]["data"]["config"]["command"]
        assert "sk-123" not in command and "label-test-key" not in command
        if profile == "none":
            assert set(kinds) == {"CustomCommandCPUNode"}
            assert workflow["edges"] == []
        else:
            assert set(kinds) == {
                "CustomCommandCPUNode",
                "LLMConfigBuilderNode",
                "AnythingToString",
            }
            assert len(workflow["edges"]) == 2
            assert {
                (
                    edge["source"],
                    edge["sourceHandle"],
                    edge["target"],
                    edge["targetHandle"],
                )
                for edge in workflow["edges"]
            } == {
                (
                    kinds["LLMConfigBuilderNode"]["id"],
                    "llm_config",
                    kinds["AnythingToString"]["id"],
                    "anything",
                ),
                (
                    kinds["AnythingToString"]["id"],
                    "string",
                    kinds["CustomCommandCPUNode"]["id"],
                    "param",
                ),
            }
            builder = kinds["LLMConfigBuilderNode"]["data"]["config"]
            assert "yaml.safe_load" in command and "runpy.run_path" in command
            if gateway is not None:
                assert builder == {
                    "source": "Custom",
                    "endpoint": "https://label.example/v1",
                    "model": "label-model",
                    "api_key": "label-test-key",
                }
            elif config is not None:
                assert builder == {
                    "source": "Custom",
                    "endpoint": "https://custom.example/v1",
                    "model": "custom-model",
                    "api_key": "sk-123",
                }
            else:
                assert builder == {
                    "source": "TokenPlan",
                    "endpoint": "http://my-llm/v1",
                    "model": "gpt-4o",
                    "api_key": "Auto-fill",
                }
        return response

    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.platform_submit.submit_workflow_task",
        submit,
    )

    observation = executor.run(
        DfSubmitPipelineAction(
            script_path="public_data/data-preparation/pipeline.py",
            input_path="/data/in.jsonl",
            output_schema="text",
            model_profile=profile,
            llm_config=config,
            labeling_gateway=gateway,
        ),
        conversation=conversation,
    )

    assert not observation.is_error
    assert observation.resumed is False
    assert observation.run_id is not None
    if managed:
        assert str(observation.run_id) == "a8d15e82-1290-46ba-a264-be02242162a4"
    assert "resumes execution automatically" in observation.text
    assert "continue remaining authorized work" in observation.text
    assert "Do not poll for progress" in observation.text
    assert "While the job runs" not in observation.text
    assert observation.output_dir is not None
    assert observation.output_dir == (
        f"/workspace/.pyromind-agent/conv-1/data_preparation/{observation.run_id}"
    )
    saved = DataPreparationTaskStore(tmp_path / "tasks").get("task-new")
    assert saved is not None
    assert saved.output_dir == observation.output_dir.removeprefix("/workspace")
    assert saved.script_path == "public_data/data-preparation/pipeline.py"
    assert conversation.state.active_long_tasks[0].model_dump() == {
        "task_id": "task-new",
        "kind": "data_preparation",
        "status": "Pending",
    }
    conversation.send_agent_message.assert_not_called()


@pytest.mark.parametrize("label_source", ["dataset", "collection", None])
def test_reusable_submission_freezes_real_steps_and_redacts_the_template(
    tmp_path, monkeypatch, label_source
):
    executor = _make_executor(tmp_path)
    workspace = tmp_path / "public_data"
    workspace.mkdir()
    for name in ("pipeline", "prepare", "export"):
        (workspace / f"{name}.py").write_text(f"# {name} script")
    (tmp_path / "runtime/verify_training_splits.py").write_text("# host verifier")
    conversation = _make_conversation_with_llm(workspace_dir=tmp_path)
    conversation.id = "conv-1"
    submit = MagicMock(return_value=MagicMock(task_id="11", status="Pending"))
    stage = MagicMock()
    monkeypatch.setattr(executor, "_stage_runtime_files", MagicMock())
    monkeypatch.setattr(executor, "_stage_script", stage)
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.submission.create_workflow_api_client",
        MagicMock(return_value=object()),
    )
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.platform_submit.submit_workflow_task",
        submit,
    )
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.platform_submit._build_llm_env",
        lambda *args: {
            "DF_API_URL": "https://example.test/inference",
            "DF_MODEL_NAME": "vision",
            "DF_API_KEY": "private-test-value",
        },
    )
    result = executor(
        DfSubmitPipelineAction(
            input_path="/workspace/source 2",
            prepare_script_path="public_data/prepare.py",
            script_path="public_data/pipeline.py",
            sft_export_script_path="public_data/export.py",
            fixed_validation_path="/workspace/fixed.jsonl",
            replay_of_task_id="10",
            batch_label_source=label_source,
        ),
        conversation=conversation,
    )
    assert not result.is_error
    receipt = submit.call_args.kwargs["dataset_recipe"]
    assert {a.role for a in receipt.assets} == {
        "prepare",
        "pipeline",
        "export",
        "verifier",
    }
    assert len(stage.call_args_list) == 4
    for asset in receipt.assets:
        assert asset.sha256 in asset.path and asset.sha256 in receipt.command_template
    assert receipt.source_path == "/workspace/source 2"
    assert receipt.fixed_validation_path == "/workspace/fixed.jsonl"
    assert receipt.replay_of_task_id == "10"
    assert receipt.batch_label_source == label_source
    assert receipt.uses_labeling_gateway
    assert ("batch_label_source" in receipt.model_dump()) == (label_source is not None)
    assert "private-test-value" not in receipt.model_dump_json()
    command = dataflow_command_node(submit.call_args.kwargs["workflow"])[1]["command"]
    assert "private-test-value" not in command and "'/workspace/source 2'" in command
    assert "yaml.safe_load" in command
    [builder] = [
        node
        for node in submit.call_args.kwargs["workflow"]["nodes"]
        if node["data"]["nodeType"] == "LLMConfigBuilderNode"
    ]
    assert builder["data"]["config"]["api_key"] == "Auto-fill"
    assert "Replay requires 1-5 manifest rows" in command
    rerender = receipt.command_template.format(
        source_batch="/workspace/next", output_uri="/workspace/results"
    )
    assert "/workspace/source 2" not in rerender
    assert "Replay requires 1-5 manifest rows" not in rerender
    for script in (command, rerender):
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_delegated_custom_llm_requires_the_sdk_submission_path(tmp_path, monkeypatch):
    executor = _make_executor(tmp_path)
    (tmp_path / "pipeline.py").write_text("print('pipeline')")
    conversation = _make_conversation_with_llm(workspace_dir=tmp_path)
    conversation.id = "conv-1"
    handler, stage, client = MagicMock(), MagicMock(), MagicMock()
    executor.submission_handler = handler
    monkeypatch.setattr(executor, "_stage_runtime_files", stage)
    monkeypatch.setattr(executor, "_stage_script", stage)
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.submission.create_workflow_api_client",
        client,
    )

    result = executor(
        DfSubmitPipelineAction(
            input_path="/workspace/source.jsonl",
            script_path="pipeline.py",
            llm_config=LLMConfigOptions(source="Custom"),
        ),
        conversation=conversation,
    )

    assert result.is_error and result.status == "Failed"
    assert "prepare_pipeline and submit_validated_workflow" in result.text
    handler.assert_not_called()
    stage.assert_not_called()
    client.assert_not_called()
    assert not list((tmp_path / "tasks").glob("*.json"))


def test_remote_workspace_submission_stages_pipeline_script(
    monkeypatch,
    tmp_path: Path,
    sandbox_workspace,
) -> None:
    """A sandbox submission stages the script before uploading it to Storage."""
    executor = _make_executor(tmp_path)
    script_dir = sandbox_workspace.workspace_dir / "public_data" / "data-preparation"
    script_dir.mkdir(parents=True)
    (script_dir / "pipeline.py").write_text("print('sandbox')")
    conversation = _make_conversation_with_llm()
    conversation.id = "conv-1"
    conversation.workspace = sandbox_workspace

    monkeypatch.setattr(
        executor,
        "_stage_runtime_files",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.submission.create_workflow_api_client",
        lambda **kwargs: object(),
    )
    response = MagicMock()
    response.task_id = "task-remote"
    response.status = "Pending"
    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.platform_submit.submit_workflow_task",
        lambda **kwargs: response,
    )
    uploaded: list[bytes] = []

    def _capture_upload(*, local_path: Path, **kwargs: Any) -> str:
        uploaded.append(Path(local_path).read_bytes())
        return "/.pyromind-agent/conv-1/data_preparation/pipeline.py"

    monkeypatch.setattr(
        "pyromind_common.tools.data_preparation.submission.upload_local_file_to_pyromind",
        _capture_upload,
    )

    observation = executor(
        DfSubmitPipelineAction(
            script_path="public_data/data-preparation/pipeline.py",
            input_path="/data/in.jsonl",
            output_schema="text",
        ),
        conversation=conversation,
    )

    assert not observation.is_error, observation.text
    assert uploaded == [b"print('sandbox')"]
    saved = DataPreparationTaskStore(tmp_path / "tasks").get("task-remote")
    assert saved is not None
    assert saved.script_path == "public_data/data-preparation/pipeline.py"


@pytest.mark.parametrize("from_storage", [False, True])
def test_submission_files_preserve_remote_source_path(
    tmp_path: Path, sandbox_workspace, from_storage: bool
) -> None:
    root = (
        sandbox_workspace.storage_dir
        if from_storage
        else sandbox_workspace.workspace_dir
    )
    script = root / "pipeline.py"
    script.write_text("print('sandbox')")
    conversation = _make_conversation_with_llm()
    conversation.workspace = sandbox_workspace
    files = _SubmissionFiles(conversation, staging=tmp_path / "staging")

    staged, display = files.resolve(str(script))

    assert staged.read_text() == "print('sandbox')"
    assert display == (str(script) if from_storage else "pipeline.py")


def test_pipeline_path_compatibility_is_normalized(tmp_path: Path) -> None:
    script = tmp_path / "public_data" / "data-preparation" / "pipeline.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('hi')")
    conversation = _make_conversation_with_llm(workspace_dir=tmp_path)
    conversation.id = "conversation-1"

    paths = [
        "public_data/data-preparation/pipeline.py",
        str(script),
        "/workspace/conversations/conversation-1/"
        "public_data/data-preparation/pipeline.py",
    ]

    files = _SubmissionFiles(conversation, staging=None)
    resolved = [_validate_pipeline(files, path) for path in paths]

    assert {local for local, _ in resolved} == {str(script)}
    assert {relative for _, relative in resolved} == {
        "public_data/data-preparation/pipeline.py"
    }


def test_pipeline_path_rejects_wrong_conversation_and_workspace_escape(
    tmp_path: Path,
) -> None:
    script = tmp_path / "pipeline.py"
    script.write_text("print('hi')")
    conversation = _make_conversation_with_llm(workspace_dir=tmp_path)
    conversation.id = "conversation-1"

    files = _SubmissionFiles(conversation, staging=None)
    with pytest.raises(ValueError, match="another conversation"):
        _validate_pipeline(
            files,
            "/workspace/conversations/conversation-2/pipeline.py",
        )
    with pytest.raises(ValueError, match="outside the conversation workspace"):
        _validate_pipeline(files, "../pipeline.py")
