import asyncio
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from harness_adapter import (
    artifact_snapshots as platform,
    workflow_submission as platform_submission,
)
from harness_adapter.pi_adapter.business_tool_host import (
    PyromindBusinessToolHost,
    ToolExecutionContext,
)
from harness_adapter.version_tools import (
    ProductVersionsAction,
    ProductVersionsTool,
    submission_bridge,
)
from pyromind_agent_server.external_task_registry import WorkflowExternalTaskRegistry
from pyromind_common.tools.pyromind_dataset.definition import StorageFileNotFoundError
from pyromind_common.tools.workflow.task_submission import (
    submit_workflow_task,
    workflow_submission_scope,
)
from pyromind_runtime.application.consolidation_evidence import (
    ConsolidationEvidence,
    ConsolidationStageEvidence,
    consolidation_definition_sha256,
    successful_dataset_recipe_runs,
)
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.pipeline_runs import PipelineRuns
from pyromind_runtime.application.versions import (
    Versions,
    VersionSnapshotError,
    snapshot_result,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.task_correlation import TaskCorrelation, TaskOrigin
from pyromind_runtime.domain.versions import (
    SaveVersion,
    SnapshotSource,
    VersionToolRequest,
)
from pyromind_runtime.domain.workflow_execution import DatasetRecipeReceipt
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore
from pyromind_runtime.ports.harness import SessionSpec

from .fake_adapter import FakeAdapter
from .test_workflow_execution import FakeSubmission


@pytest.fixture
async def version_runtime(tmp_path):
    service = Versions(
        SQLiteVersionStore(tmp_path / "versions.sqlite3"),
        FileArtifactSnapshots(tmp_path / "storage"),
    )
    submission = FakeSubmission()
    context = RequestContext(user_id="42")
    runtime = ConversationRuntime(
        tmp_path / "conversations",
        FakeAdapter(),
        workflow_submission=submission,
        versions=service,
    )
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="c",
            user_id="42",
            workspace_root=str(tmp_path / "conversations" / "c"),
        ),
        context,
    )
    yield runtime, submission, context
    await runtime.close()


async def test_version_reconciliation_does_not_request_a_plan_for_chat(
    version_runtime, monkeypatch
):
    runtime, _, context = version_runtime
    monkeypatch.setattr(runtime, "checkpoint_evaluations", MagicMock())
    lookup = AsyncMock(side_effect=PermissionError("preparation is not enabled"))
    monkeypatch.setattr(runtime, "get_project", lookup)
    assert await runtime.reconcile_versions("c", context)
    lookup.assert_not_awaited()


@pytest.fixture
def archived_runtime(version_runtime):
    runtime, _, _ = version_runtime
    runtime.versions.archive_runs = True
    return version_runtime


def archived_records(runtime, context):
    snapshots = runtime.versions.snapshots
    assert isinstance(snapshots, FileArtifactSnapshots)
    root = snapshots.path("/.pyromind-agent/c/lineage", context)
    return [json.loads(path.read_text()) for path in root.rglob("lineage.json")]


async def test_run_archives_are_disabled_by_default(version_runtime, monkeypatch):
    runtime, submission, context = version_runtime

    def unexpected_archive(*args):
        pytest.fail("disabled archives must not perform any work")

    monkeypatch.setattr(runtime.versions, "archive_run", unexpected_archive)
    await runtime.submit_versioned_workflow(
        "c", "call", submission.workflow, "workflow = 1", context
    )
    assert archived_records(runtime, context) == []
    assert submission.submissions == [(submission.workflow, "c")]


async def test_run_archives_capture_lineage_without_changing_execution(
    archived_runtime,
    tmp_path,
    monkeypatch,
):
    from pyromind_runtime.infrastructure.sql_database import create_database_engine
    from pyromind_runtime.infrastructure.sql_experiment_index import (
        SQLExperimentIndex,
        experiment_versions,
        metadata,
    )

    runtime, submission, context = archived_runtime
    engine = create_database_engine(f"sqlite:///{tmp_path / 'index.sqlite3'}")
    metadata.create_all(engine)
    monkeypatch.setattr(runtime, "_experiment_index", SQLExperimentIndex(engine))
    context = replace(context, cookie="private-cookie", authorization="private-auth")
    await runtime.submit_versioned_workflow(
        "c", "call", submission.workflow, "workflow = 1", context
    )
    initial = archived_records(runtime, context)
    assert len(initial) == 1
    assert initial[0]["execution"]["task_id"] == "task-123"
    assert initial[0]["execution"]["submission_status"] == "submitted"
    assert initial[0]["execution"]["task_status"] == "pending"
    assert any(
        document["text"] == "workflow = 1"
        for document in initial[0]["documents"].values()
    )
    await runtime.reconcile_versions("c", context)
    assert archived_records(runtime, context) == initial

    snapshots = runtime.versions.snapshots
    assert isinstance(snapshots, FileArtifactSnapshots)
    model = snapshots.path("/models/checkpoint-10", context)
    model.mkdir(parents=True)
    completion = {
        "artifacts": [
            {
                "kind": "model",
                "logical_key": "checkpoint",
                "source": {"storage_ref": "/models/checkpoint-10"},
            }
        ]
    }
    await runtime.deliver_external_task_status(
        "c",
        task_id="task-123",
        status="succeeded",
        completion_result=completion,
        auto_run=False,
    )
    await runtime.reconcile_versions("c", context)
    records = archived_records(runtime, context)
    finished = next(
        row for row in records if row["execution"]["task_status"] == "succeeded"
    )
    output = next(v for v in finished["artifacts"] if v["producer_run_id"])
    assert output["state"] == "reference_only"
    assert output["manifest"]["storage_ref"] == "/models/checkpoint-10"
    assert output["manifest"]["parents"]
    assert finished["input_snapshot_guarantee"] == "per_artifact_state_only"
    assert "source" not in output["manifest"]
    text = json.dumps(records)
    assert "private-cookie" not in text and "private-auth" not in text
    await runtime.deliver_external_task_status(
        "c", task_id="task-123", status="succeeded", auto_run=False
    )
    await runtime.reconcile_versions("c", context)
    assert archived_records(runtime, context) == records
    assert submission.submissions == [(submission.workflow, "c")]
    project = runtime.versions.store.bound_project("c")
    assert len(runtime.versions.store.list_runs(project.id)) == 1
    assert len(runtime.versions.store.list_versions(project.id)) == 3
    exports = list(
        snapshots.path(
            "/.pyromind-agent/c/projects/" + project.id + "/experiments/v1",
            context,
        ).rglob("experiment.json")
    )
    completed = [
        json.loads(path.read_text())
        for path in exports
        if json.loads(path.read_text())["execution"]["status"] == "succeeded"
    ]
    assert len(completed) == 1
    assert completed[0]["outputs"][0]["state"] == "reference_only"
    assert completed[0]["execution"]["archive_ref"]
    assert len(completed[0]["outputs"]) == 1
    initial_exports = set(exports)
    await runtime.reconcile_versions("c", context)
    assert set(exports[0].parents[2].rglob("experiment.json")) == initial_exports
    try:
        with engine.connect() as conn:
            indexed = conn.execute(experiment_versions.select()).one()
        assert indexed.status == "succeeded"
        assert indexed.document == completed[0]
        assert indexed.archive_ref.endswith("/content/experiment.json")
    finally:
        engine.dispose()


async def test_experiment_archives_share_iteration_directory_on_retry(archived_runtime):
    runtime, submission, context = archived_runtime
    await runtime.submit_versioned_workflow(
        "c", "first", submission.workflow, "workflow = 1", context
    )
    await runtime.deliver_external_task_status(
        "c", task_id="task-123", status="failed", auto_run=False
    )
    await runtime.submit_versioned_workflow(
        "c", "retry", submission.workflow, "workflow = 2", context
    )
    versions = runtime.versions
    project = versions.store.bound_project("c")
    snapshots = versions.snapshots
    root = snapshots.path(
        "/.pyromind-agent/c/projects/" + project.id + "/experiments", context
    )
    assert not (root / "v2").exists()
    attempts = [
        json.loads(path.read_text())["attempts"]
        for path in (root / "v1").rglob("experiment.json")
    ]
    assert any(
        [(item["task_id"], item["status"]) for item in archive]
        == [("task-123", "failed"), ("task-124", "pending")]
        and all(item["archive_ref"] for item in archive)
        for archive in attempts
    )

    await runtime.version_call(
        "c",
        VersionToolRequest(
            action="new_iteration",
            arguments={
                "goal": "Improve training data",
                "expected_revision": project.revision,
            },
        ),
        "next",
        context,
    )
    await runtime.submit_versioned_workflow(
        "c", "next", submission.workflow, "workflow = 3", context
    )
    assert list((root / "v2").rglob("experiment.json"))


@pytest.mark.parametrize("entry", ["direct", "native"])
async def test_run_archive_failure_recovers_without_resubmitting(
    archived_runtime, monkeypatch, entry
):
    runtime, submission, context = archived_runtime
    snapshots = runtime.versions.snapshots
    original = snapshots.save

    def unavailable(source, target, context):
        if source.filename == "lineage.json":
            raise OSError("archive transport unavailable")
        return original(source, target, context)

    monkeypatch.setattr(snapshots, "save", unavailable)
    if entry == "direct":
        result = await runtime.submit_versioned_workflow(
            "c", "call", submission.workflow, "workflow = 1", context
        )
    else:
        result = await runtime.prepare_workflow_execution(
            "c", "/workspace/workflow.py", context, request_id="call"
        )
    assert result["task_id"] == "task-123"
    assert archived_records(runtime, context) == []
    monkeypatch.setattr(snapshots, "save", original)
    await runtime.reconcile_versions("c", context)
    assert len(archived_records(runtime, context)) == 1
    assert len(submission.submissions) == 1


async def test_run_archives_include_persisted_pipeline_result(archived_runtime):
    runtime, submission, context = archived_runtime
    snapshots = runtime.versions.snapshots
    assert isinstance(snapshots, FileArtifactSnapshots)
    for reference in ("/data.jsonl", "/model"):
        path = snapshots.path(reference, context)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source")
    store = runtime._store("c")
    pipelines = PipelineRuns(
        "c",
        store,
        WorkflowExternalTaskRegistry(runtime.conversation_root),
        runtime.versions,
        context,
    )
    run = pipelines.reserve(
        {
            "input_path": "/data.jsonl",
            "inference": {"model_path": "/model"},
            "dataset_config": {},
            "evaluation_config": {},
        },
        None,
    )
    pipelines.prepare_execution(run["run_id"], {}, "# frozen DSL", "# frozen worker")
    pipelines.finish_submission(
        run["run_id"], run["revision"], "task-pipeline", "submitted"
    )
    stored = store.load_pipeline_runs()[run["run_id"]]
    result = {"selected_step": 10, "meets_target": False}
    store.save_pipeline_run(
        stored.model_copy(update={"result": result, "revision": stored.revision + 1}),
        expected_revision=stored.revision,
    )
    await runtime.reconcile_versions("c", context)
    records = archived_records(runtime, context)
    assert len(records) == 1
    assert records[0]["run"]["source"]["kind"] == "pipeline"
    assert records[0]["execution"]["task_id"] == "task-pipeline"
    assert records[0]["execution"]["result"] == result
    assert any(
        document["text"] == "# frozen worker"
        for document in records[0]["documents"].values()
    )
    assert submission.submissions == []


@pytest.mark.parametrize("entry", ["direct", "native"])
async def test_run_archives_record_uncertain_without_retrying(
    archived_runtime, monkeypatch, entry
):
    runtime, submission, context = archived_runtime
    attempts = []

    async def lost_reply(*args, **kwargs):
        attempts.append(args)
        raise TimeoutError("platform response lost")

    monkeypatch.setattr(submission, "submit", lost_reply)
    for _ in range(2):
        if entry == "direct":
            with pytest.raises(ValueError, match="uncertain"):
                await runtime.submit_versioned_workflow(
                    "c", "call", submission.workflow, "workflow = 1", context
                )
        else:
            result = await runtime.prepare_workflow_execution(
                "c", "/workspace/workflow.py", context, request_id="call"
            )
            assert result["status"] == "uncertain"
    records = archived_records(runtime, context)
    assert len(records) == 1
    assert records[0]["execution"]["submission_status"] == "uncertain"
    assert records[0]["execution"]["task_id"] is None
    assert len(attempts) == 1


@pytest.mark.parametrize(
    "context",
    [
        RequestContext(user_id="other"),
        RequestContext(user_id="42", profile_id="other"),
    ],
)
async def test_run_archives_preserve_authorization(archived_runtime, context):
    runtime, submission, authorized = archived_runtime
    await runtime.submit_versioned_workflow(
        "c", "call", submission.workflow, None, authorized
    )
    initial = archived_records(runtime, authorized)
    with pytest.raises(PermissionError):
        await runtime.reconcile_versions("c", context)
    assert archived_records(runtime, authorized) == initial


async def test_run_archives_recover_after_offline_completion(archived_runtime):
    runtime, submission, context = archived_runtime
    await runtime.submit_versioned_workflow(
        "c", "call", submission.workflow, "workflow = 1", context
    )
    await runtime.close()
    restored = ConversationRuntime(
        runtime.conversation_root,
        FakeAdapter(),
        workflow_submission=submission,
        versions=runtime.versions,
    )
    try:
        await restored.deliver_external_task_status(
            "c", task_id="task-123", status="succeeded", auto_run=False
        )
        assert len(archived_records(restored, context)) == 1
        await restored.recover_version_metadata()
        assert len(archived_records(restored, context)) == 1
        await restored.reconcile_versions("c", context)
        records = archived_records(restored, context)
        assert len(records) == 2
        assert any(row["execution"]["task_status"] == "succeeded" for row in records)
        assert len(submission.submissions) == 1
    finally:
        await restored.close()


async def test_direct_tool_submission_is_durable_and_idempotent(version_runtime):
    runtime, submission, context = version_runtime
    result = await runtime.submit_versioned_workflow(
        "c", "call-1", submission.workflow, "workflow = 1", context
    )
    assert result["task_id"] == "task-123"
    assert (
        await runtime.submit_versioned_workflow(
            "c", "call-1", submission.workflow, "workflow = 1", context
        )
        == result
    )
    assert len(submission.submissions) == 1
    project = runtime.versions.store.bound_project("c")
    records = runtime.versions.store.list_runs(project.id)
    assert len(records) == 1 and records[0].source.task_id == "task-123"
    with pytest.raises(ValueError, match="different execution"):
        await runtime.submit_versioned_workflow(
            "c", "call-1", {"name": "changed"}, None, context
        )


@pytest.mark.parametrize(
    "error", ["WORKFLOW_RESOURCES_INSUFFICIENT", "RESOURCE_CHECK_FAILED"]
)
async def test_versioned_submission_checks_resources_before_freezing(
    version_runtime, monkeypatch, error
):
    runtime, submission, context = version_runtime
    checked = []

    async def reject(workflow, ctx):
        checked.append(workflow)
        raise ValueError(error)

    monkeypatch.setattr(submission, "validate_resources", reject)
    with pytest.raises(ValueError, match=error):
        await runtime.submit_versioned_workflow(
            "c", "admission", submission.workflow, None, context
        )
    project = runtime.versions.store.bound_project("c")
    assert runtime.versions.store.list_runs(project.id) == []
    assert not runtime._store("c").load_workflow_execution_requests()
    assert submission.submissions == []
    assert len(checked) == 1

    async def allow(workflow, ctx):
        checked.append(workflow)

    monkeypatch.setattr(submission, "validate_resources", allow)
    retry = {**submission.workflow, "id": "reconverted"}
    result = await runtime.submit_versioned_workflow(
        "c", "admission", retry, None, context
    )
    assert result["task_id"] == "task-123"
    assert submission.submissions[0][0] == checked[-1]
    assert len(checked) == 2
    assert (
        await runtime.submit_versioned_workflow("c", "admission", retry, None, context)
        == result
    )
    assert len(checked) == 2 and len(submission.submissions) == 1


async def test_delegated_submission_checks_once_before_receipt(
    version_runtime, monkeypatch
):
    runtime, submission, context = version_runtime
    client = MagicMock()
    client.studio.create.return_value.task_id = "platform-task"
    client.studio.create.return_value.status = "Pending"
    port = platform_submission.PlatformWorkflowSubmission()
    checked = []

    async def admit(workflow, ctx):
        assert not runtime._store("c").load_workflow_execution_requests()
        checked.append(workflow)

    monkeypatch.setattr(port, "validate_resources", admit)
    monkeypatch.setattr(
        platform_submission, "create_workflow_api_client", lambda **kwargs: client
    )
    runtime._workflow_submission = port

    def duplicate_check(workflow):
        pytest.fail("版本化提交由 Runtime 检查，不应在写回执后再次检查")

    bridge = submission_bridge(
        runtime.submit_versioned_workflow,
        "c",
        lambda: "delegated",
        context,
        asyncio.get_running_loop(),
    )
    with workflow_submission_scope(TaskOrigin(), resource_validator=duplicate_check):
        response = await asyncio.to_thread(
            submit_workflow_task,
            client=client,
            workflow=submission.workflow,
            name="admitted",
            conversation_id="c",
            submission_handler=bridge,
        )
    assert response.task_id == "platform-task"
    assert len(checked) == 1
    assert client.studio.create.call_count == 1
    correlation = TaskCorrelation(conversation_id="c", task_kind="workflow_run")
    assert client.studio.create.call_args.args[0].workflow == {
        **checked[0],
        "execution_argos": [{"out_id": correlation.to_out_id()}],
    }


async def test_dataset_receipt_is_available_for_consolidation_after_callback(
    version_runtime,
    monkeypatch,
):
    runtime, submission, context = version_runtime
    submit = AsyncMock(return_value="123")
    monkeypatch.setattr(submission, "submit", submit)
    correlation = TaskCorrelation(conversation_id="c", task_kind="data_preparation")
    recipe = DatasetRecipeReceipt(
        source_path="/workspace/batch.jsonl",
        output_directory="/workspace/output",
        command_template="{source_batch} {output_uri}",
        assets=(),
        uses_labeling_gateway=False,
    )
    await runtime.submit_versioned_workflow(
        "c",
        "dataset",
        submission.workflow,
        None,
        context,
        correlation=correlation,
        dataset_recipe=recipe,
    )
    store = runtime._store("c")
    saved = store.load_workflow_execution_requests()["tool:dataset"]
    assert saved.dataset_recipe == recipe and saved.task_id == "123"
    assert store.load_snapshot().external_tasks[0].output_dir == recipe.output_directory
    stage = ConsolidationStageEvidence(
        task_id=saved.task_id,
        source="workflow_execution_request",
        definition_sha256=consolidation_definition_sha256(saved.workflow),
        revision=saved.revision,
    )
    evidence = ConsolidationEvidence(
        conversation_id="c", dataset=stage, train=stage, eval=stage
    )
    assert successful_dataset_recipe_runs(store, evidence) == []
    await runtime.deliver_external_task_status(
        "c",
        task_id=saved.task_id,
        status="succeeded",
        auto_run=False,
        correlation=correlation,
    )
    assert successful_dataset_recipe_runs(store, evidence) == [saved]
    with pytest.raises(ValueError, match="successful Dataset"):
        await runtime.submit_versioned_workflow(
            "c",
            "replay",
            submission.workflow,
            None,
            context,
            correlation=correlation,
            dataset_recipe=recipe.model_copy(update={"replay_of_task_id": "999"}),
        )
    submit.assert_awaited_once()


async def test_graph_submission_registers_the_await_owner_immediately(
    version_runtime,
):
    runtime, submission, context = version_runtime
    await runtime.submit_versioned_workflow(
        "c",
        "graph-call",
        submission.workflow,
        None,
        context,
        "graph-run-1",
    )

    task = next(
        task
        for task in runtime._store("c").load_snapshot().external_tasks
        if task.task_id == "task-123"
    )
    assert task.kind == "graph_await"
    assert task.graph_run_id == "graph-run-1"
    assert task.run_id == "graph-run-1"


async def test_uncertain_submission_never_auto_retries(version_runtime, monkeypatch):
    runtime, _, context = version_runtime
    calls = []

    async def timeout(*args, **kwargs):
        calls.append(args)
        raise TimeoutError("platform may have accepted it: private-submission-key")

    monkeypatch.setattr(runtime._workflow_submission, "submit", timeout)
    with pytest.raises(ValueError, match="uncertain.*TimeoutError"):
        await runtime.submit_versioned_workflow(
            "c", "same-call", {"name": "train"}, None, context
        )
    with pytest.raises(ValueError, match="uncertain"):
        await runtime.submit_versioned_workflow(
            "c", "same-call", {"name": "train"}, None, context
        )
    assert len(calls) == 1
    request = runtime._store("c").load_workflow_execution_requests()["tool:same-call"]
    assert request.error == "TimeoutError"
    for path in runtime.conversation_root.rglob("*"):
        if path.is_file():
            assert b"private-submission-key" not in path.read_bytes()


async def test_callback_snapshot_failure_replay_recovers_once(
    version_runtime, monkeypatch
):
    runtime, submission, context = version_runtime
    await runtime.submit_versioned_workflow(
        "c", "call-1", submission.workflow, None, context
    )
    snapshots = runtime.versions.snapshots
    original = snapshots.save

    def fail(*args):
        raise OSError("temporarily unavailable")

    monkeypatch.setattr(snapshots, "save", fail)
    completion = {
        "artifacts": [
            {
                "kind": "report",
                "logical_key": "report",
                "source": {"text": "result", "filename": "report.txt"},
            }
        ]
    }
    await runtime.deliver_external_task_status(
        "c",
        task_id="task-123",
        status="succeeded",
        completion_result=completion,
        auto_run=False,
    )
    project = runtime.versions.store.bound_project("c")
    outputs = [
        v for v in runtime.versions.store.list_versions(project.id) if v.producer_run_id
    ]
    assert len(outputs) == 1 and outputs[0].state == "failed"
    monkeypatch.setattr(snapshots, "save", original)
    await runtime.deliver_external_task_status(
        "c",
        task_id="task-123",
        status="succeeded",
        completion_result=completion,
        auto_run=False,
    )
    outputs = [
        v for v in runtime.versions.store.list_versions(project.id) if v.producer_run_id
    ]
    assert len(outputs) == 1 and outputs[0].state == "ready"
    assert len(submission.submissions) == 1


async def test_reconcile_links_task_after_metadata_write_failure(
    version_runtime, monkeypatch
):
    runtime, submission, context = version_runtime
    link = runtime.versions.store.link_task

    def fail(*args):
        raise OSError("sqlite unavailable")

    monkeypatch.setattr(runtime.versions.store, "link_task", fail)
    await runtime.submit_versioned_workflow(
        "c", "call-1", submission.workflow, None, context
    )
    project = runtime.versions.store.bound_project("c")
    assert runtime.versions.store.list_runs(project.id)[0].source.task_id is None
    monkeypatch.setattr(runtime.versions.store, "link_task", link)
    await runtime.reconcile_versions("c", context)
    assert runtime.versions.store.list_runs(project.id)[0].source.task_id == "task-123"
    assert len(submission.submissions) == 1


async def test_tool_entry_points_share_runtime_semantics(version_runtime, tmp_path):
    runtime, _, context = version_runtime
    host = PyromindBusinessToolHost(
        skill_roots=[],
        skills_directory=Path(__file__).resolve().parents[2] / ".agents" / "skills",
    )
    host.version_call = runtime.version_call
    spec = next(item for item in host.specs() if item["name"] == "product_versions")
    assert "input_schema" in spec
    tool_context = ToolExecutionContext(
        conversation_id="c",
        workspace_root=tmp_path,
        request_context=context,
        model_configuration={},
    )
    args = {
        "action": "save",
        "command_id": "save",
        "arguments": {
            "kind": "code",
            "logical_key": "script",
            "source": {"text": "print(1)"},
        },
    }
    saved = await host.execute("product_versions", args, tool_context)
    assert saved["details"]["state"] == "ready"
    assert {"version.snapshot_commit", "version.publish"} <= saved["details"][
        "timings_ms"
    ].keys()
    assert "timings_ms" not in saved["content"][0]["text"]
    tool = ProductVersionsTool.create(
        callback=runtime.version_call,
        scope="c",
        context=context,
        loop=asyncio.get_running_loop(),
    )[0]
    assert "set_iteration_plan" in tool.description
    assert "revise_current_round=true" in tool.description
    result = await asyncio.to_thread(tool, ProductVersionsAction.model_validate(args))
    assert not result.is_error
    project = runtime.versions.store.bound_project("c")
    assert len(runtime.versions.store.list_versions(project.id)) == 1
    with pytest.raises(PermissionError):
        await runtime.version_call(
            "c",
            VersionToolRequest(action="list"),
            "read",
            RequestContext(user_id="other"),
        )


async def test_native_submission_bridge_returns_platform_response(version_runtime):
    runtime, submission, context = version_runtime
    handler = submission_bridge(
        runtime.submit_versioned_workflow,
        "c",
        lambda: "native-action",
        context,
        asyncio.get_running_loop(),
    )
    result = await asyncio.to_thread(handler, submission.workflow, "sft", "code")
    assert result.task_id == "task-123"


@pytest.mark.parametrize("prefix", ["", "/workspace"])
def test_platform_snapshot_upload_and_resume_use_original_bytes(
    tmp_path, monkeypatch, prefix
):
    source_ref = (
        "/.pyromind-agent/2c34bb58279f442d99f216bcb7436442/public_data/"
        "data-preparation/runs/a7d6b403-f589-40ce-864b-c24f8111978a/"
        "recipe-assets/"
        "2f298769b2d4a68c346af884b777c655e03dfa97406e6c077b94b6a9e6566b4a/"
        "prepare.py"
    )
    source = SnapshotSource(storage_ref=prefix + source_ref)
    target = prefix + "/.pyromind-agent/c/versions/v"
    objects = {source_ref: b"original"}
    downloads = []
    interrupted = True

    def download(**kwargs):
        path = kwargs["storage_path"]
        downloads.append(path)
        return objects[path]

    def upload(**kwargs):
        nonlocal interrupted
        if interrupted:
            interrupted = False
            raise OSError("upload interrupted")
        path = str(Path(kwargs["target_dir"]) / kwargs["local_path"].name)
        objects[path] = kwargs["local_path"].read_bytes()
        return path

    monkeypatch.setattr(platform, "download_file_from_pyromind", download)
    monkeypatch.setattr(platform, "upload_local_file_to_pyromind", upload)
    snapshots = platform.PlatformArtifactSnapshots(tmp_path)
    context = RequestContext(user_id="42")
    with pytest.raises(OSError, match="upload interrupted"):
        snapshots.save(source, target, context)
    receipt = snapshots.staging.path(target + "/manifest.json", context)
    assert receipt.is_file()
    objects[source_ref] = b"changed"
    replay = platform.PlatformArtifactSnapshots(tmp_path).save(source, target, context)
    assert replay.model_dump_json() == receipt.read_text()
    assert downloads.count(source_ref) == 1
    assert replay.storage_ref == target + "/content/prepare.py"
    downloads.clear()
    assert snapshots.read_text(replay, context) == "original"
    content_ref = "/.pyromind-agent/c/versions/v/content/prepare.py"
    assert len(downloads) == 2 and downloads.count(content_ref) == 1
    objects[content_ref] = b"tampered"
    with pytest.raises(ValueError, match="digest changed"):
        snapshots.verify(replay, context)
    with pytest.raises(ValueError, match="digest changed"):
        snapshots.read_text(replay, context)


@pytest.mark.parametrize("prefix", ["", "/workspace"])
def test_platform_reference_verification_preserves_stored_reference(
    tmp_path, monkeypatch, prefix
):
    def names(**kwargs):
        assert kwargs["directory"] == "/datasets"
        assert kwargs["search"] == "train.jsonl"
        return ["train.jsonl"]

    monkeypatch.setattr(platform, "storage_file_names", names)
    snapshots = platform.PlatformArtifactSnapshots(tmp_path)
    context = RequestContext(user_id="42")
    reference = prefix + "/datasets/train.jsonl"
    result = snapshots.save(
        SnapshotSource(storage_ref=reference, reference_only=True), "/unused", context
    )
    snapshots.verify_reference(result.storage_ref, context)
    assert result.storage_ref == reference


@pytest.mark.parametrize("status_code", [401, 403, 503])
def test_platform_snapshot_read_preserves_storage_failure_kind(
    tmp_path, monkeypatch, status_code
):
    snapshots = platform.PlatformArtifactSnapshots(tmp_path)
    context = RequestContext(user_id="42")
    result = snapshots.staging.save(
        SnapshotSource(text="<p>evidence</p>", filename="case.html"),
        "/.pyromind-agent/c/review-evidence/test",
        context,
    )

    def unavailable(*args, **kwargs):
        raise platform.StorageReadError("http", status_code=status_code)

    monkeypatch.setattr(snapshots, "_download", unavailable)
    error = PermissionError if status_code in {401, 403} else OSError
    with pytest.raises(error):
        snapshots.read_text(result, context)


@pytest.mark.parametrize("prefix", ["", "/workspace"])
def test_platform_dataset_sizes_group_files_and_stat_missing_entries(
    tmp_path, monkeypatch, prefix
):
    calls = []

    def post(url, *, headers, json, timeout):
        calls.append((url.rsplit("/", 1)[-1], json["path"]))
        assert headers["cookie"] == "fixture-cookie"
        assert timeout == 2
        data = (
            {
                "list": [
                    {"name": "train.jsonl", "size": 123},
                    {"name": "unused", "size": 99},
                ]
            }
            if url.endswith("/file_list")
            else {"size": "456", "is_dir": False}
        )
        return platform.httpx.Response(
            200,
            json={"success": True, "data": data},
            request=platform.httpx.Request("POST", url),
        )

    monkeypatch.setattr(platform.httpx, "post", post)
    snapshots = platform.PlatformArtifactSnapshots(tmp_path)
    context = RequestContext(user_id="owner", cookie="fixture-cookie")
    references = (prefix + "/data/train.jsonl", prefix + "/data/val.jsonl")
    assert snapshots.file_sizes(references, context) == {
        references[0]: 123,
        references[1]: 456,
    }
    assert calls == [("file_list", "/data"), ("get_file_metadata", "/data/val.jsonl")]


def test_version_code_respects_architecture_boundaries():
    import ast

    root = Path(__file__).resolve().parents[2]
    for relative in (
        "pyromind-runtime/pyromind_runtime/application/versions.py",
        "pyromind-runtime/pyromind_runtime/application/reward_reviews.py",
        "pyromind-runtime/pyromind_runtime/domain/versions.py",
        "pyromind-runtime/pyromind_runtime/domain/user_input.py",
        "pyromind-runtime/pyromind_runtime/ports/versions.py",
        "pyromind-runtime/pyromind_runtime/infrastructure/sqlite_version_store.py",
    ):
        tree = ast.parse((root / relative).read_text())
        imports = [
            node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        ]
        assert not any(
            name
            and name.split(".")[0]
            in {"openhands", "harness_adapter", "fastapi", "pyromind_agent_server"}
            for name in imports
        )
        if "/application/" in relative:
            assert not any(name and ".infrastructure" in name for name in imports)


async def test_direct_submission_checks_snapshot_before_platform_submit(
    version_runtime, monkeypatch
):
    runtime, submission, context = version_runtime
    prepare_run = runtime.versions.prepare_run

    def tampered_run(*args, **kwargs):
        run = prepare_run(*args, **kwargs)
        project = runtime.versions.store.bound_project("c")
        version = runtime.versions.store.list_versions(project.id)[0]
        runtime.versions.snapshots.path(
            version.manifest.storage_ref, context
        ).write_text("tampered")
        return run

    monkeypatch.setattr(runtime.versions, "prepare_run", tampered_run)
    with pytest.raises(ValueError, match="digest changed"):
        await runtime.prepare_workflow_execution(
            "c", "/workspace/project/workflow.py", context, request_id="request"
        )
    assert submission.submissions == []


@pytest.mark.parametrize(
    ("model_source", "planned"),
    [
        ("storage", False),
        ("clone", False),
        ("download", False),
        ("storage", True),
    ],
)
def test_pipeline_execution_uses_frozen_script_and_config(
    tmp_path, model_source, planned
):
    root = tmp_path / "c"
    root.mkdir()
    product = FileProductStore(root)
    product.create(
        ConversationSnapshot(conversation_id="c", capabilities=HarnessCapabilities()),
        user_id="42",
    )
    service = Versions(
        SQLiteVersionStore(tmp_path / "versions.sqlite3"),
        FileArtifactSnapshots(tmp_path / "storage"),
    )
    context = RequestContext(
        user_id="42", plan_task_id="evaluate-model" if planned else None
    )
    assert isinstance(service.snapshots, FileArtifactSnapshots)
    for reference in ("/data.jsonl", "/model", "/trained/merged"):
        path = service.snapshots.path(reference, context)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source")
    runs = PipelineRuns(
        "c", product, WorkflowExternalTaskRegistry(tmp_path), service, context
    )
    project = service.project("c", context)
    assert project is not None
    selected = service.store.reserve_version(
        project,
        "selected-model",
        SaveVersion(
            kind="model",
            logical_key="model",
            source=SnapshotSource(storage_ref="/model"),
        ),
    )
    selected = service.finish(selected, context)
    service.store.select(
        project.id,
        "model",
        selected.id,
        "select-model",
        "previous model",
        project.revision,
    )
    reference = "/model" if model_source == "storage" else "Unlisted/Model"
    if planned:
        reference = "/trained/merged"
    definition = {
        "input_path": "/data.jsonl",
        "inference": {"model_path": reference},
        "dataset_config": {"field": "prompt"},
        "evaluation_config": {"rubrics": [], "model_source": {"type": model_source}},
    }
    run = runs.reserve(definition, None)
    directory = run["output_dir"]
    workflow = {
        "command": (
            f"python3 /workspace{directory}/evaluate_inference.py "
            f"--dataset-config /workspace{directory}/dataset_config.json"
        )
    }
    effective, effective_dsl = runs.prepare_execution(
        run["run_id"], workflow, workflow["command"], "print('frozen')"
    )
    assert directory not in effective["command"]
    assert "/versions/" in effective["command"]
    assert effective_dsl == effective["command"]
    assert runs.prepare_execution(
        run["run_id"], workflow, workflow["command"], "print('frozen')"
    ) == (effective, effective_dsl)
    project = service.store.bound_project("c")
    assert project is not None
    record = service.store.list_runs(project.id)[0]
    assert "runtime_script" in record.spec.inputs
    saved = record.spec.parameters["definition"]
    assert isinstance(saved, dict)
    saved_definition = saved["definition"]
    assert isinstance(saved_definition, dict)
    saved_inference = saved_definition["inference"]
    assert isinstance(saved_inference, dict)
    assert saved_inference["model_path"] == (
        selected.manifest.storage_ref
        if model_source == "storage" and not planned
        else reference
    )
    assert ("input.inference.model_path" in record.spec.inputs) == (
        model_source == "storage"
    )
    runs.finish_submission(run["run_id"], run["revision"], "task", "submitted")
    assert service.store.list_runs(project.id)[0].source.task_id == "task"


async def test_successful_retry_delivers_checkpoint_and_local_scores_to_v1(
    archived_runtime, monkeypatch
):
    from .test_evaluation_cases import FakeStorage

    runtime, submission, context = archived_runtime
    for request, task, status in [
        ("first", "task-123", "failed"),
        ("retry", "task-124", "succeeded"),
    ]:
        await runtime.submit_versioned_workflow(
            "c", request, submission.workflow, None, context
        )
        await runtime.deliver_external_task_status(
            "c", task_id=task, status=status, auto_run=False
        )
    checkpoint = "/models/retry/policy/export"
    runtime.versions.snapshots.path(checkpoint, context).mkdir(parents=True)
    nodes = [
        {
            "training_node_id": "train",
            "output_path": "/models/retry",
            "checkpoints": [
                {"step": 3, "kind": "lora", "path": checkpoint, "complete": True}
            ],
            "evaluations": [
                {
                    "step": 3,
                    "path": "/models/retry/eval_step_3.jsonl",
                    "sha256": "a" * 64,
                    "rows": 2,
                }
            ],
        }
    ]
    assert await runtime.record_training_artifacts("c", "task-123", nodes, context) == 0
    with pytest.raises(PermissionError):
        await runtime.record_training_artifacts(
            "c", "task-124", nodes, replace(context, profile_id="other")
        )
    outside = {**nodes[0], "output_path": "/models/other"}
    with pytest.raises(ValueError, match="training output"):
        await runtime.record_training_artifacts("c", "task-124", [outside], context)
    for _ in range(2):
        assert (
            await runtime.record_training_artifacts("c", "task-124", nodes, context)
            == 1
        )

    directory = "/.pyromind-agent/c/public_data"
    report = directory + "/eval/report.md"
    result = {
        "schema_version": 1,
        "task_id": "task-124",
        "training_node_id": "train",
        "dataset_role": "validation",
        "dataset_sha256": "b" * 64,
        "scoring_sha256": "c" * 64,
        "report_path": report,
        "selected_step": 3,
        "steps": [
            {
                "step": 3,
                "checkpoint_path": checkpoint,
                "prediction_sha256": "a" * 64,
                "metrics": {"accuracy": 0.0},
            }
        ],
    }
    names = {
        "eval_result-ok.json",
        "eval_result-invalid.json",
        "eval_result-wrong.json",
    }
    storage = FakeStorage(
        {
            report: b"# Report",
            directory + "/eval_result-ok.json": json.dumps(result).encode(),
            directory + "/eval_result-invalid.json": json.dumps(
                {**result, "selected_step": 99}
            ).encode(),
            directory + "/eval_result-wrong.json": json.dumps(
                {**result, "task_id": "task-123"}
            ).encode(),
        }
    )
    monkeypatch.setattr(storage, "list", lambda _: names)
    monkeypatch.setattr(runtime, "_evaluation_storage_factory", lambda _: storage)

    runtime._active["c"].adapter.emit(
        "c",
        "operation.completed",
        {"operation_id": "eval", "category": "subagent", "name": "Eval"},
    )
    async with asyncio.timeout(3):
        while not await runtime.get_experiment_metrics("c", context):
            await asyncio.sleep(0.01)
    await runtime.reconcile_versions("c", context)
    (experiment,) = (await runtime.get_experiments("c", context)).versions
    assert experiment.version == "v1"
    assert len(experiment.outputs) == 2
    (evaluation,) = experiment.evaluations
    assert evaluation.training_run_id == experiment.attempts[1].run_id
    assert evaluation.report_path == report
    model = next(output for output in experiment.outputs if output.kind == "model")
    assert model.prediction["sha256"] == "a" * 64
    (metric,) = await runtime.get_experiment_metrics("c", context)
    assert metric.metric == "accuracy" and metric.value == 0 and metric.selected


@pytest.mark.parametrize("status", ["succeeded", "failed"])
async def test_inference_callback_registers_result_under_source_checkpoint(
    archived_runtime, monkeypatch, tmp_path, status
):
    from .test_evaluation_cases import FakeStorage

    runtime, submission, context = archived_runtime
    await runtime.submit_versioned_workflow(
        "c", "train", submission.workflow, None, context
    )
    await runtime.deliver_external_task_status(
        "c", task_id="task-123", status="succeeded", auto_run=False
    )
    service = runtime.versions
    checkpoint = "/models/train/checkpoint-12"
    service.snapshots.path(checkpoint, context).mkdir(parents=True)
    service.snapshots.path("/validation.jsonl", context).write_text("{}\n")
    await runtime.record_training_artifacts(
        "c",
        "task-123",
        [
            {
                "training_node_id": "train",
                "output_path": "/models/train",
                "checkpoints": [
                    {"path": checkpoint, "step": 12, "kind": "full", "complete": True}
                ],
            }
        ],
        context,
    )
    project = service.store.bound_project("c")
    (artifact,) = [
        item
        for item in service.store.list_versions(project.id)
        if item.manifest.output_role == "checkpoint"
    ]
    product = runtime._store("c")
    registry = WorkflowExternalTaskRegistry(tmp_path)
    runs = PipelineRuns("c", product, registry, service, context)
    monkeypatch.setattr(runtime, "_external_tasks", registry)
    definition = {
        "input_path": "/validation.jsonl",
        "inference": {"model_path": checkpoint},
        "dataset_config": {},
        "evaluation_config": {"model_source": {"type": "checkpoint", "kind": "full"}},
    }
    with pytest.raises(ValueError, match="actual inference input"):
        runs.reserve(
            {
                **definition,
                "inference": {
                    "model_path": "/models/unrelated",
                    "source_checkpoint_version_id": artifact.id,
                },
            },
            None,
        )
    run = runs.reserve(definition, None)
    assert run["definition"]["inference"]["source_checkpoint_version_id"] == artifact.id
    run_id, root = run["run_id"], run["output_dir"]
    runs.prepare_execution(run_id, {"nodes": []}, "# DSL", "# evaluator")
    runs.finish_submission(run_id, run["revision"], "eval-1", "submitted")
    metrics = {"pass_rate": 0.0, "total": 2}
    manifest = {
        "run_id": run_id,
        "model_reference": checkpoint,
        "generation": {"temperature": 0},
        "dataset_sha256": "a" * 64,
        "evaluation_config_sha256": "b" * 64,
    }
    report = {
        "status": "succeeded",
        "evaluation_status": "validated",
        "metrics": metrics,
        "artifacts": {
            name: f"{root}/{name}" for name in ("metrics.json", "predictions.jsonl")
        },
    }
    if status == "failed":
        report = {"status": "failed", "error": "inference failed"}
    storage = FakeStorage(
        {
            f"{root}/{name}.json": json.dumps(value).encode()
            for name, value in (
                ("run_manifest", manifest),
                ("report", report),
                ("metrics", metrics),
            )
        }
    )
    monkeypatch.setattr(runtime, "_evaluation_storage_factory", lambda _: storage)
    await runtime.deliver_external_task_status(
        "c", task_id="eval-1", status=status, auto_run=False
    )
    before = product.load_pipeline_runs()[run_id]
    await runtime.reconcile_versions("c", context)
    assert product.load_pipeline_runs()[run_id] == before
    (version,) = (await runtime.get_experiments("c", context)).versions
    (evaluation,) = version.evaluations
    assert evaluation.training_run_id == version.execution.run_id
    assert evaluation.report_path == f"{root}/report.json"
    assert evaluation.status == status
    if status == "failed":
        assert await runtime.get_experiment_metrics("c", context) == ()
        return
    assert evaluation.prediction_path == f"{root}/predictions.jsonl"
    (metric,) = await runtime.get_experiment_metrics("c", context, metric="pass_rate")
    assert (metric.version, metric.step, metric.value, metric.selected) == (
        "v1",
        12,
        0.0,
        False,
    )


async def test_resources_recheck_the_version_effective_definition_before_receipt(
    version_runtime, monkeypatch
):
    runtime, submission, context = version_runtime
    resolve_definition = runtime.versions.resolve_run_definition
    checked = []

    def transformed(*args, **kwargs):
        workflow, inputs = resolve_definition(*args, **kwargs)
        workflow["resource_marker"] = "version-effective"
        return workflow, inputs

    async def reject(workflow, ctx):
        checked.append(workflow)
        raise ValueError("resource check rejected effective definition")

    monkeypatch.setattr(runtime.versions, "resolve_run_definition", transformed)
    monkeypatch.setattr(submission, "validate_resources", reject)
    with pytest.raises(ValueError, match="resource check rejected"):
        await runtime.prepare_workflow_execution(
            "c", "/train.py", context, request_id="resources"
        )
    assert checked[0]["resource_marker"] == "version-effective"
    assert not FileProductStore(
        runtime.conversation_root / "c"
    ).load_workflow_execution_requests()
    assert not submission.submissions


@pytest.mark.parametrize("change", ["generated_id", "resources"])
async def test_resource_rejection_does_not_freeze_request_before_retry(
    version_runtime, monkeypatch, change
):
    runtime, submission, context = version_runtime
    submission.workflow["id"] = "generated-A"

    async def reject(workflow, ctx):
        raise ValueError("WORKFLOW_RESOURCES_INSUFFICIENT")

    monkeypatch.setattr(submission, "validate_resources", reject)
    with pytest.raises(ValueError, match="WORKFLOW_RESOURCES_INSUFFICIENT"):
        await runtime.prepare_workflow_execution(
            "c", "/train.py", context, request_id="retry"
        )
    project = runtime.versions.store.bound_project("c")
    assert runtime.versions.store.list_runs(project.id) == []
    assert not FileProductStore(
        runtime.conversation_root / "c"
    ).load_workflow_execution_requests()

    if change == "generated_id":
        submission.workflow["id"] = "generated-B"
    else:
        submission.workflow["nodes"][0]["data"]["config"] = {"gpu_count": 1}
    checked = []

    async def allow(workflow, ctx):
        checked.append(workflow)
        assert runtime.versions.store.list_runs(project.id) == []

    monkeypatch.setattr(submission, "validate_resources", allow)
    result = await runtime.prepare_workflow_execution(
        "c", "/train.py", context, request_id="retry"
    )
    assert result["request_id"] == "retry"
    assert result["status"] == "submitted"
    assert len(submission.submissions) == 1
    assert submission.submissions[0][0] == checked[0]
    runs = runtime.versions.store.list_runs(project.id)
    assert len(runs) == 1
    assert runs[0].spec.parameters["definition"] == checked[0]


@pytest.mark.parametrize(
    "operation", ["source_download", "local_snapshot", "upload", "verification"]
)
def test_snapshot_failure_reports_step_logs_redacted_detail_and_recovers(
    tmp_path, monkeypatch, caplog, operation
):
    snapshots = platform.PlatformArtifactSnapshots(tmp_path / "staging")
    service = Versions(SQLiteVersionStore(tmp_path / "diagnostics.sqlite3"), snapshots)
    context = RequestContext(
        user_id="42",
        cookie="private-snapshot-cookie",
        authorization="Bearer private-snapshot-authentication",
    )
    assert context.cookie is not None and context.authorization is not None
    project = service.project("diagnostic-conversation", context)
    assert project is not None
    objects = {"/script.py": b"original"}
    failing = True
    message = (
        "upstream storage rejected request "
        "https://user:private-url-password@storage.test/object"
        "?Signature=private-signature " + context.cookie + " " + context.authorization
    )

    def fail_at(step):
        if failing and step == operation:
            raise ValueError(message)

    def download(**kwargs):
        fail_at("source_download")
        return objects[kwargs["storage_path"]]

    def upload(**kwargs):
        fail_at("upload")
        path = str(Path(kwargs["target_dir"]) / kwargs["local_path"].name)
        objects[path] = kwargs["local_path"].read_bytes()
        return path

    local_save = snapshots.staging.save
    remote_verify = snapshots.verify

    def stage(*args, **kwargs):
        fail_at("local_snapshot")
        return local_save(*args, **kwargs)

    def verify(*args, **kwargs):
        fail_at("verification")
        return remote_verify(*args, **kwargs)

    monkeypatch.setattr(platform, "download_file_from_pyromind", download)
    monkeypatch.setattr(platform, "upload_local_file_to_pyromind", upload)
    monkeypatch.setattr(snapshots.staging, "save", stage)
    monkeypatch.setattr(snapshots, "verify", verify)
    request = SaveVersion(
        kind="code",
        logical_key="script",
        source=SnapshotSource(storage_ref="/script.py"),
    )
    with caplog.at_level("ERROR", logger="pyromind_runtime.application.versions"):
        with pytest.raises(VersionSnapshotError) as raised:
            service.save(project, "same-save", request, context)
    assert f"operation={operation}" in str(raised.value)
    assert "upstream storage rejected request" in caplog.text
    assert "version=v1" in caplog.text and "frames=" in caplog.text
    for secret in (
        context.cookie,
        context.authorization,
        "private-url-password",
        "private-signature",
    ):
        assert secret not in caplog.text
        assert secret not in str(raised.value)
    assert "upstream storage rejected" not in str(raised.value)
    failing = False
    if operation in {"upload", "verification"}:
        objects["/script.py"] = b"changed"
    result = service.save(project, "same-save", request, context)
    assert result.id == "v1" and result.state == "ready"
    assert snapshots.read_text(snapshot_result(result), context) == "original"


def test_parallel_bundle_upload_publishes_manifest_last(tmp_path, monkeypatch):
    from threading import Barrier

    objects = {}
    target = "/.pyromind-agent/c/bundle"
    source = SnapshotSource(files={"a.txt": "alpha", "b.txt": "beta"})
    context = RequestContext(user_id="42")
    snapshots = platform.PlatformArtifactSnapshots(tmp_path)
    barrier = Barrier(2, timeout=3)
    interrupted = True

    def upload(**kwargs):
        path = kwargs["local_path"]
        if path.suffix == ".txt":
            barrier.wait()
            if interrupted and path.name == "b.txt":
                raise OSError("interrupted")
        objects[str(Path(kwargs["target_dir"]) / path.name)] = path.read_bytes()

    def download(**kwargs):
        path = kwargs["storage_path"]
        if path.endswith(".txt"):
            barrier.wait()
        return objects[path]

    monkeypatch.setattr(platform, "upload_local_file_to_pyromind", upload)
    monkeypatch.setattr(platform, "download_file_from_pyromind", download)
    with pytest.raises(OSError, match="interrupted"):
        snapshots.save(source, target, context)
    assert target + "/manifest.json" not in objects
    assert target + "/files.json" not in objects
    interrupted = False
    result = snapshots.save(source, target, context)
    assert list(objects)[-2:] == [target + "/files.json", target + "/manifest.json"]
    objects[target + "/content/a.txt"] = b"changed"
    with pytest.raises(ValueError, match="digest changed"):
        snapshots.verify(result, context)


def test_single_snapshot_reuses_separate_clients_and_verifies_in_parallel(
    tmp_path, monkeypatch
):
    from threading import Barrier

    import httpx

    original_client = httpx.Client
    clients = []
    barrier = Barrier(3, timeout=4)
    objects = {"/src/train.py": b"print(1)"}
    seen = []

    def transport(request):
        if request.url.host == "portal.test":
            assert request.headers["authorization"] == "test-token"
            body = json.loads(request.content)
            path = body["path"]
            if request.url.path.endswith("/presigned_upload_url"):
                path = str(Path(path) / body["filename"])
                data = {"upload_url": "https://objects.test" + path}
            else:
                data = {"url": "https://objects.test" + path}
            return httpx.Response(
                200,
                json={"success": True, "data": data},
                headers={"set-cookie": "portal=private; Path=/"},
            )
        assert (
            "authorization" not in request.headers and "cookie" not in request.headers
        )
        path = request.url.path
        seen.append((request.method, path))
        if path == "/v/manifest.json" or (
            request.method == "GET" and path.startswith("/v/")
        ):
            assert "/v/content/train.py" in objects and "/v/files.json" in objects
            barrier.wait()
        if request.method == "PUT":
            objects[path] = request.content
            return httpx.Response(200)
        return httpx.Response(200, content=objects[path])

    def create():
        client = original_client(transport=httpx.MockTransport(transport))
        clients.append(client)
        return client

    monkeypatch.setattr(platform.httpx, "Client", create)
    monkeypatch.setattr(
        platform, "_default_storage_base_url", lambda: "https://portal.test"
    )
    snapshots = platform.PlatformArtifactSnapshots(tmp_path)
    receipt = snapshots.save(
        SnapshotSource(storage_ref="/src/train.py"),
        "/v",
        RequestContext(user_id="42", authorization="test-token"),
    )
    assert receipt.storage_ref == "/v/content/train.py"
    assert len(seen) == 6 and len(clients) == 2 and all(c.is_closed for c in clients)


def test_review_retry_validates_remote_before_reusing_staging(tmp_path, monkeypatch):
    snapshots = platform.PlatformArtifactSnapshots(tmp_path)
    context = RequestContext(user_id="42", x_cluster="a", authorization="current")
    text = "review case"
    source = SnapshotSource(text=text, filename="case.html")
    target = (
        "/.pyromind-agent/c/review-evidence/"
        + hashlib.sha256(text.encode()).hexdigest()
    )
    files = {}
    calls = []
    blocked = False
    current = context

    def download(*, storage_path, timeout, headers, **kwargs):
        calls.append(("GET", storage_path, timeout))
        assert headers["authorization"] == current.authorization
        assert headers["x-cluster"] == current.x_cluster
        if blocked:
            raise platform.StorageReadError("get_url", status_code=403)
        if storage_path not in files:
            raise StorageFileNotFoundError("absent")
        return files[storage_path]

    def upload(*, local_path, target_dir, timeout, **kwargs):
        path = str(Path(target_dir) / local_path.name)
        calls.append(("PUT", path, timeout))
        files[path] = local_path.read_bytes()

    monkeypatch.setattr(platform, "download_file_from_pyromind", download)
    monkeypatch.setattr(platform, "upload_local_file_to_pyromind", upload)
    first = snapshots.save(source, target, context)
    assert len(calls) == 5
    assert all(
        timeout.connect == 5 and timeout.read == timeout.write == 60
        for _, _, timeout in calls
    )
    calls.clear()
    current = replace(context, authorization="refreshed")
    assert snapshots.save(source, target, current) == first
    assert sorted((method, path) for method, path, _ in calls) == sorted(
        ("GET", path) for path in files
    )

    calls.clear()
    current = replace(context, x_cluster="b")
    blocked = True
    with pytest.raises(platform.StorageReadError):
        snapshots.save(source, target, current)
    blocked = False
    current = context
    manifest = target + "/manifest.json"
    valid = files[manifest]
    files[manifest] = b'{"storage_ref":"/other"}'
    with pytest.raises(ValueError, match="receipt changed"):
        snapshots.save(source, target, context)
    files[manifest] = valid
    files[first.storage_ref] = b"changed"
    with pytest.raises(ValueError, match="digest changed"):
        snapshots.save(source, target, context)
    assert all(method == "GET" for method, _, _ in calls)

    # No remote receipt was issued if the previous upload stopped halfway.
    files.clear()
    assert snapshots.save(source, target, context) == first
    assert files[first.storage_ref] == text.encode()


def test_snapshot_timeout_limited_to_review_targets(tmp_path, monkeypatch):
    snapshots = platform.PlatformArtifactSnapshots(tmp_path)
    timeouts = []

    def download(*, timeout, **kwargs):
        timeouts.append(timeout)
        return b"ok"

    monkeypatch.setattr(platform, "download_file_from_pyromind", download)
    for folder in ("prepared", "versions"):
        snapshots._download(
            f"/.pyromind-agent/c/{folder}/{'b' * 64}/content/reward.py",
            RequestContext(user_id="42"),
        )
    assert timeouts[0].connect == 5 and timeouts[0].read == 60
    assert timeouts[1] == 60


@pytest.mark.parametrize(
    "absent",
    [
        ("content/case.html",),
        ("files.json",),
        ("manifest.json",),
        ("content/case.html", "files.json"),
        ("files.json", "manifest.json"),
    ],
)
def test_review_repair_writes_only_missing_objects(tmp_path, monkeypatch, absent):
    snapshots = platform.PlatformArtifactSnapshots(tmp_path)
    context = RequestContext(user_id="42", x_cluster="a")
    source = SnapshotSource(text="case", filename="case.html")
    target = "/.pyromind-agent/c/review-evidence/" + hashlib.sha256(b"case").hexdigest()
    first = snapshots.staging.save(source, target, context)
    root = snapshots.staging.path(target, context)
    current = {
        name: (root / name).read_bytes()
        for name in ("content/case.html", "files.json", "manifest.json")
        if name not in absent
    }
    writes = []
    failed = {}
    dropped = False

    def download(*, storage_path, **kwargs):
        name = storage_path.removeprefix(target + "/")
        if name in failed:
            raise failed[name]
        if name not in current:
            raise StorageFileNotFoundError("absent")
        return current[name]

    def upload(*, local_path, **kwargs):
        name = local_path.relative_to(root).as_posix()
        writes.append(name)
        if not dropped:
            current[name] = local_path.read_bytes()

    monkeypatch.setattr(platform, "download_file_from_pyromind", download)
    monkeypatch.setattr(platform, "upload_local_file_to_pyromind", upload)
    existing = next(iter(current))
    for code in (401, 403, 503):
        failed[existing] = platform.StorageReadError("get_url", status_code=code)
        with pytest.raises(platform.StorageReadError):
            snapshots.save(source, target, context)
    failed.clear()
    valid = current[existing]
    current[existing] = b"{}"
    with pytest.raises(ValueError):
        snapshots.save(source, target, context)
    assert not writes
    current[existing] = valid
    dropped = True
    with pytest.raises(StorageFileNotFoundError):
        snapshots.save(source, target, context)
    assert writes == list(absent)
    writes.clear()
    dropped = False
    assert snapshots.save(source, target, context) == first
    assert writes == list(absent)
    assert len(current) == 3
