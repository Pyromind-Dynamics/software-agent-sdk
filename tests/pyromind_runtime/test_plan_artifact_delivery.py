import asyncio
import json
import subprocess
import sys
from dataclasses import replace
from datetime import UTC
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_runtime.application import conversation_runtime
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.plan_artifact_delivery import (
    InvalidPlanDelivery,
    _read_report,
    delivery_key,
    delivery_report,
    delivery_version_key,
    finish_reserved_plan_report,
    rebuild_legacy_report,
    register_plan_delivery,
)
from pyromind_runtime.application.plan_execution import (
    PLAN_PATH,
    dataset_delivery_waits,
    plan_delivery_source,
    plan_executions,
    platform_results_ready,
    recover_plan_delivery_rows,
    with_plan_report,
    with_platform_states,
)
from pyromind_runtime.application.project_observations import (
    attribution_task_source,
    observation_analysis_report,
    observation_report_details,
    project_observations,
    restore_dataset_file_statistics,
    summary_only_attribution,
)
from pyromind_runtime.application.stage_analysis import ready_stage_analyses
from pyromind_runtime.application.versions import (
    Versions,
    VersionSnapshotError,
    snapshot_result,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import ExperimentTask, PlanOutput
from pyromind_runtime.domain.observations import ObservationDatasetFile
from pyromind_runtime.domain.preparation import PreparationPolicy, ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot, TimelineOperation
from pyromind_runtime.domain.versions import (
    SaveVersion,
    SnapshotSource,
    VersionParent,
    VersionToolRequest,
)
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore
from pyromind_runtime.ports.harness import (
    ProjectReportAgent,
    SessionHandle,
    SessionSpec,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageTooLargeError,
    EvaluationStorageUnavailableError,
)

from .fake_adapter import FakeAdapter
from .test_preparation import preparation_setup as preparation_setup


def test_primary_report_is_selected_by_type_and_validates_metrics():
    outputs = {"baseline_results": "/run/results.data", "notes": "/run/notes.json"}
    read = Mock(return_value=b'{"metrics":[{"label":"accuracy","value":0.55}]}')
    storage = cast(EvaluationStorage, SimpleNamespace(read=read))
    document = _read_report(storage, "init", outputs, report_name="baseline_results")
    read.assert_called_once_with("/run/results.data")
    assert document["metrics"] == [
        {"label": "accuracy", "value": 0.55, "unit": "number"}
    ]
    read.return_value = b'{"metrics":[{"label":"accuracy","value":"unknown"}]}'
    with pytest.raises(InvalidPlanDelivery, match="invalid_report_metrics"):
        _read_report(storage, "init", outputs, report_name="baseline_results")
    read.return_value = b'{"summary":"Human review finished","schema_version":1}'
    for stage in ("train", "dataset", "eval"):
        document = _read_report(
            storage,
            stage,
            outputs,
            report_name="baseline_results",
            require_schema_version=True,
        )
        assert document["summary"] == "Human review finished"
    read.return_value = b'{"metrics":[]}'
    with pytest.raises(InvalidPlanDelivery, match="invalid_report_metrics"):
        _read_report(storage, "init", outputs, report_name="baseline_results")


def test_legacy_init_is_converted_only_with_its_verified_platform_receipt():
    body = {
        "report_kind": "init_baseline",
        "source": {"platform_task_id": 1372},
        "metrics": {
            "result_accuracy": 0.55830258,
            "result_total": 542,
            "per_class": {"pass": {"f1": 0.57}},
        },
    }
    storage = cast(
        EvaluationStorage, SimpleNamespace(read=lambda _: json.dumps(body).encode())
    )
    outputs = {"report": "/run/baseline_report.json"}
    report = _read_report(
        storage, "init", outputs, report_name="report", platform_task_id="1372"
    )
    assert report["metrics"] == [
        {"label": "result_accuracy", "value": 0.55830258, "unit": "ratio"},
        {"label": "evaluated_samples", "value": 542.0, "unit": "count"},
        {"label": "pass_f1", "value": 0.57, "unit": "ratio"},
    ]
    with pytest.raises(InvalidPlanDelivery, match="invalid_report_metrics"):
        _read_report(
            storage, "init", outputs, report_name="report", platform_task_id="1373"
        )
    with pytest.raises(InvalidPlanDelivery) as failure:
        _read_report(
            storage,
            "init",
            outputs,
            report_name="report",
            platform_task_id="1372",
            require_schema_version=True,
        )
    assert failure.value.field == "schema_version"


async def test_delivery_receipt_survives_replay_and_stale_workspace_status(
    preparation_setup, tmp_path, monkeypatch
):
    preparation, owner, _ = preparation_setup
    scope = owner.conversation_id
    context = RequestContext(
        user_id=owner.user_id,
        profile_id=owner.profile_id,
        authorization="Bearer test-only",
    )
    snapshots = FileArtifactSnapshots(tmp_path / "storage")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    data_dir = snapshots.path("/run", context)
    data_dir.mkdir(parents=True)
    (data_dir / "train.jsonl").write_text('{"label":"pass"}\n')
    policy = PreparationPolicy.model_validate(
        {"workflow_nodes": [{"id": "dataset", "name": "Dataset"}]}
    )
    source = {
        "schema_version": 1,
        "files": [{"path": "/workspace/run/train.jsonl", "sample_count": 42}],
    }
    storage = cast(
        EvaluationStorage,
        SimpleNamespace(
            read=lambda _: json.dumps(source).encode(),
            list=lambda _: {"report.json", "train.jsonl"},
        ),
    )
    project = ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": scope,
            "plan_sequence": 1,
            "creation_command_id": "accept",
            "plan": {
                "stages": [{"id": "dataset", "kind": "dataset", "name": "Dataset"}],
                "tasks": [
                    {
                        "id": "prepare",
                        "stage_id": "dataset",
                        "name": "Prepare",
                        "outputs": [
                            {"name": "report", "kind": "report"},
                            {"name": "train", "kind": "dataset"},
                        ],
                    }
                ],
            },
        }
    )
    row = {
        "id": "prepare",
        "stage_id": "dataset",
        "business_status": "in_progress",
        "attempt": 1,
    }
    (data_dir / "report.json").write_text(json.dumps(source))
    root = tmp_path / "sessions"
    adapter = FakeAdapter()
    runtime = ConversationRuntime(
        root,
        adapter,
        preparation_store=preparation,
        versions=versions,
        observation_storage_factory=lambda _: storage,
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    workspace_plan = root / scope / PLAN_PATH

    def request(attempt=1, report_path="/workspace/run/report.json"):
        return VersionToolRequest(
            action="deliver_plan_outputs",
            arguments={
                "plan_task_id": "prepare",
                "plan_attempt": attempt,
                "verified_outputs": {
                    "report": report_path,
                    "train": "/workspace/run/train.jsonl",
                },
            },
        )

    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=scope,
                user_id=context.user_id,
                profile_id=context.profile_id,
                workspace_root=str(root / scope),
                preparation_policy=policy,
                tool_allowlist=("product_versions",),
            ),
            context,
        )
        workspace_plan.parent.mkdir(parents=True, exist_ok=True)
        workspace_plan.write_text(json.dumps({"tasks": [row]}))
        store = runtime._store(scope)
        active = runtime._active[scope]
        runtime._queue_task(
            store,
            scope,
            "project-continue:project:prepare",
            "project_continue",
            "prepare",
        )
        await runtime._dispatch_queued_tasks(active, store)
        execution = runtime._plan_attempt(store.load_snapshot(), project, "prepare")
        assert execution and execution.plan_attempt == 1 and execution.state == "queued"
        notification = adapter.external_task_notifications[-1][1]
        assert notification.correlation and notification.correlation.execution
        assert notification.correlation.execution.task_id == "prepare"
        preflight = request()
        preflight.arguments["validate_only"] = True
        result = await runtime.version_call(scope, preflight, "check", context)
        assert result["valid"] is True
        assert not runtime._artifact_versions(scope, context)
        with pytest.raises(ValueError, match="current approved task attempt"):
            await runtime.version_call(scope, request(attempt=2), "future", context)
        source["schema_version"] = 2
        invalid = await runtime.version_call(
            scope, request(), "superseded-command", context
        )
        assert invalid["report_state"] == "registering"
        await asyncio.gather(*runtime._stage_analysis_workers.values())
        source["schema_version"] = 1
        first, second = await asyncio.gather(
            runtime.version_call(scope, request(), "publish", context),
            runtime.version_call(scope, request(), "publish", context),
        )
        assert first["report_state"] in {"registering", "ready"}
        assert second["report_state"] in {"registering", "ready"}
        await asyncio.gather(*runtime._stage_analysis_workers.values())
        replay = await runtime.version_call(scope, request(), "publish", context)
        assert replay["report_state"] == "ready", replay
        report_id = replay["report_version_id"]
        assert isinstance(report_id, str)
        prior = await runtime.version_call(
            scope, request(), "superseded-command", context
        )
        assert (
            prior["report_state"] == "superseded" and prior["report_version_id"] is None
        )
        with pytest.raises(ValueError, match="different outputs"):
            await runtime.version_call(
                scope,
                request(report_path="/workspace/run/other.json"),
                "publish",
                context,
            )
        await runtime._capture_plan_progress(active, store)
        executions = store.load_snapshot().experiment_executions
        assert executions and len(executions) == 1
        run = executions[0]
        assert (run.state, run.report_state) == ("succeeded", "ready")
        assert run.artifacts[0]["artifact_id"] == report_id
        reports = [
            item
            for item in runtime._artifact_versions(scope, context)
            if item.registration_key == delivery_version_key(run, "report")
        ]
        assert [item.id for item in reports] == [report_id]
        assert json.loads(workspace_plan.read_text()) == {"tasks": [row]}
    finally:
        await runtime.close()


def test_train_report_export_normalizes_training_and_merge_task_ids(tmp_path):
    exporter = (
        Path(__file__).resolve().parents[2]
        / ".agents/skills/workflow-execution/scripts/export_plan_report.py"
    )
    result = tmp_path / "training_result.json"
    result.write_text(
        json.dumps(
            {
                "platform_task_ids": {"sft_training": "1398", "lora_merge": "1400"},
                "steps": 180,
            }
        )
    )
    mapping = tmp_path / "report_mapping.json"
    mapping.write_text(
        json.dumps(
            {"metrics": [{"label": "steps", "unit": "count", "path": ["steps"]}]}
        )
    )
    command = [sys.executable, str(exporter), str(result), str(mapping)]
    exported = subprocess.run(
        [*command, "--platform-task-id", "1398", "--platform-task-id", "1400"],
        check=True,
        capture_output=True,
    )
    report = json.loads(exported.stdout)
    assert report["source"] == {"platform_task_ids": ["1398", "1400"]}
    assert "platform_task_ids" not in report
    storage = cast(EvaluationStorage, SimpleNamespace(read=lambda _: exported.stdout))
    assert _read_report(
        storage,
        "train",
        {"report": "/train/report.json"},
        report_name="report",
        platform_task_id="1398",
        platform_task_ids=("1398", "1400"),
        require_platform_source=True,
        require_schema_version=True,
    )["metrics"] == [{"label": "steps", "value": 180, "unit": "count"}]

    mismatched = subprocess.run(
        [*command, "--platform-task-id", "1398"], check=False, capture_output=True
    )
    assert mismatched.returncode == 2
    assert not mismatched.stdout
    assert b"outside --platform-task-id" in mismatched.stderr


def test_v1_platform_report_must_match_its_trusted_task():
    body = {
        "schema_version": 1,
        "source": {"platform_task_id": "other"},
        "metrics": [{"label": "accuracy", "value": 0.72}],
    }
    storage = cast(
        EvaluationStorage, SimpleNamespace(read=lambda _: json.dumps(body).encode())
    )
    outputs = {"report": "/bench/report.json"}
    with pytest.raises(InvalidPlanDelivery) as failure:
        _read_report(
            storage,
            "init",
            outputs,
            report_name="report",
            platform_task_id="bound",
            require_platform_source=True,
            require_schema_version=True,
        )
    assert failure.value.field == "source.platform_task_id"
    body.pop("source")
    with pytest.raises(InvalidPlanDelivery):
        _read_report(
            storage,
            "init",
            outputs,
            report_name="report",
            platform_task_id="bound",
            require_platform_source=True,
            require_schema_version=True,
        )
    body["source"] = {"platform_task_id": "bound"}
    assert _read_report(
        storage,
        "init",
        outputs,
        report_name="report",
        platform_task_id="bound",
        require_platform_source=True,
        require_schema_version=True,
    )["metrics"]
    with pytest.raises(InvalidPlanDelivery) as narrative:
        _read_report(
            storage,
            "init",
            outputs,
            report_name="report",
            platform_task_id="bound",
            allow_narrative=True,
            require_schema_version=True,
        )
    assert narrative.value.field == "summary"


@pytest.mark.parametrize(
    ("stage", "invalid_fields", "field"),
    [
        (
            "init",
            {
                "metrics": [
                    {"label": "accuracy", "value": 0.72},
                    {"label": "bad", "value": "bad"},
                ]
            },
            "metrics[1].value",
        ),
        (
            "dataset",
            {"files": {}, "splits": {"train": {"file": "/workspace/run/train.jsonl"}}},
            "files",
        ),
        ("train", {"schema_version": None}, "schema_version"),
        (
            "eval",
            {"source": {"platform_task_ids": {"scoring": "1398"}}},
            "source.platform_task_ids",
        ),
    ],
)
def test_primary_report_controls_node_completion_even_without_explicit_delivery(
    tmp_path, stage, invalid_fields, field
):
    context = RequestContext(user_id="42")
    snapshots = FileArtifactSnapshots(tmp_path / "Storage")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    neighbors = tuple(
        kind for kind in ("init", "dataset", "train", "eval") if kind != stage
    )
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "session",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {
                "stages": [
                    {"id": "s", "kind": stage, "name": stage},
                    *({"id": kind, "kind": kind, "name": kind} for kind in neighbors),
                ],
                "tasks": [
                    {
                        "id": "task",
                        "stage_id": "s",
                        "name": "Report",
                        "outputs": [{"name": "result", "kind": "report"}],
                    },
                    *(
                        {"id": kind, "stage_id": kind, "name": kind}
                        for kind in neighbors
                    ),
                ],
            },
        }
    )
    row = {
        "id": "task",
        "stage_id": "s",
        "business_status": "completed",
        "verified_outputs": {"result": "/workspace/run/report.json"},
    }
    run, *other_runs = plan_executions(
        project,
        [
            row,
            *(
                {"id": kind, "stage_id": kind, "business_status": "in_progress"}
                for kind in neighbors
            ),
        ],
    )
    run = run.model_copy(update={"platform_task_id": "own-result"})
    other_runs = [
        item.model_copy(update={"platform_task_id": f"{item.task_id}-running"})
        for item in other_runs
    ]
    task = project.plan.tasks[0]
    scope = "session"
    valid = {
        "schema_version": 1,
        "metrics": [{"label": "result", "value": 0.72}],
        "source": {"platform_task_id": "own-result"},
        **(
            {"files": [{"name": "train", "path": "/workspace/run/train.jsonl"}]}
            if stage == "dataset"
            else {}
        ),
    }
    read = Mock(return_value=json.dumps({**valid, **invalid_fields}).encode())
    storage = cast(
        EvaluationStorage,
        SimpleNamespace(read=read, list=lambda _: {"report.json", "train.jsonl"}),
    )
    snapshot = ConversationSnapshot.model_validate(
        {
            "conversation_id": scope,
            "capabilities": {},
            "project": project,
            "external_tasks": [
                {
                    "task_id": identity,
                    "kind": "workflow_run",
                    "status": status,
                    "run_id": "same-main-turn",
                    "submitted_at": "2026-11-25T06:00:00Z",
                    "updated_at": "2026-11-25T06:00:00Z",
                }
                for identity, status in [
                    ("own-result", "succeeded"),
                    *((f"{kind}-running", "running") for kind in neighbors),
                ]
            ],
        }
    )

    def node(execution):
        current = snapshot.model_copy(
            update={"experiment_executions": (execution, *other_runs)}
        )
        target, *other_nodes = project_observations(
            with_platform_states(current), "p"
        ).nodes
        assert all(item.business_status == "running" for item in other_nodes)
        return target

    assert node(run).business_status == "waiting_analysis"
    assert node(run).delivery_status == "pending"
    assert (
        node(run.model_copy(update={"report_state": "ready"})).business_status
        == "waiting_analysis"
    )
    with pytest.raises(InvalidPlanDelivery) as failure:
        register_plan_delivery(versions, storage, task, run, row, scope, context)
    assert failure.value.field == field
    version_project = versions.project(scope, context, create=False)
    assert version_project and not versions.store.list_versions(version_project.id)
    failed = run.model_copy(
        update={
            "report_state": "registration_failed",
            "delivery_error": failure.value.code,
        }
    )
    assert node(failed).business_status == "waiting_analysis"
    assert node(failed).delivery_status == "failed"

    read.return_value = json.dumps(valid).encode()
    directory = snapshots.path("/run", context)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "report.json").write_bytes(read.return_value)
    ready = register_plan_delivery(versions, storage, task, run, row, scope, context)
    completed = node(with_plan_report(run, ready))
    assert completed.business_status == "succeeded"
    assert completed.report_version_ids == (ready.id,)


def test_baseline_retry_uses_the_latest_bound_receipt_after_failed_runs():
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "session",
            "plan_sequence": 3,
            "creation_command_id": "create",
            "plan": {
                "stages": [{"id": "init", "kind": "init", "name": "Init"}],
                "tasks": [
                    {
                        "id": "baseline_bench",
                        "stage_id": "init",
                        "kind": "bench",
                        "name": "Baseline",
                        "outputs": [{"name": "baseline_report", "kind": "report"}],
                    }
                ],
            },
        }
    )
    (run,) = plan_executions(
        project,
        [{"id": "baseline_bench", "stage_id": "init", "business_status": "completed"}],
    )
    run = run.model_copy(
        update={"platform_task_id": "1395", "platform_task_ids": ("1395", "1397")}
    )
    statuses = {"1395": "failed", "1397": "succeeded"}
    task = project.plan.tasks[0]
    source = plan_delivery_source(run, None, task=task, statuses=statuses)
    assert source.platform_task_id == "1397"
    assert source.platform_task_ids == ("1397",)
    assert platform_results_ready(source, statuses)
    assert (
        plan_delivery_source(
            run, None, task=task, statuses={**statuses, "1395": "succeeded"}
        )
        == run
    )
    assert plan_delivery_source(
        run.model_copy(update={"stage_snapshot": {"kind": "train"}}),
        None,
        task=task,
        statuses=statuses,
    ).platform_task_ids == ("1395", "1397")

    snapshot = ConversationSnapshot.model_validate(
        {
            "conversation_id": "session",
            "capabilities": {},
            "project": project,
            "experiment_executions": (run,),
            "external_tasks": [
                {
                    "task_id": identity,
                    "kind": "workflow_run",
                    "status": status,
                    "submitted_at": "2026-11-27T02:07:00Z",
                    "updated_at": "2026-11-27T02:37:00Z",
                }
                for identity, status in statuses.items()
            ],
        }
    )
    projected = with_platform_states(snapshot)
    assert projected.experiment_executions
    (current,) = projected.experiment_executions
    assert current.platform_task_id == "1397"
    assert current.platform_task_ids == ("1395", "1397")
    assert current.state == "succeeded"
    node = project_observations(projected, "p").nodes[0]
    assert (
        node.business_status == "waiting_analysis" and node.delivery_status == "pending"
    )


def test_failed_snapshot_is_never_reused_for_a_corrected_submission(
    tmp_path, monkeypatch
):
    context = RequestContext(user_id="42")
    snapshots = FileArtifactSnapshots(tmp_path / "Storage")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    directory = snapshots.path("/run", context)
    directory.mkdir(parents=True)
    for name, score in (("first.json", 0.51), ("corrected.json", 0.92)):
        (directory / name).write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "metrics": [{"label": "accuracy", "value": score}],
                }
            )
        )
    read = Mock(side_effect=lambda path: snapshots.path(path, context).read_bytes())
    storage = cast(
        EvaluationStorage,
        SimpleNamespace(read=read, list=lambda _: {"first.json", "corrected.json"}),
    )
    task = ExperimentTask(
        id="bench",
        stage_id="init",
        name="Bench",
        kind="bench",
        outputs=(PlanOutput(name="result", kind="report"),),
    )
    run = ExperimentExecutionView(
        run_id="project:bench:1",
        project_id="project",
        task_id=task.id,
        task_name=task.name,
        role_id="main",
        plan_sequence=1,
        stage_id="init",
        stage_snapshot={"kind": "init"},
        state="succeeded",
        report_state="not_started",
        delivery_command_id="first",
    )
    original_save = snapshots.save

    def fail_snapshot(source, target, request_context):
        if source.text is not None:
            raise OSError("simulated report write failure")
        return original_save(source, target, request_context)

    with monkeypatch.context() as patch:
        patch.setattr(snapshots, "save", fail_snapshot)
        with pytest.raises(ValueError, match="snapshot not completed"):
            register_plan_delivery(
                versions,
                storage,
                task,
                run,
                {"verified_outputs": {"result": "/workspace/run/first.json"}},
                "session",
                context,
            )
    version_project = versions.project("session", context)
    assert version_project
    failed = [
        item
        for item in versions.store.list_versions(version_project.id)
        if item.state == "failed"
    ]
    assert len(failed) == 1
    corrected = run.model_copy(update={"delivery_command_id": "corrected"})
    row = {"verified_outputs": {"result": "/workspace/run/corrected.json"}}
    ready = register_plan_delivery(
        versions, storage, task, corrected, row, "session", context
    )
    assert ready.id != failed[0].id
    read.assert_called_with("/run/corrected.json")
    assert (
        json.loads(snapshots.read_text(snapshot_result(ready), context))["metrics"][0][
            "value"
        ]
        == 0.92
    )
    assert (
        register_plan_delivery(
            versions, storage, task, corrected, row, "session", context
        )
        == ready
    )


def test_legacy_dataset_label_counts_require_unambiguous_split_and_total():
    train = ObservationDatasetFile(
        name="train", path="/workspace/train.jsonl", sample_count=5
    )
    val = ObservationDatasetFile(
        name="val", path="/workspace/val.jsonl", sample_count=3
    )
    raw = {
        "files": [file.model_dump() for file in (train, val)],
        "distribution": {
            "train_by_label": {"good": 3, "bad": 2},
            "val_by_label": {"good": 2},
        },
    }
    outputs = {"train_data": train.path, "val_data": val.path}
    recovered = restore_dataset_file_statistics([train, val], raw, outputs)
    assert recovered[0].distributions == {"label": {"good": 3, "bad": 2}}
    assert recovered[1].distributions == {}
    assert restore_dataset_file_statistics(
        [train], raw, {**outputs, "train_extra": val.path}
    ) == [train]


def test_primary_dataset_report_registers_files_despite_bad_auxiliary_values():
    outputs = {"prepare_report": "/run/report.json", "train": "/run/train.jsonl"}
    body = {
        "files": [
            {
                "path": "/workspace/run/train.jsonl",
                "sample_count": "390",
                "size_bytes": 1024.0,
                "distributions": {
                    "label": {"pass": "270", "fail": 120.0, "invalid": -1}
                },
            }
        ],
        "metrics": [
            {"label": "train_records", "value": 390, "unit": "count"},
            {"label": "reread_validation", "value": 1, "unit": "bool"},
            {"label": "malformed", "value": "unavailable"},
        ],
    }
    storage = cast(
        EvaluationStorage, SimpleNamespace(read=lambda _: json.dumps(body).encode())
    )
    report = _read_report(storage, "dataset", outputs, report_name="prepare_report")
    assert report["metrics"] == [
        {"label": "train_records", "value": 390, "unit": "count"}
    ]
    assert report["checks"] == {"reread_validation": True}
    assert report["files"] == [
        {
            "name": "train.jsonl",
            "path": "/workspace/run/train.jsonl",
            "sample_count": 390,
            "size_bytes": 1024,
            "distributions": {"label": {"pass": 270, "fail": 120}},
        }
    ]
    assert report["issues"] == [
        {"field": "metrics[2].value", "code": "invalid_metric"},
        {"field": "files[0].distributions.label.invalid", "code": "invalid_count"},
    ]
    body.pop("metrics")
    assert _read_report(storage, "dataset", outputs, report_name="prepare_report")[
        "files"
    ]
    body["files"] = []
    with pytest.raises(InvalidPlanDelivery, match="invalid_report") as exc:
        _read_report(storage, "dataset", outputs, report_name="prepare_report")
    assert exc.value.field == "files"


@pytest.mark.parametrize("include_train_stats", [False, True])
def test_dataset_reports_include_verified_outputs_for_new_and_saved_reports(
    tmp_path, include_train_stats
):
    context = RequestContext(user_id="owner")
    snapshots = FileArtifactSnapshots(tmp_path / "storage")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    root = snapshots.user_root(context)
    (root / "run").mkdir(parents=True)
    train = b'{"label":"pass"}\n{"label":"defect"}\n'
    val = b'{"label":"fail"}\n'
    (root / "run/train.jsonl").write_bytes(train)
    (root / "run/val.jsonl").write_bytes(val)
    (root / "run/other.jsonl").write_bytes(val)
    (root / "run/reward.py").write_text("# reward\n")
    body = {
        "schema_version": 1,
        "metrics": [{"label": "train_rows", "value": 2, "unit": "count"}],
    }
    if include_train_stats:
        body["files"] = [
            {"name": "Train", "path": "/workspace/run/train.jsonl", "sample_count": 2}
        ]
    (root / "run/report.json").write_text(json.dumps(body))
    read_bounded = Mock(
        side_effect=lambda path, limit: snapshots.path(path, context).read_bytes()
    )
    storage = cast(
        EvaluationStorage,
        SimpleNamespace(
            read=lambda path: snapshots.path(path, context).read_bytes(),
            read_bounded=read_bounded,
            list=lambda path: {f.name for f in snapshots.path(path, context).iterdir()},
        ),
    )
    project = ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": "session",
            "plan_sequence": 3,
            "creation_command_id": "create",
            "plan": {
                "stages": [{"id": "data", "kind": "dataset", "name": "Dataset"}],
                "tasks": [
                    {
                        "id": "build",
                        "stage_id": "data",
                        "name": "Prepare data",
                        "outputs": [
                            {"name": "train_sft", "kind": "dataset"},
                            {"name": "val_sft", "kind": "dataset"},
                            {"name": "reward", "kind": "code"},
                            {"name": "stats", "kind": "report"},
                        ],
                    }
                ],
            },
        }
    )
    row = {
        "id": "build",
        "stage_id": "data",
        "business_status": "completed",
        "verified_outputs": {
            "train_sft": "/workspace/run/train.jsonl",
            "val_sft": "/workspace/run/val.jsonl",
            "reward": "/workspace/run/reward.py",
            "stats": "/workspace/run/report.json",
        },
    }
    (run,) = plan_executions(project, [row])
    report = register_plan_delivery(
        versions, storage, project.plan.tasks[0], run, row, "session", context
    )
    frozen = json.loads(snapshots.read_text(snapshot_result(report), context))
    expected_paths = ["/workspace/run/train.jsonl", "/workspace/run/val.jsonl"]
    assert [item["path"] for item in frozen["files"]] == expected_paths
    assert [item["sample_count"] for item in frozen["files"]] == [2, 1]
    assert [item["size_bytes"] for item in frozen["files"]] == [len(train), len(val)]
    assert [item["distributions"] for item in frozen["files"]] == [
        {"label": {"pass": 1, "defect": 1}},
        {"label": {"fail": 1}},
    ]
    assert frozen["metrics"] == body["metrics"]

    scope = versions.project("session", context)
    assert scope is not None
    other_attempt = versions.save(
        scope,
        "other-attempt",
        SaveVersion(
            kind="dataset",
            logical_key="build/other",
            source=SnapshotSource(storage_ref="/run/other.jsonl", reference_only=True),
            summary={"plan_execution": [3, "project:build:2"]},
        ),
        context,
    )
    saved = versions.save(
        scope,
        "previous-delivery",
        SaveVersion(
            kind="report",
            logical_key=report.logical_key,
            source=SnapshotSource(
                text=json.dumps({**body, "files": []}), filename="report.json"
            ),
            summary=report.manifest.summary,
            parents=[
                *report.manifest.parents,
                VersionParent(version_id=other_attempt.id, relation="other"),
            ],
        ),
        context,
    )
    snapshot = ConversationSnapshot.model_validate(
        {
            "conversation_id": "session",
            "capabilities": {},
            "project": project,
            "experiment_executions": (with_plan_report(run, saved),),
        }
    )
    read_bounded.reset_mock()
    details = observation_report_details(
        snapshot,
        project.project_id,
        "data",
        None,
        versions,
        context,
        read_dataset_file=read_bounded,
    )
    assert details.report_version_ids == (saved.id,)
    assert [file.path for file in details.files] == expected_paths
    assert [file.size_bytes for file in details.files] == [len(train), len(val)]
    assert [file.sample_count for file in details.files] == [2, 1]
    assert [file.distributions for file in details.files] == [
        {"label": {"pass": 1, "defect": 1}},
        {"label": {"fail": 1}},
    ]
    assert [call.args[0] for call in read_bounded.call_args_list] == [
        "/run/train.jsonl",
        "/run/val.jsonl",
    ]


def test_legacy_detection_preserves_summary_reports_and_skips_oversized_non_reports():
    def read(path):
        if path == "/run/config.json":
            raise EvaluationStorageTooLargeError("file exceeds download limit")
        if path == "/run/baseline.json":
            return b'{"metrics":[{"label":"accuracy","value":0.55}]}'
        return b'{"summary":"The original verification result."}'

    storage = cast(EvaluationStorage, SimpleNamespace(read=read))
    outputs = {"model_config": "/run/config.json", "report": "/run/report.json"}
    assert _read_report(storage, "init", outputs) == {
        "summary": "The original verification result.",
        "metrics": [],
    }
    assert _read_report(
        storage, "init", {**outputs, "baseline_results": "/run/baseline.json"}
    )["metrics"] == [{"label": "accuracy", "value": 0.55, "unit": "number"}]
    with pytest.raises(InvalidPlanDelivery, match="invalid_report"):
        _read_report(storage, "init", outputs, report_name="model_config")


async def test_attribution_submission_requires_findings_and_read_evidence():
    from pyromind_runtime.application.report_agent import prepare_report_outputs
    from pyromind_runtime.ports.observability import (
        StageReportWork,
        current_stage_report,
    )

    source = "/workspace/public_data/run/errors.json"
    body = {"schema_version": 1, "summary": "probe"}
    storage = Mock(spec=EvaluationStorage)
    storage.list.return_value = {"errors.json", "other.json"}
    storage.read.return_value = b'{"missed_label":"glare"}'
    task = ExperimentTask.model_validate(
        {
            "id": "diagnose",
            "kind": "analysis",
            "stage_id": "init",
            "name": "Diagnosis",
            "outputs": [
                {"kind": "report", "name": "diagnosis"},
                {"kind": "dataset", "name": "diagnostic_dataset"},
            ],
        }
    )
    run = ExperimentExecutionView(
        project_id="p",
        plan_sequence=1,
        stage_id="init",
        stage_snapshot={"kind": "init"},
        run_id="run",
        task_id=task.id,
        task_name=task.name,
        role_id="main",
        state="waiting_analysis",
        report_state="registering",
    )

    async def prepare(handle, role, evidence, context, tool):
        await tool("list_evidence", {"path": "/workspace/public_data/run"})
        blocked = await tool("read_evidence", {"path": "/workspace/outside.txt"})
        assert "Path outside" in blocked["error"]
        assert blocked["_stage_observation"] == {
            "storage_request_count": 0,
            "cache_hit": False,
            "bytes_read": 0,
            "error_code": "evidence_path_out_of_scope",
        }
        assert "text" in await tool("read_evidence", {"path": source})
        args = {"outputs": {}, "report": body}
        assert (await tool("submit_report", args))["field"] == "findings"
        body["findings"] = ["Glare appears among missed labels."]
        body["evidence_paths"] = ["/workspace/public_data/run/other.json"]
        assert (await tool("submit_report", args))["field"] == "evidence_paths"
        storage.write.assert_not_called()
        body["evidence_paths"] = [source]
        assert await tool("submit_report", args) == {
            "accepted": True,
            "_stage_observation": {"storage_request_count": 2, "cache_hit": False},
        }

    token = current_stage_report.set(
        StageReportWork(record=lambda _: None, job_id="job")
    )
    try:
        outputs = await prepare_report_outputs(
            Mock(spec=ProjectReportAgent, prepare_project_report=prepare),
            SessionHandle(
                session_id="session",
                adapter_session_ref="session",
                capabilities=HarnessCapabilities(),
            ),
            RequestContext(user_id="42"),
            storage,
            task,
            run,
            {"verified_outputs": {"diagnostic_dataset": source}},
            ("/workspace/public_data/run",),
            lambda _: None,
        )
    finally:
        current_stage_report.reset(token)
    assert outputs is not None and "diagnosis" in outputs
    assert json.loads(storage.write.call_args.args[1])["evidence_paths"] == [source]


async def test_dataset_prefetch_reuses_pages_but_revalidates_before_submission():
    from pyromind_runtime.application.report_agent import prepare_report_outputs
    from pyromind_runtime.ports.observability import (
        StageReportWork,
        current_stage_report,
    )

    manifest = "/workspace/run/dataset_audit.json"
    original = b'{"sample_count":10,"unneeded":"private appendix"}'
    updated = b'{"sample_count":11}'
    read_page = Mock(side_effect=[original, updated, updated])
    storage = Mock(read_evidence_range=read_page)
    storage.list.return_value = {
        "train.jsonl",
        "dataset_audit.json",
        "../export_audit.json",
    }
    task = ExperimentTask.model_validate(
        {
            "id": "prepare",
            "stage_id": "dataset",
            "name": "Prepare",
            "outputs": [
                {"kind": "report", "name": "dataset_report"},
                {"kind": "dataset", "name": "train_dataset"},
            ],
        }
    )
    run = ExperimentExecutionView(
        project_id="p",
        plan_sequence=1,
        stage_id="dataset",
        stage_snapshot={"kind": "dataset"},
        run_id="run",
        task_id=task.id,
        task_name=task.name,
        role_id="main",
        state="succeeded",
        report_state="registering",
        report_evidence_key="current",
    )

    async def prepare(handle, role, evidence, context, tool):
        assert evidence["prefetched_evidence"] == [
            {"path": manifest, "fields": {"sample_count": 10}}
        ]
        first = await tool("read_evidence", {"path": manifest})
        assert first["_stage_observation"]["cache_hit"]
        assert first["_stage_observation"]["storage_request_count"] == 0
        args = {
            "report": {
                "schema_version": 1,
                "summary": "Prepared training samples",
                "metrics": [{"label": "sample_count", "value": 10}],
            },
            "outputs": {},
        }
        stale = await tool("submit_report", args)
        assert stale["error"] == "evidence_changed"
        assert stale["evidence_to_refresh"] == [{"path": manifest, "offset": 0}]
        assert (await tool("submit_report", args))["error"] == "evidence_changed"
        storage.write.assert_not_called()
        fresh = await tool("read_evidence", {"path": manifest})
        assert json.loads(fresh["text"]) == {"sample_count": 11}
        args["report"]["metrics"][0]["value"] = 11
        assert (await tool("submit_report", args))["accepted"]

    token = current_stage_report.set(
        StageReportWork(record=lambda _: None, job_id="job")
    )
    try:
        outputs = await prepare_report_outputs(
            Mock(spec=ProjectReportAgent, prepare_project_report=prepare),
            SessionHandle(
                session_id="session",
                adapter_session_ref="session",
                capabilities=HarnessCapabilities(),
            ),
            RequestContext(user_id="42"),
            storage,
            task,
            run,
            {
                "verified_outputs": {"train_dataset": "/workspace/run/train.jsonl"},
            },
            ("/workspace/run",),
            lambda _: None,
            is_current=lambda: True,
        )
    finally:
        current_stage_report.reset(token)
    assert outputs and "dataset_report" in outputs
    assert read_page.call_count == 3
    assert json.loads(storage.write.call_args.args[1])["metrics"][0]["value"] == 11


async def test_dataset_blocks_before_model_on_a_bound_failed_coverage_check():
    from pyromind_runtime.application.report_agent import prepare_report_outputs

    storage = Mock(
        read_evidence_range=Mock(
            return_value=b'{"checks":{"train_class_coverage":false}}'
        )
    )
    storage.list.return_value = {"export_audit.json"}
    agent = Mock(spec=ProjectReportAgent)
    task = ExperimentTask.model_validate(
        {
            "id": "prepare",
            "stage_id": "dataset",
            "name": "Prepare",
            "outputs": [{"kind": "report", "name": "dataset_report"}],
        }
    )
    run = ExperimentExecutionView(
        project_id="p",
        plan_sequence=1,
        stage_id="dataset",
        stage_snapshot={"kind": "dataset"},
        run_id="run",
        task_id=task.id,
        task_name=task.name,
        role_id="main",
        state="preparing",
        report_state="registering",
    )
    with pytest.raises(InvalidPlanDelivery, match="dataset_training_coverage_missing"):
        await prepare_report_outputs(
            agent,
            SessionHandle(
                session_id="session",
                adapter_session_ref="session",
                capabilities=HarnessCapabilities(),
            ),
            RequestContext(user_id="42"),
            storage,
            task,
            run,
            {},
            ("/workspace/current",),
            lambda _: None,
        )
    agent.prepare_project_report.assert_not_called()
    storage.write.assert_not_called()


def test_dataset_retry_waits_require_the_current_task_and_single_input_request():
    from datetime import datetime

    run = ExperimentExecutionView(
        project_id="p",
        plan_sequence=1,
        plan_attempt=2,
        run_id="run:2",
        task_id="prepare",
        task_name="Prepare",
        role_id="main",
        state="preparing",
        report_state="registering",
        platform_task_id="42",
    )
    previous = run.model_copy(
        update={"run_id": "run:1", "plan_attempt": 1, "state": "needs_input"}
    )
    events = [
        (
            "experiment_execution.changed",
            {"execution": previous.model_dump(mode="json")},
        ),
        ("input.requested", {"request_id": "q"}),
        ("input.resolved", {"request_id": "q"}),
        ("external_task.submitted", {"task_id": "42"}),
        ("external_task.completed", {"task_id": "42", "status": "succeeded"}),
        ("external_task.completed", {"task_id": "previous", "status": "succeeded"}),
    ]
    timeline = tuple(
        ProductEvent.model_validate(
            {
                "type": kind,
                "payload": payload,
                "conversation_id": "session",
                "seq": seq,
                "occurred_at": datetime.fromtimestamp(seq, tz=UTC),
            }
        )
        for seq, (kind, payload) in enumerate(events, start=1)
    )
    assert dict(
        (name, (start, end))
        for name, start, end in dataset_delivery_waits(timeline, run, 8000)
    ) == {
        "delivery.wait_for_input_prompt": (1000, 2000),
        "delivery.wait_for_user": (2000, 3000),
        "delivery.wait_for_resubmission": (3000, 4000),
        "delivery.wait_for_callback": (4000, 5000),
        "delivery.wait_for_requeue": (5000, 8000),
    }


def test_analysis_reuses_recent_verified_delivery_report_only_for_its_authority(
    tmp_path,
):
    snapshots = FileArtifactSnapshots(tmp_path / "snapshots")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    context = RequestContext(user_id="42", authorization="original")
    project = versions.project("session", context)
    assert project is not None
    report = versions.save(
        project,
        "plan-delivery:report",
        SaveVersion(
            kind="report",
            logical_key="prepare/delivery-report",
            source=SnapshotSource(text="frozen", filename="report.json"),
        ),
        context,
    )
    assert versions.read_stage_report(
        report, replace(context, authorization="rotated")
    ) == ("frozen", False)
    assert versions.read_stage_report(report, context) == ("frozen", True)
    assert versions.read_stage_report(report, context) == ("frozen", False)


def test_automatic_dataset_delivery_keeps_report_bound_to_its_evidence(tmp_path):
    context = RequestContext(user_id="42")
    versions = Versions(
        SQLiteVersionStore(tmp_path / "versions.db"),
        FileArtifactSnapshots(tmp_path / "storage"),
    )
    project = versions.project("session", context)
    assert project is not None
    old = ExperimentExecutionView(
        project_id="project",
        plan_sequence=1,
        run_id="project:dataset:1",
        task_id="dataset",
        task_name="Dataset",
        role_id="main",
        state="succeeded",
        stage_snapshot={"kind": "dataset"},
        report_state="not_started",
        report_evidence_key="old",
    )
    current = old.model_copy(update={"report_evidence_key": "new"})
    spec = SaveVersion(
        kind="report",
        logical_key="dataset/delivery-report",
        source=SnapshotSource(text='{"schema_version":1}', filename="report.json"),
        summary={"plan_execution": [old.plan_sequence, old.run_id]},
    )
    stale_report = versions.save(
        project, delivery_version_key(old, "report"), spec, context
    )
    assert (
        finish_reserved_plan_report(versions, current, (stale_report,), context) is None
    )
    assert (
        delivery_report(
            current,
            {"report_version_id": stale_report.id},
            (stale_report,),
            {},
            declared_report=True,
            published_only=True,
        )
        is None
    )
    reserved = versions.store.reserve_version(
        project, delivery_version_key(current, "report"), spec
    )
    assert reserved.id != stale_report.id
    report = finish_reserved_plan_report(
        versions, current, (stale_report, reserved), context
    )
    assert report is not None and report.id == reserved.id
    artifacts = (stale_report, report)
    assert delivery_report(current, {}, artifacts, {}, published_only=True) is None
    assert (
        delivery_report(
            with_plan_report(current, report), {}, artifacts, {}, published_only=True
        )
        == report
    )


def test_baseline_and_attribution_complete_together_but_have_separate_reports(tmp_path):
    context = RequestContext(user_id="42")
    snapshots = FileArtifactSnapshots(tmp_path / "storage")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "session",
            "plan_sequence": 2,
            "creation_command_id": "accept",
            "plan": {
                "stages": [{"id": "init", "kind": "init", "name": "Init"}],
                "tasks": [
                    {
                        "id": "bench",
                        "kind": "bench",
                        "stage_id": "init",
                        "name": "Measure",
                        "outputs": [{"name": "result", "kind": "report"}],
                    },
                    {
                        "id": "explain",
                        "kind": "analysis",
                        "stage_id": "init",
                        "name": "Explain",
                        "inputs": [
                            {
                                "name": "predictions",
                                "task_id": "bench",
                                "output_name": "result",
                            }
                        ],
                        "outputs": [{"name": "analysis", "kind": "report"}],
                    },
                ],
            },
        }
    )
    baseline_body = {
        "schema_version": 1,
        "metrics": [{"label": "result_accuracy", "value": 0.72, "unit": "ratio"}],
    }
    analysis_body = {
        "schema_version": 1,
        "findings": ["Low-confidence samples cause most errors."],
        "badcases": [{"category": "glare", "count": 9}],
    }
    directory = snapshots.path("/run", context)
    directory.mkdir(parents=True)
    (directory / "bench.json").write_text(json.dumps(baseline_body))
    (directory / "explain.json").write_text(json.dumps(analysis_body))
    storage = cast(
        EvaluationStorage,
        SimpleNamespace(
            read=lambda path: snapshots.path(path, context).read_bytes(),
            list=lambda path: {
                file.name for file in snapshots.path(path, context).iterdir()
            },
        ),
    )
    runs = {}
    reports = {}
    for task in project.plan.tasks:
        ready = ExperimentExecutionView(
            project_id="p",
            plan_sequence=2,
            stage_id="init",
            stage_snapshot={"kind": "init"},
            run_id=f"p:{task.id}:1",
            task_id=task.id,
            task_name=task.name,
            role_id="main",
            state="succeeded",
            report_state="not_started",
            delivery_command_id=task.id,
        )
        report = register_plan_delivery(
            versions,
            storage,
            task,
            ready,
            {
                "verified_outputs": {
                    task.outputs[0].name: f"/workspace/run/{task.id}.json"
                }
            },
            "session",
            context,
        )
        reports[task.id] = report.id
        runs[task.id] = with_plan_report(ready, report)

    runs["bench"] = runs["bench"].model_copy(
        update={"report_evidence_key": "baseline-evidence"}
    )
    snapshot = ConversationSnapshot.model_validate(
        {
            "conversation_id": "session",
            "capabilities": {},
            "project": project,
            "experiment_executions": [runs["bench"]],
        }
    )
    waiting = project_observations(snapshot, "p").nodes[0]
    assert waiting.business_status == "waiting_analysis"
    assert waiting.report_version_ids == (reports["bench"],)
    assert waiting.analysis_report_version_ids == ()
    assert not waiting.execution_complete
    unregistered = runs["explain"].model_copy(update={"artifacts": ()})
    partial = snapshot.model_copy(
        update={"experiment_executions": (runs["bench"], unregistered)}
    )
    pending = project_observations(partial, "p").nodes[0]
    assert (
        pending.business_status == "waiting_analysis" and not pending.execution_complete
    )

    complete = snapshot.model_copy(
        update={"experiment_executions": tuple(runs.values())}
    )
    node = project_observations(complete, "p").nodes[0]
    assert node.business_status == "succeeded"
    assert node.report_version_ids == (reports["bench"],)
    assert node.analysis_report_version_ids == (reports["explain"],)
    assert node.execution_complete
    source_snapshot = complete.model_copy(
        update={
            "experiment_executions": (
                runs["bench"].model_copy(update={"platform_task_id": "1420"}),
                runs["explain"],
            )
        }
    )
    row = {
        "id": "explain",
        "attempt": 1,
        "stage_id": "init",
        "verified_outputs": {"analysis": "/workspace/run/diagnosis.json"},
        "evidence_paths": ["/workspace/run/diagnosis.md"],
    }
    source = {
        "plan_task_id": "explain",
        "plan_attempt": 1,
        "parent_task_id": "bench",
        "platform_task_id": "1420",
        "summary": "Glare affected accuracy.",
        "findings": ["Glare."],
    }
    (directory / "diagnosis.md").write_text("# Diagnosis\nGlare affected accuracy.")

    def resolve_source(document, rows):
        (directory / "diagnosis.json").write_text(json.dumps(document))
        return attribution_task_source(
            source_snapshot, "init", reports["explain"], rows, storage
        )

    assert summary_only_attribution('{"summary":"probe","schema_version":1}')
    assert not summary_only_attribution(json.dumps(source))
    verified = resolve_source(source, [row])
    assert verified and verified["task_source_markdown"].startswith("# Diagnosis")
    assert resolve_source(source, [dict(row, attempt=2)]) is None
    assert resolve_source(dict(source, platform_task_id="unrelated"), [row]) is None
    assert resolve_source(dict(source, plan_attempt=2), [row]) is None
    assert resolve_source(source, [row, row]) is None
    (directory / "diagnosis.md").write_text("Another attempt")
    verified = resolve_source(source, [row])
    assert verified and "task_source_markdown" not in verified

    metrics = observation_report_details(complete, "p", "init", None, versions, context)
    assert [metric.value for metric in metrics.metrics] == [0.72]
    with pytest.raises(FileNotFoundError):
        observation_report_details(
            complete,
            "p",
            "init",
            None,
            versions,
            context,
            report_version_id=reports["explain"],
        )
    # A later export at the same path cannot change a published report.
    (directory / "explain.json").write_text('{"summary":"later export"}')
    original = observation_analysis_report(
        complete,
        "p",
        "init",
        reports["explain"],
        versions,
        context,
    )
    assert original["filename"] == "explain.json"
    assert json.loads(original["text"]) == analysis_body
    for state, identity in (
        (complete, reports["bench"]),
        (snapshot, reports["explain"]),
    ):
        with pytest.raises(FileNotFoundError):
            observation_analysis_report(state, "p", "init", identity, versions, context)


def test_legacy_report_rebuild_reuses_owned_source_and_keeps_the_previous_version(
    tmp_path,
):
    context = RequestContext(user_id="42")
    snapshots = FileArtifactSnapshots(tmp_path / "storage")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    project = versions.project("session", context)
    assert project is not None
    task = ExperimentTask(
        id="baseline",
        stage_id="init",
        name="Evaluate",
        outputs=(PlanOutput(name="baseline_results"),),
    )
    initial_run = ExperimentExecutionView(
        project_id="project",
        plan_sequence=1,
        run_id="project:baseline:1",
        task_id=task.id,
        task_name=task.name,
        stage_id="init",
        role_id="main",
        state="succeeded",
        report_state="not_started",
        stage_snapshot={"kind": "init"},
    )
    bound: JsonObject = {"plan_execution": [1, initial_run.run_id]}
    path = "/run/baseline.json"
    source = snapshots.path(path, context)
    source.parent.mkdir(parents=True)
    source.write_text('{"metrics":[{"label":"accuracy","value":0.55}]}')
    original = versions.save(
        project,
        delivery_key(initial_run, "output:baseline_results"),
        SaveVersion(
            kind="config",
            logical_key="baseline/baseline_results",
            source=SnapshotSource(storage_ref=path, reference_only=True),
            summary=bound,
        ),
        context,
    )
    previous = versions.save(
        project,
        delivery_key(initial_run, "report"),
        SaveVersion(
            kind="report",
            logical_key="baseline/delivery-report",
            source=SnapshotSource(text='{"metrics": []}', filename="report.json"),
            parents=[
                VersionParent(version_id=original.id, relation="baseline_results")
            ],
            summary=bound,
        ),
        context,
    )
    run = with_plan_report(initial_run, previous)
    read = Mock(return_value=b'{"metrics":[{"label":"accuracy","value":0.55}]}')
    storage = cast(EvaluationStorage, SimpleNamespace(read=read))
    _, report = rebuild_legacy_report(
        versions, storage, {task.id: task}, (run,), previous.id, "session", context
    )
    read.assert_called_once_with(path)
    assert report.id != previous.id and report.version_no == previous.version_no + 1
    assert report.manifest.parents[-1] == VersionParent(
        version_id=previous.id, relation="supersedes"
    )
    assert versions.store.get_version(project.id, previous.id) == previous
    with pytest.raises(InvalidPlanDelivery, match="invalid_output"):
        rebuild_legacy_report(
            versions, storage, {}, (run,), previous.id, "session", context
        )
    assert (
        rebuild_legacy_report(
            versions,
            storage,
            {task.id: task},
            (with_plan_report(run, report),),
            previous.id,
            "session",
            context,
        )[1]
        == report
    )
    saved = tuple(versions.store.list_versions(project.id))
    assert delivery_report(run, {"report_version_id": previous.id}, saved, {}) == report
    with pytest.raises(InvalidPlanDelivery, match="ambiguous_report"):
        _read_report(
            storage, "init", {"baseline_results": path, "other": "/run/other.json"}
        )


@pytest.mark.parametrize("version_failure", [False, True])
async def test_delivery_recovers_after_sign_in_and_a_storage_gateway_error(
    tmp_path, monkeypatch, version_failure
):
    context = RequestContext(user_id="42")
    versions = Versions(
        SQLiteVersionStore(tmp_path / "versions.db"),
        FileArtifactSnapshots(tmp_path / "storage"),
    )
    storage = cast(EvaluationStorage, Mock())
    runtime = ConversationRuntime(
        tmp_path / "sessions",
        FakeAdapter(),
        versions=versions,
        observation_storage_factory=lambda _: storage,
    )
    run = ExperimentExecutionView(
        project_id="project",
        plan_sequence=1,
        run_id="project:task:1",
        task_id="task",
        task_name="Prepare",
        role_id="main",
        state="succeeded",
        report_state="not_started",
    )
    task = ExperimentTask.model_validate(
        {
            "id": "task",
            "stage_id": "dataset",
            "name": "Prepare",
            "outputs": [{"name": "dataset_report"}],
        }
    )
    version_project = versions.project("session", context)
    assert version_project is not None
    report = versions.save(
        version_project,
        delivery_version_key(run, "report"),
        SaveVersion(
            kind="report",
            logical_key="task/delivery-report",
            source=SnapshotSource(text='{"schema_version":1}', filename="report.json"),
        ),
        context,
    )
    register = Mock(
        side_effect=VersionSnapshotError(
            "version temporarily unavailable", retryable=True
        )
        if version_failure
        else [
            EvaluationStorageUnavailableError("temporary gateway", retryable=True),
            report,
        ]
    )
    publish = AsyncMock(side_effect=OSError("temporary notification failure"))
    recheck = Mock()
    monkeypatch.setattr(conversation_runtime, "register_plan_delivery", register)
    monkeypatch.setattr(runtime, "_publish_artifacts", publish)
    monkeypatch.setattr(runtime, "_schedule_stage_analysis_recheck", recheck)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id="session",
                user_id="42",
                workspace_root=str(tmp_path / "sessions/session"),
            ),
            context,
        )
        store = runtime._store("session")
        active = runtime._active["session"]
        failed = runtime._schedule_plan_delivery(
            active, store, task, run, {}, None, retry=False
        )
        assert failed.delivery_error == "credentials_required"

        active.context = replace(context, authorization="Bearer test-only")
        pending = runtime._schedule_plan_delivery(
            active, store, task, run, {}, failed, retry=False
        )
        assert pending.report_state == "registering"
        assert pending.report_delivery_attempt == 1
        (worker,) = runtime._stage_analysis_workers.values()

        # Another unauthenticated requester cannot replace the in-flight state.
        active.context = context
        assert (
            runtime._schedule_plan_delivery(
                active, store, task, run, {}, pending, retry=False
            )
            == pending
        )
        runtime._record_execution(store, pending)
        if version_failure:
            await worker
            executions = store.load_snapshot().experiment_executions
            assert executions is not None
            (recorded,) = executions
            assert recorded.report_state == "registration_failed"
            assert recorded.delivery_error == "version_error"
            assert recorded.report_delivery_attempt == 3
            assert register.call_count == 3
            publish.assert_not_awaited()
        else:
            with pytest.raises(OSError, match="temporary notification failure"):
                await worker
            assert register.call_count == 2
            publish.assert_awaited_once()
            recheck.assert_called_once_with("session", active, store)
            executions = store.load_snapshot().experiment_executions
            assert executions is not None
            (recorded,) = executions
            assert recorded.registered_report_ids == (report.id,)
    finally:
        await runtime.close()


@pytest.mark.parametrize("stage_kind", ["dataset", "train"])
async def test_report_starts_with_evidence_before_all_outputs_are_bound(
    tmp_path, monkeypatch, stage_kind
):
    context = RequestContext(user_id="42", authorization="Bearer test-only")

    class Adapter(FakeAdapter):
        prepare_project_report = AsyncMock()

    runtime = ConversationRuntime(tmp_path / "sessions", Adapter())
    register = AsyncMock()
    monkeypatch.setattr(runtime, "_register_plan_delivery", register)
    monkeypatch.setattr(runtime, "_schedule_stage_analysis_recheck", Mock())
    run = ExperimentExecutionView(
        project_id="project",
        plan_sequence=1,
        stage_id="dataset",
        stage_snapshot={"kind": stage_kind},
        run_id="project:export:1",
        task_id="export",
        task_name="Export training data",
        role_id="main",
        platform_task_id="1547",
        state="preparing",
        report_state="not_started",
    )
    task = ExperimentTask.model_validate(
        {
            "id": "export",
            "stage_id": "dataset",
            "name": "Export training data",
            "outputs": [
                {"name": "prelabeled_messages", "kind": "dataset"},
                {"name": "dataset_report", "kind": "report"},
            ],
        }
    )
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id="session",
                user_id="42",
                workspace_root=str(tmp_path / "sessions/session"),
            ),
            context,
        )
        store = runtime._store("session")
        active = runtime._active["session"]
        waiting = runtime._schedule_plan_delivery(
            active, store, task, run, {}, None, retry=False
        )
        assert waiting.report_state == "not_started" and waiting.state == "preparing"
        assert not runtime._stage_analysis_workers

        row = {"evidence_paths": ["/workspace/data/raw_report.json"]}
        pending = runtime._schedule_plan_delivery(
            active, store, task, run, row, None, retry=False
        )
        assert pending.report_state == "registering" and pending.state == "preparing"
        assert not pending.execution_outputs
        assert len(runtime._stage_analysis_workers) == 1
        runtime._record_execution(store, pending)

        outputs = {"prelabeled_messages": "/workspace/data/train.jsonl"}
        ready = run.model_copy(update={"execution_outputs": outputs})
        result = runtime._schedule_plan_delivery(
            active,
            store,
            task,
            ready,
            {**row, "verified_outputs": outputs},
            pending,
            retry=False,
        )
        assert result.report_state == "registering"
        assert result.state == "succeeded" and result.execution_outputs == outputs
        assert result.report_evidence_key != pending.report_evidence_key
        assert (
            result.report_delivery_attempt_evidence_key == pending.report_evidence_key
        )
        runtime._record_execution(store, result)
        await asyncio.gather(*runtime._stage_analysis_workers.values())
        register.assert_awaited_once()
        executions = store.load_snapshot().experiment_executions
        assert executions is not None
        (projected,) = executions
        next_attempt = runtime._schedule_plan_delivery(
            active,
            store,
            task,
            ready,
            {**row, "verified_outputs": outputs},
            projected,
            retry=False,
        )
        await asyncio.gather(*runtime._stage_analysis_workers.values())
        assert next_attempt.report_delivery_attempt == 1
        assert (
            next_attempt.report_delivery_attempt_evidence_key
            == result.report_evidence_key
        )
        assert register.await_args is not None
        assert register.await_args.kwargs["retry_reason"] == "evidence_changed"
    finally:
        await runtime.close()


def test_dataset_summary_registers_against_the_single_declared_training_file():
    summary = {
        "report_type": "dataset_preparation",
        "n_train_records": 390,
        "label_distribution": {"pass": 130, "defect": 130, "fail": 130},
        "category_distribution": {"no_defect": 130},
    }
    storage = cast(
        EvaluationStorage,
        SimpleNamespace(read=lambda _: json.dumps(summary).encode()),
    )
    outputs = {
        "train_messages": "/run/train_messages.jsonl",
        "dataset_report": "/run/dataset_report.json",
    }
    assert _read_report(storage, "dataset", outputs)["files"] == [
        {
            "name": "train_messages",
            "path": "/workspace/run/train_messages.jsonl",
            "size_bytes": None,
            "sample_count": 390,
            "distributions": {
                "label": summary["label_distribution"],
                "category": summary["category_distribution"],
            },
        }
    ]
    with pytest.raises(InvalidPlanDelivery, match="invalid_report"):
        _read_report(storage, "dataset", {**outputs, "val": "/run/val.jsonl"})


def test_merged_dataset_summary_uses_only_the_declared_train_and_validation_files():
    summary = {
        "output_dir": "/workspace/run/merged",
        "n_train": 390,
        "n_val": 66,
        "train_labels": {"defect": 130, "fail": 130, "pass": 130},
        "val_labels": {"defect": 22, "fail": 22, "pass": 22},
    }
    storage = cast(
        EvaluationStorage,
        SimpleNamespace(read=lambda _: json.dumps(summary).encode()),
    )
    outputs = {
        "train_messages": "/run/merged/train.jsonl",
        "val_messages": "/run/merged/val.jsonl",
        "data_report": "/run/merged/data_report.json",
    }
    assert _read_report(storage, "dataset", outputs)["files"] == [
        {
            "name": f"{split}_messages",
            "path": f"/workspace/run/merged/{split}.jsonl",
            "size_bytes": None,
            "sample_count": summary[f"n_{split}"],
            "distributions": {"label": summary[f"{split}_labels"]},
        }
        for split in ("train", "val")
    ]
    with pytest.raises(InvalidPlanDelivery, match="invalid_report"):
        _read_report(
            storage, "dataset", {**outputs, "val_messages": "/other/val.jsonl"}
        )


@pytest.mark.parametrize("large_report", [False, True])
def test_checkpoint_comparison_populates_evaluation_status_and_selected_metrics(
    tmp_path,
    large_report,
):
    context = RequestContext(user_id="42")
    versions = Versions(
        SQLiteVersionStore(tmp_path / "versions.db"),
        FileArtifactSnapshots(tmp_path / "storage"),
    )
    project = ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": "session",
            "plan_sequence": 3,
            "creation_command_id": "create",
            "plan": {
                "stages": [{"id": "eval", "kind": "eval", "name": "Evaluation"}],
                "tasks": [
                    {
                        "id": "checkpoint",
                        "stage_id": "eval",
                        "kind": "model_eval",
                        "name": "Checkpoint evaluation",
                        "outputs": [{"name": "run", "kind": "report"}],
                    },
                    {
                        "id": "compare",
                        "stage_id": "eval",
                        "kind": "analysis",
                        "name": "Comparison",
                        "outputs": [{"name": "comparison", "kind": "report"}],
                    },
                ],
            },
        }
    )
    checkpoint, compare = plan_executions(
        project,
        [
            {
                "id": task.id,
                "stage_id": "eval",
                "attempt": 1,
                "business_status": "completed",
            }
            for task in project.plan.tasks
        ],
    )
    checkpoint = checkpoint.model_copy(
        update={
            "report_state": "ready",
            "report_uri": "/workspace/evaluations/reports/comparison.json",
            "metrics": {"checkpoint_comparison": {"selected_step": 9}},
        }
    )
    comparison = {
        "selected_step": 9,
        "reports": [
            {"step": 18, "status": "completed", "metrics": {"accuracy": 0.93}},
            {
                "step": 9,
                "status": "completed",
                "metrics": {
                    "accuracy": 0.27,
                    "macro_f1": 0.284,
                    "class_recalls": {"fail": 0.0},
                    "global_bbox_f1": 0.016,
                    "json_parse_rate": 0.8,
                },
            },
        ],
    }
    if large_report:
        comparison["evidence"] = "x" * (60 * 1024)
        compare = compare.model_copy(
            update={"metrics": {"checkpoint_comparison": {"selected_step": 9}}}
        )
    version_project = versions.project("session", context)
    assert version_project is not None
    artifact = versions.save(
        version_project,
        "comparison",
        SaveVersion(
            kind="report",
            logical_key="comparison",
            source=SnapshotSource(
                text=json.dumps(comparison), filename="comparison.json"
            ),
            summary={"plan_execution": [compare.plan_sequence, compare.run_id]},
        ),
        context,
    )
    snapshot = ConversationSnapshot.model_validate(
        {
            "conversation_id": "session",
            "capabilities": {},
            "project": project,
            "experiment_executions": (checkpoint, with_plan_report(compare, artifact)),
        }
    )
    node = project_observations(snapshot, project.project_id).nodes[0]
    assert node.business_status == "succeeded"
    assert node.delivery_status is None
    assert node.report_version_ids == (artifact.id,)
    details = observation_report_details(
        snapshot,
        project.project_id,
        "eval",
        None,
        versions,
        context,
        report_version_id=artifact.id,
    )
    assert details.report_version_ids == (artifact.id,)
    assert {metric.label: metric.value for metric in details.metrics} == {
        "result_accuracy": 0.27,
        "macro_f1": 0.284,
        "fail_recall": 0.0,
        "box_f1": 0.016,
        "json_valid_rate": 0.8,
    }
    in_progress = checkpoint.model_copy(
        update={"state": "running", "report_state": "not_started"}
    )
    active = snapshot.model_copy(
        update={"experiment_executions": (in_progress, compare)}
    )
    assert (
        project_observations(active, project.project_id).nodes[0].business_status
        == "running"
    )


@pytest.mark.parametrize("report_name", [None, "final_report"])
def test_evaluation_comparison_preserves_measured_metric_deltas(report_name):
    body = {
        "metrics": [
            {"label": "result_accuracy", "value": 0.47, "unit": "ratio"},
            {
                "label": "result_accuracy_delta",
                "baseline": 0.55,
                "candidate": 0.47,
                "delta": -0.08,
                "unit": "ratio",
            },
            {
                "label": "invalid_delta",
                "baseline": 0.5,
                "candidate": 0.4,
                "delta": "unknown",
            },
        ]
    }
    storage = cast(
        EvaluationStorage, SimpleNamespace(read=lambda _: json.dumps(body).encode())
    )
    document = _read_report(
        storage,
        "eval",
        {"final_report": "/run/final_report.json"},
        report_name=report_name,
    )
    assert document["metrics"] == [
        {"label": "result_accuracy", "value": 0.47, "unit": "ratio"},
        {"label": "result_accuracy_delta", "value": -0.08, "unit": "ratio"},
    ]
    assert document["issues"] == [
        {"field": "metrics[2].value", "code": "invalid_metric"}
    ]


@pytest.mark.parametrize(
    ("stage", "outputs"),
    [
        ("init", {"baseline_metrics": "/workspace/run/baseline.json"}),
        (
            "dataset",
            {
                "studio_dataset": "/workspace/run/dataset",
                "dataset_report": "/workspace/run/dataset_report.json",
            },
        ),
        ("train", {"lora_checkpoint": "/workspace/run/checkpoint"}),
        ("eval", {"eval_report": "/workspace/run/eval.json"}),
    ],
)
def test_completed_plan_outputs_register_once_and_recover(
    stage, outputs, tmp_path, monkeypatch
):
    context = RequestContext(user_id="42")
    snapshots = FileArtifactSnapshots(tmp_path / "storage")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    root = snapshots.user_root(context)
    (root / "run/dataset").mkdir(parents=True)
    (root / "run/checkpoint").mkdir()
    (root / "run/dataset/train.jsonl").write_text("{}\n")
    dataset_report = {
        "splits": {
            "train": {
                "file": "/workspace/run/dataset/train.jsonl",
                "n_records": 1,
                "labels": {"pass": 1},
            }
        }
    }
    for name, body in [
        ("dataset_report", dataset_report),
        (
            "baseline",
            {
                "summary": "Baseline accuracy was 0.5.",
                "metrics": [{"label": "accuracy", "value": 0.5, "unit": "ratio"}],
            },
        ),
        ("eval", {"metrics": [{"label": "accuracy", "value": 0.75, "unit": "ratio"}]}),
    ]:
        (root / "run" / f"{name}.json").write_text(json.dumps(body))

    def local_path(reference: str) -> Path:
        return snapshots.path(reference, context)

    storage = cast(
        EvaluationStorage,
        SimpleNamespace(
            read=lambda ref: local_path(ref).read_bytes(),
            list=lambda ref: {file.name for file in local_path(ref).iterdir()},
        ),
    )
    project = ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": "session",
            "plan_sequence": 3,
            "creation_command_id": "create",
            "plan": {
                "stages": [{"id": "stage", "kind": stage, "name": stage}],
                "tasks": [
                    {
                        "id": "task",
                        "stage_id": "stage",
                        "name": "Run stage",
                        "outputs": [{"name": name} for name in outputs],
                    }
                ],
            },
        }
    )
    row = {
        "id": "task",
        "stage_id": "stage",
        "attempt": 1,
        "business_status": "completed",
        "verified_outputs": outputs,
    }
    (run,) = plan_executions(project, [row])
    task = project.plan.tasks[0]
    in_progress = {**row, "business_status": "in_progress"}
    history = (
        TimelineOperation(
            item_id="write",
            started_seq=1,
            completed_seq=2,
            name="write",
            status="completed",
            arguments={
                "path": "public_data/workflowPLAN.json",
                "content": json.dumps(
                    {
                        "plan": project.plan.model_dump(mode="json"),
                        "task_records": {"task": in_progress},
                    }
                ),
            },
        ),
        TimelineOperation(
            item_id="edit",
            started_seq=3,
            completed_seq=4,
            name="edit",
            status="completed",
            arguments={
                "path": "public_data/workflowPLAN.json",
                "edits": [
                    {"oldText": json.dumps(in_progress), "newText": json.dumps(row)}
                ],
            },
        ),
    )
    recovery = ConversationSnapshot.model_validate(
        {
            "conversation_id": "session",
            "capabilities": {},
            "timeline": history,
            "project": project,
            "experiment_executions": (run,),
        }
    )
    (restored_row,) = recover_plan_delivery_rows(recovery, project)
    assert restored_row["verified_outputs"] == outputs
    assert not recover_plan_delivery_rows(
        recovery.model_copy(update={"experiment_executions": ()}), project
    )
    with pytest.raises(InvalidPlanDelivery, match="missing_output"):
        register_plan_delivery(
            versions,
            storage,
            task,
            run,
            {**row, "verified_outputs": {}},
            "session",
            context,
        )
    save = snapshots.save

    def fail_report_once(source, target, request_context):
        if source.text is not None:
            raise OSError("simulated snapshot interruption")
        return save(source, target, request_context)

    with monkeypatch.context() as patch:
        patch.setattr(snapshots, "save", fail_report_once)
        with pytest.raises(ValueError, match="snapshot not completed"):
            register_plan_delivery(
                versions, storage, task, run, restored_row, "session", context
            )
    version_project = versions.project("session", context, create=False)
    assert version_project is not None
    partial = tuple(versions.store.list_versions(version_project.id))
    assert sum(item.state == "reference_only" for item in partial) == len(outputs)
    assert sum(item.state == "failed" for item in partial) == 1

    # Re-open the version store and reconcile before publishing a run update.
    restarted = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    register_plan_delivery(restarted, storage, task, run, row, "session", context)
    saved = tuple(restarted.store.list_versions(version_project.id))
    assert {item.id for item in saved} == {item.id for item in partial}
    register_plan_delivery(restarted, storage, task, run, row, "session", context)
    assert tuple(restarted.store.list_versions(version_project.id)) == saved
    assert len(saved) == len(outputs) + 1
    report = delivery_report(run, row, saved, {})
    assert report is not None
    (new_attempt,) = plan_executions(project, [{**row, "attempt": 2}])
    assert (
        delivery_report(new_attempt, {"report_version_id": report.id}, saved, {})
        is None
    )
    bound_run = with_plan_report(run, report)
    bound_row = {**row, "report_version_id": report.id}
    assert (
        len(ready_stage_analyses(project, [bound_row], (bound_run,), (), saved, []))
        == 1
    )
    snapshot = ConversationSnapshot.model_validate(
        {
            "conversation_id": "session",
            "capabilities": {},
            "project": project,
            "experiment_executions": (bound_run,),
        }
    )
    node = project_observations(snapshot, project.project_id).nodes[0]
    assert node.delivery_status is None
    assert node.report_version_ids == (report.id,)
    details = observation_report_details(
        snapshot, project.project_id, "stage", None, versions, context
    )
    assert details.report_version_ids == (report.id,)
    if stage == "dataset":
        assert details.files[0].sample_count == 1
        assert details.files[0].distributions == {"label": {"pass": 1}}
    if stage in {"init", "eval"}:
        assert details.metrics[0].label == "accuracy"
    if stage == "init":
        assert details.summaries == ("Baseline accuracy was 0.5.",)


@pytest.mark.parametrize(
    ("stage", "role"),
    [
        ("init", "baseline_analysis"),
        ("dataset", "dataset_analysis"),
        ("train", "train_analysis"),
        ("eval", "evaluation_analysis"),
    ],
)
@pytest.mark.parametrize("source", ["workspace", "shared", "platform", "reserved"])
async def test_stage_agent_delivers_from_raw_evidence(
    stage, role, source, preparation_setup, tmp_path, monkeypatch
):
    platform = source == "platform"
    preparation, owner, _ = preparation_setup
    scope = owner.conversation_id
    context = RequestContext(
        user_id=owner.user_id,
        profile_id=owner.profile_id,
        authorization="Bearer test-only",
    )
    project = ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": scope,
            "plan_sequence": 1,
            "creation_command_id": "start",
            "plan": {
                "stages": [{"id": "s", "kind": stage, "name": stage}],
                "tasks": [
                    {
                        "id": "work",
                        "stage_id": "s",
                        "name": "approved task",
                        "outputs": [{"kind": "report", "name": "primary"}],
                    }
                ],
            },
        }
    )
    snapshots = FileArtifactSnapshots(tmp_path / "artifacts")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)

    def write(path, data):
        target = snapshots.path(path, context)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    storage = Mock(
        spec=EvaluationStorage,
        write=write,
        read=lambda p: snapshots.path(p, context).read_bytes(),
        list=lambda p: {q.name for q in snapshots.path(p, context).iterdir()},
    )
    write("/raw/result.json", b'{"score":0.5}')

    class Adapter(FakeAdapter):
        calls = 0

        async def prepare_project_report(
            self, handle, assigned_role, evidence, context, tool
        ):
            self.calls += 1
            assert assigned_role == role
            live = (await runtime.get_snapshot(scope, context)).active_subagents
            assert [(item.role, item.task_name) for item in live] == [
                (role, "approved task")
            ]
            assert "error" in await tool(
                "read_evidence", {"path": "/workspace/another/result.json"}
            )
            inspected = await tool(
                "read_evidence", {"path": "/workspace/raw/result.json"}
            )
            assert json.loads(inspected["text"])["score"] == 0.5
            invalid = await tool("submit_report", {"outputs": {}, "report": {}})
            assert invalid["field"] == "schema_version"
            body = {"schema_version": 1, "metrics": [{"label": "score", "value": 0.5}]}
            if stage == "dataset":
                body["files"] = [
                    {
                        "path": "/workspace/raw/result.json",
                        "name": "validation",
                        "sample_count": 1,
                    }
                ]
            assert await tool("submit_report", {"outputs": {}, "report": body}) == {
                "accepted": True
            }

    # A temporary registration failure must reuse the already validated report.
    if platform and stage == "train":

        def register_on_retry(*args, **kwargs):
            if register.call_count == 1:
                raise OSError("temporary storage failure")
            return register_plan_delivery(*args, **kwargs)

        register = Mock(side_effect=register_on_retry)
        monkeypatch.setattr(conversation_runtime, "register_plan_delivery", register)

    adapter = Adapter()
    root = tmp_path / "sessions"
    runtime = ConversationRuntime(
        root,
        adapter,
        preparation_store=preparation,
        versions=versions,
        observation_storage_factory=lambda _: storage,
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    policy = PreparationPolicy.model_validate(
        {"workflow_nodes": [{"id": stage, "name": stage}]}
    )
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=scope,
                user_id=context.user_id,
                profile_id=context.profile_id,
                workspace_root=str(root / scope),
                preparation_policy=policy,
                tool_allowlist=("product_versions",),
            ),
            context,
        )
        path = root / scope / PLAN_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "tasks": [
                        {
                            "id": "work",
                            "stage_id": "s",
                            "business_status": "completed",
                            "evidence_paths": ["/workspace/raw/result.json"],
                        }
                    ]
                }
            )
        )
        active, store = runtime._active[scope], runtime._store(scope)
        reserved = None
        if source == "reserved":
            version_project = versions.project(scope, context)
            assert version_project is not None
            schedule = runtime._schedule_plan_delivery

            def reserve_for_scheduled_evidence(*args, **kwargs):
                nonlocal reserved
                scheduled = schedule(*args, **kwargs)
                if reserved is None and scheduled.report_state == "registering":
                    reserved = versions.store.reserve_version(
                        version_project,
                        delivery_version_key(scheduled, "report"),
                        SaveVersion(
                            kind="report",
                            logical_key="work/delivery-report",
                            source=SnapshotSource(
                                text='{"schema_version":1}', filename="report.json"
                            ),
                            summary={
                                "plan_execution": [
                                    scheduled.plan_sequence,
                                    scheduled.run_id,
                                ],
                            },
                        ),
                    )
                    assert reserved.state == "pending"
                return scheduled

            monkeypatch.setattr(
                runtime, "_schedule_plan_delivery", reserve_for_scheduled_evidence
            )
        if source == "shared":
            path.unlink()
            mirror = {
                "plan": project.plan.model_dump(mode="json"),
                "tasks": [
                    {"id": "work", "stage_id": "s", "business_status": "pending"}
                ],
                "runtime": {
                    "project_id": None,
                    "conversation_id": scope,
                    "tasks": {
                        "work": {
                            "business_status": "completed",
                            "attempt": 1,
                            "evidence_paths": ["/workspace/raw/result.json"],
                        }
                    },
                },
            }

            def write_mirror():
                write("/public_data/workflowPLAN.json", json.dumps(mirror).encode())

            for key, value in [
                ("conversation_id", "other"),
                ("project_id", "other"),
                ("plan_sequence", project.plan_sequence + 1),
            ]:
                metadata = mirror["runtime"]
                original = metadata.get(key)
                metadata[key] = value
                write_mirror()
                await runtime._capture_plan_progress(active, store)
                assert not runtime._stage_analysis_workers
                metadata[key] = original
            mirror["plan"]["goal"] = "different plan"
            write_mirror()
            await runtime._capture_plan_progress(active, store)
            assert not runtime._stage_analysis_workers
            mirror["plan"]["goal"] = project.plan.goal
            write_mirror()
        if platform:
            # The callback may arrive before the Main Agent writes its first task row.
            path.write_text('{"tasks":[]}')
            bound = runtime._ensure_plan_attempt(store, project, "work")
            assert bound is not None
            runtime._record_execution(
                store, bound.model_copy(update={"platform_task_id": "own"})
            )
            store.append(
                ProductEvent(
                    conversation_id=scope,
                    type="external_task.submitted",
                    payload={
                        "task_id": "own",
                        "kind": "workflow_run",
                        "status": "running",
                        "output_dir": "/raw",
                        "submitted_at": "2026-11-27T00:00:00Z",
                        "updated_at": "2026-11-27T00:00:00Z",
                    },
                )
            )
            await runtime._capture_plan_progress(active, store)
            assert adapter.calls == 0 and not runtime._stage_analysis_workers
            store.append(
                ProductEvent(
                    conversation_id=scope,
                    type="external_task.completed",
                    payload={
                        "task_id": "own",
                        "status": "succeeded",
                        "output_dir": "/raw",
                    },
                )
            )
        await asyncio.gather(
            runtime._capture_plan_progress(active, store),
            runtime._capture_plan_progress(active, store),
        )
        await asyncio.gather(*runtime._stage_analysis_workers.values())
        await runtime._capture_plan_progress(active, store)
        run = runtime._plan_attempt(store.load_snapshot(), project, "work")
        assert run and run.report_state == "ready", run
        assert run.registered_report_ids and run.delivery_outputs["primary"]
        assert adapter.calls == (0 if reserved else 1)
        if reserved:
            assert run.registered_report_ids == (reserved.id,)
        assert (
            runtime._schedule_plan_delivery(
                active,
                store,
                project.plan.tasks[0],
                run.model_copy(update={"report_state": "not_started", "artifacts": ()}),
                {"evidence_paths": ["/workspace/raw/result.json"]},
                run,
                retry=False,
            )
            == run
        )
        assert not runtime._stage_analysis_workers
        await runtime._capture_plan_progress(active, store)
        handoffs = [
            e
            for e in store.replay()
            if e.type == "task.queued" and e.payload.get("kind") == "report_handoff"
        ]
        assert len(handoffs) == 1
        assert (
            handoffs[0].payload["task_id"]
            == f"report-handoff:{run.registered_report_ids[0]}"
        )
        assert not any(
            e.type == "message.completed" and e.payload.get("execution_notice")
            for e in store.replay()
        )
        assert not (await runtime.get_snapshot(scope, context)).active_subagents
        updates = [
            e.payload["activity"]
            for e in store.replay()
            if e.type == "subagent.activity"
        ]
        if reserved:
            assert updates == []
        else:
            assert isinstance(updates[0], dict) and updates[0]["tool"] is None
            assert updates[-1] is None
            assert [
                a["tool"] for a in updates if isinstance(a, dict) and a["tool"]
            ] == ["read_evidence"] * 2 + ["submit_report"] * 2
    finally:
        await runtime.close()


def test_html_evaluation_reads_metrics_from_its_bound_evidence_only(tmp_path):
    context = RequestContext(user_id="42")
    versions = Versions(
        SQLiteVersionStore(tmp_path / "versions.db"),
        FileArtifactSnapshots(tmp_path / "storage"),
    )
    project = ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": "session",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {
                "stages": [{"id": "eval", "kind": "eval", "name": "Evaluation"}],
                "tasks": [
                    {
                        "id": "test",
                        "stage_id": "eval",
                        "kind": "model_eval",
                        "name": "Test",
                        "outputs": [{"name": "report", "kind": "report"}],
                    }
                ],
            },
        }
    )
    (run,) = plan_executions(
        project,
        [
            {
                "id": "test",
                "stage_id": "eval",
                "business_status": "completed",
                "attempt": 1,
            }
        ],
    )
    run = run.model_copy(
        update={
            "report_input_paths": ("/workspace/evaluations/reports/run-9/metrics.json",)
        }
    )
    vp = versions.project("session", context)
    assert vp is not None
    artifact = versions.save(
        vp,
        "evaluation",
        SaveVersion(
            kind="report",
            logical_key="test",
            source=SnapshotSource(
                text="<html>" + ("x" * 60 * 1024) + "</html>", filename="report.html"
            ),
            summary={"plan_execution": [run.plan_sequence, run.run_id]},
        ),
        context,
    )
    snapshot = ConversationSnapshot.model_validate(
        {
            "conversation_id": "session",
            "capabilities": {},
            "project": project,
            "experiment_executions": (with_plan_report(run, artifact),),
        }
    )
    loaded = []

    def read(path):
        loaded.append(path)
        return json.dumps({"accuracy": 0.8, "macro_f1": 0.79}).encode()

    details = observation_report_details(
        snapshot,
        project.project_id,
        "eval",
        None,
        versions,
        context,
        report_version_id=artifact.id,
        load_dataset_source=read,
    )
    assert details.report_version_ids == (artifact.id,)
    assert {m.label: m.value for m in details.metrics} == {
        "result_accuracy": 0.8,
        "macro_f1": 0.79,
    }
    assert loaded == ["/evaluations/reports/run-9/metrics.json"]

    # A checkpoint has a registered HTML report while selection is still pending.
    # Its metrics may use rubric-specific names and have no legacy accuracy alias.
    scores = {"micro_f1": 0.08135, "micro_recall": 0.08266}
    order = ["micro_f1", "micro_recall"]
    for data in (
        {**scores, "ranking_order": order},
        {"metrics": scores, "ranking_order": order},
        {"metrics": {**scores, "ranking_order": order}},
    ):
        interim = observation_report_details(
            snapshot,
            project.project_id,
            "eval",
            None,
            versions,
            context,
            load_dataset_source=lambda path: json.dumps(data).encode(),
        )
        assert interim.report_version_ids == (artifact.id,)
        assert not interim.issues
        assert interim.primary_metric is None
        assert [(m.label, m.value, m.unit) for m in interim.metrics] == [
            ("micro_f1", 0.08135, "ratio"),
            ("micro_recall", 0.08266, "ratio"),
        ]
    invalid = observation_report_details(
        snapshot,
        project.project_id,
        "eval",
        None,
        versions,
        context,
        load_dataset_source=lambda path: json.dumps(
            {
                "ranking_order": ["missing", "flag", "score", "tag"],
                "flag": True,
                "score": float("nan"),
                "tag": "wrong",
            }
        ).encode(),
    )
    assert not invalid.report_version_ids and not invalid.metrics
    assert [issue.code for issue in invalid.issues] == ["invalid_report"]
    unbound = snapshot.model_copy(
        update={
            "experiment_executions": (
                with_plan_report(
                    run.model_copy(update={"report_input_paths": ()}), artifact
                ),
            )
        }
    )
    with pytest.raises(ValueError, match="Selected observation report is invalid"):
        observation_report_details(
            unbound,
            project.project_id,
            "eval",
            None,
            versions,
            context,
            report_version_id=artifact.id,
            load_dataset_source=read,
        )

    def unavailable(_path):
        from pyromind_runtime.ports.storage import EvaluationStorageUnavailableError

        raise EvaluationStorageUnavailableError("Storage temporarily unavailable")

    from pyromind_runtime.ports.storage import EvaluationStorageUnavailableError

    with pytest.raises(EvaluationStorageUnavailableError):
        observation_report_details(
            snapshot,
            project.project_id,
            "eval",
            None,
            versions,
            context,
            report_version_id=artifact.id,
            load_dataset_source=unavailable,
        )


@pytest.mark.parametrize("verified", [True, False])
async def test_train_prefetch_scopes_model_metadata_to_current_output(verified):
    from pyromind_runtime.application.report_agent import prepare_report_outputs

    model = "/workspace/run/final_model"
    config = f"{model}/config.json"
    raw = b'{"model_type":"qwen3vl","token":"private"}'
    storage = Mock(
        read_evidence_range=Mock(side_effect=[raw, b'{"model_type":"different"}'])
    )
    storage.list.return_value = {
        "config.json",
        "../trainer_state.json",
        "weights.bin",
        "final_model",
        "args.json",
    }
    task = ExperimentTask.model_validate(
        {
            "id": "train",
            "stage_id": "train",
            "name": "Train",
            "outputs": [
                {"name": "final_model", "kind": "model"},
                {"name": "report", "kind": "report"},
            ],
        }
    )
    run = ExperimentExecutionView(
        project_id="p",
        plan_sequence=1,
        stage_id="train",
        stage_snapshot={"kind": "train"},
        run_id="run",
        task_id=task.id,
        task_name=task.name,
        role_id="main",
        state="succeeded",
        report_state="registering",
        report_evidence_key="current",
        execution_outputs={"final_model": model} if verified else {},
    )

    class Checked(Exception):
        pass

    async def prepare(handle, role, evidence, context, tool):
        if verified:
            assert evidence["prefetched_evidence"] == [
                {"path": config, "fields": {"model_type": "qwen3vl"}}
            ]
            storage.list.assert_called_once_with("/run/final_model")
            storage.read_evidence_range.assert_called_once_with(
                "/run/final_model/config.json", 0, 16384
            )
            assert (
                await tool(
                    "read_evidence", {"path": "/workspace/run/checkpoint-2/config.json"}
                )
            )["code"] == "evidence_path_out_of_scope"
            changed = await tool(
                "submit_report",
                {
                    "report": {
                        "schema_version": 1,
                        "summary": "Verified output model",
                        "metrics": [],
                    }
                },
            )
            assert changed["error"] == "evidence_changed"
        else:
            assert "prefetched_evidence" not in evidence
            storage.list.assert_not_called()
            storage.read_evidence_range.assert_not_called()
        raise Checked

    with pytest.raises(Checked):
        await prepare_report_outputs(
            Mock(spec=ProjectReportAgent, prepare_project_report=prepare),
            SessionHandle(
                session_id="session",
                adapter_session_ref="session",
                capabilities=HarnessCapabilities(),
            ),
            RequestContext(user_id="42"),
            storage,
            task,
            run,
            {"verified_outputs": {"final_model": model}},
            (),
            lambda _: None,
            is_current=lambda: True,
        )
    storage.write.assert_not_called()


@pytest.mark.parametrize("mode", ["matching", "wrong_task", "wrong_model", "missing"])
def test_model_only_training_report_binds_terminal_facts(tmp_path, mode):
    context = RequestContext(user_id="owner")
    snapshots = FileArtifactSnapshots(tmp_path / "storage")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    root = snapshots.user_root(context)
    (root / "run/final_model").mkdir(parents=True)
    (root / "run/final_model/config.json").write_text("{}")
    model = "/workspace/run/final_model"
    storage = Mock(spec=EvaluationStorage)
    storage.list.side_effect = lambda path: {
        p.name for p in snapshots.path(path, context).iterdir()
    }
    task = ExperimentTask.model_validate(
        {
            "id": "train",
            "stage_id": "train",
            "name": "Train",
            "kind": "train_run",
            "outputs": [{"name": "final_model", "kind": "model"}],
        }
    )
    run = ExperimentExecutionView(
        project_id="p",
        plan_sequence=1,
        stage_id="train",
        stage_snapshot={"kind": "train"},
        run_id="run",
        task_id=task.id,
        task_name=task.name,
        role_id="main",
        state="succeeded",
        report_state="registering",
        platform_task_id="4913",
        execution_outputs={
            "final_model": model
            if mode != "wrong_model"
            else "/workspace/other/final_model"
        },
    )
    counters = {
        "platform_task_id": "4913" if mode != "wrong_task" else "other",
        "trainer_state": {"global_step": 2, "max_steps": 2, "epoch": 0.125},
        "training_log_summary": {
            "reward": {"mean": 0, "count": 2},
            "loss": {"mean": 0.75, "count": 1},
        },
    }
    row = {"verified_outputs": {"final_model": model}}
    report = register_plan_delivery(
        versions,
        storage,
        task,
        run,
        row,
        "session",
        context,
        training_counters=counters if mode != "missing" else None,
    )
    document = json.loads(snapshots.read_text(snapshot_result(report), context))
    storage.read.assert_not_called()
    expected = (
        {
            "global_step": 2,
            "max_steps": 2,
            "epoch": 0.125,
            "reward_logged_mean": 0,
            "reward_log_count": 2,
            "loss_logged_mean": 0.75,
            "loss_log_count": 1,
        }
        if mode == "matching"
        else {}
    )
    assert {m["label"]: m["value"] for m in document["metrics"]} == expected
    again = register_plan_delivery(
        versions, storage, task, run, row, "session", context
    )
    assert again.id == report.id
