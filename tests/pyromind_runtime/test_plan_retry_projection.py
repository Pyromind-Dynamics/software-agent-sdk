import json
from typing import Literal

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.plan_execution import (
    PLAN_PATH,
    accepts_pending_retry,
    next_approved_task,
    plan_executions,
    read_plan_tasks,
    restore_saved_data_status,
    validate_plan_write,
    with_platform_states,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    ExternalTaskState,
    TimelineOperation,
)

from .fake_adapter import FakeAdapter


def test_wrapped_plan_joins_status_by_task_id_and_named_outputs_by_filename():
    tasks = [{"id": "data", "outputs": [{"name": "val"}, {"name": "train"}]}]
    states = {
        "data": {
            "business_status": "completed",
            "verified_outputs": [
                "/workspace/a/train.jsonl",
                "/workspace/a/val.jsonl",
                "/workspace/b/val.jsonl",
                "/workspace/unrelated.txt",
            ],
        }
    }
    (row,) = read_plan_tasks(
        json.dumps({"plan": {"tasks": tasks}, "task_states": states})
    )
    assert row["business_status"] == "completed"
    assert row["verified_outputs"] == {"train": "/workspace/a/train.jsonl"}


def test_verified_baseline_report_uses_the_single_canonical_platform_report():
    task = {"id": "baseline", "outputs": [{"name": "baseline_report"}]}
    state = {
        "verified_outputs": [
            "/workspace/metrics.json",
            "/workspace/report.json",
            "/workspace/evaluation_report.html",
        ]
    }
    rows = read_plan_tasks(
        json.dumps({"plan": {"tasks": [task]}, "task_states": {"baseline": state}})
    )
    assert rows[0]["verified_outputs"] == {"baseline_report": "/workspace/report.json"}


def test_runtime_task_list_preserves_execution_evidence_by_approved_id():
    plan = {"tasks": [{"id": "data", "outputs": [{"name": "train"}]}]}
    record = {
        "task_id": "data",
        "attempt": 1,
        "business_status": "completed",
        "verified_outputs": {"train": "/workspace/data/train.jsonl"},
    }
    document = {"plan": plan, "runtime": {"tasks": [record]}}
    text = json.dumps(document)
    validate_plan_write(text)
    (row,) = read_plan_tasks(text)
    assert row["business_status"] == "completed"
    assert row["verified_outputs"] == record["verified_outputs"]

    document["runtime"]["tasks"].append(record)
    with pytest.raises(ValueError, match="Duplicate runtime task"):
        validate_plan_write(json.dumps(document))


@pytest.mark.parametrize("include_task_list", [False, True])
def test_runtime_task_map_projects_the_completed_baseline_on_its_bound_attempt(
    include_task_list,
):
    task = {
        "id": "bench_base",
        "stage_id": "init",
        "name": "Baseline",
        "outputs": [{"name": "baseline_report", "kind": "report"}],
    }
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "c",
            "plan_sequence": 6,
            "creation_command_id": "create",
            "plan": {
                "stages": [{"id": "init", "name": "Init", "kind": "init"}],
                "tasks": [task],
            },
        }
    )
    (queued,) = plan_executions(
        project, [{**task, "attempt": 1, "business_status": "pending"}]
    )
    bound = queued.model_copy(update={"platform_task_id": "1372"})
    outputs = {"baseline_report": "/workspace/results/baseline_report.json"}
    record = {
        "attempt": 1,
        "platform_task_id": "1372",
        "business_status": "completed",
        "verified_outputs": outputs,
    }
    document = {
        "project_id": "p",
        "runtime": {"tasks": {"bench_base": record, "unknown-task": record}},
    }
    if include_task_list:
        document["plan"] = {"tasks": [{"id": "bench_base"}]}
    rows = read_plan_tasks(json.dumps(document), project)
    (row,) = rows
    assert row["verified_outputs"] == outputs
    assert row["stage_id"] == "init"
    (completed,) = plan_executions(project, rows, registered=[bound])
    assert completed.run_id == bound.run_id
    assert completed.state == "succeeded"
    assert not list(plan_executions(project, rows, registered=[queued]))
    record["stage_id"] = "train"
    with pytest.raises(ValueError, match="stage_id must match"):
        read_plan_tasks(json.dumps(document), project)


@pytest.mark.parametrize("attempt", [1, 2])
def test_old_ledger_definition_reads_appended_approved_runtime_task(attempt):
    old_task = {"id": "train_r1", "stage_id": "train", "name": "Round 1"}
    new_task = {"id": "train_r2", "stage_id": "train_r2", "name": "Round 2"}
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "c",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {
                "stages": [
                    {"id": "train", "name": "Train", "kind": "train"},
                    {"id": "train_r2", "name": "Train R2", "kind": "train"},
                ],
                "tasks": [old_task, new_task],
            },
        }
    )
    record = {"attempt": attempt, "business_status": "pending"}
    document = {
        "plan": {"tasks": [old_task]},
        "runtime": {
            "tasks": {
                "train_r1": {"business_status": "completed"},
                "train_r2": record,
                "unapproved": record,
            }
        },
    }
    rows = read_plan_tasks(json.dumps(document), project)
    assert [row["id"] for row in rows] == ["train_r1", "train_r2"]
    assert rows[0]["business_status"] == "completed"
    assert rows[1]["attempt"] == attempt
    runs = list(plan_executions(project, rows))
    assert runs[-1].run_id == f"p:train_r2:{attempt}"
    record["stage_id"] = "train"
    with pytest.raises(ValueError, match="stage_id must match"):
        read_plan_tasks(json.dumps(document), project)


def test_nested_plan_restores_saved_local_data_completion():
    task = {"id": "data_task", "stage_id": "data", "name": "Prepare data"}
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "c",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {
                "stages": [{"id": "data", "name": "Data", "kind": "dataset"}],
                "tasks": [task],
            },
        }
    )
    record = {
        "plan_task_id": "data_task",
        "plan_attempt": 1,
        "business_status": "completed",
        "verified_outputs": {"dataset": "/workspace/results.jsonl"},
    }
    stored = json.dumps({"tasks": [task], "runtime": {"tasks": {"data_task": record}}})
    (queued,) = plan_executions(project, [{**task, "business_status": "pending"}])
    saved = TimelineOperation(
        item_id="write",
        started_seq=1,
        completed_seq=2,
        status="completed",
        name="write",
        arguments={"path": PLAN_PATH, "content": stored},
    )
    snapshot = ConversationSnapshot(
        conversation_id="c",
        capabilities=HarnessCapabilities(),
        project=project,
        experiment_executions=(queued,),
        timeline=(saved,),
    )
    assert read_plan_tasks(stored)[0]["verified_outputs"] == record["verified_outputs"]
    completed = restore_saved_data_status(snapshot).experiment_executions
    assert completed and completed[0].state == "succeeded"
    assert completed[0].platform_task_id is None
    later_edit = saved.model_copy(
        update={"name": "edit", "item_id": "editing", "completed_seq": 4}
    )
    edited = snapshot.model_copy(update={"timeline": (saved, later_edit)})
    assert restore_saved_data_status(edited) == edited


def test_two_failed_attempts_then_accepted_training_result(tmp_path):
    task = {"id": "sft_train", "stage_id": "train", "name": "SFT"}
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "c",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {"stages": [{"id": "train", "name": "Train"}], "tasks": [task]},
        }
    )
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    (tmp_path / "c").mkdir()
    store = runtime._store("c")
    store.create(
        ConversationSnapshot(conversation_id="c", capabilities=HarnessCapabilities()),
        user_id="owner",
    )

    attempts: list[tuple[str, Literal["failed", "succeeded"]]] = [
        ("1269", "failed"),
        ("1270", "failed"),
        ("1271", "succeeded"),
    ]
    for attempt, (task_id, status) in enumerate(attempts, start=1):
        (run,) = plan_executions(
            project,
            [{**task, "plan_attempt": attempt, "business_status": "in_progress"}],
        )
        runtime._record_execution(
            store, run.model_copy(update={"platform_task_id": task_id})
        )
        external = ExternalTaskState(
            task_id=task_id,
            kind="workflow_run",
            status=status,
            submitted_at="2026-11-23T04:00:00Z",
            updated_at="2026-11-23T04:00:01Z",
        )
        store.append(
            ProductEvent(
                conversation_id="c",
                type="external_task.submitted",
                payload=external.model_copy(update={"status": "pending"}).model_dump(
                    mode="json"
                ),
            )
        )
        store.append(
            ProductEvent(
                conversation_id="c",
                type="external_task.completed",
                payload=external.model_dump(mode="json"),
            )
        )
    snapshot = store.load_snapshot()
    runs = snapshot.experiment_executions
    projected = with_platform_states(snapshot).experiment_executions
    assert runs and projected
    assert projected[-1].state == "waiting_analysis"
    completed = {**task, "business_status": "completed"}
    for identity in [
        {"plan_attempt": 3, "actual_platform_task_id": "1271"},
        {"attempt": 3},
        {"platform_task_id": "1271"},
    ]:
        (update,) = plan_executions(
            project, [{**completed, **identity}], registered=runs
        )
        assert update.run_id == runs[-1].run_id
        assert update.platform_task_id is None
        runtime._record_execution(store, update)
        after = with_platform_states(store.load_snapshot()).experiment_executions
        assert after
        assert [(r.platform_task_id, r.state) for r in after] == [
            ("1269", "failed"),
            ("1270", "failed"),
            ("1271", "succeeded"),
        ]
    for ambiguous in [
        {},
        {"attempt": 1, "plan_attempt": 3},
        {"attempt": 1, "platform_task_id": "1271"},
        {"actual_platform_task_id": "unregistered"},
    ]:
        assert not list(
            plan_executions(project, [{**completed, **ambiguous}], registered=runs)
        )


def test_sdk_plan_completion_is_projected_against_the_registered_attempt():
    task = {"id": "ds_prelabel", "stage_id": "ds", "name": "Prelabel"}
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "c",
            "plan_sequence": 3,
            "creation_command_id": "create",
            "plan": {
                "stages": [{"id": "ds", "name": "Dataset", "kind": "dataset"}],
                "tasks": [task],
            },
        }
    )
    (queued,) = plan_executions(project, [{**task, "business_status": "pending"}])
    receipt = queued.model_copy(update={"platform_task_id": "1366"})
    saved = {
        "plan_task_id": "ds_prelabel",
        "stage_id": "ds",
        "attempt": 1,
        "platform_task_id": "1366",
        "business_status": "completed",
        "verified_outputs": {"sft_train_messages": "/workspace/dataset/train.jsonl"},
    }

    def project_rows(row):
        rows = read_plan_tasks(json.dumps({"tasks": [row]}), project)
        return list(plan_executions(project, rows, registered=[receipt]))

    (completed,) = project_rows(saved)
    assert completed.run_id == receipt.run_id and completed.state == "succeeded"
    with pytest.raises(ValueError, match="id and plan_task_id must match"):
        project_rows({**saved, "id": "ds_prelabel", "plan_task_id": "other"})
    assert not project_rows({**saved, "platform_task_id": "unregistered"})


def test_runtime_task_map_uses_approved_tasks_and_bound_receipts():
    task = {"id": "prelabel", "stage_id": "data", "name": "Prepare data"}
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "c",
            "plan_sequence": 3,
            "creation_command_id": "create",
            "plan": {
                "goal": "Train on labeled samples",
                "stages": [{"id": "data", "name": "Data", "kind": "dataset"}],
                "tasks": [{**task, "outputs": [{"name": "messages"}]}],
            },
        }
    )
    (queued,) = plan_executions(project, [{**task, "business_status": "pending"}])
    bound = queued.model_copy(update={"platform_task_id": "1379"})
    record = {
        "stage_id": "data",
        "attempt": 1,
        "platform_task_id": "1379",
        "business_status": "completed",
        "verified_outputs": {"messages": "/workspace/train.jsonl"},
    }

    def project_record(**updates):
        records = {"unplanned": record, "prelabel": {**record, **updates}}
        rows = read_plan_tasks(
            json.dumps(
                {
                    "project_plan": {"goal": project.plan.goal},
                    "runtime": {"tasks": records},
                }
            ),
            project,
        )
        return rows, list(plan_executions(project, rows, registered=[bound]))

    (row,), (completed,) = project_record()
    assert row["verified_outputs"] == record["verified_outputs"]
    assert completed.run_id == bound.run_id and completed.state == "succeeded"
    for conflict in [
        {"id": "other"},
        {"task_id": "other"},
        {"stage_id": "train"},
        {"plan_task_id": "other"},
    ]:
        with pytest.raises(ValueError, match="approved Project.*workflowPLAN.json"):
            project_record(**conflict)
    for mismatch in [{"attempt": 2}, {"platform_task_id": "different"}]:
        assert not project_record(**mismatch)[1]

    records_only = {
        "project_id": project.project_id,
        "runtime": {"tasks": {"prelabel": record}},
    }
    assert read_plan_tasks(json.dumps(records_only), project) == [row]
    records_only["project_id"] = "another-project"
    with pytest.raises(ValueError, match="approved project ID"):
        read_plan_tasks(json.dumps(records_only), project)

    replacement = {
        "attempt": 2,
        "business_status": "pending",
        "verified_outputs": {},
    }
    retry_ledger = json.dumps(
        {
            "runtime": {"tasks": {"prelabel": record}},
            "plan": {"tasks": {"prelabel": replacement, "unplanned": replacement}},
        }
    )
    validate_plan_write(retry_ledger)
    validate_plan_write(retry_ledger, project)
    canonical = {
        "plan": project.plan.model_dump(mode="json"),
        "runtime": {
            "conversation_id": project.conversation_id,
            "project_id": project.project_id,
            "plan_sequence": project.plan_sequence,
            "tasks": {"prelabel": record},
        },
    }
    validate_plan_write(json.dumps(canonical), project)
    for key, value in [
        ("conversation_id", "foreign"),
        ("project_id", "foreign"),
        ("plan_sequence", project.plan_sequence + 1),
        ("plan_sequence", True),
    ]:
        with pytest.raises(ValueError, match=f"runtime.{key}"):
            validate_plan_write(
                json.dumps(
                    {**canonical, "runtime": {**canonical["runtime"], key: value}}
                ),
                project,
            )
    for plan_header in [canonical["plan"], {}]:
        with pytest.raises(ValueError, match="plan.goal"):
            validate_plan_write(
                json.dumps({**canonical, "plan": {**plan_header, "goal": "changed"}}),
                project,
            )
    with pytest.raises(ValueError, match="runtime_tasks"):
        validate_plan_write(json.dumps({**canonical, "runtime_tasks": {}}), project)
    with pytest.raises(ValueError, match="business_status"):
        validate_plan_write(
            json.dumps(
                {
                    **canonical,
                    "task_states": {"prelabel": {"business_status": "pending"}},
                }
            ),
            project,
        )
    with pytest.raises(ValueError, match="stage_id"):
        validate_plan_write(
            json.dumps({"runtime": {"tasks": {"prelabel": {"stage_id": "wrong"}}}}),
            project,
        )
    (retry_row,) = read_plan_tasks(retry_ledger, project)
    (retry,) = plan_executions(project, [retry_row], registered=[bound])
    assert retry_row["verified_outputs"] == {}
    assert retry.platform_task_id is None
    assert accepts_pending_retry(bound, retry, {"1379": "failed"})

    failed_training = bound.model_copy(
        update={"state": "failed", "stage_snapshot": {"kind": "train"}}
    )
    successful_studio = {"1379": "succeeded"}
    assert not accepts_pending_retry(failed_training, retry, successful_studio)
    assert accepts_pending_retry(
        failed_training,
        retry,
        successful_studio,
        replace_incomplete_checkpoint_training=True,
    )
    assert accepts_pending_retry(
        failed_training.model_copy(update={"state": "succeeded"}),
        retry,
        successful_studio,
        replace_incomplete_checkpoint_training=True,
    )


def test_approved_retry_without_a_registered_platform_receipt():
    previous = ExperimentExecutionView(
        run_id="project:train:3",
        project_id="project",
        task_id="train",
        task_name="Train",
        role_id="main",
        plan_attempt=3,
        state="preparing",
        report_state="not_started",
    )
    retry = previous.model_copy(
        update={"run_id": "project:train:4", "plan_attempt": 4, "state": "queued"}
    )
    assert accepts_pending_retry(previous, retry, {})
    submitted = previous.model_copy(update={"platform_task_id": "1803"})
    assert not accepts_pending_retry(submitted, retry, {"1803": "running"})
    completed = submitted.model_copy(
        update={"state": "succeeded", "stage_snapshot": {"kind": "train"}}
    )
    assert accepts_pending_retry(completed, retry, {"1803": "succeeded"})
    assert not accepts_pending_retry(completed, retry, {})
    paused = previous.model_copy(
        update={"state": "needs_input", "blockers": ("unsubmitted_turn_paused",)}
    )
    assert accepts_pending_retry(paused, retry, {})
    assert not accepts_pending_retry(
        paused.model_copy(update={"blockers": ()}), retry, {}
    )


@pytest.mark.parametrize(
    ("definition_fields", "record_fields", "error"),
    [
        ({}, {}, None),
        ({"stage_id": "other"}, {}, "stage_id must match"),
        ({}, {"stage_id": "other"}, "stage_id must match"),
        ({}, {"task_id": "other"}, "task_id must match"),
        ({"id": "unapproved"}, {}, "not in the approved Project"),
    ],
)
def test_approved_task_definitions_bind_pending_retry(
    definition_fields, record_fields, error
):
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "c",
            "plan_sequence": 3,
            "creation_command_id": "create",
            "plan": {
                "stages": [
                    {"id": "dataset", "name": "Dataset"},
                    {"id": "train", "name": "Train"},
                ],
                "tasks": [
                    {
                        "id": "prelabel",
                        "stage_id": "dataset",
                        "name": "Prelabel",
                        "outputs": [{"name": "messages"}],
                    },
                    {
                        "id": "train_sft",
                        "stage_id": "train",
                        "name": "SFT",
                        "inputs": [
                            {
                                "name": "dataset",
                                "task_id": "prelabel",
                                "output_name": "messages",
                            }
                        ],
                        "outputs": [{"name": "adapter", "kind": "model"}],
                    },
                ],
            },
        }
    )
    document = {
        "plan": {
            "tasks": [
                {"id": "prelabel", "outputs": [{"name": "unapproved"}]},
                {"id": "train_sft", **definition_fields},
            ]
        },
        "runtime": {
            "tasks": {
                "prelabel": {
                    "business_status": "completed",
                    "verified_outputs": ["/workspace/data/messages.jsonl"],
                },
                "train_sft": {
                    "attempt": 3,
                    "business_status": "pending",
                    **record_fields,
                },
            }
        },
    }
    if error:
        with pytest.raises(ValueError, match=error):
            read_plan_tasks(json.dumps(document), project)
        return

    rows = read_plan_tasks(json.dumps(document), project)
    assert rows[1]["stage_id"] == "train"
    assert (
        rows[1]["outputs"] == project.plan.tasks[1].model_dump(mode="json")["outputs"]
    )
    (retry,) = [
        run for run in plan_executions(project, rows) if run.task_id == "train_sft"
    ]
    assert (retry.plan_attempt, retry.state) == (3, "queued")
    previous = retry.model_copy(
        update={
            "run_id": "p:train_sft:2",
            "plan_attempt": 2,
            "platform_task_id": "failed-train",
        }
    )
    assert accepts_pending_retry(previous, retry, {"failed-train": "failed"})
    assert next_approved_task(project, rows, "prelabel") == (
        project.plan.tasks[1],
        {"dataset": "/workspace/data/messages.jsonl"},
    )
