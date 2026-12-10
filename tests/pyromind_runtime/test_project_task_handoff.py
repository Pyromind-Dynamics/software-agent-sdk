import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from requests.adapters import HTTPAdapter

from pyromind_common.platform.workflows import submit_workflow
from pyromind_runtime.application.plan_execution import PLAN_PATH, plan_executions
from pyromind_runtime.domain.commands import UserMessageCommand
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.events import HarnessEvent, ProductEvent
from pyromind_runtime.domain.experiment_plans import PlanInput, PlanOutput
from pyromind_runtime.domain.snapshot import ExternalTaskState, TaskRunProgress

from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_project_user_continuation import (
    _start_user_turn,
    stopped_project as stopped_project,
)


@pytest.fixture
async def handoff_project(stopped_project, monkeypatch, request):
    case = stopped_project
    source, target = request.param
    kinds = {"dataset": "clean_label", "train": "train_run", "eval": "model_eval"}
    stage = case.project.plan.stages[0]
    previous = case.task.model_copy(
        update={
            "id": source,
            "stage_id": source,
            "kind": kinds[source],
            "outputs": (PlanOutput(name="artifact"),),
        }
    )
    following = case.task.model_copy(
        update={
            "id": target,
            "stage_id": target,
            "kind": kinds[target],
            "inputs": (
                PlanInput(name="input", task_id=source, output_name="artifact"),
            ),
            "outputs": (),
        }
    )
    case.project = case.project.model_copy(
        update={
            "plan": case.project.plan.model_copy(
                update={
                    "stages": tuple(
                        stage.model_copy(update={"id": name, "kind": name})
                        for name in (source, target)
                    ),
                    "tasks": (previous, following),
                }
            )
        }
    )
    monkeypatch.setattr(
        case.runtime, "get_project", AsyncMock(return_value=case.project)
    )
    case.rows = [
        {
            "id": source,
            "stage_id": source,
            "attempt": 1,
            "business_status": "in_progress",
        },
        {"id": target, "stage_id": target, "attempt": 1, "business_status": "pending"},
    ]
    for run in plan_executions(case.project, case.rows):
        case.runtime._record_execution(case.store, run)
    _write_ledger(case)
    case.target = target
    case.platform_kind = "workflow_run" if target == "train" else "evaluation"
    case.target_scope = case.runtime._continuation_id(case.project, target, 1)
    case.command = UserMessageCommand(
        command_id="previous-step-turn",
        immediate=True,
        content=(TextContent(text="继续当前步骤"),),
    )
    await _start_user_turn(case, case.command)
    case.rows[0].update(
        business_status="completed",
        platform_task_id="previous-platform-task",
        verified_outputs={"artifact": "/workspace/fixtures/artifact.jsonl"},
    )
    for completed in (False, True):
        case.store.append(
            ProductEvent(
                conversation_id=case.project.conversation_id,
                type="external_task.completed"
                if completed
                else "external_task.submitted",
                payload=ExternalTaskState(
                    task_id="previous-platform-task",
                    kind="data_preparation" if source == "dataset" else "workflow_run",
                    status="succeeded" if completed else "pending",
                    submitted_at="2026-12-07T00:00:00Z",
                    updated_at="2026-12-07T00:01:00Z",
                ).model_dump(mode="json"),
            )
        )
    _write_ledger(case)
    await case.runtime._capture_plan_progress(case.active, case.store)
    predecessor = case.runtime._plan_attempt(
        case.store.load_snapshot(), case.project, source
    )
    assert predecessor is not None
    case.runtime._record_execution(
        case.store,
        predecessor.model_copy(
            update={
                "state": "succeeded",
                "platform_task_id": "previous-platform-task",
                "execution_outputs": {"artifact": "/workspace/fixtures/artifact.jsonl"},
            }
        ),
    )
    assert not case.runtime._submission_prerequisites(
        case.store, case.store.load_snapshot(), case.project, following
    )
    case.runtime._queue_task(
        case.store,
        case.project.conversation_id,
        case.target_scope,
        "project_continue",
        "Continue the next approved task with verified inputs.",
    )
    return case


def _write_ledger(case):
    (case.store.conversation_dir / PLAN_PATH).write_text(
        json.dumps({"tasks": case.rows})
    )


async def _emit_status(case, run_id, task_id, status):
    case.adapter.queues[case.project.conversation_id].put_nowait(
        HarnessEvent(
            session_id=case.project.conversation_id,
            type="status.changed",
            run_id=run_id,
            task_id=task_id,
            payload={"status": status},
        )
    )
    async with asyncio.timeout(2):
        while (case.store.load_snapshot().task_runs or {}).get(run_id) is None or (
            case.store.load_snapshot().task_runs[run_id].status != status
        ):
            await asyncio.sleep(0.01)


@pytest.mark.parametrize(
    "handoff_project", [("dataset", "train"), ("train", "eval")], indirect=True
)
@pytest.mark.parametrize("restore_pending", [True, False])
async def test_unowned_preparing_step_is_dispatched_once_after_previous_turn(
    handoff_project, restore_pending, monkeypatch
):
    case = handoff_project
    schedule_dashboard = Mock()
    monkeypatch.setattr(
        case.runtime, "_schedule_dashboard_authoring", schedule_dashboard
    )
    case.rows[1]["business_status"] = "in_progress"
    _write_ledger(case)
    await case.runtime._capture_plan_progress(case.active, case.store)
    environment = await case.runtime.platform_sdk_context(
        case.project.conversation_id, case.context
    )
    entries = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    target = next(entry for entry in entries if entry["task_id"] == case.target)
    assert not target["is_current_turn"]
    assert target["out_ids"][case.platform_kind]
    assert not any(
        turn.task_id == case.target_scope
        for turn in (case.store.load_snapshot().task_runs or {}).values()
    )
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    client = Mock()
    client.studio.session.get_adapter.return_value = HTTPAdapter(max_retries=0)
    client.studio.create.return_value.task_id = "new-platform-task"
    if restore_pending:
        case.rows[1]["business_status"] = "pending"
        _write_ledger(case)
        await case.runtime._capture_plan_progress(case.active, case.store)
    assert (
        json.loads((case.store.conversation_dir / PLAN_PATH).read_text())["tasks"][1]
        == (case.rows[1])
    )
    previous_scope = case.runtime._continuation_id(case.project, case.rows[0]["id"], 1)
    await _emit_status(case, case.command.command_id, previous_scope, "idle")
    case.adapter.queues[case.project.conversation_id].put_nowait(
        HarnessEvent(
            session_id=case.project.conversation_id,
            type="run.finished",
            run_id=case.command.command_id,
            task_id=previous_scope,
            payload={"status": "idle"},
        )
    )
    await case.runtime._dispatch_queued_tasks(case.active, case.store)
    async with asyncio.timeout(2):
        while not case.adapter.external_task_notifications:
            await asyncio.sleep(0.01)
    [(_, notification, _)] = case.adapter.external_task_notifications
    assert notification.task_id == case.target_scope
    assert "Automatically maintain" not in notification.hidden_text
    assert "register_dashboard" not in notification.hidden_text
    if case.target == "train":
        assert any(
            call.args[1].project_node_id == "train"
            for call in schedule_dashboard.call_args_list
        )
    await _emit_status(case, "next-step-turn", case.target_scope, "running")
    await case.runtime._capture_plan_progress(case.active, case.store)
    await case.runtime._dispatch_queued_tasks(case.active, case.store)
    environment = await case.runtime.platform_sdk_context(
        case.project.conversation_id, case.context
    )
    [current] = [
        entry
        for entry in json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
        if entry["is_current_turn"]
    ]
    assert (current["task_id"], current["attempt"]) == (case.target, 1)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    assert (
        submit_workflow(
            client,
            {"name": "handoff", "nodes": []},
            out_id=current["out_ids"][case.platform_kind],
        ).task_id
        == "new-platform-task"
    )
    client.studio.create.assert_called_once()
    await _emit_status(case, case.command.command_id, previous_scope, "idle")
    await case.runtime._dispatch_queued_tasks(case.active, case.store)
    assert len(case.adapter.external_task_notifications) == 1


@pytest.mark.parametrize("handoff_project", [("dataset", "train")], indirect=True)
@pytest.mark.parametrize(
    "blocker",
    ["platform", "owned_running", "owned_stopped", "needs_input", "hard_blocked"],
)
async def test_handoff_preserves_real_submission_ownership_and_user_waits(
    handoff_project, blocker
):
    case = handoff_project
    run = case.runtime._plan_attempt(
        case.store.load_snapshot(), case.project, case.target
    )
    assert run is not None
    updates: dict[str, object] = {"state": "preparing"}
    if blocker == "platform":
        updates["platform_task_id"] = "already-submitted"
    elif blocker in {"needs_input", "hard_blocked"}:
        updates.update(state="needs_input", waiting_reason="等待用户确认")
        if blocker == "hard_blocked":
            updates["blockers"] = ("upstream:dependency",)
    case.runtime._record_execution(case.store, run.model_copy(update=updates))
    if blocker in {"needs_input", "hard_blocked"}:
        case.rows[1]["business_status"] = "in_progress"
        _write_ledger(case)
        await case.runtime._capture_plan_progress(case.active, case.store)
        waiting = case.runtime._plan_attempt(
            case.store.load_snapshot(), case.project, case.target
        )
        assert waiting is not None and waiting.state == "needs_input"
        assert waiting.waiting_reason == "等待用户确认"
    if blocker in {"owned_running", "owned_stopped"}:
        case.store.append(
            ProductEvent(
                conversation_id=case.project.conversation_id,
                type="status.changed",
                run_id="owned-step-turn",
                task_id=case.target_scope,
                payload={"status": "running" if blocker == "owned_running" else "idle"},
            )
        )
    case.store.append(
        ProductEvent(
            conversation_id=case.project.conversation_id,
            type="status.changed",
            run_id=case.command.command_id,
            payload={"status": "idle"},
        )
    )
    await case.runtime._dispatch_queued_tasks(case.active, case.store)
    assert not case.adapter.external_task_notifications
    latest = case.runtime._plan_attempt(
        case.store.load_snapshot(), case.project, case.target
    )
    assert latest is not None
    if blocker in {"needs_input", "hard_blocked"}:
        assert latest.state == "needs_input" and latest.waiting_reason


@pytest.mark.parametrize("handoff_project", [("dataset", "train")], indirect=True)
async def test_report_handoff_cannot_pause_an_unowned_next_step(handoff_project):
    case = handoff_project
    run = case.runtime._plan_attempt(
        case.store.load_snapshot(), case.project, case.target
    )
    assert run is not None
    case.runtime._record_execution(
        case.store, run.model_copy(update={"state": "preparing"})
    )
    for run_id, task_id, status in [
        (case.command.command_id, None, "idle"),
        ("report-turn", "report-handoff:fixture-report", "running"),
        ("report-turn", "report-handoff:fixture-report", "idle"),
    ]:
        case.store.append(
            ProductEvent(
                conversation_id=case.project.conversation_id,
                type="status.changed",
                run_id=run_id,
                task_id=task_id,
                payload={"status": status},
            )
        )
    await case.runtime._pause_finished_project_turn(
        case.active, case.store, "report-turn"
    )
    latest = case.runtime._plan_attempt(
        case.store.load_snapshot(), case.project, case.target
    )
    assert latest is not None and latest.state == "preparing"
    assert not latest.waiting_reason and not latest.blockers


@pytest.mark.parametrize("handoff_project", [("dataset", "train")], indirect=True)
@pytest.mark.parametrize("owner_attempt", [1, 2])
async def test_task_ownership_is_specific_to_the_attempt(
    handoff_project, owner_attempt
):
    case = handoff_project
    snapshot = case.store.load_snapshot()
    run = case.runtime._plan_attempt(snapshot, case.project, case.target)
    assert run is not None
    retry = run.model_copy(
        update={
            "run_id": run.run_id.rsplit(":", 1)[0] + ":2",
            "plan_attempt": 2,
            "state": "preparing",
        }
    )
    snapshot = snapshot.model_copy(
        update={
            "experiment_executions": tuple(
                item
                for item in snapshot.experiment_executions or ()
                if item.task_id != case.target
            )
            + (retry,),
            "task_runs": {
                "owned-turn": TaskRunProgress(
                    task_id=case.runtime._continuation_id(
                        case.project, case.target, owner_attempt
                    ),
                    status="idle",
                    seq=snapshot.through_seq,
                )
            },
        }
    )
    assert await case.runtime._unclaimed_plan_attempt(
        case.active, case.project, snapshot, retry
    ) is (owner_attempt != 2)
