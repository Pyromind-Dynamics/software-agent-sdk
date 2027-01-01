import asyncio
import json
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from requests.adapters import HTTPAdapter

from pyromind_common.platform.checkpoint_graph import (
    TRAIN_SUBMISSION_DIRECTORY,
    evaluation_submission_filename,
)
from pyromind_common.platform.recipe import dataset_submission_filename
from pyromind_common.platform.workflows import submit_workflow
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.echomind_chat import MANAGER_PROFILE
from pyromind_runtime.application.plan_execution import (
    DATASET_STUDIO_REOPENED,
    PLAN_PATH,
    UNSUBMITTED_TURN_PAUSED,
    accepts_pending_retry,
    delivery_rows,
    pause_unsubmitted_plan_execution,
    plan_evidence_instruction,
    plan_executions,
    platform_results_ready,
    resumable_plan_execution,
    with_platform_states,
)
from pyromind_runtime.application.plan_task_update import PlanTaskUpdate
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.application.turn_recovery import ConversationRecoveryCoordinator
from pyromind_runtime.domain.commands import UserMessageCommand
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import HarnessEvent, ProductEvent
from pyromind_runtime.domain.experiment_plans import PlanInput, PlanOutput, PlanResource
from pyromind_runtime.domain.preparation import PreparationPolicy
from pyromind_runtime.domain.snapshot import (
    ExternalTaskState,
    PendingPermission,
    TaskRunProgress,
    TimelineMessage,
    TimelineOperation,
)
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    TaskCorrelation,
)
from pyromind_runtime.domain.user_input import PendingUserInput, UserInputQuestion
from pyromind_runtime.domain.workflow_execution import WorkflowExecutionRequest
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.harness import SessionSpec

from .fake_adapter import FakeAdapter
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)


@pytest.fixture
async def stopped_project(preparation_setup, ready_request, tmp_path, monkeypatch):
    preparations, owner, original_policy = preparation_setup
    owner = owner.model_copy(update={"profile_id": MANAGER_PROFILE})
    preparations.initialize(owner)
    policy = PreparationPolicy(
        workflow_nodes=tuple(
            node.model_copy(update={"roles": ()})
            for node in original_policy.workflow_nodes
        )
    )
    Preparations(preparations).set_plan(owner, ready_request, policy, 0)
    original = preparations.activate(owner, 1, "create", cluster="test-cluster")
    runtime = ConversationRuntime(
        tmp_path / "conversations", FakeAdapter(), preparation_store=preparations
    )
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test-cluster"
    )
    await runtime.create_conversation(
        SessionSpec(
            conversation_id=owner.conversation_id,
            user_id=owner.user_id,
            profile_id=owner.profile_id,
            workspace_root=str(tmp_path / "conversations" / owner.conversation_id),
            preparation_policy=policy,
            delegated_roles=(),
            tool_allowlist=("record_plan_task",),
        ),
        context,
    )
    task = original.plan.tasks[0].model_copy(
        update={"id": "prepare_data", "stage_id": "dataset", "inputs": ()}
    )
    stage = original.plan.stages[0].model_copy(
        update={"id": "dataset", "kind": "dataset"}
    )
    project = original.model_copy(
        update={
            "plan": original.plan.model_copy(
                update={"stages": (stage,), "tasks": (task,)}
            )
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    monkeypatch.setattr(runtime, "_schedule_read_recovery", lambda *a, **kw: None)
    monkeypatch.setattr(runtime, "_schedule_notification_retry", lambda *a: None)
    store = runtime._store(project.conversation_id)
    active = runtime._active[project.conversation_id]
    assert isinstance(active.adapter, FakeAdapter)
    row = {
        "id": task.id,
        "stage_id": task.stage_id,
        "attempt": 2,
        "business_status": "in_progress",
    }
    (execution,) = plan_executions(project, [row])
    runtime._record_execution(store, execution)
    (store.conversation_dir / PLAN_PATH).write_text(json.dumps({"tasks": [row]}))
    case = SimpleNamespace(
        runtime=runtime,
        context=context,
        project=project,
        store=store,
        active=active,
        adapter=active.adapter,
        execution=execution,
        row=row,
        task=task,
    )
    try:
        yield case
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    "scenario",
    [
        "finish",
        "interrupted",
        "already_supervised",
        "other_run",
        "scope_changed",
        "blocked",
        "stopped",
        "suspended",
        "ambiguous",
    ],
)
async def test_steered_immediate_recovery(stopped_project, tmp_path, scenario):
    case = stopped_project
    cid = case.project.conversation_id
    store = case.store
    coordinator = ConversationRecoveryCoordinator(tmp_path, AsyncMock(), lambda c: c)
    case.runtime.turn_recovery = coordinator
    command = UserMessageCommand(
        command_id="correction", immediate=True, content=(TextContent(text="continue"),)
    )
    running, _ = store.append(
        ProductEvent(
            conversation_id=cid,
            type="status.changed",
            run_id="callback:plan",
            payload={"status": "running"},
        )
    )
    # A user gate may have retired supervision while the callback kept running.
    if scenario == "already_supervised":
        coordinator.event(store, case.context, running)

    async def steer(*args):
        nonlocal expected
        expected = store.recovery_record()
        assert expected
        if scenario == "blocked":
            expected = coordinator.save(
                store, expected, phase="blocked", reason="submission_unknown"
            )
        elif scenario == "stopped":
            coordinator.cancel(store)
            expected = store.recovery_record()
        elif scenario == "scope_changed":
            store.append(
                running.model_copy(
                    update={"seq": 0, "event_id": "next", "run_id": "next"}
                )
            )
        elif scenario == "suspended":
            store.append(
                ProductEvent(
                    conversation_id=cid,
                    type="execution.policy.updated",
                    payload={"automatic_turns_suspended": True},
                )
            )
        return {
            **({} if scenario == "ambiguous" else {"accepted": True}),
            "steered": True,
            "run_id": "other" if scenario == "other_run" else running.run_id,
        }

    expected = None
    case.adapter.send = AsyncMock(side_effect=steer)
    receipt = await case.runtime.submit_command(cid, command, case.context)
    current = store.recovery_record()
    assert current and expected
    if scenario not in {"finish", "interrupted"}:
        assert current == expected
        if scenario == "already_supervised":
            assert current.pending_commands == (command,)
        if scenario == "suspended":
            assert store.load_snapshot().automatic_turns_suspended
        return
    assert current.run_id == coordinator.running[cid] == running.run_id
    assert current.root_run_id == command.command_id and current.command == command
    coordinator.probe = AsyncMock(return_value=False)
    await coordinator.heartbeat(cid, command.command_id)
    assert store.recovery_record() == current
    coordinator.finish(
        store,
        HarnessEvent(
            session_id=cid,
            type="run.finished",
            run_id=running.run_id,
            payload={"recoverable": "submission_unknown"}
            if scenario == "interrupted"
            else {"status": "idle"},
        ),
    )
    assert cid not in coordinator.running
    if scenario == "interrupted":
        deferred = store.recovery_record()
        assert deferred and deferred.phase == "waiting"
        assert deferred.reason == "submission_unknown"
        case.adapter.resume_turn = AsyncMock(return_value="history_missing")
        case.adapter.stop_recovery = AsyncMock()
        case.adapter.check_execution = AsyncMock()
        case.adapter.resume_scheduling = AsyncMock()
        await case.runtime._recover_turn(cid, deferred)
        case.adapter.resume_turn.assert_awaited_once()
        assert case.adapter.resume_turn.await_args is not None
        request = case.adapter.resume_turn.await_args.args[1]
        assert request["previous_run_id"] == running.run_id
        assert request["root_run_id"] == command.command_id
        assert request["user_recorded"] is True
        blocked = store.recovery_record()
        assert blocked and blocked.phase == "blocked"
        assert blocked.reason == "history_missing"
    else:
        assert store.recovery_record() is None
    assert await case.runtime.submit_command(cid, command, case.context) == receipt
    case.adapter.send.assert_awaited_once()


async def _start_user_turn(case, command, *, context=None):
    await case.runtime.submit_command(
        case.project.conversation_id, command, context or case.context
    )
    case.adapter.emit(
        case.project.conversation_id,
        "status.changed",
        {"status": "running"},
        event_id=command.command_id + ":running",
        run_id=command.command_id,
    )
    async with asyncio.timeout(2):
        while case.store.load_snapshot().active_run_id != command.command_id:
            await asyncio.sleep(0.01)
    return json.loads(
        (
            await case.runtime.platform_sdk_context(
                case.project.conversation_id, context or case.context
            )
        )["PYROMIND_PROJECT_EXECUTIONS"]
    )


@pytest.mark.parametrize("approved", [True, False])
async def test_reader_registration_only_armed_for_current_rl_train(
    stopped_project, monkeypatch, approved
):
    case = stopped_project
    scope = case.project.conversation_id
    stage = case.project.plan.stages[0].model_copy(update={"kind": "train"})
    task = case.task.model_copy(update={"kind": "train_run"})
    project = case.project.model_copy(
        update={
            "reward_bundle": SimpleNamespace(manifest_digest="a" * 64)
            if approved
            else None,
            "plan": case.project.plan.model_copy(
                update={"stages": (stage,), "tasks": (task,)}
            ),
        }
    )
    monkeypatch.setattr(case.runtime, "get_project", AsyncMock(return_value=project))
    target = ProjectTaskReference(
        project_id=project.project_id,
        plan_sequence=project.plan_sequence,
        task_id=task.id,
        attempt=2,
    )
    monkeypatch.setattr(
        case.runtime, "_project_turn_reference", AsyncMock(return_value=target)
    )
    case.store.append(
        ProductEvent(
            conversation_id=scope,
            run_id="reader",
            type="status.changed",
            payload={"status": "running"},
        )
    )
    env = await case.runtime.platform_sdk_context(scope, case.context)
    assert json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])[0]["is_current_turn"]
    registration = case.active.iteration_registration
    if approved:
        assert registration and registration[0] == "reader"
    else:
        assert registration is None


@pytest.mark.parametrize("business_status", ["pending", "in_progress"])
async def test_sdk_context_reads_the_retry_attempt_from_the_live_ledger(
    stopped_project, business_status
):
    case = stopped_project
    case.runtime._record_execution(
        case.store,
        case.execution.model_copy(
            update={"state": "needs_input", "waiting_reason": "Old submission error"}
        ),
    )
    row = {
        **case.row,
        "attempt": 3,
        "business_status": business_status,
        "platform_task_id": "pending_submission",
    }
    (case.store.conversation_dir / PLAN_PATH).write_text(json.dumps({"tasks": [row]}))

    environment = await case.runtime.platform_sdk_context(
        case.project.conversation_id, case.context
    )

    (entry,) = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    assert entry["attempt"] == 3
    assert not entry["is_current_turn"]
    association = case.store.resolve_task_correlation(
        entry["out_ids"]["data_preparation"]
    )
    assert association.execution is not None
    assert association.execution.attempt == 3
    assert case.store.verify_task_correlation(association)
    assert not case.adapter.external_task_notifications


@pytest.mark.parametrize(
    ("studio_status", "projection_lag"),
    [("failed", False), ("succeeded", False), ("succeeded", True)],
)
async def test_failed_dataset_callback_uses_the_recorded_retry_address(
    stopped_project, monkeypatch, studio_status, projection_lag
):
    case = stopped_project
    scope = case.project.conversation_id
    dataset = case.task.model_copy(update={"requires_dataset_studio": True})
    plan = case.project.plan.model_copy(update={"tasks": (dataset,)})
    project = case.project.model_copy(update={"plan": plan})
    monkeypatch.setattr(case.runtime, "get_project", AsyncMock(return_value=project))
    first = ProjectTaskReference(
        project_id=project.project_id,
        plan_sequence=project.plan_sequence,
        task_id=dataset.id,
        attempt=case.execution.plan_attempt,
    )
    signed = case.store.issue_task_correlation(
        TaskCorrelation(
            conversation_id=scope,
            task_kind="data_preparation",
            cluster=project.cluster,
            execution=first,
        )
    )
    case.runtime.register_external_task(
        scope,
        {
            "task_id": "122",
            "kind": "data_preparation",
            "status": studio_status,
            "correlation": signed.model_dump(mode="json"),
        },
    )
    bound = case.execution.with_platform_binding("122", ("122",))
    if projection_lag:
        bound = bound.model_copy(update={"state": "waiting_platform"})
    case.runtime._record_execution(case.store, bound)
    origin = f"callback:122:{studio_status}:repair"
    case.store.append(
        ProductEvent(
            conversation_id=scope,
            run_id=origin,
            task_id="122",
            type="status.changed",
            payload={"status": "running"},
        )
    )
    failed = PlanTaskUpdate(
        plan_sequence=project.plan_sequence,
        task_id=dataset.id,
        attempt=first.attempt,
        business_status="failed",
        decision="Incomplete training export",
        evidence_paths=("/workspace/run122/verification.json",),
    )
    ledger = case.store.conversation_dir / PLAN_PATH
    text, _ = await case.runtime.prepare_plan_task_update(
        scope, None, failed, case.context
    )
    ledger.write_text(text)
    retry = failed.model_copy(
        update={
            "attempt": first.attempt + 1,
            "business_status": "in_progress",
            "decision": "Process the complete source",
            "evidence_paths": (),
        }
    )
    text, result = await case.runtime.prepare_plan_task_update(
        scope, text, retry, case.context
    )
    assert "platform_task_id" not in result
    assert not result["verified_outputs"] and not result["evidence_paths"]
    ledger.write_text(text)
    env = await case.runtime.platform_sdk_context(scope, case.context)
    (entry,) = json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])
    assert entry["attempt"] == retry.attempt and entry["is_current_turn"]
    assert not entry["platform_task_ids"]
    snapshot = case.store.load_snapshot()
    previous, current = snapshot.experiment_executions
    assert previous.state == "failed" and previous.platform_task_id == "122"
    assert snapshot.external_tasks[0].status == studio_status
    assert current.state == "preparing" and not current.platform_task_id
    correlation = case.store.resolve_task_correlation(
        entry["out_ids"]["data_preparation"]
    )
    assert correlation.execution == first.model_copy(update={"attempt": retry.attempt})
    assert correlation.origin_run_id == origin
    assert case.store.verify_task_correlation(correlation)


@pytest.mark.parametrize("requires_studio", [True, False])
def test_approved_plan_explains_who_submits_the_current_dataset(
    stopped_project, requires_studio
):
    case = stopped_project
    task = case.task.model_copy(update={"requires_dataset_studio": requires_studio})
    project = case.project.model_copy(
        update={"plan": case.project.plan.model_copy(update={"tasks": (task,)})}
    )
    instructions = plan_evidence_instruction(project)
    for detail in (
        "same pipeline",
        "run_pipeline_locally",
        "data_preparation out_id",
        "Submit the prepared workflow",
        "downstream blocked_by",
    ):
        assert (detail in instructions) is requires_studio


async def test_train_waits_for_verified_dataset_studio_outputs(stopped_project):
    case = stopped_project
    dataset = case.task.model_copy(
        update={
            "requires_dataset_studio": True,
            "outputs": (PlanOutput(name="train_messages", kind="dataset"),),
        }
    )
    train = case.task.model_copy(
        update={
            "id": "train",
            "stage_id": "train",
            "inputs": (
                PlanInput(
                    name="data", task_id=dataset.id, output_name="train_messages"
                ),
            ),
        }
    )
    plan = case.project.plan
    train_stage = plan.stages[0].model_copy(update={"id": "train", "kind": "train"})
    project = case.project.model_copy(
        update={
            "plan": plan.model_copy(
                update={
                    "tasks": (dataset, train),
                    "stages": (*plan.stages, train_stage),
                }
            )
        }
    )
    case.runtime.get_project.return_value = project
    row = {**case.row, "business_status": "completed"}
    (case.store.conversation_dir / PLAN_PATH).write_text(json.dumps({"tasks": [row]}))
    await case.runtime._capture_plan_progress(case.active, case.store)
    snapshot = case.store.load_snapshot()
    run = case.runtime._plan_attempt(snapshot, project, dataset.id)
    assert run is not None and run.state in {"preparing", "needs_input"}

    def blockers():
        return case.runtime._submission_prerequisites(
            case.store, case.store.load_snapshot(), project, train
        )

    assert blockers() == [dataset.id]
    output_dir = "/workspace/project/dataset/full"
    reference = ProjectTaskReference(
        project_id=project.project_id,
        plan_sequence=project.plan_sequence,
        task_id=dataset.id,
        attempt=2,
    )
    correlation = case.store.issue_task_correlation(
        TaskCorrelation(
            conversation_id=project.conversation_id,
            task_kind="data_preparation",
            cluster=project.cluster,
            execution=reference,
        )
    )
    case.runtime.register_external_task(
        project.conversation_id,
        {
            "task_id": "123",
            "kind": "data_preparation",
            "status": "succeeded",
            "output_dir": output_dir,
            "correlation": correlation.model_dump(mode="json"),
        },
    )
    run = run.model_copy(update={"state": "succeeded", "platform_task_id": "123"})
    for path, expected in (
        ("/workspace/sample/train_messages.jsonl", [dataset.id]),
        (f"{output_dir}/../sample/train_messages.jsonl", [dataset.id]),
        (f"{output_dir}/train_messages.jsonl", []),
    ):
        case.runtime._record_execution(
            case.store,
            run.model_copy(update={"execution_outputs": {"train_messages": path}}),
        )
        assert blockers() == expected

    canonical = f"{output_dir}/train_messages.jsonl"
    shared_copy = "/workspace/run/train.jsonl"
    stored = run.model_copy(
        update={
            "execution_outputs": {"train_messages": shared_copy},
            "delivery_outputs": {"train_messages": shared_copy},
            "report_state": "ready",
        }
    )
    correction = {**row, "verified_outputs": {"train_messages": canonical}}
    [effective] = delivery_rows(
        project, [correction], (stored,), dataset_output_dirs={run.run_id: output_dir}
    )
    assert effective["verified_outputs"]["train_messages"] == canonical
    [untrusted] = delivery_rows(
        project,
        [
            {
                **correction,
                "verified_outputs": {"train_messages": "/workspace/other/train.jsonl"},
            }
        ],
        (stored,),
        dataset_output_dirs={run.run_id: output_dir},
    )
    assert untrusted["verified_outputs"]["train_messages"] == shared_copy

    retry = {**case.row, "attempt": 3, "business_status": "pending"}
    (case.store.conversation_dir / PLAN_PATH).write_text(json.dumps({"tasks": [retry]}))
    await case.runtime._capture_plan_progress(case.active, case.store)
    snapshot = case.store.load_snapshot()
    assert case.runtime._plan_attempt(snapshot, project, dataset.id).plan_attempt == 3
    assert any(
        attempt.run_id == run.run_id and attempt.platform_task_id == "123"
        for attempt in snapshot.experiment_executions
    )


async def test_preparing_execution_returns_to_pending_when_no_job_was_submitted(
    stopped_project,
):
    case = stopped_project
    pending = {**case.row, "business_status": "pending"}
    (case.store.conversation_dir / PLAN_PATH).write_text(
        json.dumps({"tasks": [pending]})
    )

    await case.runtime._capture_plan_progress(case.active, case.store)

    run = case.runtime._plan_attempt(
        case.store.load_snapshot(), case.project, case.task.id
    )
    assert run is not None and run.run_id == case.execution.run_id
    assert run.state == "queued" and run.platform_task_id is None


async def test_pending_ledger_reopens_local_dataset_for_its_first_studio_job(
    stopped_project,
):
    case = stopped_project
    case.runtime._record_execution(
        case.store,
        case.execution.model_copy(
            update={
                "state": "succeeded",
                "report_state": "ready",
                "execution_outputs": {
                    "train_messages": "/workspace/sample/train.jsonl"
                },
                "delivery_outputs": {"train_messages": "/workspace/sample/train.jsonl"},
            }
        ),
    )
    row = {**case.row, "business_status": "pending"}
    (case.store.conversation_dir / PLAN_PATH).write_text(json.dumps({"tasks": [row]}))
    await case.runtime._capture_plan_progress(case.active, case.store)
    reopened = case.runtime._plan_attempt(
        case.store.load_snapshot(), case.project, case.task.id
    )
    assert reopened is not None and reopened.state == "needs_input"
    assert reopened.plan_attempt == case.execution.plan_attempt
    assert reopened.blockers == (DATASET_STUDIO_REOPENED, UNSUBMITTED_TURN_PAUSED)
    assert reopened.platform_task_id is None
    await case.runtime._capture_plan_progress(case.active, case.store)
    assert (
        case.runtime._plan_attempt(
            case.store.load_snapshot(), case.project, case.task.id
        )
        == reopened
    )


async def test_first_sdk_context_keeps_admitted_scope_before_running_is_persisted(
    stopped_project, monkeypatch
):
    case = stopped_project
    command = UserMessageCommand(
        command_id="continue-before-status-flush",
        immediate=True,
        content=(TextContent(text="继续当前步骤"),),
    )
    loop = asyncio.get_running_loop()
    appending, appended = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    original = FileProductStore.append

    def delayed_append(store, event):
        delay = (
            store.conversation_dir.name == case.project.conversation_id
            and event.run_id == command.command_id
            and event.type == "status.changed"
            and event.payload.get("status") == "running"
        )
        if delay:
            loop.call_soon_threadsafe(appending.set)
            assert release.wait(2), "test did not release the status write"
        result = original(store, event)
        if delay:
            loop.call_soon_threadsafe(appended.set)
        return result

    monkeypatch.setattr(FileProductStore, "append", delayed_append)
    await case.runtime.submit_command(
        case.project.conversation_id, command, case.context
    )
    case.adapter.emit(
        case.project.conversation_id,
        "status.changed",
        {"status": "running"},
        event_id=command.command_id + ":running",
        run_id=command.command_id,
    )
    try:
        async with asyncio.timeout(2):
            await appending.wait()
        assert case.store.load_snapshot().active_run_id is None
        environment = await case.runtime.platform_sdk_context(
            case.project.conversation_id, case.context
        )
        entries = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
        [target] = [entry for entry in entries if entry["is_current_turn"]]
        assert (target["task_id"], target["attempt"]) == (case.task.id, 2)
        assert target["out_ids"]["data_preparation"]
        address = case.store.resolve_task_correlation(
            target["out_ids"]["data_preparation"]
        )
        assert address.origin_run_id == command.command_id
        assert address.execution
        assert address.execution.plan_sequence == case.project.plan_sequence
    finally:
        release.set()
        async with asyncio.timeout(2):
            await appended.wait()


async def test_pending_user_admissions_do_not_guess_the_current_turn(stopped_project):
    case = stopped_project
    for identity in ("first-admission", "second-admission"):
        await case.runtime.submit_command(
            case.project.conversation_id,
            UserMessageCommand(
                command_id=identity,
                immediate=True,
                content=(TextContent(text="当前步骤的状态？"),),
            ),
            case.context,
        )
    environment = await case.runtime.platform_sdk_context(
        case.project.conversation_id, case.context
    )
    entries = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    assert all(not entry["is_current_turn"] for entry in entries)
    assert not case.adapter.external_task_notifications


@pytest.mark.parametrize("recovered_on_read", [False, True])
@pytest.mark.parametrize("blockers", [(), (UNSUBMITTED_TURN_PAUSED,)])
async def test_pending_ledger_cannot_clear_waiting_without_the_matching_turn(
    stopped_project, monkeypatch, recovered_on_read, blockers
):
    case = stopped_project
    monkeypatch.setattr(case.runtime, "_uses_report_agents", lambda active: True)
    case.runtime._record_execution(
        case.store,
        case.execution.model_copy(
            update={
                "state": "needs_input",
                "waiting_reason": "Awaiting configuration",
                "blockers": blockers,
            }
        ),
    )
    pending = {**case.row, "business_status": "pending"}
    (case.store.conversation_dir / PLAN_PATH).write_text(
        json.dumps({"tasks": [pending]})
    )

    if recovered_on_read:
        await case.runtime._recover_saved_project_step(
            case.store, case.store.load_snapshot(), case.context
        )
    else:
        await case.runtime._capture_plan_progress(case.active, case.store)

    await case.runtime._capture_plan_progress(case.active, case.store)
    snapshot = case.store.load_snapshot()
    (resumable,) = snapshot.experiment_executions
    assert resumable.run_id == case.execution.run_id
    assert resumable.state == "needs_input" and resumable.blockers == blockers
    assert resumable_plan_execution(case.project, snapshot) == resumable
    assert not snapshot.experiment_queue


async def test_continue_after_model_error_reuses_the_unsubmitted_attempt(
    stopped_project,
):
    case = stopped_project
    case.store.append(
        ProductEvent(
            conversation_id=case.project.conversation_id,
            event_id="interrupted-model-turn",
            type="status.changed",
            payload={"status": "error"},
        )
    )
    assert case.store.load_snapshot().status == "error"
    command = UserMessageCommand(
        command_id="continue-interrupted-plan",
        immediate=True,
        content=(TextContent(text="继续当前步骤"),),
    )
    entries = await _start_user_turn(case, command)
    [current] = [entry for entry in entries if entry["is_current_turn"]]
    assert (current["task_id"], current["attempt"]) == (case.task.id, 2)
    assert current["out_ids"]["data_preparation"]
    (run,) = case.store.load_snapshot().experiment_executions
    assert run.run_id == case.execution.run_id


@pytest.mark.parametrize("signed", [True, False])
@pytest.mark.parametrize("state", ["preparing", "queued", "needs_input"])
@pytest.mark.parametrize(
    "receipt_origin",
    [
        "current",
        "failed_attempt",
        "other_task",
        "validated_request",
        "known_request",
        "unknown_request",
        "known_request_without_continuation",
        "unknown_request_without_continuation",
        "known_message_without_continuation",
        "unknown_message_without_continuation",
    ],
)
async def test_signed_dataset_receipt_recovers_external_output_without_ledger(
    stopped_project,
    monkeypatch,
    signed,
    state,
    receipt_origin,
):
    case = stopped_project
    task = case.task.model_copy(update={"requires_dataset_studio": True})
    project = case.project.model_copy(
        update={
            "plan": case.project.plan.model_copy(update={"tasks": (task,)}),
        }
    )
    case.runtime.get_project.return_value = project
    monkeypatch.setattr(
        case.runtime._preparations.store, "project", Mock(return_value=project)
    )
    command = UserMessageCommand(
        command_id="resume-without-ledger",
        immediate=True,
        content=(TextContent(text="继续数据准备"),),
    )
    [current] = await _start_user_turn(case, command)
    address = current["out_ids"]["data_preparation"]
    if receipt_origin in {"failed_attempt", "other_task"}:
        previous = case.store.issue_task_correlation(
            TaskCorrelation(
                conversation_id=project.conversation_id,
                task_kind="data_preparation",
                cluster=project.cluster,
                execution=ProjectTaskReference(
                    project_id=project.project_id,
                    task_id=task.id if receipt_origin == "failed_attempt" else "other",
                    attempt=1,
                    plan_sequence=project.plan_sequence,
                ),
            )
        )
        case.runtime.register_external_task(
            project.conversation_id,
            {
                "task_id": "430",
                "kind": "data_preparation",
                "status": "failed",
                "correlation": previous.model_dump(mode="json"),
            },
        )
        address = case.store.issue_task_correlation(
            case.store.resolve_task_correlation(address).model_copy(
                update={"origin_run_id": "callback:430:failed:repair-turn"}
            )
        ).to_out_id()
    if receipt_origin == "validated_request":
        address = case.store.issue_task_correlation(
            case.store.resolve_task_correlation(address).model_copy(
                update={"origin_run_id": "callback:requirement:repair:succeeded:turn"}
            )
        ).to_out_id()
    request_origin = "callback:requirement:chat:follow-up:succeeded:turn"
    if receipt_origin.startswith(
        ("known_request", "unknown_request", "known_message", "unknown_message")
    ):
        address = case.store.issue_task_correlation(
            case.store.resolve_task_correlation(address).model_copy(
                update={"origin_run_id": request_origin}
            )
        ).to_out_id()
    receipt = {
        "task_id": "431",
        "workflow_id": "approved-workflow",
        "out_id": address if signed else "unsigned",
    }
    snapshot = case.store.load_snapshot()
    validation = TimelineOperation(
        item_id="validation",
        started_seq=snapshot.through_seq,
        status="completed",
        name="validate_workflow_dsl",
        details={"workflow_id": receipt["workflow_id"]},
        run_id=(
            case.store.resolve_task_correlation(address).origin_run_id
            if receipt_origin == "validated_request"
            else command.command_id
        ),
    )
    run = next(
        run
        for run in snapshot.experiment_executions
        if run.run_id == case.execution.run_id
    )
    case.runtime._record_execution(
        case.store,
        run.model_copy(
            update={
                "state": state,
                "waiting_reason": "Missing submission context"
                if state == "needs_input"
                else None,
            }
        ),
    )
    snapshot = case.store.load_snapshot()
    snapshot = snapshot.model_copy(
        update={
            "timeline": (
                *snapshot.timeline,
                validation,
                *(
                    (
                        TimelineMessage(
                            item_id="immediate-user-message",
                            role="user",
                            run_id=request_origin,
                            status="completed",
                            started_seq=snapshot.through_seq,
                        ),
                    )
                    if receipt_origin.startswith("known_message")
                    else ()
                ),
            ),
            "task_runs": {
                **(
                    {}
                    if receipt_origin.endswith("_without_continuation")
                    else (snapshot.task_runs or {})
                ),
                **(
                    {
                        request_origin: TaskRunProgress(
                            task_id="requirement:chat:follow-up",
                            status="idle",
                            seq=snapshot.through_seq,
                        )
                    }
                    if receipt_origin.startswith("known_request")
                    else {}
                ),
            },
        }
    )
    reader = AsyncMock(return_value={"id": receipt["workflow_id"]})
    monkeypatch.setattr(case.runtime, "_accepted_workflow_reader", reader)
    monkeypatch.setattr(
        case.adapter, "read_workspace_text", AsyncMock(return_value=json.dumps(receipt))
    )
    monkeypatch.setattr(
        "pyromind_runtime.application.conversation_runtime.validated_init_graphs",
        lambda _snapshot: {receipt["workflow_id"]: {"nodes": []}},
    )
    output = "/workspace/approved-project/outputs/dataset/attempt_2"
    monkeypatch.setattr(
        "pyromind_runtime.application.conversation_runtime.matching_dataset_recipe",
        lambda *_args: SimpleNamespace(
            output_directory=output,
            replay_of_task_id=None,
            assets=(SimpleNamespace(path=f"{output}/recipe-assets/hash/pipeline.py"),),
        ),
    )
    restored = await case.runtime._recover_dataset_submissions(
        case.store,
        snapshot,
        project,
        [] if signed else [{**case.row, "platform_task_id": "431"}],
        case.context,
    )
    expected = (
        signed
        and receipt_origin != "other_task"
        and not receipt_origin.startswith(("unknown_request", "unknown_message"))
    )
    assert restored is expected
    assert [task.task_id for task in case.store.load_snapshot().external_tasks] == (
        (["430"] if receipt_origin in {"failed_attempt", "other_task"} else [])
        + (["431"] if expected else [])
    )
    assert case.adapter.read_workspace_text.await_args.args[1].endswith(
        dataset_submission_filename(case.execution.run_id)
    )
    if expected:
        bound = next(
            run
            for run in case.store.load_snapshot().experiment_executions
            if run.run_id == case.execution.run_id
        )
        assert bound.platform_task_id == "431"
        assert bound.waiting_reason is None
        if state == "needs_input":
            assert bound.state == "waiting_platform"


@pytest.mark.parametrize(
    "evidence",
    [
        "verified",
        "resolved_tracking",
        "changed_tracking_project",
        "changed_graph",
        "unvalidated",
        "wrong_route",
        "old_attempt",
        "foreign",
    ],
)
async def test_training_callback_recovery_requires_owned_validated_graph(
    stopped_project, monkeypatch, evidence
):
    case = stopped_project
    stage = case.project.plan.stages[0].model_copy(update={"kind": "train"})
    project = case.project.model_copy(
        update={"plan": case.project.plan.model_copy(update={"stages": (stage,)})}
    )
    case.runtime.get_project.return_value = project
    monkeypatch.setattr(case.runtime._preparations.store, "project", lambda _: project)
    graph = {
        "id": "validated-training",
        "nodes": [
            {
                "id": "train",
                "data": {
                    "nodeType": "ModelTrainSFTNode",
                    "config": {"output_path": "/workspace/project/train"},
                },
            }
        ],
        "edges": [],
    }
    if evidence in {"resolved_tracking", "changed_tracking_project"}:
        graph["nodes"].append(
            {
                "id": "tracking",
                "data": {
                    "nodeType": "PyroMindWandbConfigBuilderNode",
                    "config": {
                        "wandb_api_key": "Auto-fill",
                        "wandb_project": "training",
                    },
                },
            }
        )
    accepted = json.loads(json.dumps(graph))
    if evidence in {"resolved_tracking", "changed_tracking_project"}:
        accepted["nodes"][1]["data"]["config"]["wandb_api_key"] = "resolved-test-key"
    if evidence == "changed_tracking_project":
        accepted["nodes"][1]["data"]["config"]["wandb_project"] = "another-project"
    if evidence == "changed_graph":
        accepted["nodes"][0]["data"]["config"]["output_path"] += "-other"
    validation = TimelineOperation(
        item_id="training-validation",
        started_seq=case.store.load_snapshot().through_seq,
        status="completed",
        name="validate_workflow_dsl",
        details={
            "valid": True,
            "workflow_id": graph["id"],
            "raw_response": {"data": {"workflow": graph}},
        },
    )
    snapshot = case.store.load_snapshot().model_copy(
        update={"timeline": () if evidence == "unvalidated" else (validation,)}
    )
    reader = AsyncMock(return_value=accepted)
    query = AsyncMock(return_value={"status": "Running"})
    monkeypatch.setattr(case.runtime, "_accepted_workflow_reader", reader)
    monkeypatch.setattr(
        case.runtime, "_external_task_query", SimpleNamespace(query=query)
    )
    if evidence == "foreign":
        monkeypatch.setattr(
            case.runtime, "resolve_external_task_owner", lambda _: "other"
        )
    row = {
        **case.row,
        "platform_task_id": "432",
        "attempt": 1 if evidence == "old_attempt" else 2,
    }
    context = (
        replace(case.context, x_cluster="other")
        if evidence == "wrong_route"
        else case.context
    )
    restored = await case.runtime._recover_training_submissions(
        case.store, snapshot, project, [row], context
    )
    expected = evidence in {"verified", "resolved_tracking"}
    assert restored is expected
    if evidence in {"unvalidated", "wrong_route", "old_attempt", "foreign"}:
        reader.assert_not_awaited()
    tasks = case.store.load_snapshot().external_tasks
    if expected:
        assert [(task.task_id, task.status) for task in tasks] == [("432", "pending")]
        bound = case.runtime._plan_attempt(
            case.store.load_snapshot(), project, case.task.id
        )
        assert bound.platform_task_id == "432"
        assert case.store.verify_task_correlation(tasks[0].correlation)
    else:
        assert not tasks
        query.assert_not_awaited()


@pytest.mark.parametrize(
    "variant",
    [
        "signed",
        "legacy",
        "ledger_only",
        "wrong_model",
        "wrong_data",
        "changed_graph",
        "foreign",
        "stale_attempt",
        "unsigned",
        "previous_round",
        "conflict",
    ],
)
async def test_evaluation_without_callback_is_monitored_once(
    stopped_project, monkeypatch, variant
):
    case = stopped_project
    stage = case.project.plan.stages[0].model_copy(update={"kind": "eval"})
    task = case.task.model_copy(
        update={
            "kind": "model_eval",
            "inputs": (
                PlanInput(
                    name="candidate",
                    task_id="train",
                    output_name="checkpoints",
                    evaluation_role="model",
                ),
                PlanInput(
                    name="validation", resource_id="dev", evaluation_role="dataset"
                ),
            ),
        }
    )
    project = case.project.model_copy(
        update={
            "plan": case.project.plan.model_copy(
                update={
                    "stages": (stage,),
                    "tasks": (task,),
                    "resources": (
                        PlanResource(
                            id="dev",
                            name="dev",
                            storage_path=(
                                "/workspace/test.jsonl"
                                if variant == "wrong_data"
                                else "/workspace/dev.jsonl"
                            ),
                        ),
                    ),
                },
            )
        }
    )
    monkeypatch.setattr(case.runtime._preparations.store, "project", lambda _: project)
    model = "/workspace/run/checkpoint-9"
    graph = {
        "id": "valid-eval",
        "nodes": [
            {
                "id": "1",
                "data": {"nodeType": "VLLMInference", "config": {"model_path": model}},
            },
            {
                "id": "2",
                "data": {
                    "nodeType": "CustomCommandCPUNode",
                    "config": {
                        "command": (
                            f"python evaluate_inference.py --model-reference {model} "
                            "--dataset-path /workspace/dev.jsonl --endpoint $param"
                        )
                    },
                },
            },
        ],
        "edges": [
            {
                "source": "1",
                "target": "2",
                "sourceHandle": "endpoint",
                "targetHandle": "param",
            }
        ],
    }
    accepted = json.loads(json.dumps(graph))
    if variant == "changed_graph":
        accepted["nodes"][0]["data"]["config"]["model_path"] += "-other"
    reader = AsyncMock(return_value=accepted)
    monkeypatch.setattr(case.runtime, "_accepted_workflow_reader", reader)
    monitor = Mock()
    case.runtime.task_monitor = monitor
    if variant == "foreign":
        monkeypatch.setattr(
            case.runtime, "resolve_external_task_owner", lambda _: "other"
        )
    validation = TimelineOperation(
        item_id="valid",
        started_seq=1,
        run_id="turn",
        status="completed",
        name="validate_workflow_dsl",
        details={
            "valid": True,
            "workflow_id": graph["id"],
            "raw_response": {"data": {"workflow": graph}},
        },
    )
    terminal = TimelineOperation(
        item_id="submit",
        started_seq=2,
        run_id="turn",
        status="completed",
        name="terminal",
        output=(
            TextContent(
                text=json.dumps(
                    {
                        "task_id": "123",
                        "plan_task_id": task.id,
                        "attempt": 2,
                        "status": "Pending",
                        "output_dir": "/workspace/" + "d" * 560,
                    }
                )
            ),
        ),
    )
    snapshot = case.store.load_snapshot().model_copy(
        update={
            "timeline": (validation, terminal)
            if variant == "legacy"
            else (validation,),
        }
    )
    rows = [
        {
            "id": "train",
            "business_status": "failed",
            "verified_outputs": {
                "checkpoints": model if variant != "wrong_model" else "/workspace/wrong"
            },
        }
    ]
    if variant in ("legacy", "ledger_only"):
        rows.append({**case.row, "platform_task_id": "123"})
    else:
        ref = ProjectTaskReference(
            project_id=project.project_id,
            task_id=task.id,
            attempt=1 if variant == "stale_attempt" else 2,
            plan_sequence=project.plan_sequence + int(variant == "previous_round"),
        )
        corr = TaskCorrelation(
            conversation_id=project.conversation_id,
            cluster=project.cluster,
            task_kind="evaluation",
            execution=ref,
            origin_run_id="turn",
        )
        if variant != "unsigned":
            corr = case.store.issue_task_correlation(corr)
        if variant == "conflict":
            rows.append({**case.row, "platform_task_id": "321"})
        path = (
            case.store.conversation_dir
            / TRAIN_SUBMISSION_DIRECTORY
            / evaluation_submission_filename(case.execution.run_id)
        )
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "task_id": "123",
                    "workflow_id": graph["id"],
                    "out_id": (
                        corr.to_out_id()
                        if variant != "unsigned"
                        else corr.model_dump_json(exclude_none=True)
                    ),
                }
            )
        )

    async def recover(current):
        return await case.runtime._recover_evaluation_submissions(
            case.active, case.store, current, project, rows, {task.id}
        )

    assert await recover(snapshot) is (variant in ("signed", "legacy"))
    after = case.store.load_snapshot()
    if variant in ("signed", "legacy"):
        assert not await recover(after)
        monitor.register.assert_called_once()
        (external,) = after.external_tasks
        assert external.task_id == "123" and external.status == "pending"
        assert case.store.verify_task_correlation(external.correlation)
        assert (
            case.runtime._plan_attempt(after, project, task.id).platform_task_id
            == "123"
        )
    else:
        monitor.register.assert_not_called()
        assert not after.external_tasks


@pytest.mark.parametrize(
    "scenario",
    [
        "stopped",
        "terminated",
        "failed",
        "incomplete",
        "early",
        "missing_final",
        "wrong_step",
        "foreign",
        "wrong_model",
        "nan",
        "stale",
        "downstream",
        "missing_target",
        "wrong_base",
        "resume",
        "invalid_signal",
    ],
)
async def test_training_exit_after_save_recovers_only_verified_completion(
    stopped_project, monkeypatch, scenario
):
    case = stopped_project
    stage = case.project.plan.stages[0].model_copy(update={"kind": "train"})
    task = case.task.model_copy(
        update={
            "kind": "train_run",
            "outputs": (
                PlanOutput(name="checkpoints", kind="model"),
                PlanOutput(name="report", kind="report"),
            ),
        }
    )
    project = case.project.model_copy(
        update={
            "plan": case.project.plan.model_copy(
                update={"stages": (stage,), "tasks": (task,)}
            )
        }
    )
    case.runtime.get_project.return_value = project
    monkeypatch.setattr(case.runtime._preparations.store, "project", lambda _: project)
    store = case.store
    status = scenario if scenario in {"stopped", "terminated", "failed"} else "stopped"
    ref = ProjectTaskReference(
        project_id=project.project_id,
        task_id=task.id,
        attempt=1 if scenario == "stale" else 2,
        plan_sequence=project.plan_sequence,
    )
    corr = store.issue_task_correlation(
        TaskCorrelation(
            conversation_id=project.conversation_id,
            cluster=project.cluster,
            task_kind="workflow_run",
            execution=ref,
        )
    )
    case.runtime.register_external_task(
        project.conversation_id,
        {
            "task_id": "234",
            "kind": "workflow_run",
            "status": status,
            "correlation": corr.model_dump(mode="json"),
        },
    )
    root = "/workspace/own-run"
    model = root + "/checkpoint-8"
    graph = {
        "nodes": [
            {
                "id": "model",
                "data": {
                    "nodeType": "ModelConfigBuilderNode",
                    "config": {"model_path": "/workspace/base"},
                },
            },
            {
                "id": "config",
                "data": {
                    "nodeType": "GRPOTrainingExtraConfigBuilderNode",
                    "config": {"max_steps": 9 if scenario == "wrong_step" else 8},
                },
            },
            {
                "id": "train",
                "data": {
                    "nodeType": "ModelTrainGRPONode",
                    "config": {"output_path": root},
                },
            },
        ],
        "edges": [
            {
                "source": key,
                "target": "train",
                "sourceHandle": port,
                "targetHandle": port,
            }
            for key, port in (
                ("model", "model_config"),
                ("config", "grpo_extra_config"),
            )
        ],
    }
    if scenario == "resume":
        graph["nodes"][1]["data"]["config"]["resume_from_checkpoint"] = True
    if scenario == "missing_target":
        graph["nodes"][1]["data"]["config"] = {}
    if scenario == "downstream":
        graph["edges"].append(
            {"source": "train", "target": "next", "targetHandle": "input"}
        )
    store.save_workflow_execution_request(
        WorkflowExecutionRequest(
            request_id="sdk:234",
            task_id="234",
            conversation_id=project.conversation_id,
            correlation=corr,
            status="submitted",
            workflow=graph,
            workflow_path="version://234",
            fingerprint="hash",
            summary={"metadata_source": "studio_task"},
        ),
        expected_revision=None,
    )
    row = {
        **case.row,
        "business_status": "failed",
        "platform_task_id": "234",
        "verified_outputs": {
            "checkpoints": model if scenario != "wrong_model" else "/workspace/old"
        },
    }
    (store.conversation_dir / PLAN_PATH).write_text(json.dumps({"tasks": [row]}))
    run = case.execution.model_copy(
        update={
            "stage_snapshot": stage.model_dump(mode="json"),
            "state": "failed",
            "report_required": True,
        }
    ).with_platform_binding("234", ("234",))
    case.runtime._record_execution(store, run)
    store.append(
        ProductEvent(
            conversation_id=project.conversation_id,
            type="operation.started",
            payload={
                "operation_id": "facts",
                "name": "training_analysis",
                "arguments": {},
            },
        )
    )
    store.append(
        ProductEvent(
            conversation_id=project.conversation_id,
            type="operation.completed",
            payload={
                "operation_id": "facts",
                "name": "training_analysis",
                "output": [],
                "details": {
                    "operation": "artifacts",
                    "result": {
                        "task_id": "233" if scenario == "foreign" else "234",
                        "training_nodes": [
                            {
                                "training_node_id": "train",
                                "output_path": root,
                                "checkpoints": [
                                    {
                                        "step": 8,
                                        "path": model,
                                        "kind": "lora",
                                        "complete": scenario != "incomplete",
                                        "base_model": "/workspace/wrong"
                                        if scenario == "wrong_base"
                                        else "/workspace/base",
                                        "adapter_signal": "bad"
                                        if scenario == "invalid_signal"
                                        else {"finite": scenario != "nan"},
                                    }
                                ],
                            }
                        ],
                    },
                },
            },
        )
    )

    class Storage:
        def list(self, path):
            if scenario == "missing_final" and path.endswith("final_model"):
                return set()
            return {"adapter_config.json", "adapter_model.safetensors"}

        def read(self, path):
            if path.endswith("trainer_state.json"):
                return json.dumps(
                    {"global_step": 7 if scenario == "early" else 8, "max_steps": 8}
                ).encode()
            return b'{"base_model_name_or_path":"/workspace/base"}'

    monkeypatch.setattr(
        case.runtime, "_observation_storage_factory", lambda _: Storage()
    )
    monkeypatch.setattr(case.runtime, "versions", Mock())
    monkeypatch.setattr(case.runtime, "_artifact_versions", lambda *_: ())
    monkeypatch.setattr(case.runtime, "_advance_independent_steps", Mock())
    monkeypatch.setattr(
        case.adapter, "prepare_project_report", AsyncMock(), raising=False
    )
    report = AsyncMock()
    monkeypatch.setattr(case.runtime, "_register_plan_delivery", report)
    monkeypatch.setattr(case.runtime, "_schedule_stage_analysis_recheck", Mock())
    case.active.context = replace(case.context, cookie="session=test")
    rows = await case.runtime._capture_plan_progress(case.active, store)
    await asyncio.sleep(0)
    snapshot = store.load_snapshot()
    assert snapshot.external_tasks[0].status == status
    current = case.runtime._plan_attempt(
        with_platform_states(snapshot), project, task.id
    )
    if scenario in {"stopped", "terminated", "failed"}:
        assert current.training_artifacts_verified
        assert current.state == "succeeded" and current.report_state == "registering"
        assert current.execution_outputs["checkpoints"] == model
        assert platform_results_ready(current, {"234": status})
        assert rows[0]["business_status"] == "completed"
        assert not case.runtime._submission_prerequisites(
            store,
            snapshot,
            project,
            task.model_copy(
                update={
                    "id": "dev",
                    "inputs": (
                        PlanInput(
                            name="model", task_id=task.id, output_name="checkpoints"
                        ),
                    ),
                }
            ),
        )
        report.assert_awaited_once()
        monkeypatch.setattr(case.runtime, "_registry_only_update", lambda *_: True)
        case.runtime.versions = None
        notification = await case.runtime._task_notification(
            case.active,
            store,
            snapshot.external_tasks[0],
            status=status,
            error_summary=None,
            auto_run=True,
        )
        assert "Do not resubmit" in notification.hidden_text
        env = await case.runtime.platform_sdk_context(
            project.conversation_id, case.context
        )
        (entry,) = json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])
        assert entry["out_ids"] == {}
        assert case.runtime._plan_attempt(
            store.load_snapshot(), project, task.id
        ).training_artifacts_verified
    else:
        assert not current.training_artifacts_verified
        assert current.state in {"failed", "cancelled"}
        report.assert_not_called()


@pytest.mark.parametrize(
    "case_name", ["train", "other", "unsigned", "failed", "passive", "restricted"]
)
async def test_successful_train_callback_groups_watch_checks_before_reporting(
    stopped_project, monkeypatch, case_name
):
    case = stopped_project
    store = case.store
    run = case.execution.with_platform_binding("234", ("234",))
    stage = "dataset" if case_name == "other" else "train"
    case.runtime._record_execution(
        store, run.model_copy(update={"stage_snapshot": {"kind": stage}})
    )
    policy = store.access_policy()
    policy["command_allowlist"] = ("enqueue_task",)
    if case_name != "restricted":
        policy["tool_allowlist"] = (
            "sdk_query",
            "training_analysis",
            "run_checkpoint_eval",
        )
    monkeypatch.setattr(store, "access_policy", lambda: policy)
    monkeypatch.setattr(case.runtime, "checkpoint_evaluations", Mock())
    ref = TaskCorrelation(
        conversation_id=case.project.conversation_id,
        cluster=case.context.x_cluster,
        task_kind="workflow_run",
        execution=ProjectTaskReference(
            project_id=run.project_id,
            task_id=run.task_id,
            plan_sequence=run.plan_sequence,
            attempt=run.plan_attempt,
        ),
    )
    task = ExternalTaskState(
        kind="workflow_run",
        task_id="234",
        submitted_at="2026-12-29T00:00:00Z",
        updated_at="2026-12-29T00:20:00Z",
        status="failed" if case_name == "failed" else "succeeded",
        correlation=ref
        if case_name == "unsigned"
        else store.issue_task_correlation(ref),
    )
    notice = await case.runtime._task_notification(
        case.active,
        store,
        task,
        status=task.status,
        error_summary=None,
        auto_run=case_name != "passive",
    )
    assert notice.trigger_turn == (case_name != "passive")
    facts = json.loads(notice.hidden_text)
    instruction = facts.get("reporting_instruction", "")
    assert ("save_total_limit=0" in instruction) == (case_name == "train")
    assert ("managed checkpoint Watch" in instruction) == (case_name == "train")
    if case_name == "train":
        assert "training_analysis(operation=artifacts)" in instruction
        assert "trainer_state" in instruction
        assert "wait for artifacts to finish" in instruction
        assert "training_nodes[].training_node_id" in instruction
        assert "training_log_summary" in instruction
        assert "checkpoint_status" in instruction
        assert "[[echomind:reply]]" in instruction
    if case_name == "failed":
        assert "retry_instruction" in facts


async def test_projection_reuses_owned_version_project(stopped_project, monkeypatch):
    case = stopped_project
    versions = Mock()
    versions.project.return_value.id = "versions"
    versions.store.list_versions.return_value = [
        SimpleNamespace(
            id="data",
            project_id="versions",
            producer_run_id="source",
            created_at=1,
            kind="dataset",
            state="ready",
        )
    ]
    versions.store.list_runs.return_value = []
    monkeypatch.setattr(case.runtime, "versions", versions)

    assert await case.runtime._capture_plan_progress(case.active, case.store)
    versions.project.assert_called_once_with(
        case.project.conversation_id, case.context, create=False
    )
    versions.store.list_runs.assert_called_once_with("versions")


async def test_slow_projection_times_reconciliation_without_ledger(
    stopped_project, monkeypatch, caplog
):
    case = stopped_project
    clock = Mock(return_value=0.0)
    monkeypatch.setattr("pyromind_runtime.ports.observability.monotonic", clock)
    monkeypatch.setattr(
        case.adapter, "read_workspace_text", AsyncMock(return_value=None)
    )

    def check_retries(*args):
        clock.return_value = 1.5
        return {}

    monkeypatch.setattr(
        "pyromind_runtime.application.conversation_runtime.verified_plan_retries",
        check_retries,
    )
    with caplog.at_level("INFO", logger=ConversationRuntime.__module__):
        assert (
            await case.runtime._capture_plan_progress(case.active, case.store) is None
        )
    assert "outcome=no_ledger" in caplog.text
    assert "'reconcile': 1500" in caplog.text


@pytest.mark.parametrize("failure", [None, OSError("private details")])
async def test_slow_projection_records_lock_time_on_early_exit(
    stopped_project, monkeypatch, caplog, failure
):
    case = stopped_project
    case.runtime.get_project.return_value = None
    case.runtime.get_project.side_effect = failure
    monkeypatch.setattr(
        "pyromind_runtime.ports.observability.monotonic",
        Mock(side_effect=[10.0, 10.25, 12.0]),
    )
    with caplog.at_level("INFO", logger=ConversationRuntime.__module__):
        result = await case.runtime._capture_plan_progress(case.active, case.store)
    assert result == ([] if failure is None else None)
    assert not case.active.plan_projection_lock.locked()
    outcome = "error" if failure else "no_project"
    assert f"outcome={outcome} wait_ms=250 hold_ms=1750" in caplog.text
    assert "private details" not in caplog.text


@pytest.mark.parametrize("read_seconds", [0.1, 2.0])
async def test_projection_timing_excludes_report_handoff(
    stopped_project, monkeypatch, caplog, read_seconds
):
    case = stopped_project
    clock = Mock(return_value=0.0)
    monkeypatch.setattr("pyromind_runtime.ports.observability.monotonic", clock)

    async def read_ledger(*args, **kwargs):
        clock.return_value = read_seconds
        return json.dumps({"tasks": [case.row]})

    async def handoff(*args):
        clock.return_value = 10.0

    monkeypatch.setattr(case.adapter, "read_workspace_text", read_ledger)
    monkeypatch.setattr(case.runtime, "_queue_report_handoffs", handoff)
    with caplog.at_level("INFO", logger=ConversationRuntime.__module__):
        await case.runtime._capture_plan_progress(case.active, case.store)
    assert clock.return_value == 10.0
    if read_seconds < 1:
        assert "Slow plan projection" not in caplog.text
    else:
        assert "outcome=completed wait_ms=0 hold_ms=2000" in caplog.text
        assert "'plan_read': 2000" in caplog.text


async def test_immediate_user_turn_keeps_scope_and_stopped_step_can_continue(
    stopped_project, monkeypatch
):
    case = stopped_project
    question = UserMessageCommand(
        command_id="ask-current-status",
        immediate=True,
        content=(TextContent(text="当前进度是什么？"),),
    )
    entries = await _start_user_turn(case, question)
    [current] = [entry for entry in entries if entry["is_current_turn"]]
    assert (current["task_id"], current["attempt"]) == (case.task.id, 2)
    assert not case.adapter.external_task_notifications
    assert len(case.store.load_snapshot().experiment_executions) == 1
    scope = case.runtime._continuation_id(case.project, case.task.id, 2)
    assert case.store.load_snapshot().task_runs[question.command_id].task_id == scope
    for event_type in ("status.changed", "run.finished"):
        case.adapter.emit(
            case.project.conversation_id,
            event_type,
            {"status": "idle"},
            event_id=question.command_id + ":" + event_type,
            run_id=question.command_id,
        )
    async with asyncio.timeout(2):
        while (
            UNSUBMITTED_TURN_PAUSED
            not in case.store.load_snapshot().experiment_executions[0].blockers
        ):
            await asyncio.sleep(0.01)
    await case.runtime._capture_plan_progress(case.active, case.store)
    [paused] = case.store.load_snapshot().experiment_executions
    assert paused.state == "needs_input" and paused.waiting_reason
    assert paused.plan_sequence == case.project.plan_sequence
    assert paused.plan_attempt == 2 and paused.platform_task_id is None
    assert case.store.load_snapshot().task_runs[question.command_id].status == "idle"
    resume = question.model_copy(
        update={
            "command_id": "continue-current-step",
            "content": (TextContent(text="继续当前步骤"),),
        }
    )
    entries = await _start_user_turn(case, resume)
    [current] = [entry for entry in entries if entry["is_current_turn"]]
    [resumed] = case.store.load_snapshot().experiment_executions
    assert resumed.run_id == paused.run_id
    assert resumed.plan_attempt == 2
    assert resumed.state == "preparing" and resumed.waiting_reason is None
    assert UNSUBMITTED_TURN_PAUSED not in resumed.blockers
    assert not case.adapter.external_task_notifications
    for name, value in (
        await case.runtime.platform_sdk_context(
            case.project.conversation_id, case.context
        )
    ).items():
        monkeypatch.setenv(name, value)
    client = Mock()
    client.studio.session.get_adapter.return_value = HTTPAdapter(max_retries=0)
    client.studio.create.return_value.task_id = "fixture-submission"
    assert (
        submit_workflow(
            client,
            {"name": "test-scoped-submit", "nodes": []},
            out_id=current["out_ids"]["data_preparation"],
        ).task_id
        == "fixture-submission"
    )
    client.studio.create.assert_called_once()


@pytest.mark.parametrize("resumed_status", ["pending", "in_progress"])
async def test_sample_confirmation_preserves_association_before_ledger_resumes(
    stopped_project, monkeypatch, resumed_status
):
    case = stopped_project
    case.row.update(business_status="blocked", decision="等待确认小样标签口径")
    (case.store.conversation_dir / PLAN_PATH).write_text(
        json.dumps({"tasks": [case.row]})
    )
    case.runtime._record_execution(
        case.store,
        case.execution.model_copy(
            update={"state": "needs_input", "waiting_reason": "等待确认小样标签口径"}
        ),
    )
    command = UserMessageCommand(
        command_id="accept-prelabel-sample",
        immediate=True,
        content=(TextContent(text="确认小样口径，继续平台全量处理"),),
    )
    entries = await _start_user_turn(case, command)
    [entry] = [entry for entry in entries if entry["task_id"] == case.task.id]
    assert not entry["is_current_turn"]
    assert entry["out_ids"]["data_preparation"]
    snapshot = case.store.load_snapshot()
    scope = case.runtime._continuation_id(case.project, case.task.id, 2)
    assert snapshot.task_runs[command.command_id].task_id == scope
    [waiting] = snapshot.experiment_executions
    assert waiting.run_id == case.execution.run_id
    assert waiting.state == "needs_input"
    environment = await case.runtime.platform_sdk_context(
        case.project.conversation_id, case.context
    )
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    client = Mock()
    client.studio.session.get_adapter.return_value = HTTPAdapter(max_retries=0)
    client.studio.create.return_value.task_id = "confirmed-sample-submission"
    assert (
        submit_workflow(
            client,
            {"name": "confirmed-sample", "nodes": []},
            out_id=entry["out_ids"]["data_preparation"],
        ).task_id
        == "confirmed-sample-submission"
    )
    client.studio.create.assert_called_once()

    case.row.update(business_status=resumed_status, decision="小样已确认，准备提交全量")
    (case.store.conversation_dir / PLAN_PATH).write_text(
        json.dumps({"tasks": [case.row]})
    )
    await case.runtime._capture_plan_progress(case.active, case.store)
    environment = await case.runtime.platform_sdk_context(
        case.project.conversation_id, case.context
    )
    [current] = [
        entry
        for entry in json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
        if entry["is_current_turn"]
    ]
    assert (current["task_id"], current["attempt"]) == (case.task.id, 2)
    [resumed] = case.store.load_snapshot().experiment_executions
    assert resumed.run_id == waiting.run_id
    assert resumed.state == ("queued" if resumed_status == "pending" else "preparing")
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    assert (
        current["out_ids"]["data_preparation"] == entry["out_ids"]["data_preparation"]
    )
    assert not case.adapter.external_task_notifications


@pytest.mark.parametrize(
    ("message", "blockers", "can_submit"),
    [
        ("用户要求继续已授权的任务。", (), True),
        ("继续当前步骤", (), True),
        ("Dataset 节点当前为什么阻塞？", (), False),
        ("继续当前步骤", ("requires_configuration",), False),
    ],
)
async def test_explicit_continue_can_retry_the_blocked_dataset_after_reopening_ledger(
    stopped_project, message, blockers, can_submit
):
    case = stopped_project
    case.row.update(business_status="blocked")
    (case.store.conversation_dir / PLAN_PATH).write_text(
        json.dumps({"tasks": [case.row]})
    )
    case.runtime._record_execution(
        case.store,
        case.execution.model_copy(
            update={
                "state": "needs_input",
                "waiting_reason": "Dataset source verification failed",
                "blockers": blockers,
            }
        ),
    )
    command = UserMessageCommand(
        command_id="recover-dataset",
        immediate=True,
        content=(TextContent(text=message),),
    )
    [entry] = await _start_user_turn(case, command)
    assert not entry["is_current_turn"]
    assert entry["out_ids"]["data_preparation"]
    if can_submit:
        case.row.update(business_status="in_progress")
        (case.store.conversation_dir / PLAN_PATH).write_text(
            json.dumps({"tasks": [case.row]})
        )
        await case.runtime._capture_plan_progress(case.active, case.store)
        sdk = await case.runtime.platform_sdk_context(
            case.project.conversation_id, case.context
        )
        [entry] = json.loads(sdk["PYROMIND_PROJECT_EXECUTIONS"])
        assert entry["is_current_turn"]
        correlation = case.store.resolve_task_correlation(
            entry["out_ids"]["data_preparation"]
        )
        assert correlation.origin_run_id == command.command_id
        assert correlation.execution == ProjectTaskReference(
            project_id=case.project.project_id,
            task_id=case.task.id,
            attempt=2,
            plan_sequence=case.project.plan_sequence,
        )
        assert case.store.verify_task_correlation(correlation)
    [run] = case.store.load_snapshot().experiment_executions
    assert run.run_id == case.execution.run_id
    assert run.platform_task_id is None


@pytest.mark.parametrize(
    "case_name",
    [
        "business_blocked",
        "hard_blocked",
        "external",
        "multiple",
        "upstream",
        "other_target",
    ],
)
async def test_immediate_turn_does_not_guess_or_bypass_another_scope(
    stopped_project, monkeypatch, case_name
):
    case = stopped_project
    if case_name in {"business_blocked", "hard_blocked"}:
        case.row["business_status"] = "blocked"
        (case.store.conversation_dir / PLAN_PATH).write_text(
            json.dumps({"tasks": [case.row]})
        )
        case.runtime._record_execution(
            case.store,
            case.execution.model_copy(
                update={
                    "state": "needs_input",
                    "waiting_reason": "需要确认标签策略",
                    "blockers": ("upstream:dependency",)
                    if case_name == "hard_blocked"
                    else (),
                }
            ),
        )
    elif case_name == "external":
        case.store.append(
            ProductEvent(
                conversation_id=case.project.conversation_id,
                type="external_task.submitted",
                payload=ExternalTaskState(
                    task_id="pending-platform-task",
                    kind="data_preparation",
                    status="running",
                    submitted_at="2026-12-04T00:00:00Z",
                    updated_at="2026-12-04T00:00:00Z",
                ).model_dump(mode="json"),
            )
        )
    elif case_name in {"multiple", "upstream"}:
        other = case.task.model_copy(
            update={"id": "other", "outputs": (PlanOutput(name="data"),)}
        )
        task = case.task
        if case_name == "upstream":
            task = task.model_copy(
                update={
                    "inputs": (
                        PlanInput(name="input", task_id="other", output_name="data"),
                    )
                }
            )
        case.project = case.project.model_copy(
            update={
                "plan": case.project.plan.model_copy(update={"tasks": (other, task)})
            }
        )
        monkeypatch.setattr(
            case.runtime, "get_project", AsyncMock(return_value=case.project)
        )
        if case_name == "multiple":
            case.runtime._record_execution(
                case.store,
                case.execution.model_copy(
                    update={"run_id": "other:1", "task_id": "other", "plan_attempt": 1}
                ),
            )
    context = (
        replace(case.context, plan_task_id="explicit-other-target")
        if case_name == "other_target"
        else case.context
    )
    command = UserMessageCommand(
        command_id="user-control",
        immediate=True,
        content=(TextContent(text="继续处理"),),
    )
    entries = await _start_user_turn(case, command, context=context)
    assert all(not entry["is_current_turn"] for entry in entries)
    assert not case.adapter.external_task_notifications
    for name, value in (
        await case.runtime.platform_sdk_context(case.project.conversation_id, context)
    ).items():
        monkeypatch.setenv(name, value)
    entry = next(entry for entry in entries if entry["task_id"] == case.task.id)
    client = Mock()
    client.studio.session.get_adapter.return_value = HTTPAdapter(max_retries=0)
    client.studio.create.return_value.task_id = "fixture-submission"
    workflow = {"name": "explicit-submission", "nodes": []}
    out_id = entry["out_ids"].get("data_preparation", "")
    submit_workflow(client, workflow, out_id=out_id)
    client.studio.create.assert_called_once()
    assert client.studio.create.call_args.args[0].workflow["execution_argos"] == [
        {"out_id": out_id}
    ]


@pytest.mark.parametrize("waiting", ["input", "permission", "terminal", "submitted"])
async def test_sdk_context_keeps_associations_for_waiting_or_submitted_attempts(
    stopped_project, monkeypatch, waiting
):
    case = stopped_project
    previous = await case.runtime.platform_sdk_context(
        case.project.conversation_id, case.context
    )
    [ready] = json.loads(previous["PYROMIND_PROJECT_EXECUTIONS"])
    address = ready["out_ids"]["data_preparation"]
    if waiting == "input":
        case.store.append(
            ProductEvent(
                conversation_id=case.project.conversation_id,
                type="input.requested",
                payload=PendingUserInput(
                    request_id="confirm",
                    questions=(UserInputQuestion(id="sample", prompt="确认小样"),),
                ).model_dump(mode="json"),
            )
        )
    elif waiting == "permission":
        case.store.append(
            ProductEvent(
                conversation_id=case.project.conversation_id,
                type="permission.requested",
                payload=PendingPermission(permission_id="permission").model_dump(
                    mode="json"
                ),
            )
        )
    else:
        case.runtime._record_execution(
            case.store,
            case.execution.model_copy(
                update={
                    "state": "succeeded" if waiting == "terminal" else "preparing",
                    "platform_task_id": "submitted-task"
                    if waiting == "submitted"
                    else None,
                }
            ),
        )
    environment = await case.runtime.platform_sdk_context(
        case.project.conversation_id, case.context
    )
    [blocked] = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    current = case.store.resolve_task_correlation(
        blocked["out_ids"]["data_preparation"]
    )
    assert current == case.store.resolve_task_correlation(address)
    assert case.store.verify_task_correlation(current)


async def test_ordinary_message_or_unowned_project_cannot_inherit_scope(
    stopped_project, monkeypatch
):
    case = stopped_project
    command = UserMessageCommand(
        command_id="ordinary-new-request", content=(TextContent(text="新的需求"),)
    )
    await case.runtime._bind_project_user_turn(
        case.active, case.store, command, case.store.load_snapshot(), case.context
    )
    assert not case.active.project_user_turns
    with pytest.raises(PermissionError):
        await case.runtime.platform_sdk_context(
            case.project.conversation_id,
            replace(case.context, user_id="another-user"),
        )
    monkeypatch.setattr(case.runtime, "get_project", AsyncMock(return_value=None))
    with pytest.raises(ProductRuntimeError, match="active EchoMind project"):
        await case.runtime.submit_command(
            case.project.conversation_id,
            command.model_copy(update={"immediate": True}),
            case.context,
        )


@pytest.mark.parametrize("waiting", ["business", "queue", "external", "report"])
def test_turn_pause_does_not_replace_real_waiting_or_delivery(stopped_project, waiting):
    case = stopped_project
    snapshot, run = case.store.load_snapshot(), case.execution
    if waiting == "business":
        run = run.model_copy(
            update={"state": "needs_input", "waiting_reason": "确认范围"}
        )
    elif waiting == "queue":
        snapshot = snapshot.model_copy(update={"experiment_queue": ({"task_id": "q"},)})
    elif waiting == "external":
        run = run.model_copy(update={"platform_task_id": "already-submitted"})
    else:
        run = run.model_copy(
            update={"report_input_paths": ("/workspace/output.jsonl",)}
        )
    assert pause_unsubmitted_plan_execution(run, snapshot) == run


def test_dataset_studio_submission_skips_sft_reader_check_when_training_data_present(
    monkeypatch,
):
    out_id = "dataset-out-id-r3"
    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        json.dumps(
            [
                {
                    "project_id": "proj-1",
                    "task_id": "dataset_r3",
                    "attempt": 1,
                    "out_ids": {"data_preparation": out_id},
                    "requires_dataset_studio": True,
                    "training_data": {
                        "splits": {"train": "/workspace/public_data/r3_train.jsonl"},
                        "train_fields": {
                            "user_prompt_field": "question",
                            "assistant_response_field": "answer",
                        },
                        "split_unit": "record",
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(
        "pyromind_common.platform.workflows._check_dataset_sample",
        lambda workflow, sample_dir: None,
    )
    client = Mock()
    client.studio.session.get_adapter.return_value = HTTPAdapter(max_retries=0)
    client.studio.create.return_value.task_id = "dataset-task-999"
    workflow = {"name": "dataset-r3-studio", "nodes": []}
    with pytest.raises(ValueError, match="current Dataset task data_preparation"):
        submit_workflow(
            client, workflow, out_id="unbound", dataset_sample_dir="/workspace/sample"
        )
    client.studio.create.assert_not_called()
    response = submit_workflow(
        client, workflow, out_id=out_id, dataset_sample_dir="/workspace/sample"
    )
    assert response.task_id == "dataset-task-999"
    client.studio.create.assert_called_once()


@pytest.mark.parametrize(
    "variant",
    [
        "dataset",
        "signed",
        "no_ledger",
        "legacy",
        "wrong_turn",
        "wrong_attempt",
        "wrong_graph",
        "bad_signature",
        "missing",
        "training",
    ],
)
async def test_recover_before_first_dispatch(stopped_project, monkeypatch, variant):
    case = stopped_project
    studio = variant == "dataset"
    task = case.task.model_copy(
        update={"id": "new_check", "requires_dataset_studio": True}
    )
    project = case.project.model_copy(
        update={"plan": case.project.plan.model_copy(update={"tasks": (task,)})}
    )
    monkeypatch.setattr(
        type(project), "needs_dataset_studio", lambda self, task: studio
    )
    monkeypatch.setattr(
        case.runtime._preparations.store, "project", lambda owner: project
    )
    reference = ProjectTaskReference(
        project_id=project.project_id,
        plan_sequence=project.plan_sequence,
        task_id=task.id,
        attempt=1,
    )
    kind = "data_preparation" if studio else "workflow_run"
    signed = case.store.issue_task_correlation(
        TaskCorrelation(
            conversation_id=project.conversation_id,
            cluster=project.cluster,
            origin_run_id="turn",
            task_kind=kind,
            execution=reference,
        )
    )
    graph = {
        "id": "check-graph",
        "nodes": [
            {
                "id": "1",
                "data": {
                    "nodeType": "ModelTrainSFTNode"
                    if variant == "training"
                    else "ReaderCheck",
                    "config": {"length": 8},
                },
            }
        ],
        "edges": [],
    }
    receipt = {
        "task_id": "911",
        "workflow_id": graph["id"],
        "out_id": signed.to_out_id() if variant != "bad_signature" else "invalid",
    }
    monkeypatch.setattr(
        case.adapter,
        "read_workspace_text",
        AsyncMock(
            return_value=json.dumps(receipt)
            if variant in {"dataset", "signed", "bad_signature", "no_ledger"}
            else None
        ),
    )
    accepted = json.loads(json.dumps(graph))
    if variant == "wrong_graph":
        accepted["nodes"][0]["data"]["config"]["length"] = 32
    reader = AsyncMock(return_value=accepted)
    monkeypatch.setattr(case.runtime, "_accepted_workflow_reader", reader)
    if studio:
        monkeypatch.setattr(
            "pyromind_runtime.application.conversation_runtime.matching_dataset_recipe",
            lambda *_: SimpleNamespace(
                output_directory=f"/workspace/.pyromind-agent/{project.conversation_id}/public_data/new",
                replay_of_task_id=None,
            ),
        )
    validation = TimelineOperation(
        item_id="validation",
        started_seq=1,
        run_id="turn",
        status="completed",
        name="validate_workflow_dsl",
        details={
            "workflow_id": graph["id"],
            "valid": True,
            "raw_response": {"data": {"workflow": graph}},
        },
    )
    terminal = TimelineOperation(
        item_id="submit",
        started_seq=2,
        run_id="other" if variant == "wrong_turn" else "turn",
        status="completed",
        name="terminal",
        output=(
            TextContent(
                text=json.dumps(
                    {
                        "task_id": "911",
                        "plan_task_id": task.id,
                        "attempt": 1,
                        "status": "Pending",
                    }
                )
            ),
        ),
    )
    timeline = (
        (validation,)
        if variant in {"dataset", "signed", "missing"}
        else (validation, terminal)
    )
    rows = [
        {
            "stage_id": task.stage_id,
            "id": task.id,
            "platform_task_id": "911",
            "attempt": 2 if variant == "wrong_attempt" else 1,
        }
    ]

    if variant == "no_ledger":
        rows = []

    async def recover():
        snapshot = case.store.load_snapshot().model_copy(update={"timeline": timeline})
        return await case.runtime._recover_dataset_submissions(
            case.store, snapshot, project, rows, case.context
        )

    expected = variant in {"signed", "legacy", "dataset", "no_ledger"}
    assert await recover() is expected
    snapshot = case.store.load_snapshot()
    run = case.runtime._plan_attempt(snapshot, project, task.id)
    if not expected:
        assert not snapshot.external_tasks and run is None
        return
    assert run.platform_task_id == "911"
    (saved,) = snapshot.external_tasks
    assert saved.correlation == signed
    assert saved.kind == kind
    assert not await recover()
    reader.assert_awaited_once()


def _blocked_training_attempt(case):
    task = case.task.model_copy(
        update={
            "kind": "train_run",
            "description": "Check that the answer is not truncated.",
        }
    )
    stage = case.project.plan.stages[0].model_copy(update={"kind": "train"})
    case.project = case.project.model_copy(
        update={
            "plan": case.project.plan.model_copy(
                update={"stages": (stage,), "tasks": (task,)}
            )
        }
    )
    case.runtime.get_project.return_value = case.project
    case.row.update(
        business_status="blocked", next_action="No trainer-side label export"
    )
    (run,) = plan_executions(case.project, [case.row])
    case.runtime._record_execution(case.store, run)
    (case.store.conversation_dir / PLAN_PATH).write_text(
        json.dumps({"tasks": [case.row]})
    )
    return run


async def test_train_recheck_is_bound_to_the_unsubmitted_attempt(stopped_project):
    case = stopped_project
    run = _blocked_training_attempt(case)
    scope = case.project.conversation_id
    snap = case.store.load_snapshot().model_copy(update={"project": case.project})
    assert case.runtime._train_recheck_run_id(snap, case.store) == run.run_id
    for patch in (
        {"platform_task_id": "1"},
        {"platform_task_ids": ("1",)},
        {"blockers": ("manual_review",)},
        {"state": "failed"},
        {"execution_outputs": {"ck": "/workspace/ck"}},
        {"plan_sequence": case.project.plan_sequence + 1},
    ):
        changed = snap.model_copy(
            update={"experiment_executions": (run.model_copy(update=patch),)}
        )
        assert case.runtime._train_recheck_run_id(changed, case.store) is None
    command = UserMessageCommand(
        command_id="train-recheck",
        immediate=True,
        train_recheck_run_id=run.run_id,
        content=(TextContent(text="复查并继续训练"),),
    )
    with pytest.raises(ProductRuntimeError, match="训练状态已变化"):
        await case.runtime.submit_command(
            scope,
            command.model_copy(
                update={"command_id": "stale", "train_recheck_run_id": run.run_id + "0"}
            ),
            case.context,
        )
    reference = ProjectTaskReference(
        project_id=case.project.project_id,
        plan_sequence=case.project.plan_sequence,
        task_id=run.task_id,
        attempt=2,
    )
    expected = {
        case.store.issue_task_out_id(
            TaskCorrelation(
                conversation_id=scope,
                cluster=case.project.cluster,
                execution=reference,
                task_kind="workflow_run",
                origin_run_id=origin,
            )
        )
        for origin in ("prior", "later")
    }
    assert set(case.store.training_out_ids(reference, case.project.cluster)) == expected
    lookup = AsyncMock()
    case.runtime._external_task_query = lookup
    lookup.has_tasks_for_out_ids.side_effect = [TimeoutError(), True, False]
    for name in ("unavailable", "already-submitted"):
        with pytest.raises(ProductRuntimeError, match="未启动新的训练"):
            await case.runtime.submit_command(
                scope, command.model_copy(update={"command_id": name}), case.context
            )
        assert not case.active.project_user_turns
    [entry] = await _start_user_turn(case, command)
    assert set(lookup.has_tasks_for_out_ids.await_args.args[0]) == expected
    assert not entry["is_current_turn"]
    assert entry["attempt"] == 2
    assert entry["platform_task_ids"] == []
    case.row.update(business_status="in_progress")
    (case.store.conversation_dir / PLAN_PATH).write_text(
        json.dumps({"tasks": [case.row]})
    )
    await case.runtime._capture_plan_progress(case.active, case.store)
    sdk = await case.runtime.platform_sdk_context(scope, case.context)
    [updated] = json.loads(sdk["PYROMIND_PROJECT_EXECUTIONS"])
    assert updated["is_current_turn"]
    assert updated["out_ids"]["workflow_run"] == entry["out_ids"]["workflow_run"]
    [current] = case.store.load_snapshot().experiment_executions
    assert current.run_id == run.run_id
    assert not current.platform_task_id


@pytest.mark.parametrize(
    ("status", "can_continue"),
    [
        ("required_check", True),
        ("check_failed", True),
        ("user_decision", False),
        ("submission_uncertain", False),
    ],
)
async def test_train_repair_does_not_override_user_or_receipt_holds(
    stopped_project, status, can_continue
):
    case = stopped_project
    _blocked_training_attempt(case)
    case.row["next_action"] = {
        "status": status,
        "reason": "Check the effective configuration",
        "evidence": "preflight.json",
    }
    [run] = plan_executions(case.project, [case.row])
    case.runtime._record_execution(case.store, run)
    (case.store.conversation_dir / PLAN_PATH).write_text(
        json.dumps({"tasks": [case.row]})
    )
    [entry] = await _start_user_turn(
        case,
        UserMessageCommand(
            command_id="check",
            immediate=True,
            content=(TextContent(text="Check progress"),),
        ),
    )
    assert entry["is_current_turn"] is can_continue
    assert entry["attempt"] == run.plan_attempt
    assert not entry["platform_task_ids"]
    assert not case.store.load_snapshot().experiment_queue


async def test_train_block_resolution_distinguishes_user_decisions_and_receipts(
    stopped_project,
):
    case = stopped_project
    _blocked_training_attempt(case)

    async def validate(action):
        await case.runtime.validate_plan_content(
            case.project.conversation_id,
            json.dumps({"tasks": [{**case.row, "next_action": action}]}),
            case.context,
        )

    await validate(case.row["next_action"])
    reason = "Check answer placement"
    action = {"status": "required_check", "reason": reason, "evidence": "export labels"}
    for invalid in (
        None,
        "Need labels",
        {**action, "reason": ""},
        {**action, "status": "diagnostic_unavailable"},
        {**action, "status": "check_failed", "evidence": " "},
    ):
        with pytest.raises(ValueError, match="unsubmitted Train"):
            await validate(invalid)
    snapshot = case.store.load_snapshot()
    for status, state in (
        ("check_failed", "preparing"),
        ("required_check", "preparing"),
        ("user_decision", "needs_input"),
        ("submission_uncertain", "submission_uncertain"),
        ("platform_error", "preparing"),
    ):
        observed = {
            **action,
            "status": status,
            "evidence": "Observed label truncation.",
        }
        await validate(observed)
        (run,) = plan_executions(case.project, [{**case.row, "next_action": observed}])
        assert run.state == state
        assert run.waiting_reason == reason
        assert run.train_block and run.train_block.model_dump() == observed
        assert run.can_resume_after_repair == (state == "preparing")
        current = snapshot.model_copy(update={"experiment_executions": (run,)})
        assert pause_unsubmitted_plan_execution(run, current) == run
        assert resumable_plan_execution(case.project, current) == run
        assert not accepts_pending_retry(
            run,
            run.model_copy(update={"plan_attempt": (run.plan_attempt or 1) + 1}),
            {},
        )
        bound = run.with_platform_binding("123", ("123",))
        assert bound.state == "waiting_platform"
        assert bound.train_block is None and bound.waiting_reason is None
        replay = plan_executions(
            case.project,
            [{**case.row, "next_action": observed}],
            registered=[bound],
        )
        assert list(replay) == [bound]


async def test_pending_report_explains_why_revision_must_yield(stopped_project):
    case = stopped_project
    snapshot = case.store.load_snapshot().model_copy(
        update={
            "experiment_queue": [
                {"task_id": "report-handoff:v1", "kind": "report_handoff"}
            ],
        }
    )
    status = case.runtime._iteration_status(snapshot, case.project)
    assert status["next_action"] == "wait_for_queue"
    assert not status["can_revise"]
    assert status["queued_kinds"] == ["report_handoff"]
    assert "Finish this turn" in status["queue_guidance"]


@pytest.mark.parametrize("mode", ["error", "wrong_directory", "changed", "stale"])
async def test_watch_recovers_only_one_current_signed_attempt(
    stopped_project, monkeypatch, mode
):
    case = stopped_project
    runtime = case.runtime
    run = _blocked_training_attempt(case)
    project = case.project
    snapshot = case.store.load_snapshot()
    status = runtime._iteration_status(snapshot, project)
    assert not status["can_revise"] and status["blocking_tasks"] == [run.task_id]
    ref = ProjectTaskReference(
        project_id=project.project_id,
        task_id=run.task_id,
        attempt=run.plan_attempt or 1,
        plan_sequence=project.plan_sequence,
    )
    signature = TaskCorrelation(
        conversation_id=project.conversation_id,
        cluster=project.cluster,
        task_kind="workflow_run",
        execution=ref,
        origin_run_id="original",
    )
    address = case.store.issue_task_out_id(signature)
    query = AsyncMock()
    query.unique_training_receipt.return_value = (
        "stale" if mode == "stale" else address,
        "3602",
    )

    async def detail(*args):
        if mode == "changed":
            case.store.issue_task_out_id(
                signature.model_copy(update={"origin_run_id": "other"})
            )
        return {"task_id": "3602", "status": "Error"}

    query.query.side_effect = detail
    runtime._external_task_query = query
    runtime._accepted_workflow_reader = AsyncMock(return_value={})
    monkeypatch.setattr(
        "pyromind_runtime.application.conversation_runtime.checkpoint_producer",
        lambda _: SimpleNamespace(
            directory="/other" if mode == "wrong_directory" else "/ck"
        ),
    )
    deliver = AsyncMock()
    monkeypatch.setattr(runtime, "deliver_external_task_status", deliver)

    async def recover():
        return await runtime.checkpoint_training_task(
            project.conversation_id,
            case.context,
            {
                "training_node": run.task_id,
                "training_run": run.run_id,
                "directory": "/ck",
                "config": {},
            },
        )

    result = await recover()
    if mode == "error":
        assert result == ("3602", "failed")
        assert deliver.await_args is not None
        assert deliver.await_args.kwargs["correlation"].execution == ref
        assert deliver.await_args.kwargs["trusted_platform"]
    else:
        assert result is None
        deliver.assert_not_awaited()
    assert await recover() is None
    query.unique_training_receipt.assert_awaited_once()


@pytest.mark.parametrize("case_kind", ["conflict", "other", "evaluated", "submitted"])
async def test_verified_recheck_preserves_input_watch(stopped_project, case_kind):
    case = stopped_project
    run = _blocked_training_attempt(case)
    runtime = case.runtime
    project = case.project
    source = "/workspace/models/step-396"
    task = project.plan.tasks[0].model_copy(
        update={"inputs": (PlanInput(name="base_model", resource_id="source"),)}
    )
    plan = project.plan.model_copy(
        update={
            "tasks": (task,),
            "resources": (
                PlanResource(id="source", name="model", storage_path=source),
            ),
        }
    )
    project = project.model_copy(
        update={
            "plan": plan,
            "reward_bundle": SimpleNamespace(manifest_digest="a" * 64),
        }
    )
    runtime.get_project.return_value = project
    assert runtime._watch_targets_input(project, task, source)
    assert not runtime._watch_targets_input(project, task, source + "0")
    ref = ProjectTaskReference(
        project_id=project.project_id,
        plan_sequence=project.plan_sequence,
        task_id=run.task_id,
        attempt=2,
    )
    case.store.issue_task_out_id(
        TaskCorrelation(
            conversation_id=project.conversation_id,
            cluster=project.cluster,
            task_kind="workflow_run",
            execution=ref,
            origin_run_id="previous",
        )
    )
    runtime._external_task_query = AsyncMock()
    runtime._external_task_query.has_tasks_for_out_ids.return_value = (
        case_kind == "submitted"
    )
    ledger = Mock()
    runtime.checkpoint_evaluations = ledger
    ledger.watches.return_value = [
        {
            "project": project.project_id,
            "training_node": task.id,
            "training_run": run.run_id,
            "config": {"managed": True},
            "directory": source if case_kind != "other" else "/workspace/outputs",
        }
    ]
    ledger.attempts.return_value = (
        [{"training_run": run.run_id}] if case_kind == "evaluated" else []
    )
    command = UserMessageCommand(
        command_id="check-watch",
        immediate=True,
        train_recheck_run_id=run.run_id,
        content=(TextContent(text="复查并继续训练"),),
    )
    if case_kind == "submitted":
        with pytest.raises(ProductRuntimeError, match="未启动新的训练"):
            await runtime.submit_command(project.conversation_id, command, case.context)
    else:
        [entry] = await _start_user_turn(case, command)
        assert entry["attempt"] == (3 if case_kind == "conflict" else 2)
        assert entry["is_current_turn"] == (case_kind == "conflict")
    ledger.watch.assert_not_called()
    assert run in case.store.load_snapshot().experiment_executions
    assert not case.active.watch_rechecks
