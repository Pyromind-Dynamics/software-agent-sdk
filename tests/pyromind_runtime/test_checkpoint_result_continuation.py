import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_agent_server.api.execution_view import execution_event, execution_snapshot
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application.plan_execution import CHECKPOINT_SELECTION_PENDING
from pyromind_runtime.domain.events import HarnessEvent, ProductEvent
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.snapshot import TimelineMessage
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    TaskCorrelation,
)
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)

from .test_native_evaluation_delivery import _project
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_sdk_task_callbacks import sdk_project_runtime as sdk_project_runtime


@pytest.fixture
def train_eval_project(sdk_project_runtime, monkeypatch):
    runtime, _, original = sdk_project_runtime
    project = _project(
        {
            **original.model_dump(),
            "plan": {
                "resources": [{"id": "val", "storage_path": "/workspace/val.jsonl"}],
                "stages": [
                    {"id": "train", "kind": "train"},
                    {"id": "eval", "kind": "eval"},
                ],
                "tasks": [
                    {
                        "id": "train",
                        "stage_id": "train",
                        "kind": "train_run",
                        "inputs": [{"name": "validation", "resource_id": "val"}],
                        "outputs": [{"name": "checkpoints", "kind": "model"}],
                    },
                    {
                        "id": "select",
                        "stage_id": "eval",
                        "kind": "model_eval",
                        "inputs": [
                            {
                                "name": "model",
                                "task_id": "train",
                                "output_name": "checkpoints",
                            },
                            {"name": "dataset", "resource_id": "val"},
                        ],
                        "outputs": [
                            {"name": "selected_model", "kind": "model"},
                            {"name": "report", "kind": "report"},
                        ],
                    },
                ],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    return project


async def test_public_progress_is_not_delivery_of_the_pending_report(
    sdk_project_runtime,
):
    runtime, _, project = sdk_project_runtime
    scope = project.conversation_id
    store = runtime._store(scope)
    queue = runtime._active[scope].adapter.queues[scope]
    for message_id, text in (
        ("progress", "正在核对评测结果。"),
        ("final", "报告已交付。"),
    ):
        queue.put_nowait(
            HarnessEvent(
                event_id=message_id,
                session_id=scope,
                run_id="delivery",
                task_id="report-handoff:v8",
                type="message.completed",
                payload={
                    "message_id": message_id,
                    "role": "assistant",
                    "project_reply": text,
                    "intermediate": message_id == "progress",
                },
            )
        )
    async with asyncio.timeout(3):
        while not any(
            item.item_id == "final" for item in store.load_snapshot().timeline
        ):
            await asyncio.sleep(0.01)
    progress, final = [
        m
        for m in execution_snapshot(store.load_snapshot()).timeline
        if isinstance(m, TimelineMessage)
    ]
    assert progress.project_reply == "正在核对评测结果。"
    assert not progress.execution_notice
    assert final.execution_notice and final.execution_notice.target_id == "v8"


async def test_studio_submission_and_completion_update_one_task_without_chat_notices(
    sdk_project_runtime, train_eval_project, monkeypatch
):
    runtime, _, _ = sdk_project_runtime
    project = train_eval_project
    monkeypatch.setattr(runtime._preparations.store, "project", lambda _: project)
    scope = project.conversation_id
    store = runtime._store(scope)
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            command_allowlist=("enqueue_task",),
        )
    )
    correlation = store.issue_task_correlation(
        TaskCorrelation(
            conversation_id=scope,
            task_kind="workflow_run",
            execution=ProjectTaskReference(
                project_id=project.project_id,
                plan_sequence=project.plan_sequence,
                task_id="train",
                attempt=1,
            ),
        )
    )
    for status in ("Pending", "Running", "Running", "Succeeded", "Succeeded"):
        await runtime.deliver_external_task_status(
            scope,
            task_id="42",
            status=status,
            correlation=correlation,
            trusted_platform=True,
        )
    assert not any(e.type == "message.completed" for e in store.replay())
    view = execution_snapshot(store.load_snapshot())
    assert [(t.task_id, t.status) for t in view.external_tasks] == [("42", "succeeded")]
    assert not any(isinstance(m, TimelineMessage) for m in view.timeline)


async def test_watch_reports_accepted_run_before_eval_is_queued(
    sdk_project_runtime, train_eval_project, tmp_path, monkeypatch
):
    runtime, context, _ = sdk_project_runtime
    project = train_eval_project
    scope = project.conversation_id
    store = runtime._store(scope)
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval",),
        )
    )
    monkeypatch.setattr(runtime, "reconcile_versions", AsyncMock(return_value=True))
    train = runtime._ensure_plan_attempt(store, project, "train")
    assert train is not None
    ledger = CheckpointEvaluations(tmp_path)
    runtime.checkpoint_evaluations = ledger

    def register(source):
        key, _ = ledger.register(
            owner=context.user_id,
            conversation=scope,
            project=project.project_id,
            route=project.cluster,
            training_run=source,
            node="eval",
            checkpoint="/workspace/train/checkpoint-8",
            step=8,
            kind="checkpoint",
            attempt=1,
            config={
                "training_run": source,
                "node_id": "eval",
                "sample_data": "/workspace/val.jsonl",
            },
        )
        return key

    async def refresh():
        runtime.checkpoint_evaluation_changed(scope, None)
        await runtime._checkpoint_rechecks[scope]
        saved = store.load_snapshot()
        assert not saved.experiment_queue
        return [
            m.project_reply
            for m in execution_snapshot(saved).timeline
            if isinstance(m, TimelineMessage)
        ]

    ledger.record(register("previous-training"), {"phase": "submitted", "run_id": 271})
    key = register(train.run_id)
    ledger.record(key, {"phase": "waiting_submission", "job_id": 10})
    assert await refresh() == []
    receipt = {"phase": "submitted", "run_id": 272, "task_status": "Pending"}
    ledger.record(key, receipt)
    assert await refresh() == ["第 8 步模型的评测已提交，评测运行 #272。"]
    ledger.record(key, {**receipt, "task_id": "2459"})
    expected = "第 8 步模型的评测已提交，评测运行 #272（Studio 任务 #2459）。"
    assert await refresh() == [expected]
    assert await refresh() == [expected]
    events = [
        execution_event(e) for e in store.replay() if e.type == "message.completed"
    ]
    assert len(events) == 2
    assert events[0].payload["message_id"] == events[1].payload["message_id"]
    assert events[1].payload["project_reply"] == expected


@pytest.mark.parametrize(
    "case",
    [
        "checkpoint",
        "test",
        "baseline",
        "failed",
        "waiting",
        "wrong_training",
        "selection_completed",
        "paused",
        "busy",
        "mismatched_inputs",
    ],
)
async def test_checkpoint_result_resumes_its_existing_task_once(
    sdk_project_runtime, train_eval_project, tmp_path, monkeypatch, case
):
    runtime, context, _ = sdk_project_runtime
    project = train_eval_project
    if case == "failed":
        context = replace(context, x_cluster=project.cluster)
    monkeypatch.setattr(runtime, "_schedule_notification_retry", Mock())
    store = runtime._store(project.conversation_id)
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval",),
        )
    )
    train = runtime._ensure_plan_attempt(store, project, "train")
    selection = runtime._ensure_plan_attempt(store, project, "select")
    assert train is not None and selection is not None
    runtime._record_execution(store, train.model_copy(update={"state": "succeeded"}))
    selection = selection.model_copy(
        update={
            "state": "succeeded"
            if case == "selection_completed"
            else "waiting_analysis",
            "report_state": "ready",
            "platform_task_id": "earlier-checkpoint",
            "blockers": (CHECKPOINT_SELECTION_PENDING,),
        }
    )
    runtime._record_execution(store, selection)
    ledger = CheckpointEvaluations(tmp_path)
    runtime.checkpoint_evaluations = ledger
    training_run = "older-training" if case == "wrong_training" else train.run_id
    key, _ = ledger.register(
        owner=context.user_id,
        conversation=project.conversation_id,
        project=project.project_id,
        route=project.cluster or "",
        training_run=training_run,
        node="select",
        checkpoint="/workspace/train/checkpoint-8",
        step=8,
        kind="checkpoint"
        if case == "checkpoint"
        else "baseline"
        if case == "baseline"
        else "test",
        attempt=1,
        config={
            "training_run": training_run,
            "node_id": "select",
            "sample_data": "/workspace/other.jsonl"
            if case == "mismatched_inputs"
            else "/workspace/val.jsonl",
        },
    )
    ledger.record(
        key,
        {
            "phase": "failed"
            if case == "failed"
            else "submitted"
            if case == "waiting"
            else "report_ready",
            "run_id": 272,
            "task_id": "2459",
            "task_status": "Running" if case == "waiting" else "Succeeded",
        },
    )
    snapshot = store.load_snapshot()
    if case == "paused":
        snapshot = snapshot.model_copy(update={"automatic_turns_suspended": True})
    queued = await runtime._queue_checkpoint_result_continuations(
        store, snapshot, context
    )
    if case == "waiting":
        assert [
            m.project_reply
            for m in store.load_snapshot().timeline
            if isinstance(m, TimelineMessage)
        ] == ["模型评测已提交，评测运行 #272（Studio 任务 #2459）。"]
    if case in {
        "checkpoint",
        "waiting",
        "wrong_training",
        "selection_completed",
        "paused",
    }:
        assert not queued and not store.load_snapshot().experiment_queue
        return

    assert queued
    queue = store.load_snapshot().experiment_queue or ()
    assert len(queue) == 1
    item = queue[0]
    assert item["kind"] == "project_continue"
    assert f":checkpoint-result:{project.plan_sequence}:{key}" in item["task_id"]
    assert "do not resubmit" in item["instruction"]
    assert "comparability failure" in item["instruction"]
    if case == "failed":
        assert "eval_inspect" in item["instruction"]
        await runtime.queue_evaluation_failure(project.conversation_id, context, key)
        assert len(store.load_snapshot().experiment_queue or ()) == 2
    assert not await runtime._queue_checkpoint_result_continuations(
        store, store.load_snapshot(), context
    )
    active = runtime._active[project.conversation_id]
    adapter = active.adapter
    before = len(adapter.external_task_notifications)
    if case == "busy":
        store.append(
            ProductEvent(
                conversation_id=project.conversation_id,
                type="status.changed",
                payload={"status": "running"},
            )
        )
        await runtime._dispatch_queued_tasks(active, store)
        assert len(adapter.external_task_notifications) == before
        store.append(
            ProductEvent(
                conversation_id=project.conversation_id,
                type="status.changed",
                payload={"status": "idle"},
            )
        )
    await runtime._dispatch_queued_tasks(active, store)
    assert len(adapter.external_task_notifications) == before + 1
    _, notice, _ = adapter.external_task_notifications[-1]
    assert notice.correlation is not None and notice.correlation.execution is not None
    assert notice.correlation.execution.task_id == "select"
    assert notice.correlation.execution.attempt == selection.plan_attempt
    assert runtime._plan_attempt(store.load_snapshot(), project, "select") == selection
    if case == "failed":
        assert await runtime._current_evaluation_failure(store, context, key)
        for command, status in [
            (item["task_id"] + "-other", "idle"),
            (item["task_id"], "running"),
            (item["task_id"], "idle"),
        ]:
            store.append(
                ProductEvent(
                    conversation_id=project.conversation_id,
                    type="status.changed",
                    run_id="continuation-" + command,
                    task_id=command,
                    payload={"status": status},
                )
            )
            current = await runtime._current_evaluation_failure(store, context, key)
            assert bool(current) == (command != item["task_id"] or status != "idle")
        await runtime._dispatch_queued_tasks(active, store)
    assert not store.load_snapshot().experiment_queue
    # A persisted dispatch stays consumed when the recovery check runs again.
    assert not await runtime._queue_checkpoint_result_continuations(
        store, store.load_snapshot(), context
    )
    await runtime._dispatch_queued_tasks(active, store)
    assert len(adapter.external_task_notifications) == before + 1
