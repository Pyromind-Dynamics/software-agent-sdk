from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application.plan_execution import CHECKPOINT_SELECTION_PENDING
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)

from .test_native_evaluation_delivery import _project
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_sdk_task_callbacks import sdk_project_runtime as sdk_project_runtime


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
    sdk_project_runtime, tmp_path, monkeypatch, case
):
    runtime, context, original = sdk_project_runtime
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
    assert not store.load_snapshot().experiment_queue
    # A persisted dispatch stays consumed when the recovery check runs again.
    assert not await runtime._queue_checkpoint_result_continuations(
        store, store.load_snapshot(), context
    )
    await runtime._dispatch_queued_tasks(active, store)
    assert len(adapter.external_task_notifications) == before + 1
