from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from harness_adapter.pi_adapter.business_tool_host import (
    PyromindBusinessToolHost,
    ToolExecutionContext,
)
from pyromind_agent_server.api.execution_view import execution_event, execution_snapshot
from pyromind_runtime.application.checkpoint_summary import (
    checkpoint_submission_blocker,
)
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import (
    UserMessageCommand,
)
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import HarnessEvent, ProductEvent
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    ExternalTaskState,
    TimelineOperation,
)
from pyromind_runtime.domain.storage_paths import resolve_conversation_storage_path
from pyromind_runtime.domain.task_correlation import TaskCorrelation, TaskOrigin
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.harness import SessionSpec

from .fake_adapter import FakeAdapter


class FakeSubmission:
    def __init__(self, *, training: bool = True) -> None:
        self.training = training
        self.workflow = {"name": "sft", "nodes": [{"data": {"nodeType": "SFTTrain"}}]}
        self.submissions: list[tuple[dict, str]] = []
        self.correlations: list[TaskCorrelation | None] = []
        self.prepared_paths: list[str] = []

    async def prepare(self, workflow_path: str, context: RequestContext) -> dict:
        self.prepared_paths.append(workflow_path)
        return {
            "workflow": dict(self.workflow),
            "fingerprint": "sha256",
            "summary": {
                "name": "sft",
                "workflow_path": workflow_path,
                "has_training_node": self.training,
            },
        }

    async def validate_resources(self, workflow: dict, context: RequestContext) -> None:
        pass

    async def submit(
        self,
        workflow: dict,
        conversation_id: str,
        context: RequestContext,
        *,
        correlation: TaskCorrelation | None = None,
    ) -> str:
        self.submissions.append((workflow, conversation_id))
        self.correlations.append(correlation)
        return f"task-{122 + len(self.submissions)}"


@pytest.mark.parametrize(
    "path",
    ["../workflow.py", "storage/workflow.py", "/target-workspace/workflow.py"],
)
def test_conversation_storage_path_rejects_non_conversation_paths(path):
    with pytest.raises(ValueError):
        resolve_conversation_storage_path("conversation-1", path, field="workflow_path")


async def _runtime(
    tmp_path, *, training: bool = True, harness_id: str = "pi", profile_id=None
):
    adapter = FakeAdapter(harness_id)
    submission = FakeSubmission(training=training)
    runtime = ConversationRuntime(
        tmp_path,
        {harness_id: adapter},
        default_harness_id=harness_id,
        workflow_submission=submission,
    )
    context = RequestContext(
        user_id="42", cookie="auth_token=ephemeral", profile_id=profile_id
    )
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="workflow-conversation",
            user_id="42",
            profile_id=profile_id,
            workspace_root=str(tmp_path / "workflow-conversation"),
        ),
        context,
    )
    return runtime, adapter, submission, context


async def test_conversation_workflow_path_is_resolved_only_for_preparation(tmp_path):
    runtime, _, submission, context = await _runtime(tmp_path)
    conversation_id = "workflow-conversation"
    workflow_path = "public_data/workflow_canvas/workflow.py"

    prepared = await runtime.prepare_workflow_execution(
        conversation_id,
        workflow_path,
        context,
        request_id="request-1",
        workflow_storage_path=(
            f"/workspace/.pyromind-agent/{conversation_id}/{workflow_path}"
        ),
    )

    assert prepared["summary"]["workflow_path"] == workflow_path
    assert submission.prepared_paths == [
        f"/workspace/.pyromind-agent/{conversation_id}/{workflow_path}"
    ]
    await runtime.close()


@pytest.mark.parametrize("status", ["submitting", "uncertain", "submitted"])
async def test_native_workflow_reuses_receipt_across_tool_calls_and_restart(
    tmp_path, status
):
    runtime, _, submission, context = await _runtime(tmp_path)
    identity = "workflow-conversation"
    origin = TaskOrigin(type="subagent", subagent_id="original-context")
    first = await runtime.prepare_workflow_execution(
        identity, "/train.py", context, request_id="first", origin=origin
    )
    store = FileProductStore(tmp_path / identity)
    request = store.load_workflow_execution_requests()["first"]
    store.save_workflow_execution_request(
        request.model_copy(
            update={
                "status": status,
                "task_id": "task-existing" if status == "submitted" else None,
                "revision": request.revision + 1,
            }
        ),
        expected_revision=request.revision,
    )
    await runtime.close()
    runtime = ConversationRuntime(
        tmp_path,
        {"pi": FakeAdapter("pi")},
        default_harness_id="pi",
        workflow_submission=submission,
    )
    try:
        replies = await asyncio.gather(
            *(
                runtime.prepare_workflow_execution(
                    identity,
                    "/train.py",
                    context,
                    request_id=f"new-call-{index}",
                    origin=TaskOrigin(type="subagent", subagent_id=f"fresh-{index}"),
                )
                for index in range(3)
            )
        )
        assert all(reply["request_id"] == first["request_id"] for reply in replies)
        assert all(reply["status"] == status and reply["reused"] for reply in replies)
        assert all(
            reply["task_id"] == (None if status != "submitted" else "task-existing")
            for reply in replies
        )
        assert len(store.load_workflow_execution_requests()) == 1
        assert not store.load_snapshot().pending_permissions
        assert len(submission.submissions) == 1
    finally:
        await runtime.close()


@pytest.mark.parametrize("same_request_id", [False, True])
async def test_duplicate_workflow_submissions_reuse_the_same_task(
    tmp_path, same_request_id
):
    runtime, _, submission, context = await _runtime(tmp_path)
    identity = "workflow-conversation"
    store = FileProductStore(tmp_path / identity)
    original_prepare = submission.prepare

    async def prepare(*args, **kwargs):
        await asyncio.sleep(0)
        return await original_prepare(*args, **kwargs)

    submission.prepare = prepare
    try:
        results = await asyncio.gather(
            *(
                runtime.prepare_workflow_execution(
                    identity,
                    "/train.py",
                    context,
                    request_id="same" if same_request_id else key,
                    origin=TaskOrigin(type="subagent", subagent_id="worker"),
                )
                for key in ("first", "second")
            )
        )
        assert len(submission.submissions) == 1
        assert all(reply["task_id"] == "task-123" for reply in results)
        assert results[1]["reused"] is True
        assert not store.load_snapshot().pending_permissions
    finally:
        await runtime.close()


async def test_native_submission_keeps_changed_files_and_non_child_requests_separate(
    tmp_path,
):
    runtime, _, submission, context = await _runtime(tmp_path)
    identity = "workflow-conversation"
    origin = TaskOrigin(type="subagent", subagent_id="one")
    try:
        for key, selected in (("child", origin), ("main", TaskOrigin())):
            reply = await runtime.prepare_workflow_execution(
                identity,
                "/train.py",
                context,
                request_id=key,
                origin=selected,
            )
            assert reply["request_id"] == key
        original = submission.prepare

        async def changed(workflow_path: str, context: RequestContext):
            return {
                **await original(workflow_path, context),
                "fingerprint": "new-content",
            }

        submission.prepare = changed
        reply = await runtime.prepare_workflow_execution(
            identity,
            "/train.py",
            context,
            request_id="changed",
            origin=origin,
        )
        assert reply["request_id"] == "changed"
    finally:
        await runtime.close()


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("harness_id", ["pi", "other-harness"])
async def test_workflow_submits_directly_once_and_resumes_followup(
    tmp_path, training, harness_id
):
    runtime, adapter, submission, context = await _runtime(
        tmp_path, training=training, harness_id=harness_id
    )
    conversation_id = "workflow-conversation"
    prepared = await runtime.prepare_workflow_execution(
        conversation_id,
        "/workspace/.pyromind-agent/workflow.py",
        context,
        request_id="request-1",
        continue_after_completion=True,
    )
    assert prepared["status"] == "submitted"
    assert prepared["task_id"] == "task-123"
    assert not (
        await runtime.get_snapshot(conversation_id, context)
    ).pending_permissions
    assert not any(
        event.type.startswith("permission.")
        for event in FileProductStore(tmp_path / conversation_id).replay()
    )

    submission.workflow["name"] = "changed-after-prepare"
    repeated = await runtime.prepare_workflow_execution(
        conversation_id,
        "/workspace/.pyromind-agent/workflow.py",
        context,
        request_id="request-1",
        continue_after_completion=True,
    )
    assert repeated["task_id"] == "task-123"
    assert submission.submissions == [
        (
            {"name": "sft", "nodes": [{"data": {"nodeType": "SFTTrain"}}]},
            conversation_id,
        )
    ]
    assert adapter.sent == []
    assert len(adapter.external_task_notifications) == 1
    submitted = adapter.external_task_notifications[0][1]
    assert submitted.task_id == "task-123"
    snapshot = await runtime.get_snapshot(conversation_id, context)
    assert snapshot.external_tasks[0].workflow_name == "sft"
    assert submitted.trigger_turn is False
    assert submitted.visible_text is None
    reference = json.loads(submitted.hidden_text.split(": ", 1)[1])
    assert reference == {
        "request_id": "request-1",
        "task_id": "task-123",
        "workflow_path": "/workspace/.pyromind-agent/workflow.py",
        "status": "pending",
    }
    assert (
        await runtime.get_snapshot(conversation_id, context)
    ).pending_permissions == ()

    await runtime.deliver_external_task_status(
        conversation_id, task_id="task-123", status="Succeeded"
    )
    notification = adapter.external_task_notifications[-1][1]
    assert notification.trigger_turn is True
    if training:
        assert "training-analysis skill" in notification.hidden_text
        assert "inference-evaluation" in notification.hidden_text
        assert "follow-up requested by the user or included in the accepted plan" in (
            notification.hidden_text
        )
        assert "run inference with the specified training output" in (
            notification.hidden_text
        )
        assert "score saved validation predictions" in notification.hidden_text
        assert "decide the next authorized improvement" in notification.hidden_text
    else:
        assert "inference-evaluation" not in notification.hidden_text
        assert "without a training node" in notification.hidden_text
    assert "task-123" in notification.hidden_text
    product_text = (
        tmp_path / conversation_id / "product" / "workflow-execution-requests.json"
    ).read_text()
    assert "auth_token=ephemeral" not in product_text
    assert "permission_id" not in product_text
    assert json.loads(product_text)["request-1"]["task_id"] == "task-123"
    await runtime.close()


@pytest.mark.parametrize("fail_initial_sync", [False, True])
async def test_workflow_task_reference_is_recovered_before_next_user_turn(
    tmp_path, monkeypatch, fail_initial_sync
):
    runtime, adapter, submission, context = await _runtime(tmp_path)
    original_notify = adapter.notify_external_task

    async def unavailable(*args, **kwargs):
        raise RuntimeError("harness temporarily unavailable")

    if fail_initial_sync:
        monkeypatch.setattr(adapter, "notify_external_task", unavailable)
    result = await runtime.prepare_workflow_execution(
        "workflow-conversation",
        "/workspace/project/workflow.py",
        context,
        request_id="r",
    )
    assert result["status"] == "submitted"
    assert len(submission.submissions) == 1
    if fail_initial_sync:
        assert adapter.external_task_notifications == []
        monkeypatch.setattr(adapter, "notify_external_task", original_notify)
    else:
        await runtime.close()
        adapter = FakeAdapter("pi")
        runtime = ConversationRuntime(
            tmp_path, {"pi": adapter}, default_harness_id="pi"
        )

    await runtime.submit_command(
        "workflow-conversation",
        UserMessageCommand(
            command_id="check-task",
            content=(TextContent(text="查看执行情况"),),
        ),
        context,
    )
    assert len(adapter.external_task_notifications) == 1
    reference = adapter.external_task_notifications[0][1]
    assert reference.trigger_turn is False
    assert reference.task_id == "task-123"
    assert "/workspace/project/workflow.py" in reference.hidden_text
    assert adapter.sent[-1][1].command_id == "check-task"
    await runtime.close()


async def test_workflow_submission_failure_is_uncertain_and_not_retried(tmp_path):
    runtime, adapter, submission, context = await _runtime(tmp_path)
    attempts = 0

    async def failed_submit(
        workflow: dict,
        conversation_id: str,
        context: RequestContext,
        *,
        correlation: TaskCorrelation | None = None,
    ) -> str:
        nonlocal attempts
        attempts += 1
        raise TimeoutError("platform create response lost")

    submission.submit = failed_submit
    for _ in range(2):
        result = await runtime.prepare_workflow_execution(
            "workflow-conversation",
            "/workspace/project/workflow.py",
            context,
            request_id="r",
        )
        assert result["status"] == "uncertain"
    assert attempts == 1
    assert submission.submissions == []
    assert not (
        await runtime.get_snapshot("workflow-conversation", context)
    ).pending_permissions
    await runtime.close()


async def test_failed_workflow_callback_routes_to_failure_analysis(tmp_path):
    runtime, adapter, _, context = await _runtime(tmp_path, training=False)
    await runtime.prepare_workflow_execution(
        "workflow-conversation",
        "/workspace/project/workflow.py",
        context,
        request_id="r",
        continue_after_completion=True,
    )
    await runtime.deliver_external_task_status(
        "workflow-conversation", task_id="task-123", status="Failed"
    )
    notification = adapter.external_task_notifications[-1][1]
    assert notification.trigger_turn is True
    assert "workflow-execution" in notification.hidden_text
    assert "inspect failed nodes and their logs" in notification.hidden_text
    assert "continue the user's task" in notification.hidden_text
    assert "using that skill's submission entry" in notification.hidden_text
    assert "user confirmation" not in notification.hidden_text
    assert "Do not edit or rerun" not in notification.hidden_text
    assert "then stop" not in notification.hidden_text
    assert (
        FileProductStore(tmp_path / "workflow-conversation")
        .load_snapshot()
        .external_tasks[0]
        .status
        == "failed"
    )
    await runtime.close()


async def test_delegated_training_success_routes_model_handoff_to_owner(tmp_path):
    runtime, adapter, submission, context = await _runtime(tmp_path)
    origin = TaskOrigin(type="subagent", subagent_id="train-owner")
    try:
        await runtime.prepare_workflow_execution(
            "workflow-conversation",
            "/workspace/project/workflow.py",
            context,
            request_id="r",
            origin=origin,
            continue_after_completion=True,
        )
        correlation = submission.correlations[0]
        assert correlation is not None
        adapter.external_task_notifications.clear()
        for _ in range(2):
            await runtime.deliver_external_task_status(
                "workflow-conversation",
                task_id="task-123",
                status="Succeeded",
                correlation=correlation,
            )

        assert len(adapter.external_task_notifications) == 1
        notification = adapter.external_task_notifications[0][1]
        assert notification.correlation == correlation
        assert notification.trigger_turn is True
        assert "training_analysis(operation=artifacts)" in notification.hidden_text
        assert "Manager delegates independent evaluation" in notification.hidden_text
        assert "W&B availability does not block" in notification.hidden_text
        assert "df_submit_pipeline" not in notification.hidden_text
    finally:
        await runtime.close()


async def test_callback_arriving_during_create_waits_for_task_registration(tmp_path):
    runtime, adapter, submission, context = await _runtime(tmp_path)
    callback: asyncio.Task | None = None

    async def submit_with_fast_callback(
        workflow: dict,
        conversation_id: str,
        context: RequestContext,
        *,
        correlation: TaskCorrelation | None = None,
    ) -> str:
        nonlocal callback
        callback = asyncio.create_task(
            runtime.deliver_external_task_status(
                conversation_id, task_id="task-123", status="Succeeded"
            )
        )
        await asyncio.sleep(0)
        return "task-123"

    submission.submit = submit_with_fast_callback
    await runtime.prepare_workflow_execution(
        "workflow-conversation",
        "/workspace/project/workflow.py",
        context,
        request_id="r",
        continue_after_completion=True,
    )
    assert callback is not None
    await callback
    assert (
        "training-analysis skill"
        in adapter.external_task_notifications[-1][1].hidden_text
    )
    await runtime.close()


@pytest.mark.parametrize(
    ("status", "reason", "expected"),
    [
        ("Succeeded", None, "工作流任务 task-123 已完成。"),
        (
            "Failed",
            "Missing loader field gt",
            "工作流任务 task-123 失败。\n\nMissing loader field gt",
        ),
    ],
)
@pytest.mark.parametrize("profile_id", [None, "echomind"])
async def test_workflow_callback_reports_without_starting_a_turn(
    tmp_path, status, reason, expected, profile_id
):
    runtime, adapter, _, context = await _runtime(tmp_path, profile_id=profile_id)
    try:
        conversation_id = "workflow-conversation"
        await runtime.prepare_workflow_execution(conversation_id, "/train.py", context)
        for _ in range(2):
            await runtime.deliver_external_task_status(
                conversation_id, task_id="task-123", status=status, error_summary=reason
            )
        assert not any(
            entry[1].trigger_turn for entry in adapter.external_task_notifications
        )
        store = FileProductStore(tmp_path / conversation_id)
        notices = [
            event
            for event in store.replay()
            if event.type == "message.completed"
            and event.payload.get("message_id") == "external-task:task-123:notice"
        ]
        snapshot = store.load_snapshot()
        view = execution_snapshot(snapshot)
        (task,) = view.external_tasks
        assert task.status == status.lower()
        assert task.error_summary == reason
        assert not any(
            item.item_id == "external-task:task-123:notice" for item in view.timeline
        )
        if profile_id == "echomind":
            assert not notices
        else:
            (notice,) = notices
            assert notice.payload["preparation_reply"] == expected
            assert execution_event(notice).payload == {}
    finally:
        await runtime.close()


@pytest.mark.parametrize("status", ["Failed", "Succeeded", "Terminated", "Stopped"])
async def test_project_evaluation_resumes_without_runtime_chat_notice(tmp_path, status):
    conversation_id = "evaluation-project"
    adapter = FakeAdapter("pi")
    runtime = ConversationRuntime(tmp_path, {"pi": adapter}, default_harness_id="pi")
    context = RequestContext(user_id="42", profile_id="echomind")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id=conversation_id,
            user_id=context.user_id,
            profile_id=context.profile_id,
            command_allowlist=("enqueue_task",),
            workspace_root=str(tmp_path / conversation_id),
        ),
        context,
    )
    store = FileProductStore(tmp_path / conversation_id)
    correlation = store.issue_task_correlation(
        TaskCorrelation(conversation_id=conversation_id, task_kind="evaluation")
    )
    task_id = "eval-123"
    message_id = f"external-task:{task_id}:continuation"

    def notices():
        return [
            event
            for event in store.replay()
            if event.type == "message.completed"
            and event.payload["message_id"] == message_id
        ]

    runtime.register_external_task(
        conversation_id,
        {
            "task_id": task_id,
            "kind": "data_preparation",
            "correlation": correlation.model_dump(mode="json"),
        },
    )

    async def deliver():
        await runtime.deliver_external_task_status(
            conversation_id,
            task_id=task_id,
            status=status,
            correlation=correlation,
            trusted_platform=True,
        )

    try:
        await deliver()
        assert not notices()
        assert adapter.external_task_notifications[-1][1].trigger_turn
        adapter.queues[conversation_id].put_nowait(
            HarnessEvent(
                event_id="continuation-started",
                session_id=conversation_id,
                task_id=task_id,
                run_id="continuation-run",
                type="status.changed",
                payload={"status": "running"},
            )
        )
        async with asyncio.timeout(2):
            while not any(
                event.run_id == "continuation-run" and event.type == "status.changed"
                for event in store.replay()
            ):
                await asyncio.sleep(0.01)
        await deliver()
        assert not notices()
        (task,) = execution_snapshot(store.load_snapshot()).external_tasks
        assert task.status == status.lower()
        assert len(adapter.external_task_notifications) == 1
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    "notice_id",
    [
        "external-task:4472:continuation",
        "external-task:4472:notice",
        "execution-notice:studio:4472",
    ],
)
async def test_legacy_platform_status_is_hidden_without_filtering_real_replies(
    tmp_path, notice_id
):
    runtime, _, _, _ = await _runtime(tmp_path, profile_id="echomind")
    conversation_id = "workflow-conversation"
    store = FileProductStore(tmp_path / conversation_id)
    text = "评测任务 4472 已完成。Main Agent 已开始处理平台结果。"
    try:
        for message_id in (notice_id, "agent-response"):
            event, snapshot = store.append(
                ProductEvent(
                    event_id=message_id,
                    conversation_id=conversation_id,
                    type="message.completed",
                    payload={
                        "message_id": message_id,
                        "role": "assistant",
                        "project_reply": text,
                        "content": [{"type": "text", "text": text}],
                    },
                )
            )
            public = execution_event(event)
            assert public.seq == event.seq
            if message_id == "agent-response":
                assert public.payload["project_reply"] == text
            else:
                assert public.payload == {}
            assert event in store.replay()
        assert [item.item_id for item in execution_snapshot(snapshot).timeline] == [
            "agent-response"
        ]
    finally:
        await runtime.close()


async def test_checkpoint_submission_blocker_stays_available_without_legacy_chat_notice(
    tmp_path,
):
    runtime, _, _, _ = await _runtime(tmp_path)
    conversation_id = "workflow-conversation"
    receipt = {
        "phase": "waiting_submission",
        "reason": "Platform HTML validation failed",
        "error": "request_failed: Playwright is unavailable in the Eval sandbox",
    }
    blocker = checkpoint_submission_blocker(receipt)
    assert blocker == "Eval 沙箱缺少 Playwright，无法验收评测报告。"
    assert checkpoint_submission_blocker({**receipt, "phase": "submitted"}) is None
    try:
        store = FileProductStore(tmp_path / conversation_id)
        message_id = "execution-notice:checkpoint-submission:legacy"
        notice, _ = store.append(
            ProductEvent(
                event_id=message_id,
                conversation_id=conversation_id,
                type="message.completed",
                payload={
                    "message_id": message_id,
                    "role": "assistant",
                    "project_reply": blocker,
                },
            )
        )
        assert execution_event(notice).payload == {}
        assert execution_event(notice).seq == notice.seq
        assert all(
            item.item_id != message_id
            for item in execution_snapshot(store.load_snapshot()).timeline
        )
        assert notice in store.replay()
    finally:
        await runtime.close()


@pytest.mark.parametrize("delegated", [False, True])
async def test_pi_tool_exposes_direct_workflow_submission(tmp_path, delegated):
    skills = Path(__file__).parents[2] / ".agents" / "skills"
    host = PyromindBusinessToolHost(
        [skills / "data-processing", skills / "training-analysis"]
    )
    calls: list[tuple[str, str, str, str | None, TaskOrigin | None]] = []
    task_origin = (
        TaskOrigin(type="subagent", subagent_id="train-owner") if delegated else None
    )

    async def prepare(
        conversation_id,
        workflow_path,
        context,
        *,
        request_id,
        workflow_storage_path,
        continue_after_completion,
        origin=None,
    ):
        assert continue_after_completion is False
        calls.append(
            (conversation_id, workflow_path, workflow_storage_path, request_id, origin)
        )
        return {"request_id": request_id, "status": "submitted", "task_id": "task-123"}

    host.set_workflow_preparer(prepare)
    assert "submit_workflow" in {spec["name"] for spec in host.specs()}
    result = await host.execute(
        "submit_workflow",
        {"workflow_path": "public_data/workflow_canvas/workflow.py"},
        ToolExecutionContext(
            conversation_id="conversation-1",
            workspace_root=tmp_path,
            request_context=RequestContext(user_id="42", task_origin=task_origin),
            model_configuration={},
        ),
        tool_call_id="call-1",
    )
    assert result["details"]["status"] == "submitted"
    assert result["details"]["task_id"] == "task-123"
    receipt_text = result["content"][0]["text"]
    assert ("resumes your task directly" in receipt_text) == delegated
    assert calls == [
        (
            "conversation-1",
            "public_data/workflow_canvas/workflow.py",
            "/workspace/.pyromind-agent/conversation-1/"
            "public_data/workflow_canvas/workflow.py",
            "call-1",
            task_origin,
        )
    ]


async def test_resource_failure_precedes_receipt_and_can_be_rechecked(tmp_path):
    runtime, _, submission, context = await _runtime(tmp_path)

    async def reject(workflow: dict, context: RequestContext) -> None:
        raise ValueError("WORKFLOW_RESOURCES_INSUFFICIENT max_gpu_count=4")

    submission.validate_resources = reject
    try:
        with pytest.raises(ValueError, match="WORKFLOW_RESOURCES_INSUFFICIENT"):
            await runtime.prepare_workflow_execution(
                "workflow-conversation",
                "/train.py",
                context,
                request_id="resource-check",
            )
        store = FileProductStore(tmp_path / "workflow-conversation")
        assert not store.load_workflow_execution_requests()
        assert not submission.submissions
        submission.validate_resources = FakeSubmission.validate_resources.__get__(
            submission
        )
        result = await runtime.prepare_workflow_execution(
            "workflow-conversation", "/train.py", context, request_id="resource-check"
        )
        assert result["status"] == "submitted" and len(submission.submissions) == 1
    finally:
        await runtime.close()


async def test_request_id_is_generated_only_after_resource_admission(
    tmp_path, monkeypatch
):
    runtime, _, submission, context = await _runtime(tmp_path)

    def unexpected_request_id():
        pytest.fail("资源预检失败时不应生成正式 request_id")

    async def reject(workflow, ctx):
        raise ValueError("WORKFLOW_RESOURCES_INSUFFICIENT")

    monkeypatch.setattr(
        "pyromind_runtime.application.conversation_runtime.uuid4", unexpected_request_id
    )
    monkeypatch.setattr(submission, "validate_resources", reject)
    try:
        with pytest.raises(ValueError, match="WORKFLOW_RESOURCES_INSUFFICIENT"):
            await runtime.prepare_workflow_execution(
                "workflow-conversation", "/train.py", context
            )
        assert not FileProductStore(
            tmp_path / "workflow-conversation"
        ).load_workflow_execution_requests()
    finally:
        await runtime.close()


@pytest.mark.parametrize("inspect", [False, True])
async def test_pi_manager_can_propose_runtime_resources_for_review(tmp_path, inspect):
    skills = Path(__file__).parents[2] / ".agents" / "skills"
    host = PyromindBusinessToolHost(
        [skills / "data-processing", skills / "training-analysis"]
    )
    tool = "propose_runtime_resources"
    context = ToolExecutionContext(
        conversation_id="conversation-1",
        workspace_root=tmp_path,
        request_context=RequestContext(user_id="42", profile_id="echomind"),
        model_configuration={},
    )
    calls: list[tuple[str, JsonObject, RequestContext]] = []

    async def propose(
        conversation_id: str, arguments: JsonObject, request_context: RequestContext
    ) -> JsonObject:
        calls.append((conversation_id, arguments, request_context))
        return {"status": "awaiting_user_confirmation", "proposal_id": "proposal-1"}

    assert tool not in {spec["name"] for spec in host.specs()}
    host.set_runtime_resource_proposer(propose)
    assert tool in {spec["name"] for spec in host.specs()}
    arguments = (
        {"action": "inspect"}
        if inspect
        else {"inference_id": "inference-1", "model_name": "model", "batch_size": 12}
    )
    result = await host.execute(
        tool,
        arguments,
        context,
    )
    assert result["details"]["status"] == "awaiting_user_confirmation"
    invalid = await host.execute(tool, {"admin_key": "fixture-secret"}, context)
    assert invalid["is_error"]
    assert "fixture-secret" not in str(invalid)
    with pytest.raises(PermissionError):
        await host.execute(
            tool,
            {},
            replace(
                context,
                request_context=replace(
                    context.request_context,
                    task_origin=TaskOrigin(type="subagent", subagent_id="train-1"),
                ),
            ),
        )
    assert calls == [
        (
            "conversation-1",
            {"action": "inspect"} if inspect else {"action": "propose", **arguments},
            context.request_context,
        )
    ]


async def test_compact_snapshot_recovers_legacy_name_by_platform_id(tmp_path):
    runtime, _, _, context = await _runtime(tmp_path)
    try:
        scope = "workflow-conversation"
        runtime.register_external_task(scope, {"kind": "workflow_run", "task_id": "42"})
        snapshot = await runtime.get_snapshot(scope, context)
        receipts = tuple(
            TimelineOperation(
                name="submit_workflow",
                item_id=key,
                started_seq=i,
                status="completed",
                details={"task_id": key, "summary": {"name": "流程" + key}},
            )
            for i, key in enumerate(("42", "55"), 1)
        )
        legacy = snapshot.model_copy(update={"timeline": receipts})
        result = execution_snapshot(legacy, compact_tools=True)
        assert result.external_tasks[0].workflow_name == "流程42"
        assert legacy.external_tasks[0].workflow_name is None
    finally:
        await runtime.close()


@pytest.mark.parametrize("compact", [True, False])
def test_evaluation_uses_only_the_matching_validated_workflow_name(compact):
    original = "agent-evaluation-2a24f96f"
    instance = f"4472-{original}g8jwh"
    task = ExternalTaskState(
        task_id="4472",
        kind="data_preparation",
        status="succeeded",
        run_id="submit",
        correlation=TaskCorrelation(
            conversation_id="c",
            task_kind="evaluation",
            origin_run_id="submit",
            signature="a" * 64,
        ),
        workflow_name=instance,
        submitted_at="2026-12-29T17:06:57+08:00",
        updated_at="2026-12-29T17:07:25+08:00",
    )

    def validation(key, name, run="submit", valid=True):
        return TimelineOperation(
            name="validate_workflow_dsl",
            run_id=run,
            item_id=key,
            started_seq=1,
            status="completed",
            details={
                "valid": valid,
                "workflow_id": key,
                "raw_response": {"data": {"workflow": {"id": key, "name": name}}},
            },
        )

    snapshot = ConversationSnapshot(
        conversation_id="c",
        capabilities=HarnessCapabilities(),
        external_tasks=(task,),
        timeline=(
            validation("other", original, run="other"),
            validation("failed", original, valid=False),
            validation("unrelated", "different-workflow"),
        ),
    )
    assert execution_snapshot(snapshot, compact_tools=compact).external_tasks == (task,)
    snapshot = snapshot.model_copy(
        update={"timeline": (*snapshot.timeline, validation("match", original))}
    )
    result = execution_snapshot(snapshot, compact_tools=compact)
    assert result.external_tasks[0].workflow_name == original
    assert result.external_tasks[0].task_id == "4472"
    assert snapshot.external_tasks[0].workflow_name == instance
    for name in ("4472-real-name", original, "4472-" + original + "-retry"):
        named = task.model_copy(update={"workflow_name": name})
        view = snapshot.model_copy(update={"external_tasks": (named,)})
        assert execution_snapshot(view, compact_tools=compact).external_tasks == (
            named,
        )
