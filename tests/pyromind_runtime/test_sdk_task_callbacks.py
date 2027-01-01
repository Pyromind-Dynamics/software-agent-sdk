"""Route direct SDK tasks to conversations and Projects from trusted callbacks."""

import asyncio
import hashlib
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_agent_server.api.router import _session_policy
from pyromind_agent_server.external_task_registry import WorkflowExternalTaskRegistry
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_common.platform.credentials import materialize_runtime_environment
from pyromind_common.platform.workflows import project_task_out_id
from pyromind_runtime.application import conversation_runtime
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.plan_execution import (
    PLAN_PATH,
    independent_plan_steps,
    plan_executions,
)
from pyromind_runtime.application.plan_task_update import PlanTaskUpdate
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.application.project_observations import (
    observation_report_details,
    project_observations,
)
from pyromind_runtime.domain.commands import UserMessageCommand
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_plans import PlanInput
from pyromind_runtime.domain.preparation import (
    PreparationPolicy,
    ProjectView,
    SetPreparationPlan,
)
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.snapshot import ExternalTaskState
from pyromind_runtime.domain.task_correlation import (
    WORKFLOW_FAILURE_DIAGNOSIS_ROLE,
    ProjectTaskReference,
    TaskCorrelation,
    WorkflowCallbackReceipt,
)
from pyromind_runtime.domain.workflow_execution import WorkflowExecutionRequest
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.harness import SessionSpec
from pyromind_runtime.ports.storage import EvaluationStorage

from .fake_adapter import FakeAdapter
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_train_retry_delivery import train_graph
from .test_version_integration import version_runtime as version_runtime
from .test_workflow_execution import _runtime


@pytest.fixture
async def sdk_project_runtime(preparation_setup, ready_request, tmp_path):
    preparations, owner, original = preparation_setup
    policy = PreparationPolicy(
        workflow_nodes=tuple(
            node.model_copy(update={"roles": ()}) for node in original.workflow_nodes
        )
    )
    Preparations(preparations).set_plan(owner, ready_request, policy, 0)
    project = preparations.activate(owner, 1, "create", cluster="test-cluster")
    runtime = ConversationRuntime(
        tmp_path / "conversations", FakeAdapter(), preparation_store=preparations
    )
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="other-cluster"
    )
    await runtime.create_conversation(
        SessionSpec(
            conversation_id=owner.conversation_id,
            user_id=owner.user_id,
            profile_id=owner.profile_id,
            workspace_root=str(tmp_path / "conversations" / owner.conversation_id),
            preparation_policy=policy,
            delegated_roles=(),
        ),
        context,
    )
    try:
        yield runtime, context, project
    finally:
        await runtime.close()


def correlation(store, environment, kind="workflow_run"):
    return store.resolve_task_correlation(
        json.loads(environment["PYROMIND_TASK_CONTEXTS"])[kind]
    )


async def test_project_handoff_settles_review_and_obsolete_start_notice(
    sdk_project_runtime,
):
    runtime, context, project = sdk_project_runtime
    scope = project.conversation_id
    store = runtime._store(scope)
    notice = f"project-start:{project.project_id}"
    assert not await runtime.can_settle_turn(scope, "recovered", context, notice)
    address = store.issue_task_correlation(
        TaskCorrelation(
            conversation_id=scope,
            task_kind="workflow_run",
            origin_run_id="later-user-turn",
            execution=ProjectTaskReference(
                project_id=project.project_id,
                plan_sequence=project.plan_sequence,
                task_id="first",
                attempt=1,
            ),
        )
    )
    runtime.register_external_task(
        scope,
        {
            "task_id": "platform-entry",
            "kind": "workflow_run",
            "status": "running",
            "run_id": "later-user-turn",
            "correlation": address.model_dump(mode="json"),
        },
    )
    # Independent tools remain usable; only the redundant model review is skipped.
    assert await runtime.pending_external_tasks(scope, "later-user-turn", context) == ()
    assert await runtime.can_settle_turn(scope, "later-user-turn", context)
    assert await runtime.can_settle_turn(scope, "recovered", context, notice)
    assert not await runtime.can_settle_turn(
        scope, "recovered", context, "project-start:another-project"
    )
    assert not await runtime.can_settle_turn(scope, "recovered", context, "other-task")
    with pytest.raises(PermissionError):
        await runtime.can_settle_turn(
            scope, "recovered", replace(context, user_id="other")
        )

    await runtime.deliver_external_task_status(
        scope,
        task_id="platform-entry",
        status="Succeeded",
        auto_run=False,
        trusted_platform=True,
    )
    assert not await runtime.can_settle_turn(scope, "later-user-turn", context)
    assert not await runtime.can_settle_turn(scope, "recovered", context, notice)


@pytest.mark.parametrize(
    "reference_change",
    [{"task_id": "independent"}, {"plan_sequence": 99}, {"project_id": "another"}],
)
async def test_unrelated_project_submission_does_not_settle_entry_recovery(
    sdk_project_runtime, reference_change
):
    runtime, context, project = sdk_project_runtime
    scope = project.conversation_id
    address = runtime._store(scope).issue_task_correlation(
        TaskCorrelation(
            conversation_id=scope,
            task_kind="workflow_run",
            origin_run_id="later-user-turn",
            execution=ProjectTaskReference.model_validate(
                {
                    "project_id": project.project_id,
                    "plan_sequence": project.plan_sequence,
                    "task_id": "first",
                    "attempt": 1,
                    **reference_change,
                }
            ),
        )
    )
    runtime.register_external_task(
        scope,
        {
            "task_id": "unrelated",
            "kind": "workflow_run",
            "status": "running",
            "run_id": "later-user-turn",
            "correlation": address.model_dump(mode="json"),
        },
    )
    assert not await runtime.can_settle_turn(
        scope, "recovered", context, f"project-start:{project.project_id}"
    )


async def test_supplied_worb_key_is_bound_without_current_train_turn(
    sdk_project_runtime, monkeypatch
):
    runtime, context, active_project = sdk_project_runtime
    secret = "A" * 40
    context = replace(context, x_cluster=active_project.cluster, authorization="owner")
    project = ProjectView.model_validate(
        {
            **active_project.model_dump(),
            "plan": {
                "stages": [{"id": "train", "kind": "train", "name": "Train"}],
                "tasks": [
                    {"id": "sft", "stage_id": "train", "kind": "sft", "name": "SFT"}
                ],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    scope = project.conversation_id
    store = runtime._store(scope)
    store.append(
        ProductEvent(
            conversation_id=scope,
            type="message.completed",
            payload={
                "message_id": "user-worb",
                "role": "user",
                "content": [
                    {"type": "text", "text": f"WANDB_API_KEY，直接填写{secret}即可"}
                ],
            },
        )
    )
    without_auth = await runtime.platform_sdk_context(
        scope, replace(context, authorization=None)
    )
    assert "WANDB_API_KEY" not in without_auth
    environment = await runtime.platform_sdk_context(scope, context)
    assert environment["WANDB_API_KEY"] == secret
    assert secret not in environment["PYROMIND_PROJECT_EXECUTIONS"]
    (train_execution,) = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    assert train_execution["wandb_configured"] is True
    assert train_execution["is_current_turn"] is False
    store.append(
        ProductEvent(
            conversation_id=scope,
            type="status.changed",
            task_id=runtime._continuation_id(project, "sft", 1),
            run_id="approved-training",
            payload={"status": "running"},
        )
    )
    environment = await runtime.platform_sdk_context(scope, context)
    assert environment["WANDB_API_KEY"] == secret
    graph = {
        "nodes": [
            {
                "data": {
                    "nodeType": "PyroMindWandbConfigBuilderNode",
                    "config": {"wandb_api_key": "WANDB_API_KEY"},
                }
            }
        ]
    }
    config = graph["nodes"][0]["data"]["config"]
    with pytest.raises(ValueError, match="no valid WORB API key"):
        materialize_runtime_environment(graph, {})
    submitted = materialize_runtime_environment(graph, environment)
    assert submitted["nodes"][0]["data"]["config"]["wandb_api_key"] == secret
    assert config["wandb_api_key"] == "WANDB_API_KEY"


@pytest.mark.parametrize("blockers", [(), ("dataset_unavailable",)])
async def test_checkpoint_train_can_verify_an_upstream_block_in_its_own_turn(
    sdk_project_runtime, monkeypatch, blockers
):
    runtime, _, active_project = sdk_project_runtime
    task = {"id": "sft", "stage_id": "train", "kind": "sft", "name": "SFT"}
    project = ProjectView.model_validate(
        {
            **active_project.model_dump(),
            "plan": {
                "stages": [{"id": "train", "kind": "train", "name": "Train"}],
                "tasks": [task],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    monkeypatch.setattr(runtime, "_uses_checkpoint_eval", lambda _: True)
    monkeypatch.setattr(
        conversation_runtime, "checkpoint_eval_tasks", lambda *_: {"eval": "sft"}
    )
    scope = project.conversation_id
    store = runtime._store(scope)
    active = runtime._active[scope]
    command = runtime._continuation_id(project, "sft", 1)
    runtime._queue_task(store, scope, command, "project_continue", "Train")
    (run,) = plan_executions(project, [{**task, "business_status": "blocked"}])
    runtime._record_execution(store, run.model_copy(update={"blockers": blockers}))

    await runtime._dispatch_queued_tasks(active, store)

    notifications = active.adapter.external_task_notifications
    if blockers:
        assert not notifications
    else:
        ((_, notification, _),) = notifications
        assert notification.correlation.execution == ProjectTaskReference(
            project_id=project.project_id,
            plan_sequence=project.plan_sequence,
            task_id="sft",
            attempt=1,
        )
    assert not store.load_snapshot().experiment_queue


async def test_chat_resume_scopes_sdk_submission_to_dataset_prepared_in_turn(
    sdk_project_runtime, monkeypatch
):
    runtime, context, active_project = sdk_project_runtime
    dataset = {
        "id": "label",
        "stage_id": "dataset",
        "kind": "clean_label",
        "name": "Label",
    }
    project = ProjectView.model_validate(
        {
            **active_project.model_dump(),
            "plan": {
                "stages": [{"id": "dataset", "kind": "dataset", "name": "Dataset"}],
                "tasks": [dataset, {**dataset, "id": "other", "name": "Other"}],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    scope = project.conversation_id
    store = runtime._store(scope)
    turns = [
        {**task, "attempt": 1, "business_status": "in_progress"}
        for task in (dataset, {**dataset, "id": "other"})
    ]
    resumed, stale = plan_executions(project, turns)
    assert resumed.state == stale.state == "preparing"
    runtime._record_execution(store, stale)
    task_id = "requirement:chat:request"
    runtime._queue_task(
        store,
        scope,
        task_id,
        "requirement",
        "Resume Dataset",
        origin_turn_id="user-turn",
    )
    store.append(
        ProductEvent(
            conversation_id=scope,
            type="status.changed",
            run_id="resume-turn",
            task_id=task_id,
            payload={"status": "running"},
        )
    )
    runtime._record_execution(store, resumed)
    environment = await runtime.platform_sdk_context(scope, context)
    rows = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    selected = [row for row in rows if row["is_current_turn"]]
    assert [row["task_id"] for row in selected] == ["label"]
    address = store.resolve_task_correlation(selected[0]["out_ids"]["data_preparation"])
    assert address.execution == ProjectTaskReference(
        project_id=project.project_id,
        task_id="label",
        attempt=1,
        plan_sequence=project.plan_sequence,
    )
    assert address.origin_run_id == "resume-turn"
    assert store.verify_task_correlation(address)

    runtime._record_execution(store, resumed.with_platform_binding("124", ("124",)))
    environment = await runtime.platform_sdk_context(scope, context)
    assert not any(
        row["is_current_turn"]
        for row in json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    )


async def test_monitor_wakes_main_on_failure_after_project_binds_a_workflow_receipt(
    sdk_project_runtime,
):
    runtime, context, project = sdk_project_runtime
    scope = project.conversation_id
    store = runtime._store(scope)
    store.apply_configuration(SessionPolicy(command_allowlist=("enqueue_task",)))
    task_id = "restored-workflow"
    runtime.register_external_task(scope, {"task_id": task_id, "kind": "workflow_run"})
    monitored = runtime.task_monitor_state(scope, task_id)
    assert monitored and not monitored.resume_auto_run
    await runtime.deliver_external_task_status(
        scope, task_id=task_id, status="Running", auto_run=monitored.resume_auto_run
    )
    await runtime.bind_plan_submission(
        scope, project.plan.tasks[0].id, 1, context, platform_task_id=task_id
    )
    monitored = runtime.task_monitor_state(scope, task_id)
    assert monitored and monitored.resume_auto_run
    for _ in range(2):
        await runtime.deliver_external_task_status(
            scope,
            task_id=task_id,
            status="Failed",
            error_summary="Missing field",
            auto_run=monitored.resume_auto_run,
            trusted_platform=True,
        )
    adapter = runtime._active[scope].adapter
    assert isinstance(adapter, FakeAdapter)
    ((_, notification, _),) = adapter.external_task_notifications
    assert notification.trigger_turn
    facts = json.loads(notification.hidden_text)
    assert facts["error_summary"] == "Missing field" and facts["retry_instruction"]


@pytest.mark.parametrize("iteration", [False, True])
async def test_thinking_init_failure_uses_only_its_scoped_repair_signal(
    sdk_project_runtime, monkeypatch, iteration
):
    runtime, context, current = sdk_project_runtime
    scope = current.conversation_id
    store = runtime._store(scope)
    policy = store.preparation_policy()
    assert policy
    store.apply_configuration(
        SessionPolicy(
            command_allowlist=("enqueue_task",),
            preparation_policy=policy.model_copy(
                update={"baseline_required_for": ("sft",)}
            ),
        )
    )
    project = None
    ref = None
    if iteration:
        task = {"id": "bench", "stage_id": "entry", "kind": "bench", "name": "Init"}
        project = ProjectView.model_validate(
            {
                **current.model_dump(),
                "sft_init_task_id": "bench",
                "plan": {
                    "stages": [{"id": "entry", "kind": "init", "name": "Init"}],
                    "tasks": [task],
                },
            }
        )
        (run,) = plan_executions(
            project, [{**task, "attempt": 1, "business_status": "in_progress"}]
        )
        runtime._record_execution(store, run.with_platform_binding("4368", ("4368",)))
        ref = ProjectTaskReference(
            project_id=project.project_id,
            plan_sequence=project.plan_sequence,
            task_id="bench",
            attempt=1,
        )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    address = store.issue_task_correlation(
        TaskCorrelation(
            conversation_id=scope,
            task_kind="evaluation",
            execution=ref,
            cluster=current.cluster if project else context.x_cluster,
        )
    )
    run_id = "d93fd29a-8d89-4d64-9b7a-69d3baf1ad1d"
    folder = f"/.pyromind-agent/{scope}/public_data/init/runs/{run_id}"
    failed = ExternalTaskState(
        task_id="4368",
        correlation=address,
        kind="data_preparation",
        output_dir=f"/workspace{folder}",
        status="failed",
        submitted_at="2026-12-28T00:00:00Z",
        updated_at="2026-12-28T01:00:00Z",
    )
    storage = Mock(spec=EvaluationStorage)
    runtime._evaluation_storage_factory = lambda _: storage

    async def instruction(signal, *, stale=False):
        raw = json.dumps(signal).encode()
        report = {
            "run_id": run_id,
            "status": "failed",
            "response_repair_sha256": "stale"
            if stale
            else hashlib.sha256(raw).hexdigest(),
        }
        storage.read.side_effect = [raw, json.dumps(report).encode()]
        notification = await runtime._task_notification(
            runtime._active[scope],
            store,
            failed,
            status="failed",
            error_summary=None,
            auto_run=True,
        )
        return json.loads(notification.hidden_text)["retry_instruction"]

    marker = {"version": 1, "run_id": run_id, "status": "ready", "reason": "private"}
    ready = await instruction(marker)
    storage.read.assert_any_call(folder + "/response_repair.json")
    storage.read.assert_called_with(folder + "/report.json")
    assert "private" not in ready
    assert run_id in ready and "stage_init_response_repair" in ready
    assert ("record_plan_task" in ready) == iteration
    blocked = await instruction({**marker, "status": "blocked"})
    assert "Do not retry" in blocked and "stage_init_response_repair" not in blocked
    unrelated = await instruction({**marker, "run_id": "unrelated"})
    assert "inspect_init_response_repair" not in unrelated
    assert "inspect_init_response_repair" not in await instruction(marker, stale=True)
    if not iteration:
        raw = json.dumps(marker).encode()
        report = {
            "run_id": run_id,
            "status": "failed",
            "response_repair_sha256": hashlib.sha256(raw).hexdigest(),
        }
        storage.read.side_effect = [raw, json.dumps(report).encode()]
        assert (
            await runtime._init_response_repair(store, context, scope, folder) == ready
        )


async def test_failed_baseline_retry_is_projected_signed_and_dispatched_once(
    sdk_project_runtime, monkeypatch
):
    runtime, context, active_project = sdk_project_runtime
    task = {"id": "bench", "stage_id": "init", "kind": "bench", "name": "Baseline"}
    project = ProjectView.model_validate(
        {
            **active_project.model_dump(),
            "plan": {
                "stages": [{"id": "init", "kind": "init", "name": "Init"}],
                "tasks": [task],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    monkeypatch.setattr(runtime, "_uses_report_agents", lambda _: True)
    monkeypatch.setattr(runtime, "_schedule_notification_retry", lambda _: None)
    scope = project.conversation_id
    store = runtime._store(scope)
    active = runtime._active[scope]
    (first,) = plan_executions(
        project, [{**task, "attempt": 1, "business_status": "in_progress"}]
    )
    runtime._record_execution(
        store, first.model_copy(update={"platform_task_ids": ("1493",)})
    )
    prior_command = f"project-continue:{project.project_id}:bench"
    store.append(
        ProductEvent(
            conversation_id=scope,
            type="status.changed",
            run_id="initial-bench-turn",
            task_id=prior_command,
            payload={"status": "idle"},
        )
    )
    tracked = ExternalTaskState(
        task_id="1493",
        kind="workflow_run",
        status="pending",
        submitted_at="2026-11-30T00:00:00Z",
        updated_at="2026-11-30T00:00:00Z",
    )
    store.append(
        ProductEvent(
            conversation_id=scope,
            type="external_task.submitted",
            payload=tracked.model_dump(mode="json"),
        )
    )
    plan_file = store.conversation_dir / "public_data/workflowPLAN.json"
    plan_file.parent.mkdir(exist_ok=True)

    def write_attempt(attempt):
        plan_file.write_text(
            json.dumps(
                {"tasks": [{**task, "attempt": attempt, "business_status": "pending"}]}
            )
        )

    async def execution_context():
        environment = await runtime.platform_sdk_context(scope, context)
        return json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])[0]

    store.append(
        ProductEvent(
            conversation_id=scope,
            type="external_task.completed",
            payload=tracked.model_copy(update={"status": "failed"}).model_dump(
                mode="json"
            ),
        )
    )
    write_attempt(2)
    assert isinstance(active.adapter, FakeAdapter)
    active.adapter.emit(
        scope,
        "operation.started",
        {
            "operation_id": "retry-plan-write",
            "name": "edit",
            "arguments": {"path": "public_data/workflowPLAN.json"},
        },
    )
    active.adapter.emit(
        scope,
        "operation.completed",
        {"operation_id": "retry-plan-write", "name": "edit"},
    )
    async with asyncio.timeout(2):
        while not store.load_snapshot().experiment_queue:
            await asyncio.sleep(0.01)
    await runtime._capture_plan_progress(active, store)
    queued = store.load_snapshot().experiment_queue
    assert queued and len(queued) == 1
    assert queued[0]["task_id"] != prior_command
    sdk = await execution_context()
    assert sdk["attempt"] == 2
    address = store.resolve_task_correlation(sdk["out_ids"]["evaluation"])
    assert address.execution and address.execution.attempt == 2
    assert store.verify_task_correlation(address)

    await runtime._dispatch_queued_tasks(active, store)
    await runtime._capture_plan_progress(active, store)
    await runtime._dispatch_queued_tasks(active, store)
    (notification,) = [n for _, n, _ in active.adapter.external_task_notifications]
    assert notification.correlation and notification.correlation.execution
    assert notification.correlation.execution == address.execution
    assert not store.load_snapshot().experiment_queue
    runs = store.load_snapshot().experiment_executions or ()
    assert [(r.plan_attempt, r.platform_task_ids) for r in runs] == [
        (1, ("1493",)),
        (2, ()),
    ]


async def test_training_waits_for_baseline_execution_and_only_consumed_reports(
    sdk_project_runtime, monkeypatch
):
    runtime, context, active_project = sdk_project_runtime
    project = ProjectView.model_validate(
        {
            **active_project.model_dump(),
            "plan": {
                "stages": [
                    {"id": "init", "kind": "init", "name": "Baseline"},
                    {"id": "train", "kind": "train", "name": "Train"},
                ],
                "tasks": [
                    {
                        "id": "bench",
                        "stage_id": "init",
                        "kind": "bench",
                        "name": "Baseline evaluation",
                        "outputs": [{"name": "baseline_report", "kind": "report"}],
                    },
                    {
                        "id": "analysis",
                        "stage_id": "init",
                        "kind": "analysis",
                        "name": "Baseline attribution",
                        "outputs": [{"name": "diagnosis", "kind": "report"}],
                    },
                    {"id": "sft", "stage_id": "train", "name": "Train"},
                ],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    scope = project.conversation_id
    store = runtime._store(scope)

    async def contexts():
        environment = await runtime.platform_sdk_context(scope, context)
        return {
            task["task_id"]: task
            for task in json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
        }

    (bench, analysis) = plan_executions(
        project,
        [
            {"id": task, "stage_id": "init", "business_status": "completed"}
            for task in ("bench", "analysis")
        ],
    )
    initial = await contexts()
    assert initial["bench"]["out_ids"]
    assert initial["sft"]["blocked_by"] == ["bench"]
    with pytest.raises(
        ValueError, match="Unfinished execution or required report input: bench"
    ):
        await runtime.bind_plan_submission(scope, "sft", 1, context)
    runtime._record_execution(
        store, bench.model_copy(update={"report_state": "registering"})
    )
    runtime._record_execution(
        store, analysis.model_copy(update={"report_state": "registration_failed"})
    )
    assert (await contexts())["sft"]["out_ids"]

    allowed = (await contexts())["sft"]
    assert "blocked_by" not in allowed
    address = store.resolve_task_correlation(allowed["out_ids"]["workflow_run"])
    assert address.execution and address.execution.task_id == "sft"
    assert store.verify_task_correlation(address)
    assert await runtime.bind_plan_submission(scope, "sft", 1, context) is None
    address = store.issue_task_correlation(
        address.model_copy(update={"origin_run_id": "foreground"})
    )
    await runtime.deliver_external_task_status(
        scope,
        task_id="training-1",
        status="Running",
        correlation=address,
        trusted_platform=True,
        auto_run=False,
    )
    during_training = await contexts()
    assert during_training["sft"]["out_ids"]["workflow_run"]
    assert during_training["sft"]["waiting_for"] == ["training-1"]
    assert during_training["bench"]["out_ids"]
    assert during_training["analysis"]["out_ids"]
    assert await runtime.pending_external_tasks(scope, "foreground", context) == ()

    (retry,) = plan_executions(
        project,
        [
            {
                "id": "bench",
                "stage_id": "init",
                "attempt": 2,
                "business_status": "pending",
            }
        ],
    )
    runtime._record_execution(store, retry)
    retry_contexts = await contexts()
    assert retry_contexts["sft"]["blocked_by"] == ["bench"]
    retry_address = store.resolve_task_correlation(
        retry_contexts["bench"]["out_ids"]["workflow_run"]
    )
    assert retry_address.execution and retry_address.execution.attempt == 2

    await runtime.deliver_external_task_status(
        scope,
        task_id="training-1",
        status="Succeeded",
        correlation=address,
        trusted_platform=True,
    )
    subsequent = await contexts()
    assert "waiting_for" not in subsequent["sft"]
    adapter = runtime._active[scope].adapter
    assert isinstance(adapter, FakeAdapter)
    notification = adapter.external_task_notifications[-1][1]
    assert notification.task_id == "training-1"
    assert notification.stage_kind == "train"
    assert notification.blocks_origin_turn is False


async def test_prelabel_callbacks_resume_without_completing_the_dataset(
    preparation_setup, tmp_path
):
    preparations, owner, _ = preparation_setup
    profile = ECHOMIND_PRODUCT_PROFILE
    owner = owner.model_copy(update={"profile_id": profile.profile_id})
    preparations.initialize(owner)
    policy = profile.preparation_policy
    assert policy is not None
    adapter = FakeAdapter()
    scope = owner.conversation_id
    root = tmp_path / "conversations"
    runtime = ConversationRuntime(root, adapter, preparation_store=preparations)
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test-cluster"
    )
    await runtime.create_conversation(
        SessionSpec(
            conversation_id=scope,
            user_id=owner.user_id,
            profile_id=owner.profile_id,
            workspace_root=str(root / scope),
            preparation_policy=policy,
            command_allowlist=profile.command_allowlist,
            tool_allowlist=profile.tool_allowlist,
            skill_allowlist=profile.skill_allowlist,
            development_tool_allowlist=profile.development_tool_allowlist,
            development_skill_allowlist=profile.development_skill_allowlist,
            session_relay=profile.session_relay,
        ),
        context,
    )
    store = runtime._store(scope)

    async def prelabel(task_id):
        assert store.permits_tool("label_studio_project")
        assert {"data-processing", "label-studio"} <= set(
            store.access_policy()["skill_allowlist"]
        )
        env = await runtime.platform_sdk_context(scope, context)
        address = correlation(store, env, "data_preparation")
        assert address.execution is None
        for status in ("Running", "Succeeded", "Succeeded"):
            await runtime.deliver_external_task_status(
                scope,
                task_id=task_id,
                status=status,
                correlation=address,
                trusted_platform=True,
            )
        notifications = [
            n for _, n, _ in adapter.external_task_notifications if n.task_id == task_id
        ]
        assert len(notifications) == 1 and notifications[0].trigger_turn
        assert notifications[0].correlation == address

    try:
        previous = SessionPolicy(
            configuration_version=99,
            preparation_policy=policy,
            tool_allowlist=("read", "set_preparation_plan"),
            skill_allowlist=("model-evaluation-preparation",),
        )
        assert await runtime.apply_session_configuration(scope, previous, context)
        assert not store.permits_tool("label_studio_project")
        assert await runtime.apply_session_configuration(
            scope, _session_policy(profile), context
        )
        assert not store.permits_tool("record_plan_task")
        await prelabel("prepare-preview")
        assert not store.load_snapshot().experiment_executions
        request = SetPreparationPlan.model_validate(
            {
                "entry_task_id": "export",
                "plan": {
                    "goal": "Review and export the dataset",
                    "resources": [
                        {
                            "id": "src",
                            "name": "Input",
                            "storage_path": "/workspace/images",
                        }
                    ],
                    "stages": [{"id": "ds", "kind": "dataset", "name": "Dataset"}],
                    "tasks": [
                        {
                            "id": "export",
                            "name": "Export reviewed labels",
                            "stage_id": "ds",
                            "kind": "clean_label",
                            "inputs": [{"name": "source_batch", "resource_id": "src"}],
                            "outputs": [{"name": "messages", "kind": "dataset"}],
                        }
                    ],
                },
            }
        )
        draft = Preparations(preparations).set_plan(owner, request, policy, 0)
        project = preparations.activate(
            owner, draft.revision, "create", cluster="test-cluster"
        )
        await runtime._activate_development_policy(scope, store, context)
        runtime._ensure_plan_attempt(store, project, "export")
        await prelabel("experiment-preview")
        ledger = root / scope / PLAN_PATH
        review = PlanTaskUpdate(
            plan_sequence=project.plan_sequence,
            task_id="export",
            business_status="blocked",
            next_action="Await manual review",
            evidence_paths=("public_data/review.json",),
        )
        text, _ = await runtime.prepare_plan_task_update(scope, None, review, context)
        ledger.write_text(text)
        await runtime.platform_sdk_context(scope, context)
        run = runtime._plan_attempt(store.load_snapshot(), project, "export")
        assert run and run.state == "needs_input" and not run.platform_task_id
        with pytest.raises(ValueError, match="successful platform receipt"):
            await runtime.prepare_plan_task_update(
                scope,
                text,
                review.model_copy(update={"business_status": "completed"}),
                context,
            )
        command = UserMessageCommand(
            command_id="review-complete",
            immediate=True,
            content=(TextContent(text="已复核，请导出这批标注"),),
        )
        await runtime.submit_command(scope, command, context)
        adapter.emit(
            scope,
            "status.changed",
            {"status": "running"},
            event_id="review-running",
            run_id=command.command_id,
        )
        async with asyncio.timeout(2):
            while store.load_snapshot().active_run_id != command.command_id:
                await asyncio.sleep(0.01)
        resumed = PlanTaskUpdate(
            plan_sequence=project.plan_sequence,
            task_id="export",
            business_status="in_progress",
            next_action="Export reviewed labels",
        )
        text, patch = await runtime.prepare_plan_task_update(
            scope, text, resumed, context
        )
        assert patch["evidence_paths"] == [
            f"/workspace/.pyromind-agent/{scope}/public_data/review.json"
        ]
        ledger.write_text(text)
        env = await runtime.platform_sdk_context(scope, context)
        run = runtime._plan_attempt(store.load_snapshot(), project, "export")
        assert run and run.state == "preparing" and run.plan_attempt == 1
        (entry,) = json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])
        assert entry["is_current_turn"] and entry["requires_dataset_studio"]
        assert not entry["platform_task_ids"]
        official = store.resolve_task_correlation(entry["out_ids"]["data_preparation"])
        assert official.execution is not None and official.execution.task_id == "export"
        await runtime.deliver_external_task_status(
            scope,
            task_id="final-export",
            status="Succeeded",
            correlation=official,
            trusted_platform=True,
        )
        run = runtime._plan_attempt(
            await runtime.get_snapshot(scope, context), project, "export"
        )
        assert run and run.platform_task_ids == ("final-export",)
        assert run.state == "waiting_analysis"
    finally:
        await runtime.close()


async def test_training_waits_for_successful_dataset_retry(
    sdk_project_runtime, monkeypatch
):
    runtime, context, active_project = sdk_project_runtime
    project = ProjectView.model_validate(
        {
            **active_project.model_dump(),
            "plan": {
                "stages": [
                    {"id": "dataset", "kind": "dataset", "name": "Dataset"},
                    {"id": "train", "kind": "train", "name": "Train"},
                ],
                "tasks": [
                    {
                        "id": "prelabel",
                        "kind": "clean_label",
                        "stage_id": "dataset",
                        "name": "Prelabel and export",
                        "outputs": [
                            {"name": "messages", "kind": "dataset"},
                            {"name": "dataset_report", "kind": "report"},
                        ],
                    },
                    {
                        "id": "sft",
                        "stage_id": "train",
                        "name": "Train",
                        "inputs": [
                            {
                                "name": "train_messages",
                                "task_id": "prelabel",
                                "output_name": "messages",
                            }
                        ],
                    },
                ],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    scope = project.conversation_id
    store = runtime._store(scope)

    async def contexts():
        environment = await runtime.platform_sdk_context(scope, context)
        return {
            entry["task_id"]: entry
            for entry in json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
        }

    def record_dataset(task_id, status):
        runtime.register_external_task(
            scope, {"task_id": task_id, "kind": "data_preparation", "status": status}
        )
        run = runtime._ensure_plan_attempt(store, project, "prelabel")
        assert run is not None
        runtime._record_execution(store, run.with_platform_binding(task_id, (task_id,)))

    env = await runtime.platform_sdk_context(scope, context)
    await runtime.deliver_external_task_status(
        scope,
        task_id="standalone-prelabel",
        status="Succeeded",
        correlation=correlation(store, env, "data_preparation"),
        trusted_platform=True,
    )
    assert (await contexts())["sft"]["blocked_by"] == ["prelabel"]
    record_dataset("dataset-1", "failed")
    failed = runtime._plan_attempt(store.load_snapshot(), project, "prelabel")
    assert failed is not None
    runtime._record_execution(store, failed.model_copy(update={"state": "succeeded"}))
    train = (await contexts())["sft"]
    assert train["blocked_by"] == ["prelabel"]
    assert train["out_ids"]["workflow_run"]
    with pytest.raises(ValueError, match="Unfinished execution.*prelabel"):
        await runtime.bind_plan_submission(scope, "sft", 1, context)

    (retry,) = plan_executions(
        project,
        [
            {
                "id": "prelabel",
                "stage_id": "dataset",
                "attempt": 2,
                "business_status": "pending",
            }
        ],
    )
    runtime._record_execution(store, retry)
    assert (await contexts())["sft"]["blocked_by"] == ["prelabel"]
    runtime._record_execution(store, retry.model_copy(update={"state": "succeeded"}))
    assert (await contexts())["sft"]["blocked_by"] == ["prelabel"]
    runtime._record_execution(store, retry)
    record_dataset("dataset-2", "succeeded")
    succeeded = runtime._plan_attempt(store.load_snapshot(), project, "prelabel")
    assert succeeded is not None
    assert (await contexts())["sft"]["blocked_by"] == ["prelabel"]
    runtime._record_execution(
        store,
        succeeded.model_copy(
            update={
                "report_state": "registering",
                "execution_outputs": {"messages": "/workspace/retry/train.jsonl"},
            }
        ),
    )
    assert (await contexts())["sft"]["out_ids"]
    assert await runtime.bind_plan_submission(scope, "sft", 1, context) is None


async def test_recover_train_report_after_outputs_persisted(
    sdk_project_runtime, monkeypatch
):
    runtime, context, project = sdk_project_runtime
    store = runtime._store(project.conversation_id)
    run = runtime._ensure_plan_attempt(store, project, "first")
    assert run is not None
    recovered = run.with_platform_binding("1548", ("1548",)).model_copy(
        update={
            "state": "succeeded",
            "stage_snapshot": {"kind": "train"},
            "report_required": True,
            "report_state": "registering",
            "execution_outputs": {"trained_model": "/workspace/train/final_model"},
        }
    )
    snapshot = store.load_snapshot().model_copy(
        update={
            "status": "idle",
            "experiment_executions": (recovered,),
            "external_tasks": (
                ExternalTaskState.model_validate(
                    {
                        "task_id": "1548",
                        "kind": "workflow_run",
                        "status": "succeeded",
                        "submitted_at": "2026-11-27T02:07:00Z",
                        "updated_at": "2026-11-27T02:37:00Z",
                    }
                ),
            ),
        }
    )
    recheck = AsyncMock(return_value=None)
    monkeypatch.setattr(runtime, "_capture_plan_progress", recheck)
    await runtime._recover_saved_project_step(store, snapshot, context)
    await runtime._recover_saved_project_step(store, snapshot, context)
    recheck.assert_awaited_once()


@pytest.mark.parametrize(
    "case",
    [
        "fresh",
        "recover",
        "no_versions",
        "other_task",
        "changed",
        "log",
        "log_partial",
        "log_empty",
        "log_missing",
        "log_stale",
    ],
)
async def test_train_delivery_uses_only_the_accepted_config(
    sdk_project_runtime, version_runtime, monkeypatch, case
):
    output_name = "trainer_log" if case.startswith("log") else "training_config"
    runtime, context, original = sdk_project_runtime
    context = replace(context, cookie="session=owner", x_cluster=original.cluster)
    project = ProjectView.model_validate(
        {
            **original.model_dump(),
            "plan": {
                "stages": [{"id": "train", "kind": "train", "name": "Train"}],
                "tasks": [
                    {
                        "id": "sft",
                        "stage_id": "train",
                        "name": "SFT",
                        "outputs": [
                            {"name": "final_model", "kind": "model"},
                            {"name": output_name, "kind": "config"},
                        ],
                    }
                ],
            },
        }
    )
    scope = project.conversation_id
    active = runtime._active[scope]
    active.context = context
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    versions = version_runtime[0].versions
    runtime.versions = versions
    snapshots = versions.snapshots
    assert isinstance(snapshots, FileArtifactSnapshots)
    owner = versions.project(scope, context)
    graph = train_graph("/workspace/run", "/workspace/rows")
    graph["nodes"].pop()
    graph["edges"].pop()
    config = versions.save_run_config(
        owner,
        "sdk:99" if case == "other_task" else "sdk:21",
        "workflow",
        graph,
        context,
    )
    if case == "no_versions":
        monkeypatch.setattr(runtime, "_artifact_versions", lambda *_: ())
    elif case == "changed":
        snapshots.path(config.manifest.storage_ref, context).write_text("{}")
    model = "/workspace/run/adapter/final_model"
    directory = snapshots.path("/run/adapter/final_model", context)
    directory.mkdir(parents=True)
    (directory / "adapter_config.json").write_text(
        '{"base_model_name_or_path":"/workspace/base"}'
    )
    (directory / "adapter_model.safetensors").write_bytes(b"weights")
    expected = f"/workspace{config.manifest.storage_ref}"
    if case.startswith("log"):
        expected = "/workspace/run/adapter/checkpoint-132/trainer_state.json"
        log = directory.parent / "checkpoint-132" / "trainer_state.json"
        log.parent.mkdir()
        if case != "log_missing":
            log.write_text(
                json.dumps(
                    {
                        "global_step": 131 if case == "log_stale" else 132,
                        "max_steps": 133 if case == "log_partial" else 132,
                        "log_history": []
                        if case == "log_empty"
                        else [{"step": 130, "loss": 0.254}],
                    }
                )
            )
    storage = Mock(spec=EvaluationStorage)
    storage.list.side_effect = lambda p: {
        f.name for f in snapshots.path(p, context).iterdir()
    }
    storage.read.side_effect = lambda p: snapshots.path(p, context).read_bytes()
    runtime._observation_storage_factory = lambda _: storage
    reader = AsyncMock(return_value=model)
    runtime._accepted_node_output_reader = reader
    store = runtime._store(scope)
    plan = runtime.conversation_root / scope / PLAN_PATH
    plan.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "id": "sft",
        "stage_id": "train",
        "business_status": "in_progress",
        "evidence_paths": ["/workspace/draft/training_config.json"],
    }
    if case.startswith("log"):
        row["verified_outputs"] = {"trainer_log": "/workspace/draft/old_log.json"}
    plan.write_text(json.dumps({"tasks": [row]}))
    train = runtime._ensure_plan_attempt(store, project, "sft")
    assert train is not None
    train = train.with_platform_binding("21", ("21",))
    corr = store.issue_task_correlation(
        TaskCorrelation(
            conversation_id=scope,
            task_kind="workflow_run",
            cluster=project.cluster,
            execution=ProjectTaskReference(
                project_id=project.project_id,
                task_id="sft",
                plan_sequence=project.plan_sequence,
                attempt=1,
            ),
        )
    )
    runtime.register_external_task(
        scope,
        {
            "task_id": "21",
            "kind": "workflow_run",
            "status": "succeeded",
            "correlation": corr.model_dump(mode="json"),
        },
    )
    store.save_workflow_execution_request(
        WorkflowExecutionRequest(
            request_id="sdk:21",
            task_id="21",
            correlation=corr,
            conversation_id=scope,
            status="submitted",
            workflow=graph,
            workflow_path=f"version://{config.id}",
            fingerprint="hash",
            summary={"metadata_source": "studio_task"},
        ),
        expected_revision=None,
    )
    if case != "fresh":
        train = runtime._delivery_failed(
            train.model_copy(
                update={
                    "state": "succeeded",
                    "execution_outputs": {"final_model": model},
                }
            ),
            "missing_output",
            f"verified_outputs.{output_name}",
        )
    runtime._record_execution(store, train)
    store.append(
        ProductEvent(
            conversation_id=scope, type="status.changed", payload={"status": "idle"}
        )
    )
    await runtime._recover_saved_project_step(store, store.load_snapshot(), context)
    await asyncio.gather(*runtime._stage_analysis_workers.values())
    current = runtime._plan_attempt(store.load_snapshot(), project, "sft")
    assert current is not None
    assert reader.await_count == int(case == "fresh")
    if case in {
        "no_versions",
        "other_task",
        "changed",
        "log_partial",
        "log_empty",
        "log_missing",
        "log_stale",
    }:
        assert current.report_state == "registration_failed"
        assert current.delivery_error_field == f"verified_outputs.{output_name}"
        assert current.execution_outputs == {"final_model": model}
        assert current.report_delivery_attempt is None
        return
    assert current.report_state == "ready"
    assert current.delivery_error is None and current.delivery_error_field is None
    assert (
        current.execution_outputs
        == current.delivery_outputs
        == {
            "final_model": model,
            output_name: expected,
        }
    )
    artifacts = versions.store.list_versions(owner.id)
    report = next(item for item in artifacts if item.kind == "report")
    assert {p.relation for p in report.manifest.parents} == {
        "final_model",
        output_name,
    }
    await runtime._capture_plan_progress(active, store)
    assert versions.store.list_versions(owner.id) == artifacts
    assert reader.await_count == int(case == "fresh")


@pytest.mark.parametrize("ledger_model", [None, "/workspace/stale/checkpoint-60"])
async def test_train_callback_dispatches_eval_with_verified_output_before_report(
    sdk_project_runtime, version_runtime, monkeypatch, ledger_model
):
    runtime, context, original = sdk_project_runtime
    project = ProjectView.model_validate(
        {
            **original.model_dump(),
            "plan": {
                "stages": [
                    {"id": "train", "kind": "train", "name": "Train"},
                    {"id": "eval", "kind": "eval", "name": "Eval"},
                ],
                "resources": [
                    {"id": "val", "name": "Val", "storage_path": "/workspace/val.jsonl"}
                ],
                "tasks": [
                    {
                        "id": "train",
                        "stage_id": "train",
                        "name": "SFT",
                        "outputs": [
                            {"name": "trained_model", "kind": "model"},
                            {"name": "train_report", "kind": "report"},
                        ],
                    },
                    {
                        "id": "eval",
                        "stage_id": "eval",
                        "name": "Eval",
                        "inputs": [
                            {
                                "name": "model",
                                "task_id": "train",
                                "output_name": "trained_model",
                            },
                            {"name": "dataset", "resource_id": "val"},
                        ],
                    },
                ],
            },
        }
    )
    scope = project.conversation_id
    active = runtime._active[scope]
    active.context = replace(context, authorization="Bearer fixture")
    adapter = active.adapter
    assert isinstance(adapter, FakeAdapter)
    report_pending = asyncio.Event()

    async def wait_for_report(*_args, **_kwargs):
        await report_pending.wait()

    monkeypatch.setattr(adapter, "prepare_project_report", AsyncMock(), raising=False)
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    monkeypatch.setattr(runtime, "_register_plan_delivery", wait_for_report)
    runtime.versions = version_runtime[0].versions
    runtime._observation_storage_factory = lambda _: Mock(spec=EvaluationStorage)
    runtime._accepted_node_output_reader = AsyncMock()
    outputs = {"trained_model": "/workspace/train/final_model"}
    proof = AsyncMock(side_effect=[ValueError("model not visible yet"), outputs])
    monkeypatch.setattr(conversation_runtime, "verified_sdk_train_outputs", proof)
    monkeypatch.setattr(conversation_runtime, "has_sdk_train_graph", lambda *_: True)
    store = runtime._store(scope)
    plan = runtime.conversation_root / scope / PLAN_PATH
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "id": "train",
                        "stage_id": "train",
                        "business_status": "in_progress",
                        "verified_outputs": (
                            {"trained_model": ledger_model} if ledger_model else {}
                        ),
                        "evidence_paths": ["/workspace/train/preflight.json"],
                    }
                ]
            }
        )
    )
    train = runtime._ensure_plan_attempt(store, project, "train")
    assert train is not None
    runtime._record_execution(store, train.with_platform_binding("1548", ("1548",)))
    correlation = store.issue_task_correlation(
        TaskCorrelation(
            conversation_id=scope,
            task_kind="workflow_run",
            cluster=project.cluster,
            execution=ProjectTaskReference(
                project_id=project.project_id,
                task_id="train",
                plan_sequence=project.plan_sequence,
                attempt=1,
            ),
        )
    )
    runtime.register_external_task(
        scope,
        {
            "task_id": "1548",
            "kind": "workflow_run",
            "status": "running",
            "correlation": correlation.model_dump(mode="json"),
        },
    )
    assert not any(
        q.get("task_id", "").endswith(":eval")
        for q in store.load_snapshot().experiment_queue or ()
    )
    await runtime.deliver_external_task_status(
        scope,
        task_id="1548",
        status="Succeeded",
        correlation=correlation,
        trusted_platform=True,
    )
    for _ in range(100):
        delayed = runtime._plan_attempt(store.load_snapshot(), project, "train")
        if delayed and delayed.waiting_reason == "model not visible yet":
            break
        await asyncio.sleep(0.01)
    else:
        pytest.fail("model discovery failure was not surfaced")
    assert delayed.report_state == "not_started"
    assert not delayed.execution_outputs
    (terminal,) = store.load_snapshot().external_tasks
    await runtime._resume_archived_project_task(store, active.context, terminal)
    registered = runtime._plan_attempt(store.load_snapshot(), project, "train")
    assert registered is not None
    assert registered.state == "succeeded" and registered.execution_outputs == outputs
    assert (
        registered.waiting_reason is None and registered.report_state == "registering"
    )
    assert await runtime._capture_plan_progress(active, store)
    assert proof.await_count == 2
    assert [job["task_id"] for job in store.load_snapshot().experiment_queue or ()] == [
        f"project-continue:{project.project_id}:eval"
    ]


@pytest.mark.parametrize(
    ("owner", "verified_predictions"),
    [
        ("compare", True),
        ("shared_path", True),
        ("other_training", True),
        ("evaluate", True),
        ("evaluate", False),
        ("no_report", True),
        ("dual", True),
        ("dual", False),
    ],
)
async def test_checkpoint_eval_retry_delivers_new_report_without_a_ranking(
    sdk_project_runtime, version_runtime, monkeypatch, owner, verified_predictions
):
    runtime, context, original = sdk_project_runtime
    outputs = [{"name": "scores", "kind": "report"}]
    if owner != "no_report":
        outputs.append({"name": "case_predictions", "kind": "evaluation"})
    if owner in {"dual", "no_report"}:
        outputs.append({"name": "trajectory", "kind": "trajectory"})
    project = ProjectView.model_validate(
        {
            **original.model_dump(),
            "plan": {
                "stages": [
                    {"id": "train", "kind": "train", "name": "Train"},
                    {"id": "eval", "kind": "eval", "name": "Eval"},
                ],
                "tasks": [
                    {
                        "id": "train",
                        "stage_id": "train",
                        "name": "SFT",
                        "outputs": [{"name": "model", "kind": "model"}],
                    },
                    {
                        "id": "evaluate",
                        "stage_id": "eval",
                        "kind": "model_eval",
                        "name": "Evaluate checkpoints",
                        "inputs": [
                            {
                                "name": "model",
                                "task_id": "train",
                                "output_name": "model",
                            }
                        ],
                        "outputs": outputs,
                    },
                    {
                        "id": "compare",
                        "stage_id": "eval",
                        "kind": "analysis",
                        "name": "Compare",
                        "description": (
                            "Maximize accuracy; choose the earliest "
                            "checkpoint on a tie."
                        ),
                        "completion_conditions": [
                            {
                                "kind": "selection",
                                "description": (
                                    "Use only validation scores for selection."
                                ),
                            }
                        ],
                        "inputs": [
                            {
                                "name": "scores",
                                "task_id": "evaluate",
                                "output_name": "scores",
                            }
                        ],
                        "outputs": [{"name": "comparison", "kind": "report"}],
                    },
                ],
            },
        }
    )
    consumer = None
    if owner not in {"compare", "shared_path", "other_training"}:
        tasks = tuple(task for task in project.plan.tasks if task.id != "compare")
        if owner == "no_report":
            tasks = tuple(
                task.model_copy(
                    update={
                        "outputs": tuple(
                            output for output in task.outputs if output.kind != "report"
                        )
                    }
                )
                for task in tasks
            )
        else:
            consumer = tasks[0].model_copy(
                update={
                    "id": "consume_report",
                    "stage_id": "consume",
                    "inputs": (
                        PlanInput(
                            name="result", task_id="evaluate", output_name="scores"
                        ),
                    ),
                }
            )
            tasks = (*tasks, consumer)
        project = project.model_copy(
            update={
                "plan": project.plan.model_copy(
                    update={
                        "tasks": tasks,
                        "stages": (
                            *project.plan.stages,
                            project.plan.stages[-1].model_copy(
                                update={"id": "consume"}
                            ),
                        ),
                    }
                )
            }
        )
    store = runtime._store(project.conversation_id)
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE

    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval",),
        )
    )
    runtime.versions = version_runtime[0].versions
    train = runtime._ensure_plan_attempt(store, project, "train")
    assert train is not None and runtime.versions is not None
    watch = {
        "project": project.project_id,
        "training_run": train.run_id,
        "training_node": "train",
        "config": {"node_id": "eval", "managed": True},
    }
    if owner == "compare":
        criteria = await runtime.checkpoint_comparison_criteria(
            project.conversation_id, replace(context, x_cluster=project.cluster), watch
        )
        assert criteria is not None
        assert criteria["evaluation_task_id"] == "evaluate"
        assert criteria["selection"] == project.plan.tasks[-1].description
        assert criteria["completion_conditions"] == [
            "Use only validation scores for selection."
        ]
    ledger = Mock()
    ledger.watches.return_value = [watch]
    ledger.remember_watch_steps.return_value = set()
    runtime.checkpoint_evaluations = ledger
    if owner == "evaluate":
        assert consumer is not None
        assert runtime._submission_prerequisites(
            store, store.load_snapshot(), project, consumer
        ) == ["evaluate"]
    version_ids = []
    for attempt, step in [(1, 9), (2, 18), (2, 18)]:
        path = f"/evaluations/comparison-{attempt}.json"
        predictions = f"/workspace/evaluations/run-{attempt}/predictions.jsonl"
        body = {
            "attempt_ids": [f"eval-{attempt}"],
            "selected_step": step,
            "reports": [
                {
                    "step": step,
                    "status": "completed",
                    "predictions_path": predictions,
                    "verified_sample_ids_sha256": "a" * 64
                    if verified_predictions
                    else None,
                }
            ],
        }
        source = runtime.versions.snapshots.path(path, context)
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(json.dumps(body))
        ledger.summary.return_value = {**body, "path": path}
        model = f"/workspace/models/merged-{step}"
        config = {
            "training_run": train.run_id,
            "node_id": "eval",
            "step": step,
            "checkpoint": f"/workspace/models/checkpoint-{step}",
            "model_path": model,
        }
        ledger.attempts.return_value = [
            {
                "id": f"eval-{attempt}",
                "node": "eval",
                "kind": "checkpoint",
                "attempt": attempt,
                "training_run": train.run_id,
                "step": step,
                "checkpoint": config["checkpoint"],
                "status": "completed",
                "config": config,
                "receipt": {
                    "phase": "report_ready",
                    "run_id": attempt,
                    "verified_execution": {
                        "run_id": attempt,
                        "training_run": train.run_id,
                        "stage": "eval",
                        "step": step,
                        "checkpoint": config["checkpoint"],
                        "model_path": model,
                    },
                },
            }
        ]
        ledger.summary.return_value["selected_model"] = model
        if owner in {"compare", "shared_path", "other_training"} and attempt == 1:
            from pyromind_runtime.domain.versions import SaveVersion, SnapshotSource

            old = runtime._ensure_plan_attempt(store, project, "compare")
            assert old is not None
            old_path = (
                path if owner == "shared_path" else "/evaluations/comparison-older.json"
            )
            old_source = runtime.versions.snapshots.path(old_path, context)
            old_source.parent.mkdir(parents=True, exist_ok=True)
            old_source.write_text(
                json.dumps(
                    {
                        "training_run": "other:train:1"
                        if owner == "other_training"
                        else train.run_id,
                        "attempt_ids": ["old-evaluation"],
                        "selected_step": 1,
                    }
                )
            )
            version_project = runtime.versions.project(project.conversation_id, context)
            assert version_project is not None
            old_version = runtime.versions.save(
                version_project,
                "manual:shared-report"
                if owner == "shared_path"
                else f"checkpoint-comparison:{old.run_id}:old-evidence",
                SaveVersion(
                    kind="report",
                    logical_key="comparison",
                    source=SnapshotSource(
                        storage_ref=old_path, filename="comparison.json"
                    ),
                    summary={"plan_execution": [old.plan_sequence, old.run_id]},
                ),
                context,
            )
            runtime._record_execution(
                store,
                old.model_copy(
                    update={
                        "state": "succeeded",
                        "report_state": "ready",
                        "delivery_outputs": {"comparison": f"/workspace{old_path}"},
                        "artifacts": ({"artifact_id": old_version.id},),
                    }
                ),
            )

        await runtime._register_checkpoint_comparisons(store, context)

        snapshot = store.load_snapshot()
        comparison = runtime._plan_attempt(snapshot, project, "evaluate")
        assert comparison is not None and comparison.report_state == "ready"
        if owner in {"compare", "shared_path", "other_training"}:
            analysis = runtime._plan_attempt(snapshot, project, "compare")
            assert analysis is not None
            if owner == "compare":
                assert (
                    analysis.state == "queued"
                    and analysis.report_state == "not_started"
                )
                assert (
                    not analysis.delivery_outputs and not analysis.registered_report_ids
                )
            else:
                assert (
                    analysis.state == "succeeded" and analysis.report_state == "ready"
                )
                assert analysis.registered_report_ids
        if owner != "no_report":
            assert comparison.delivery_outputs["scores"] == f"/workspace{path}"
        if owner in {"no_report", "dual"}:
            assert comparison.delivery_outputs.get("trajectory") == (
                predictions if verified_predictions else None
            )
        version_ids.append(comparison.registered_report_ids[0])
        if owner in {"evaluate", "dual"}:
            assert consumer is not None
            assert comparison.platform_task_id is None
            assert comparison.report_evidence_key
            assert comparison.delivery_outputs.get("case_predictions") == (
                predictions if verified_predictions else None
            )
            assert (
                runtime._submission_prerequisites(store, snapshot, project, consumer)
                == []
            )
            snapshot = snapshot.model_copy(update={"project": project})
            node = next(
                node
                for node in project_observations(snapshot, project.project_id).nodes
                if node.id == "eval"
            )
            assert node.business_status == "succeeded" and node.execution_complete
            details = observation_report_details(
                snapshot, project.project_id, "eval", None, runtime.versions, context
            )
            assert details.report_version_ids == comparison.registered_report_ids
    assert version_ids[0] != version_ids[1] == version_ids[2]


@pytest.mark.parametrize("explicit_execution", [True, False])
async def test_verified_preparation_baseline_is_imported_without_blocking_train(
    sdk_project_runtime, monkeypatch, explicit_execution
):
    runtime, context, active_project = sdk_project_runtime
    project = ProjectView.model_validate(
        {
            **active_project.model_dump(),
            "baseline": {
                "run_id": "preparation-run",
                "task_id": "1578",
                "cluster": active_project.cluster,
                "output_dir": "/agent-runs/conversation/baseline/preparation-run",
                "status": "completed",
                "purpose": "training_plan" if not explicit_execution else None,
                "predictions_sha256": "a" * 64,
                "request": {
                    "source_path": "/source.jsonl",
                    "dataset_path": "/sample.jsonl",
                    "dataset_sha256": "b" * 64,
                    "model_path": "/models/base",
                    "task_prompt": "Evaluate the baseline",
                    "dataset_mapping": {},
                },
            },
            "plan": {
                "stages": [
                    {"id": "init", "kind": "init", "name": "Init"},
                    {"id": "data", "kind": "dataset", "name": "Dataset"},
                    {"id": "train", "kind": "train", "name": "Train"},
                ],
                "stage_executions": {"init": ["1578"]} if explicit_execution else {},
                "tasks": [
                    {
                        "id": "baseline_bench",
                        "stage_id": "init",
                        "kind": "bench",
                        "name": "Baseline",
                        "outputs": [
                            {"name": "predictions", "kind": "trajectory"},
                            {"name": "baseline_report", "kind": "report"},
                        ],
                    },
                    {
                        "id": "build_data",
                        "stage_id": "data",
                        "name": "Build data",
                        "outputs": [{"name": "samples", "kind": "dataset"}],
                    },
                    {
                        "id": "train_model",
                        "stage_id": "train",
                        "name": "Train",
                        "inputs": [
                            {
                                "name": "samples",
                                "task_id": "build_data",
                                "output_name": "samples",
                            }
                        ],
                    },
                ],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    store = runtime._store(project.conversation_id)
    (data,) = plan_executions(
        project,
        [{"id": "build_data", "stage_id": "data", "business_status": "completed"}],
    )
    runtime._record_execution(
        store,
        data.model_copy(
            update={"execution_outputs": {"samples": "/workspace/prepared.jsonl"}}
        ),
    )
    start = store.load_snapshot()
    assert [run.task_id for run in start.experiment_executions or ()] == ["build_data"]
    rows = [
        {
            "id": "train_model",
            "business_status": "ready_blocked",
            "blocked_by": ["baseline_bench"],
        }
    ]
    steps = list(independent_plan_steps(project, start, rows))
    assert [(task.id, inputs) for task, inputs, _ in steps] == [
        ("train_model", {"samples": "/workspace/prepared.jsonl"})
    ]
    environment = await runtime.platform_sdk_context(project.conversation_id, context)
    contexts = {
        row["task_id"]: row
        for row in json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    }
    train = contexts["train_model"]
    assert train["out_ids"]["workflow_run"] and "blocked_by" not in train
    assert contexts["baseline_bench"]["out_ids"]
    assert (
        await runtime.bind_plan_submission(
            project.conversation_id, "baseline_bench", 1, context
        )
        == "1578"
    )

    saved = runtime._sync_preparation_baseline_execution(store, start, project)
    result = runtime._sync_preparation_baseline_execution(store, saved, project)
    assert result.through_seq == saved.through_seq
    baseline = next(
        run
        for run in result.experiment_executions or ()
        if run.task_id == "baseline_bench"
    )
    root = "/agent-runs/conversation/baseline/preparation-run"
    assert (baseline.state, baseline.platform_task_id, baseline.preparation_run_id) == (
        "succeeded",
        "1578",
        "preparation-run",
    )
    assert baseline.execution_outputs == {
        "predictions": f"/workspace{root}/predictions.jsonl"
    }
    assert baseline.report_uri == f"{root}/report.json"
    assert baseline.registered_report_ids == ()


async def test_sdk_context_is_stable_without_a_submission_ledger_and_survives_restart(
    tmp_path,
):
    runtime, adapter, _, context = await _runtime(tmp_path)
    scope = "workflow-conversation"
    store = FileProductStore(tmp_path / scope)
    registry = WorkflowExternalTaskRegistry(tmp_path)
    runtime._external_tasks = registry
    before = store.load_snapshot().through_seq
    environment = await runtime.platform_sdk_context(scope, context)
    address = correlation(store, environment)
    assert address.signature is not None and address.execution is None
    assert json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"]) == []
    assert store.load_snapshot().through_seq == before
    assert store.load_snapshot().external_tasks == ()
    assert not store.commands_path.read_text()
    assert not list((tmp_path / scope).rglob("*correlations.key"))
    try:
        await runtime.deliver_external_task_status(
            scope,
            task_id="sdk-direct",
            status="Pending",
            correlation=address,
            trusted_platform=True,
        )
        assert not adapter.external_task_notifications
        for status in ("Running", "Pending"):
            await runtime.deliver_external_task_status(
                scope,
                task_id="sdk-direct",
                status=status,
                correlation=address,
                trusted_platform=True,
            )
        assert store.load_snapshot().external_tasks[0].status == "running"
        for _ in range(2):
            await runtime.deliver_external_task_status(
                scope,
                task_id="sdk-direct",
                status="Succeeded",
                correlation=address,
                trusted_platform=True,
            )
        assert len(adapter.external_task_notifications) == 1
        await runtime.deliver_external_task_status(
            scope,
            task_id="sdk-direct",
            status="Running",
            correlation=address,
            trusted_platform=True,
        )
        assert store.load_snapshot().external_tasks[0].status == "succeeded"
        registered = registry.resolve(scope, "sdk-direct")
        assert registered is not None and registered["status"] == "succeeded"
    finally:
        await runtime.close()
    recovered = ConversationRuntime(tmp_path, FakeAdapter())
    try:
        refreshed = await recovered.platform_sdk_context(scope, context)
        assert (
            refreshed["PYROMIND_TASK_CONTEXTS"] == environment["PYROMIND_TASK_CONTEXTS"]
        )
        assert (
            json.loads(refreshed["PYROMIND_TASK_ASSOCIATIONS"])[0]["task_id"]
            == "sdk-direct"
        )
        assert store.verify_task_correlation(address)
    finally:
        await recovered.close()


async def test_untrusted_early_observation_cannot_win_over_the_platform_result(
    tmp_path,
):
    runtime, adapter, _, context = await _runtime(tmp_path)
    scope = "workflow-conversation"
    address = correlation(
        runtime._store(scope), await runtime.platform_sdk_context(scope, context)
    )
    try:
        observed = await runtime.deliver_external_task_status(
            scope, task_id="sdk-task", status="Succeeded", correlation=address
        )
        assert observed.type == "external_task.observed"
        assert not adapter.external_task_notifications
        await runtime.deliver_external_task_status(
            scope,
            task_id="sdk-task",
            status="Failed",
            correlation=address,
            trusted_platform=True,
        )
        await asyncio.gather(*tuple(runtime._observation_replays))
        task = FileProductStore(tmp_path / scope).load_snapshot().external_tasks[0]
        assert task.status == "failed"
        assert len(adapter.external_task_notifications) == 1
        with pytest.raises(PermissionError, match="trusted platform"):
            await runtime.deliver_external_task_status(
                scope, task_id="sdk-task", status="Succeeded"
            )
    finally:
        await runtime.close()


async def test_kafka_receipt_is_persisted_for_failure_diagnosis(tmp_path):
    runtime, adapter, _, context = await _runtime(tmp_path)
    scope = "workflow-conversation"
    store = FileProductStore(tmp_path / scope)
    store.apply_configuration(
        SessionPolicy(
            command_allowlist=("enqueue_task",),
            delegated_roles=({"name": WORKFLOW_FAILURE_DIAGNOSIS_ROLE},),
        )
    )
    try:
        address = correlation(
            runtime._store(scope), await runtime.platform_sdk_context(scope, context)
        )
        receipt = WorkflowCallbackReceipt(
            message_id="msg-42", topic="workflow_monitor_topic", received_at_ms=42
        )
        await runtime.deliver_external_task_status(
            scope,
            task_id="sdk-task",
            status="Failed",
            correlation=address,
            trusted_platform=True,
            callback_receipt=receipt,
        )
        (task,) = store.load_snapshot().external_tasks
        assert task.callback_receipt == receipt
        ((_, notification, _),) = adapter.external_task_notifications
        assert notification.diagnosis_role == WORKFLOW_FAILURE_DIAGNOSIS_ROLE
        assert notification.callback_receipt == receipt
        assert notification.callback_recorded_at == task.updated_at
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    "change", [{"cluster": "foreign"}, {"task_kind": "workflow_debug"}]
)
async def test_tampered_sdk_addresses_cannot_adopt_unknown_tasks(tmp_path, change):
    runtime, _, _, context = await _runtime(tmp_path)
    scope = "workflow-conversation"
    address = correlation(
        runtime._store(scope), await runtime.platform_sdk_context(scope, context)
    )
    try:
        with pytest.raises(PermissionError, match="signature"):
            await runtime.deliver_external_task_status(
                scope,
                task_id="forged",
                status="Succeeded",
                correlation=address.model_copy(update=change),
                trusted_platform=True,
            )
        assert FileProductStore(tmp_path / scope).load_snapshot().external_tasks == ()
        with pytest.raises(PermissionError):
            await runtime.platform_sdk_context(scope, replace(context, user_id="other"))
    finally:
        await runtime.close()


async def test_consolidation_turn_keeps_task_associations(
    sdk_project_runtime, monkeypatch
):
    runtime, context, project = sdk_project_runtime
    scope = project.conversation_id
    store = runtime._store(scope)
    normal = await runtime.platform_sdk_context(scope, context)
    command_id = f"consolidation-{'1' * 64}-dataset-{'2' * 20}-1"
    store.append(
        ProductEvent(
            conversation_id=scope,
            type="message.started",
            event_id="local-replay-request",
            run_id="repair-run",
            payload={
                "role": "user",
                "message_id": "repair-message",
                "command_id": command_id,
            },
        )
    )
    for run_id in ("repair-run", "later-development-run"):
        store.append(
            ProductEvent(
                conversation_id=scope,
                type="status.changed",
                event_id=f"status:{run_id}",
                run_id=run_id,
                payload={"status": "running"},
            )
        )
        current = await runtime.platform_sdk_context(scope, context)
        assert (
            current["PYROMIND_TASK_ASSOCIATIONS"]
            == normal["PYROMIND_TASK_ASSOCIATIONS"]
        )
        entries = json.loads(current["PYROMIND_PROJECT_EXECUTIONS"])
        assert entries
        if run_id == "repair-run":
            assert json.loads(current["PYROMIND_TASK_CONTEXTS"])
            assert all(entry["out_ids"] for entry in entries)
        else:
            assert correlation(store, current).origin_run_id == run_id
            assert any(entry["out_ids"] for entry in entries)


async def test_project_callbacks_bind_all_shards_and_preserve_a_newer_attempt(
    sdk_project_runtime, monkeypatch
):
    runtime, context, project = sdk_project_runtime
    scope = project.conversation_id
    store = runtime._store(scope)
    runtime._ensure_plan_attempt(store, project, project.plan.tasks[0].id)
    environment = await runtime.platform_sdk_context(scope, context)
    execution = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])[0]
    await runtime.deliver_external_task_status(
        scope,
        task_id="unscoped-failure",
        status="Failed",
        correlation=correlation(store, environment, "data_preparation"),
        trusted_platform=True,
        auto_run=False,
    )
    executions = store.load_snapshot().experiment_executions
    assert executions is not None and len(executions) == 1
    queued = executions[0]
    assert queued.state == "queued" and queued.platform_task_id is None
    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS", environment["PYROMIND_PROJECT_EXECUTIONS"]
    )
    first = store.resolve_task_correlation(
        project_task_out_id(
            project_id=project.project_id,
            task_id=execution["task_id"],
            attempt=execution["attempt"],
            task_kind="data_preparation",
        )
    )
    assert first.cluster == "test-cluster"
    assert first.execution is not None and first.execution.attempt == 1
    for identity in ("shard-1", "shard-2"):
        await runtime.deliver_external_task_status(
            scope,
            task_id=identity,
            status="Pending",
            correlation=first,
            trusted_platform=True,
        )
    await runtime.bind_plan_submission(scope, first.execution.task_id, 2, context)
    second_environment = await runtime.platform_sdk_context(scope, context)
    second_execution = json.loads(second_environment["PYROMIND_PROJECT_EXECUTIONS"])[0]
    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        second_environment["PYROMIND_PROJECT_EXECUTIONS"],
    )
    with pytest.raises(ValueError, match="current Project/task/attempt"):
        project_task_out_id(
            project_id=project.project_id,
            task_id=execution["task_id"],
            attempt=execution["attempt"],
            task_kind="data_preparation",
        )
    second = store.resolve_task_correlation(
        project_task_out_id(
            project_id=project.project_id,
            task_id=second_execution["task_id"],
            attempt=second_execution["attempt"],
            task_kind="data_preparation",
        )
    )
    assert second.execution is not None and second.execution.attempt == 2
    await runtime.deliver_external_task_status(
        scope,
        task_id="new-attempt",
        status="Pending",
        correlation=second,
        trusted_platform=True,
    )
    for identity in ("shard-1", "shard-2"):
        await runtime.deliver_external_task_status(
            scope,
            task_id=identity,
            status="Succeeded",
            correlation=first,
            trusted_platform=True,
        )
    snapshot = await runtime.get_snapshot(scope, context)
    runs = {run.plan_attempt: run for run in snapshot.experiment_executions or ()}
    assert runs[1].platform_task_id == "shard-1"
    assert runs[1].platform_task_ids == ("shard-1", "shard-2")
    assert runs[1].state == "waiting_analysis"
    assert runs[2].platform_task_ids == ("new-attempt",)
    assert runs[2].state == "waiting_platform"
    assert all(task.run_id is None for task in snapshot.external_tasks)
    associations = json.loads(
        (await runtime.platform_sdk_context(scope, context))[
            "PYROMIND_TASK_ASSOCIATIONS"
        ]
    )
    assert {
        row["task_id"] for row in associations if row["run_id"] == runs[1].run_id
    } == {"shard-1", "shard-2"}
    store = FileProductStore(runtime.conversation_root / scope)
    current = next(
        run
        for run in store.load_snapshot().experiment_executions or ()
        if run.plan_attempt == 2
    )
    runtime._record_execution(store, current.model_copy(update={"state": "succeeded"}))
    stale = current.model_copy(update={"platform_task_ids": ("another-shard",)})
    runtime._record_execution(store, stale, binding_only=True)
    saved = next(
        run
        for run in store.load_snapshot().experiment_executions or ()
        if run.plan_attempt == 2
    )
    assert saved.state == "succeeded"
    assert saved.platform_task_ids == ("new-attempt", "another-shard")


async def test_sdk_context_rejects_historical_role_orchestration(sdk_project_runtime):
    runtime, context, project = sdk_project_runtime
    store = FileProductStore(runtime.conversation_root / project.conversation_id)
    policy = store.preparation_policy()
    assert policy is not None
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=policy.model_copy(update={"allowed_roles": ("eval",)})
        )
    )
    with pytest.raises(PermissionError, match="single Main"):
        await runtime.platform_sdk_context(project.conversation_id, context)


async def test_sdk_retry_clears_only_the_submission_block(sdk_project_runtime):
    runtime, context, project = sdk_project_runtime
    scope = project.conversation_id
    store = runtime._store(scope)
    task = project.plan.tasks[0]
    row = {
        "id": task.id,
        "stage_id": task.stage_id,
        "attempt": 2,
        "business_status": "blocked",
        "next_action": {"status": "blocked_before_submission"},
    }
    (blocked,) = plan_executions(project, [row])
    (ready,) = plan_executions(project, [{**row, "business_status": "pending"}])
    runtime._record_execution(store, ready)
    environment = await runtime.platform_sdk_context(scope, context)
    execution = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])[0]
    address = store.resolve_task_correlation(execution["out_ids"]["data_preparation"])
    assert address.execution is not None and address.execution.attempt == 2
    runtime._record_execution(store, blocked)
    blocked_environment = await runtime.platform_sdk_context(scope, context)
    assert (
        json.loads(blocked_environment["PYROMIND_PROJECT_EXECUTIONS"])[0]["out_ids"][
            "data_preparation"
        ]
        == address.to_out_id()
    )
    await runtime.deliver_external_task_status(
        scope,
        task_id="retry-task",
        status="Pending",
        correlation=address,
        trusted_platform=True,
    )
    bound_runs = store.load_snapshot().experiment_executions
    assert bound_runs is not None and len(bound_runs) == 1
    bound = bound_runs[0]
    assert bound.state == "waiting_platform"
    assert bound.platform_task_ids == ("retry-task",)
    assert list(plan_executions(project, [row], registered=[bound])) == [bound]

    await runtime.deliver_external_task_status(
        scope,
        task_id="retry-task",
        status="Succeeded",
        correlation=address,
        trusted_platform=True,
        auto_run=False,
    )
    snapshot = await runtime.get_snapshot(scope, context)
    returned_runs = snapshot.experiment_executions
    assert returned_runs is not None and len(returned_runs) == 1
    returned = returned_runs[0]
    assert returned.state == "waiting_analysis"
    assert not returned.execution_outputs
    assert returned.report_state == "not_started"

    (output_blocked,) = plan_executions(
        project,
        [
            {
                **row,
                "platform_task_id": "retry-task",
                "next_action": "Output still needs review",
            }
        ],
        registered=[bound],
    )
    runtime._record_execution(store, output_blocked)
    review_runs = (await runtime.get_snapshot(scope, context)).experiment_executions
    assert review_runs is not None and len(review_runs) == 1
    review = review_runs[0]
    assert review.state == "needs_input"
    assert review.waiting_reason == "Output still needs review"


async def test_rejected_project_fork_cannot_change_the_sdk_execution_cluster(
    sdk_project_runtime,
):
    runtime, context, project = sdk_project_runtime
    scope = project.conversation_id
    await runtime._read_store(scope, context)
    before = runtime._active[scope].context
    assert before.x_cluster == project.cluster
    with pytest.raises(ValueError, match="cannot be forked"):
        await runtime.fork_conversation(
            scope,
            event_id="unused",
            title=None,
            context=replace(context, x_cluster="foreign-cluster"),
        )
    assert runtime._active[scope].context == before
    signed = correlation(
        runtime._store(scope), await runtime.platform_sdk_context(scope, before)
    )
    assert signed.cluster == before.x_cluster


async def test_all_issued_sdk_task_kinds_can_join_the_persisted_task_contract(tmp_path):
    runtime, _, _, context = await _runtime(tmp_path)
    scope = "workflow-conversation"
    addresses = json.loads(
        (await runtime.platform_sdk_context(scope, context))["PYROMIND_TASK_CONTEXTS"]
    )
    try:
        for kind, address in addresses.items():
            await runtime.deliver_external_task_status(
                scope,
                task_id="sdk-" + kind,
                status="Pending",
                correlation=runtime._store(scope).resolve_task_correlation(address),
                trusted_platform=True,
            )
        tasks = FileProductStore(tmp_path / scope).load_snapshot().external_tasks
        assert len(tasks) == len(addresses)
        for task in tasks:
            assert task.correlation is not None
            expected = (
                "data_preparation"
                if task.correlation.task_kind == "evaluation"
                else task.correlation.task_kind
            )
            assert task.kind == expected
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    "turn", ["start", "continue", "retry", "callback", "stale_callback", "unscoped"]
)
async def test_sdk_submission_context_marks_only_the_dispatched_task_attempt(
    sdk_project_runtime, monkeypatch, turn
):
    runtime, context, original = sdk_project_runtime
    first = original.plan.tasks[0]
    project = original.model_copy(
        update={
            "plan": original.plan.model_copy(
                update={
                    "tasks": (
                        *original.plan.tasks,
                        first.model_copy(update={"id": "other"}),
                    )
                }
            )
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    store = runtime._store(project.conversation_id)
    attempt = 2 if turn in {"retry", "stale_callback"} else 1
    if attempt == 2:
        run = next(
            iter(
                plan_executions(
                    project,
                    [
                        {
                            "id": first.id,
                            "stage_id": first.stage_id,
                            "attempt": attempt,
                            "business_status": "pending",
                        }
                    ],
                )
            )
        )
        runtime._record_execution(store, run)
    command = f"project-start:{project.project_id}"
    if turn in {"continue", "retry"}:
        command = runtime._continuation_id(project, first.id, attempt)
    elif turn in {"callback", "stale_callback"}:
        command = "platform-task"
        address = store.issue_task_correlation(
            TaskCorrelation(
                conversation_id=project.conversation_id,
                task_kind="workflow_run",
                execution=ProjectTaskReference(
                    project_id=project.project_id,
                    task_id=first.id,
                    attempt=1,
                    plan_sequence=project.plan_sequence,
                ),
            )
        )
        store.append(
            ProductEvent(
                conversation_id=project.conversation_id,
                type="external_task.submitted",
                payload={
                    "task_id": command,
                    "kind": "workflow_run",
                    "status": "succeeded",
                    "correlation": address.model_dump(mode="json"),
                    "submitted_at": "2026-12-03T00:00:00Z",
                    "updated_at": "2026-12-03T00:01:00Z",
                },
            )
        )
    elif turn == "unscoped":
        command = "chat-message:user"
    store.append(
        ProductEvent(
            conversation_id=project.conversation_id,
            type="task.queued",
            payload={
                "task_id": command,
                "kind": "test",
                "origin_turn_id": "approved-turn",
            },
        )
    )
    store.append(
        ProductEvent(
            conversation_id=project.conversation_id,
            type="status.changed",
            run_id="current-turn",
            task_id=command,
            payload={"status": "running"},
        )
    )
    environment = await runtime.platform_sdk_context(project.conversation_id, context)
    entries = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    targets = [entry for entry in entries if entry["is_current_turn"]]
    if turn in {"stale_callback", "unscoped"}:
        assert targets == []
    else:
        assert [(entry["task_id"], entry["attempt"]) for entry in targets] == [
            (first.id, attempt)
        ]


async def test_sdk_read_scope_rejects_stale_attempts_and_refreshes_on_changes(
    preparation_setup, ready_request, tmp_path, monkeypatch
):
    preparations, original_owner, original = preparation_setup
    owner = original_owner.model_copy(
        update={"profile_id": "echomind", "conversation_id": "sdk-read"}
    )
    preparations.initialize(owner)
    policy = PreparationPolicy(
        workflow_nodes=tuple(
            node.model_copy(update={"roles": ()}) for node in original.workflow_nodes
        )
    )
    Preparations(preparations).set_plan(owner, ready_request, policy, 0)
    project = preparations.activate(owner, 1, "create", cluster="test-cluster")
    runtime = ConversationRuntime(
        tmp_path / "conversations", FakeAdapter(), preparation_store=preparations
    )
    scope = project.conversation_id
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test-cluster"
    )
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=scope,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(tmp_path / "conversations" / scope),
                preparation_policy=policy,
                delegated_roles=(),
                tool_allowlist=("terminal", "sdk_query", "sdk_describe"),
            ),
            context,
        )
        store = runtime._store(scope)

        async def project_read(state, storage):
            await asyncio.sleep(0)
            state.sdk_synced_seq = state.sdk_dirty_seq
            state.sdk_plan = (project.project_id, project.plan_sequence)
            state.sdk_projection_at = asyncio.get_running_loop().time()
            return []

        refresh = AsyncMock(side_effect=project_read)
        monkeypatch.setattr(runtime, "_capture_plan_progress", refresh)

        def read(operation="context", out_id=None, actor=context):
            return runtime.platform_sdk_read_scope(
                scope, actor, "sdk_query", operation, out_id
            )

        assert await read("get_node_info") == {"cluster": "test-cluster"}
        refresh.assert_not_awaited()
        left, right = await asyncio.gather(read(), read())
        assert left == right and "out_ids" not in str(left)
        assert refresh.await_count == 1
        runtime._publish(ProductEvent(conversation_id=scope, type="project.changed"))
        await read()
        assert refresh.await_count == 2
        await runtime.platform_sdk_context(scope, context)
        assert refresh.await_count == 3
        for attempt in (1, 2):
            signed = store.issue_task_out_id(
                TaskCorrelation(
                    conversation_id=scope,
                    cluster=context.x_cluster,
                    task_kind="workflow_run",
                    execution=ProjectTaskReference(
                        project_id=project.project_id,
                        plan_sequence=project.plan_sequence,
                        task_id="first",
                        attempt=attempt,
                    ),
                )
            )
            if attempt == 1:
                assert (await read("list_tasks_by_out_id", signed))[
                    "project_id"
                ] == project.project_id
            else:
                with pytest.raises(PermissionError):
                    await read("list_tasks_by_out_id", signed)
        for actor in [
            replace(context, x_cluster="other"),
            replace(context, user_id="other"),
        ]:
            with pytest.raises(PermissionError):
                await read(actor=actor)
    finally:
        await runtime.close()
