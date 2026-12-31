import asyncio
import json
from hashlib import sha256

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.echomind_chat import completed_chat_turns
from pyromind_runtime.application.echomind_notices import (
    visible_chat_event,
)
from pyromind_runtime.application.plan_execution import (
    INVALID_PLAN_STATUS,
    PLAN_PATH,
    independent_plan_steps,
    next_approved_task,
    plan_executions,
    validate_plan_write,
)
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import CreateProjectCommand, UserMessageCommand
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_chat import CHAT_PROFILE
from pyromind_runtime.domain.events import HarnessEvent, ProductEvent, ProductEventType
from pyromind_runtime.domain.experiment_plans import ExperimentContext
from pyromind_runtime.domain.preparation import (
    PlanExtensionRecord,
    ProjectView,
    SetPreparationPlan,
)
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    ExternalTaskState,
    TimelineMessage,
)
from pyromind_runtime.ports.harness import DelegatedRole, SessionSpec

from .fake_adapter import FakeAdapter
from .test_preparation import preparation_setup as preparation_setup


async def wait_for(check):
    async with asyncio.timeout(8):
        while not check():
            await asyncio.sleep(0.02)


def plan_request():
    return SetPreparationPlan.model_validate(
        {
            "entry_task_id": "data",
            "plan": {
                "goal": "Prepare data and use it in a baseline",
                "resources": [
                    {
                        "id": "source",
                        "name": "source",
                        "storage_path": "/workspace/source.jsonl",
                    }
                ],
                "stages": [{"id": "stage", "kind": "measure", "name": "Test"}],
                "tasks": [
                    {
                        "id": "data",
                        "stage_id": "stage",
                        "kind": "score",
                        "name": "Prepare",
                        "inputs": [{"name": "dataset", "resource_id": "source"}],
                        "outputs": [{"name": "samples"}],
                    },
                    {
                        "id": "baseline",
                        "stage_id": "stage",
                        "kind": "score",
                        "name": "Baseline",
                        "inputs": [
                            {
                                "name": "dataset",
                                "task_id": "data",
                                "output_name": "samples",
                            }
                        ],
                    },
                ],
            },
        }
    )


def local_completion():
    return {
        "id": "data",
        "stage_id": "stage",
        "business_status": "completed",
        "verified_outputs": {"samples": "/workspace/prepared.jsonl"},
    }


@pytest.mark.parametrize(
    "wrap",
    [
        lambda record: {"runtime": {"tasks": {"eval": record}}},
        lambda record: {"tasks": [{"id": "eval", **record}]},
        lambda record: {"task_records": {"eval": record}},
    ],
)
def test_plan_write_requires_canonical_business_status(wrap):
    validate_plan_write(json.dumps(wrap({"business_status": "pending"})))
    with pytest.raises(ValueError, match="business_status.*保持 pending"):
        validate_plan_write(
            json.dumps(wrap({"business_status": "pending_execution_context"}))
        )


@pytest.mark.parametrize(
    "outputs",
    [
        None,
        [],
        {"samples": {"path": "/workspace/prepared.jsonl", "rows": 5}},
        {"samples": 5},
        {"samples": "public_data/prepared.jsonl"},
        {"samples": "/tmp/prepared.jsonl"},
        {"samples": "/workspace/../prepared.jsonl"},
    ],
)
def test_plan_write_rejects_invalid_output_paths_with_task_and_field(outputs):
    record = {"business_status": "completed", "verified_outputs": outputs}
    field = "verified_outputs" + (".samples" if isinstance(outputs, dict) else "")
    with pytest.raises(ValueError, match=f"task data {field}"):
        validate_plan_write(json.dumps({"runtime": {"tasks": {"data": record}}}))


@pytest.mark.parametrize("layout", ["runtime", "tasks", "task_records"])
def test_plan_write_accepts_pending_and_verified_outputs_without_report(layout):
    records = [
        {"business_status": "pending"},
        {"business_status": "pending", "verified_outputs": {}},
        {
            **local_completion(),
            "evidence_paths": ["/workspace/evidence.json"],
        },
    ]
    for record in records:
        if layout == "runtime":
            document = {"runtime": {"tasks": {"data": record}}}
        elif layout == "tasks":
            document = {"tasks": [{"id": "data", **record}]}
        else:
            document = {"task_records": {"data": record}}
        validate_plan_write(json.dumps(document))


@pytest.mark.parametrize("delivery", ["registering", "registration_failed", "ready"])
def test_independent_analysis_and_execution_use_declared_inputs(delivery, caplog):
    definition = plan_request().plan.model_dump(mode="json")
    first, next_task = definition["tasks"]
    first["outputs"].append({"name": "report", "kind": "report"})
    definition["resources"].append(
        {"id": "base", "name": "Base model", "model_registry_id": "org/base"}
    )
    next_task["inputs"].append({"name": "initial_policy", "resource_id": "base"})
    analysis = {
        **next_task,
        "inputs": [dict(item) for item in next_task["inputs"]],
        "kind": "analysis",
        "id": "diagnosis",
        "outputs": [{"name": "diagnosis", "kind": "report"}],
    }
    definition["tasks"] = [first, analysis, next_task]
    project = ProjectView(
        project_id="project",
        conversation_id="session",
        plan_sequence=1,
        creation_command_id="create",
        plan=ExperimentContext.model_validate(definition),
    )
    data = next(plan_executions(project, [local_completion()])).model_copy(
        update={
            "execution_outputs": {"samples": "/workspace/prepared.jsonl"},
            "delivery_outputs": {"report": "/workspace/report.json"},
            "report_state": delivery,
            "artifacts": ({"artifact_id": "v1"},) if delivery == "ready" else (),
        }
    )
    snapshot = ConversationSnapshot(
        conversation_id="session",
        capabilities=HarnessCapabilities(),
        experiment_executions=(data,),
    )

    def eligible(rows):
        return [t.id for t, _, _ in independent_plan_steps(project, snapshot, rows)]

    assert eligible([]) == ["diagnosis", "baseline"]
    evidence_ready = {
        "id": "diagnosis",
        "stage_id": analysis["stage_id"],
        "business_status": "evidence_ready",
        "evidence_paths": ["/workspace/undeclared.jsonl"],
    }
    steps = list(independent_plan_steps(project, snapshot, [evidence_ready]))
    assert steps[0][0].id == "diagnosis"
    assert steps[0][1] == {
        "dataset": "/workspace/prepared.jsonl",
        "initial_policy": "org/base",
    }
    assert eligible([evidence_ready, {**evidence_ready, "id": "baseline"}]) == [
        "diagnosis"
    ]
    assert eligible([{**evidence_ready, "business_status": "unexpected"}]) == [
        "baseline"
    ]
    assert "task=diagnosis status='unexpected'" in caplog.text
    completed = {
        "id": "diagnosis",
        "stage_id": analysis["stage_id"],
        "business_status": "completed",
    }
    row = {**completed, "attempt": 2, "report_version_id": "v1"}
    steps = list(independent_plan_steps(project, snapshot, [row]))
    diagnosis = steps[0][2]
    assert (
        diagnosis and diagnosis.task_id == "diagnosis" and diagnosis.plan_attempt == 2
    )
    assert diagnosis.state == "queued" and not diagnosis.registered_report_ids
    assert eligible([row, {"id": "baseline", "business_status": "completed"}]) == [
        "diagnosis"
    ]
    assert eligible([{**row, "attempt": 0}]) == ["baseline"]
    issued = diagnosis.model_copy(
        update={
            "state": "succeeded",
            "report_state": "ready",
            "artifacts": ({"artifact_id": "v2"},),
        }
    )
    settled = snapshot.model_copy(update={"experiment_executions": (data, issued)})
    for attempt in (1, 2):
        assert [
            t.id
            for t, _, _ in independent_plan_steps(
                project, settled, [{**row, "attempt": attempt}]
            )
        ] == ["baseline"]
    blocked = {
        "id": "baseline",
        "business_status": "ready_blocked",
        "blocked_by": ["data"],
    }
    assert eligible([blocked]) == (
        ["diagnosis", "baseline"] if delivery == "ready" else ["diagnosis"]
    )
    assert eligible([{**blocked, "blocked_by": ["missing"]}]) == ["diagnosis"]
    assert eligible([{**blocked, "platform_task_id": "existing"}]) == ["diagnosis"]
    assert eligible([{"id": "baseline", "business_status": "blocked"}]) == ["diagnosis"]
    awaiting_context = {
        "id": "baseline",
        "stage_id": "stage",
        "business_status": "pending_execution_context",
    }
    assert eligible([awaiting_context]) == ["diagnosis", "baseline"]
    (pending,) = plan_executions(project, [awaiting_context])
    assert pending.state == "queued"
    invalid = {**awaiting_context, "business_status": "typo"}
    (rejected,) = plan_executions(project, [invalid])
    assert rejected.state == "needs_input"
    assert rejected.waiting_reason == INVALID_PLAN_STATUS
    assert eligible([invalid]) == ["diagnosis"]
    next_task["inputs"][0]["output_name"] = "report"
    project = ProjectView.model_validate({**project.model_dump(), "plan": definition})
    assert eligible([]) == (
        ["diagnosis", "baseline"] if delivery == "ready" else ["diagnosis"]
    )
    snapshot = snapshot.model_copy(
        update={
            "experiment_executions": (
                data,
                data.model_copy(
                    update={
                        "plan_attempt": 2,
                        "state": "failed",
                        "report_state": "not_started",
                    }
                ),
            )
        }
    )
    assert eligible([]) == []
    assert eligible([evidence_ready]) == []


@pytest.mark.parametrize("analysis_first", [True, False])
@pytest.mark.parametrize("completion", ["local", "unverified", "callback", "native"])
def test_resource_analysis_stage_gate_is_independent_of_task_order(
    analysis_first, completion
):
    definition = plan_request().plan.model_dump(mode="json")
    first, following = definition["tasks"]
    analysis = {
        "id": "resource_audit",
        "stage_id": "stage",
        "kind": "analysis",
        "name": "Audit frozen resource",
        "inputs": [{"name": "frozen", "resource_id": "source"}],
        "outputs": [{"name": "audit", "kind": "report"}],
    }
    definition["tasks"] = (
        [analysis, first, following] if analysis_first else [first, analysis, following]
    )
    project = ProjectView(
        project_id="project",
        conversation_id="session",
        plan_sequence=1,
        creation_command_id="create",
        plan=ExperimentContext.model_validate(definition),
    )
    completed = next(plan_executions(project, [local_completion()])).model_copy(
        update={"execution_outputs": {"samples": "/workspace/prepared.jsonl"}}
    )
    if completion != "local":
        completed = completed.with_platform_binding("platform-task", ("platform-task",))
    snapshot = ConversationSnapshot(
        conversation_id="session",
        capabilities=HarnessCapabilities(),
        experiment_executions=(completed,),
        external_tasks=(
            ExternalTaskState(
                task_id="platform-task",
                kind="workflow_run",
                status="succeeded",
                resume_auto_run=True,
                submitted_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:01Z",
            ),
        )
        if completion == "callback"
        else (),
    )
    steps = list(
        independent_plan_steps(
            project,
            snapshot,
            [],
            completed_native_evaluations={completed.run_id}
            if completion == "native"
            else set(),
        )
    )
    if completion == "unverified":
        assert steps == []
    else:
        assert [task.id for task, _, _ in steps] == ["resource_audit", "baseline"]
        assert steps[0][1] == {"frozen": "/workspace/source.jsonl"}
        assert steps[0][2] is not None


def test_pending_consumer_does_not_hold_its_own_producer():
    plan = plan_request().plan.model_dump(mode="json")
    source, consumer = plan["tasks"]
    producer = {**consumer, "id": "prepare", "outputs": [{"name": "features"}]}
    consumer["inputs"] = [
        {"name": "data", "task_id": "prepare", "output_name": "features"}
    ]
    plan["tasks"] = [source, consumer, producer, {**producer, "id": "another"}]
    project = ProjectView(
        project_id="project",
        conversation_id="session",
        plan_sequence=1,
        creation_command_id="create",
        plan=ExperimentContext.model_validate(plan),
    )
    done = local_completion()
    data = next(plan_executions(project, [done])).model_copy(
        update={"execution_outputs": done["verified_outputs"]}
    )
    snapshot = ConversationSnapshot(
        conversation_id="session",
        capabilities=HarnessCapabilities(),
        experiment_executions=(data,),
    )
    expected = (project.plan.tasks[2], {"dataset": "/workspace/prepared.jsonl"})
    assert next_approved_task(project, [done], "data") == expected
    assert list(independent_plan_steps(project, snapshot, [done])) == [
        (*expected, None)
    ]
    pending = PlanExtensionRecord(
        approved=False,
        request_id="update",
        extension_version=1,
        payload_sha256="a" * 64,
        updated_task_ids=("prepare",),
        reason="New scope",
    )
    awaiting = project.model_copy(update={"plan_extensions": (pending,)})
    assert next_approved_task(awaiting, [done], "data") is None
    assert not list(independent_plan_steps(awaiting, snapshot, [done]))
    for status in ("blocked", "submitted", "in_progress", "failed"):
        rows = [done, {"id": "prepare", "business_status": status}]
        assert not list(independent_plan_steps(project, snapshot, rows))
        assert next_approved_task(project, rows, "data") is None

    ready = {
        "id": "prepare",
        "stage_id": "stage",
        "business_status": "completed",
        "verified_outputs": {"features": "/workspace/features.jsonl"},
    }
    prepared = next(plan_executions(project, [ready])).model_copy(
        update={"execution_outputs": ready["verified_outputs"]}
    )
    snapshot = snapshot.model_copy(update={"experiment_executions": (data, prepared)})
    expected = (project.plan.tasks[1], {"data": "/workspace/features.jsonl"})
    assert next_approved_task(project, [done, ready], "prepare") == expected
    assert list(independent_plan_steps(project, snapshot, [done, ready])) == [
        (*expected, None)
    ]


def test_only_consumers_of_the_report_wait_for_its_delivery():
    plan = plan_request().plan.model_dump(mode="json")
    source, consumer = plan["tasks"]
    source["outputs"].append({"name": "summary", "kind": "report"})
    project = ProjectView(
        project_id="project",
        conversation_id="session",
        plan_sequence=1,
        creation_command_id="create",
        plan=ExperimentContext.model_validate(plan),
    )
    done = local_completion()
    assert next_approved_task(project, [done], "data", ready_deliveries=set()) == (
        project.plan.tasks[1],
        {"dataset": "/workspace/prepared.jsonl"},
    )
    consumer["inputs"][0]["output_name"] = "summary"
    project = project.model_copy(
        update={"plan": ExperimentContext.model_validate(plan)}
    )
    done["verified_outputs"]["summary"] = "/workspace/report.json"
    assert next_approved_task(project, [done], "data", ready_deliveries=set()) is None
    assert next_approved_task(project, [done], "data", ready_deliveries={"data"}) == (
        project.plan.tasks[1],
        {"dataset": "/workspace/report.json"},
    )


def test_approved_continuation_requires_proven_local_outputs():
    project = ProjectView(
        project_id="project",
        conversation_id="session",
        plan_sequence=1,
        creation_command_id="create",
        plan=plan_request().plan,
    )
    definition = project.plan.model_dump(mode="json")
    definition["resources"].append(
        {"id": "base", "name": "Base model", "model_registry_id": "org/base"}
    )
    definition["tasks"][1]["inputs"].append(
        {"name": "initial_policy", "resource_id": "base"}
    )
    project = ProjectView.model_validate({**project.model_dump(), "plan": definition})
    done = local_completion()
    ready = next_approved_task(project, [done], "data")
    assert ready is not None and ready[0].id == "baseline"
    assert ready[1] == {
        "dataset": "/workspace/prepared.jsonl",
        "initial_policy": "org/base",
    }
    assert (
        next_approved_task(
            project, [{**done, "verified_outputs": {"other": "x"}}], "data"
        )
        is None
    )
    assert (
        next_approved_task(
            project, [{**done, "platform_task_id": "already-submitted"}], "data"
        )
        is None
    )
    assert (
        next_approved_task(
            project, [done, {"id": "baseline", "business_status": "blocked"}], "data"
        )
        is None
    )


async def test_sandbox_read_recovery_requires_login_and_keeps_failure_out_of_chat(
    preparation_setup, tmp_path
):
    preparations, owner, policy = preparation_setup
    cid = owner.conversation_id
    viewer = RequestContext(user_id=owner.user_id, profile_id="echomind")
    signed_in = RequestContext(
        user_id=owner.user_id, profile_id="echomind", authorization="Bearer fixture"
    )
    refreshed = []

    class SandboxAdapter(FakeAdapter):
        def can_recover_on_read(self, context):
            return bool(context.authorization)

        def refresh_execution_context(self, handle, context):
            refreshed.append((handle.session_id, context.authorization))

    adapter = SandboxAdapter()
    runtime = ConversationRuntime(tmp_path, adapter, preparation_store=preparations)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id=owner.user_id,
                profile_id="echomind",
                workspace_root=str(tmp_path / cid),
                preparation_policy=policy,
                delegated_roles=(DelegatedRole(name="eval"),),
            ),
            signed_in,
        )
        chat = await runtime.echomind_chat.open(cid, {}, signed_in)
        await runtime._release(cid, reason="test")
        store = runtime._store(cid)
        task = "project-start:fixture"
        runtime._queue_task(
            store, cid, task, "project_start", "Inspect", origin_turn_id="turn"
        )
        await runtime.get_snapshot(cid, viewer)
        await runtime._read_store(cid, viewer)
        assert cid not in runtime._active
        await runtime.get_snapshot(cid, signed_in)
        await wait_for(
            lambda: cid in runtime._active and runtime._active[cid].ready.is_set()
        )
        await runtime.get_snapshot(cid, signed_in)
        assert (cid, "Bearer fixture") in refreshed
        for seq in range(2):
            event, _ = store.append(
                ProductEvent(
                    conversation_id=cid,
                    task_id=task,
                    run_id="run",
                    type="operation.failed",
                    payload={
                        "operation_id": f"term-{seq}",
                        "name": "terminal",
                        "error_code": "sandbox_authorization_required",
                    },
                )
            )
            runtime._publish(event)
        notices = [
            m
            for m in runtime._store(chat.conversation_id).load_snapshot().timeline
            if isinstance(m, TimelineMessage) and m.execution_notice
        ]
        assert not notices
    finally:
        await runtime.close()


@pytest.fixture
async def started_echomind_project(preparation_setup, tmp_path):
    preparations, owner, old_policy = preparation_setup
    owner = owner.model_copy(
        update={"profile_id": "echomind", "conversation_id": "recover-plan"}
    )
    preparations.initialize(owner)
    policy = old_policy.model_copy(
        update={
            "allowed_roles": (),
            "workflow_nodes": tuple(
                node.model_copy(update={"roles": ()})
                for node in old_policy.workflow_nodes
            ),
        }
    )
    cid = owner.conversation_id
    context = RequestContext(
        user_id=owner.user_id,
        profile_id=owner.profile_id,
        x_cluster="test",
        cookie="auth_token=test",
    )
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter, preparation_store=preparations)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id=context.user_id,
                profile_id=context.profile_id,
                workspace_root=str(tmp_path / cid),
                preparation_policy=policy,
                command_allowlist=("create_project", "enqueue_task"),
            ),
            context,
        )
        runtime._queue_task(
            runtime._store(cid),
            cid,
            "initial",
            "requirement",
            "Initial plan",
            origin_turn_id="original",
        )
        runtime._mark_task_dispatched(runtime._store(cid), cid, "initial")
        runtime._store(cid).append(
            ProductEvent(
                conversation_id=cid,
                type="status.changed",
                task_id="initial",
                run_id="initial-run",
                payload={"status": "idle"},
            )
        )
        plan = Preparations(preparations).set_plan(owner, plan_request(), policy, 0)
        receipt = await runtime.submit_command(
            cid,
            CreateProjectCommand(
                command_id="create",
                expected_preparation_revision=plan.revision,
            ),
            context,
        )
        await wait_for(lambda: bool(adapter.external_task_notifications))
        first = adapter.external_task_notifications[0][1]
        assert first.kind == "project_start"
        assert first.stage_kind == "measure"
        started = HarnessEvent(
            session_id=cid,
            type="status.changed",
            run_id="first-run",
            task_id=first.task_id,
            payload={"status": "running"},
        )
        adapter.queues[cid].put_nowait(started)
        store = runtime._store(cid)
        await wait_for(lambda: store.load_snapshot().status == "running")
        yield (
            runtime,
            adapter,
            store,
            context,
            first.task_id,
            receipt.response["project_id"],
        )
    finally:
        await runtime.close()


async def test_local_project_continuation_precedes_a_later_requirement(
    started_echomind_project, tmp_path
):
    runtime, adapter, store, _, first_id, project_id = started_echomind_project
    cid = store.load_snapshot().conversation_id
    runtime._queue_task(
        store, cid, "requirement:later", "requirement", "Inspect something new"
    )
    (tmp_path / cid / PLAN_PATH).write_text(json.dumps({"tasks": [local_completion()]}))
    adapter.queues[cid].put_nowait(
        HarnessEvent(
            session_id=cid,
            type="run.finished",
            run_id="first-run",
            task_id=first_id,
            payload={"status": "idle"},
        )
    )
    await wait_for(lambda: len(adapter.external_task_notifications) >= 2)
    continuation = adapter.external_task_notifications[1][1]
    assert continuation.task_id == f"project-continue:{project_id}:baseline"
    assert continuation.stage_kind == "measure"
    assert "/workspace/prepared.jsonl" in continuation.hidden_text
    assert adapter.external_task_notifications[1][1].kind == "project_continue"
    await wait_for(lambda: len(adapter.external_task_notifications) >= 3)
    assert adapter.external_task_notifications[2][1].task_id == "requirement:later"


async def test_authenticated_read_recovers_a_missed_wrapped_plan_continuation(
    started_echomind_project, tmp_path
):
    runtime, adapter, store, context, first_id, project_id = started_echomind_project
    cid = store.load_snapshot().conversation_id
    # Older versions wrote the final status without projecting this layout.
    store.append(
        ProductEvent(
            conversation_id=cid,
            run_id="first-run",
            task_id=first_id,
            type="status.changed",
            payload={"status": "idle"},
        )
    )
    (tmp_path / cid / PLAN_PATH).write_text(
        json.dumps(
            {
                "plan": {
                    "tasks": [
                        {
                            "id": "data",
                            "stage_id": "stage",
                            "outputs": [{"name": "samples"}],
                        }
                    ]
                },
                "task_states": {
                    "data": {
                        "business_status": "completed",
                        "verified_outputs": ["/workspace/samples.jsonl"],
                    }
                },
            }
        )
    )
    for _ in range(2):
        await runtime.get_snapshot(cid, context)
        await wait_for(lambda: not runtime._read_recoveries)
    continuations = [
        n
        for _, n, _ in adapter.external_task_notifications
        if n.kind == "project_continue"
    ]
    assert len(continuations) == 1
    assert continuations[0].task_id == f"project-continue:{project_id}:baseline"
    assert "/workspace/samples.jsonl" in continuations[0].hidden_text


async def test_delivered_report_advances_after_turn_ends_without_a_next_attempt(
    started_echomind_project, tmp_path
):
    runtime, adapter, store, context, first_id, project_id = started_echomind_project
    snapshot = store.load_snapshot()
    cid = snapshot.conversation_id
    assert not any(
        run.task_id == "baseline" for run in snapshot.experiment_executions or ()
    )
    (tmp_path / cid / PLAN_PATH).write_text(json.dumps({"tasks": [local_completion()]}))
    store.append(
        ProductEvent(
            conversation_id=cid,
            type="status.changed",
            run_id="first-run",
            task_id=first_id,
            payload={"status": "idle"},
        )
    )
    saved = store.load_snapshot().experiment_executions
    assert saved
    runtime._record_execution(
        store,
        saved[0].model_copy(
            update={
                "state": "succeeded",
                "report_state": "ready",
                "delivery_outputs": local_completion()["verified_outputs"],
                "artifacts": ({"artifact_id": "report-version"},),
            }
        ),
    )
    for _ in range(2):
        await runtime._recover_saved_project_step(store, store.load_snapshot(), context)
    continuations = [
        note
        for _, note, _ in adapter.external_task_notifications
        if note.kind == "project_continue"
    ]
    assert [note.task_id for note in continuations] == [
        f"project-continue:{project_id}:baseline"
    ]
    assert continuations[0].correlation and continuations[0].correlation.execution
    assert continuations[0].correlation.execution.task_id == "baseline"


async def test_saved_successful_callback_projects_its_output_before_dispatch(
    started_echomind_project, tmp_path
):
    runtime, adapter, store, context, _, project_id = started_echomind_project
    cid = store.load_snapshot().conversation_id
    run = store.load_snapshot().experiment_executions[0]
    runtime._record_execution(
        store, run.model_copy(update={"platform_task_id": "1293", "state": "preparing"})
    )
    store.append(
        ProductEvent(
            conversation_id=cid,
            type="status.changed",
            run_id="first-run",
            task_id=f"project-start:{project_id}",
            payload={"status": "idle"},
        )
    )
    receipt = ExternalTaskState(
        task_id="1293",
        kind="workflow_run",
        status="pending",
        submitted_at="2026-11-23T00:00:00Z",
        updated_at="2026-11-23T00:01:00Z",
    )
    for status in ("pending", "succeeded"):
        store.append(
            ProductEvent(
                conversation_id=cid,
                type="external_task.submitted"
                if status == "pending"
                else "external_task.completed",
                payload={**receipt.model_dump(mode="json"), "status": status},
            )
        )
    for status in ("running", "idle"):
        store.append(
            ProductEvent(
                conversation_id=cid,
                type="status.changed",
                task_id="1293",
                run_id="callback-run",
                payload={"status": status},
            )
        )
    plan_path = tmp_path / cid / PLAN_PATH
    row = {**local_completion(), "actual_platform_task_id": "1293"}
    plan_path.write_text(
        json.dumps({"tasks": [{**row, "business_status": "in_progress"}]})
    )
    await runtime.get_snapshot(cid, context)
    await wait_for(lambda: not runtime._read_recoveries)
    assert not any(
        n.kind == "project_continue" for _, n, _ in adapter.external_task_notifications
    )
    # The plan file has now caught up to the successful external callback.
    plan_path.write_text(json.dumps({"tasks": [row]}))
    run_seq, retry_after = runtime._plan_recovery_checks[cid]
    assert retry_after < float("inf")
    runtime._plan_recovery_checks[cid] = (run_seq, 0)
    for _ in range(2):
        await runtime.get_snapshot(cid, context)
        await wait_for(lambda: not runtime._read_recoveries)
    assert [
        n.task_id
        for _, n, _ in adapter.external_task_notifications
        if n.kind == "project_continue"
    ] == [f"project-continue:{project_id}:baseline"]


async def test_successful_bound_platform_callback_continues_only_with_verified_output(
    started_echomind_project,
):
    runtime, adapter, store, context, _, project_id = started_echomind_project
    cid = store.load_snapshot().conversation_id
    project = await runtime.get_project(cid, context)
    assert project
    active = runtime._active[cid]
    row = {**local_completion(), "actual_platform_task_id": "1290"}
    registered = (
        store.load_snapshot()
        .experiment_executions[0]
        .model_copy(update={"platform_task_id": "1290", "state": "succeeded"})
    )
    runtime._record_execution(store, registered)
    for status in ("pending", "succeeded"):
        store.append(
            ProductEvent(
                conversation_id=cid,
                type="external_task.submitted"
                if status == "pending"
                else "external_task.completed",
                payload=ExternalTaskState(
                    task_id="1290",
                    submitted_at="2026-11-23T00:00:00Z",
                    updated_at="2026-11-23T00:01:00Z",
                    kind="data_preparation",
                    status=status,
                    run_id="platform-pipeline-id",
                ).model_dump(mode="json"),
            )
        )
        store.append(
            ProductEvent(
                conversation_id=cid,
                type="status.changed",
                run_id="callback-run",
                task_id="1290",
                payload={"status": "running"},
            )
        )
        await runtime._continue_approved_project(
            active,
            store,
            "callback-run",
            "1290",
            [{**row, "actual_platform_task_id": "different"}],
        )
        assert not store.load_snapshot().experiment_queue
        await runtime._continue_approved_project(
            active, store, "callback-run", "1290", [row]
        )
        queued = list(store.load_snapshot().experiment_queue or ())
        if status == "pending":
            assert not queued
        else:
            assert [q["task_id"] for q in queued] == [
                f"project-continue:{project_id}:baseline"
            ]
            assert (
                queued[0]["origin_turn_id"]
                == store.load_snapshot().task_origins[f"project-start:{project_id}"]
            )


async def test_adapter_queued_receipt_keeps_oldest_requirement_at_head(tmp_path):
    class Adapter(FakeAdapter):
        ready_to_start = False

        async def notify_external_task(
            self, handle, notification, context
        ) -> JsonObject:
            await super().notify_external_task(handle, notification, context)
            return {"accepted": True, "queued": not self.ready_to_start}

    adapter = Adapter()
    runtime = ConversationRuntime(tmp_path, adapter)
    cid = "queue-order"
    context = RequestContext(user_id="owner")
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid, user_id="owner", workspace_root=str(tmp_path / cid)
            ),
            context,
        )
        store = runtime._store(cid)
        active = runtime._active[cid]
        for task in ("older", "newer"):
            runtime._queue_task(store, cid, task, "requirement", task)
        await runtime._dispatch_queued_tasks(active, store)
        await runtime._dispatch_queued_tasks(active, store)
        assert [n.task_id for _, n, _ in adapter.external_task_notifications] == [
            "older",
            "older",
        ]
        assert [
            item["task_id"] for item in store.load_snapshot().experiment_queue or ()
        ] == ["older", "newer"]
        adapter.ready_to_start = True
        await runtime._dispatch_queued_tasks(active, store)
        assert [
            item["task_id"] for item in store.load_snapshot().experiment_queue or ()
        ] == ["newer"]
    finally:
        await runtime.close()


async def test_chat_accepts_messages_durably_and_starts_one_at_a_time(tmp_path):
    cid = "echomind-chat-order"
    context = RequestContext(user_id="owner", profile_id=CHAT_PROFILE)
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id="owner",
                profile_id=CHAT_PROFILE,
                workspace_root=str(tmp_path / cid),
                command_allowlist=("user_message",),
            ),
            context,
        )
        store = runtime._store(cid)
        store.append(
            ProductEvent(
                conversation_id=cid,
                type="execution.policy.updated",
                payload={"automatic_turns_suspended": True},
            )
        )
        for request in ("A", "B", "C"):
            receipt = await runtime.submit_command(
                cid,
                UserMessageCommand(
                    command_id=request, content=(TextContent(text=request),)
                ),
                context,
            )
            assert receipt.response["queued"]
        store = runtime._store(cid)
        assert [cmd.command_id for _, cmd, _ in adapter.sent] == ["A"]
        assert not store.load_snapshot().automatic_turns_suspended
        assert [
            item["task_id"] for item in store.load_snapshot().experiment_queue or ()
        ] == [
            "chat-message:A",
            "chat-message:B",
            "chat-message:C",
        ]
        for index, request in enumerate(("A", "B", "C"), 1):
            await wait_for(lambda: len(adapter.sent) == index)
            adapter.emit(
                cid,
                "status.changed",
                {"status": "running"},
                event_id=f"{request}:start",
                run_id=request,
            )
            adapter.emit(
                cid,
                "message.started",
                {
                    "role": "user",
                    "command_id": request,
                    "message_id": f"message:{request}",
                },
                event_id=f"{request}:message",
                run_id=request,
            )
            await wait_for(
                lambda: all(
                    item["task_id"] != f"chat-message:{request}"
                    for item in store.load_snapshot().experiment_queue or ()
                )
            )
            assert len(adapter.sent) == index
            adapter.emit(
                cid,
                "run.finished",
                {"status": "idle"},
                event_id=f"{request}:done",
                run_id=request,
            )
        assert [cmd.command_id for _, cmd, _ in adapter.sent] == ["A", "B", "C"]
    finally:
        await runtime.close()


async def test_chat_recovery_uses_recorded_user_message_as_dispatch_ack(tmp_path):
    cid = "echomind-chat-recovery"
    context = RequestContext(user_id="owner", profile_id=CHAT_PROFILE)
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id="owner",
                profile_id=CHAT_PROFILE,
                workspace_root=str(tmp_path / cid),
                command_allowlist=("user_message",),
            ),
            context,
        )
        for request in ("A", "B"):
            await runtime.submit_command(
                cid,
                UserMessageCommand(
                    command_id=request, content=(TextContent(text=request),)
                ),
                context,
            )
        store = runtime._store(cid)
        store.append(
            ProductEvent(
                conversation_id=cid,
                type="message.completed",
                run_id="A",
                turn_id="A",
                payload={
                    "role": "user",
                    "message_id": "message:A",
                    "command_id": "A",
                    "content": [{"type": "text", "text": "A"}],
                },
            )
        )
    finally:
        await runtime.close()

    restored_adapter = FakeAdapter()
    restored = ConversationRuntime(tmp_path, restored_adapter)
    try:
        await restored.get_snapshot(cid, context)
        await wait_for(lambda: bool(restored_adapter.sent))
        assert [cmd.command_id for _, cmd, _ in restored_adapter.sent] == ["B"]
        assert [
            item["task_id"] for item in store.load_snapshot().experiment_queue or ()
        ] == ["chat-message:B"]
    finally:
        await restored.close()


async def test_unacknowledged_platform_callback_is_retried_before_new_requirement(
    tmp_path,
):
    class Adapter(FakeAdapter):
        available = False

        async def notify_external_task(
            self, handle, notification, context
        ) -> JsonObject:
            await super().notify_external_task(handle, notification, context)
            return {"accepted": self.available}

    adapter = Adapter()
    runtime = ConversationRuntime(tmp_path, adapter)
    cid = "callback-order"
    context = RequestContext(user_id="owner")
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid, user_id="owner", workspace_root=str(tmp_path / cid)
            ),
            context,
        )
        store = runtime._store(cid)
        task = ExternalTaskState(
            task_id="platform-result",
            kind="workflow_run",
            status="succeeded",
            submitted_at="2026-11-23T00:00:00Z",
            updated_at="2026-11-23T00:00:01Z",
            resume_pending=True,
            resume_auto_run=True,
        )
        store.append(
            ProductEvent(
                conversation_id=cid,
                type="external_task.submitted",
                payload=task.model_copy(
                    update={"status": "pending", "resume_pending": False}
                ).model_dump(mode="json"),
            )
        )
        store.append(
            ProductEvent(
                conversation_id=cid,
                type="external_task.completed",
                payload=task.model_dump(mode="json"),
            )
        )
        runtime._queue_task(store, cid, "newer", "requirement", "Run later")
        active = runtime._active[cid]
        await runtime._resume_notifications(active, store)
        assert [n.task_id for _, n, _ in adapter.external_task_notifications] == [
            "platform-result"
        ]
        adapter.available = True
        await runtime._resume_notifications(active, store)
        assert [n.task_id for _, n, _ in adapter.external_task_notifications] == [
            "platform-result",
            "platform-result",
            "newer",
        ]
    finally:
        await runtime.close()


async def test_manager_execution_never_writes_chat_or_replays_old_notices(
    preparation_setup, tmp_path
):
    preparations, owner, policy = preparation_setup
    cid = owner.conversation_id
    context = RequestContext(user_id=owner.user_id, profile_id="echomind")
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter, preparation_store=preparations)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id=context.user_id,
                profile_id=context.profile_id,
                workspace_root=str(tmp_path / cid),
                preparation_policy=policy,
                delegated_roles=(DelegatedRole(name="eval"),),
            ),
            context,
        )
        chat = await runtime.echomind_chat.open(cid, {}, context)
        manager = runtime._store(cid)
        chat_store = runtime._store(chat.conversation_id)
        task = "requirement:chat:live"
        run = "analysis"
        runtime._queue_task(
            manager, cid, task, "requirement", "Inspect", origin_turn_id="user-turn"
        )
        evidence = "  ## 交付物\n[HTML](https://example.org/report?signature=abc)\n\n```json\n{}\n```\n"
        blocks: list = [
            {"type": "text", "text": evidence},
            {"type": "image_url", "url": "https://example.org/figure.png"},
        ]

        def publish(kind: ProductEventType, payload: JsonObject):
            event, _ = manager.append(
                ProductEvent(
                    conversation_id=cid,
                    type=kind,
                    run_id=run,
                    task_id=task,
                    payload=payload,
                )
            )
            runtime._publish(event)
            runtime._publish(event)

        publish("status.changed", {"status": "running"})
        source = "echomind-update:analysis:milestone"
        publish("message.delta", {"message_id": "draft", "text": "internal only"})
        for fragment in ("  ## ", "交付物"):
            publish(
                "message.delta",
                {"message_id": source, "text": fragment, "public_delta": fragment},
            )
        publish(
            "message.completed",
            {"message_id": source, "role": "assistant", "content": blocks},
        )
        publish("status.changed", {"status": "idle"})
        chat_store.append(
            ProductEvent(
                conversation_id=chat.conversation_id,
                type="message.completed",
                payload={
                    "message_id": "legacy",
                    "role": "assistant",
                    "content": blocks,
                    "execution_notice": {
                        "origin_turn_id": "user-turn",
                        "public_copy": True,
                    },
                },
            )
        )
        for message_id, notice in (
            ("report-delivery:v1", {"action": "report", "public_copy": True}),
            ("chat-reply", None),
        ):
            chat_store.append(
                ProductEvent(
                    conversation_id=chat.conversation_id,
                    event_id=f"execution-notice:{message_id}"
                    if notice
                    else "chat-reply",
                    type="message.completed",
                    payload={
                        "message_id": message_id,
                        "role": "assistant",
                        "content": blocks,
                        **({"execution_notice": notice} if notice else {}),
                    },
                )
            )
        chat_events = chat_store.replay()
        for snapshot in (
            await runtime.echomind_chat.snapshot(cid, context),
            await runtime.echomind_chat.open(cid, {}, context),
        ):
            assert snapshot
            assert [
                m.item_id for m in snapshot.timeline if isinstance(m, TimelineMessage)
            ] == ["chat-reply"]
        assert chat_store.replay() == chat_events
        for event in chat_events:
            if event.payload.get("execution_notice"):
                replay = visible_chat_event(event)
                assert replay.seq == event.seq
                assert replay.type == "chat.notification.skipped" and not replay.payload
        assert visible_chat_event(chat_events[-1]) == chat_events[-1]
    finally:
        await runtime.close()


def test_chat_model_keeps_own_receipts_and_excludes_historical_main_results():
    rows = []

    def message(role, turn, text, *, run=None, notice=None, identity=None):
        seq = len(rows) + 1
        rows.append(
            dict(
                kind="message",
                item_id=identity or str(seq),
                turn_id=turn,
                run_id=run or turn,
                role=role,
                content=[{"type": "text", "text": text}],
                started_seq=seq,
                completed_seq=seq,
                status="completed",
                execution_notice=notice,
            )
        )

    message("user", "a", "Inspect A")
    rows.append(
        dict(
            kind="operation",
            item_id="queue",
            turn_id="a",
            started_seq=2,
            completed_seq=2,
            name="queue_echomind_requirement",
            category="tool",
            status="completed",
        )
    )
    message("assistant", "a", "Queue receipt")
    message("user", "b", "Explain B")
    message("assistant", "b", "Answer B")
    message(
        "assistant",
        None,
        "Old A",
        run="old",
        notice={"origin_turn_id": "a"},
        identity="execution-notice:" + sha256(b"round:old").hexdigest(),
    )
    message(
        "assistant",
        None,
        "A result",
        notice={"origin_turn_id": "a", "has_result": True},
    )
    message(
        "assistant",
        None,
        "Status only",
        notice={"origin_turn_id": "a", "has_result": False},
    )
    message("assistant", None, "Orphan", notice={"has_result": True})
    message("user", "c", "Current question")
    message("assistant", "c", "Current intermediate step")
    snapshot = ConversationSnapshot.model_validate(
        {"conversation_id": "chat", "capabilities": {}, "timeline": rows}
    )
    assert completed_chat_turns(snapshot, "c") == [
        {"question": "Inspect A", "answer": "Queue receipt"},
        {"question": "Explain B", "answer": "Answer B"},
    ]


def test_chat_handoff_uses_only_completed_public_preparation_answers():
    rows = [
        ("user", "u1", "a", "Remember Cedar", None, None),
        ("assistant", "a1", "a", "private draft", "Cedar", None),
        ("user", "u2", "b", "Another question", None, None),
        ("assistant", "a2", "b", "internal execution output", None, None),
        ("assistant", "a3", "a", "task details", "background result", "task"),
    ]
    snapshot = ConversationSnapshot.model_validate(
        {
            "conversation_id": "manager",
            "capabilities": {},
            "timeline": [
                dict(
                    kind="message",
                    role=role,
                    item_id=item,
                    turn_id=turn,
                    started_seq=seq,
                    status="completed",
                    content=[dict(type="text", text=text)],
                    preparation_reply=reply,
                    task_id=task,
                )
                for seq, (role, item, turn, text, reply, task) in enumerate(rows, 1)
            ],
        }
    )
    assert completed_chat_turns(snapshot, "new", preparation=True) == [
        {"question": "Remember Cedar", "answer": "Cedar"}
    ]
    assert completed_chat_turns(snapshot, "new", preparation=True, budget=1) == []


@pytest.mark.parametrize("prepared_in_chat", [False, True])
async def test_pending_retry_survives_reprojection_and_dispatches_its_own_attempt(
    prepared_in_chat,
    tmp_path,
    preparation_setup,
    monkeypatch,
):
    from unittest.mock import AsyncMock

    from pyromind_runtime.domain.preparation import PreparationPolicy

    preparations, owner, _ = preparation_setup
    cid = owner.conversation_id
    context = RequestContext(user_id=owner.user_id, profile_id=owner.profile_id)
    project = ProjectView(
        project_id="p",
        conversation_id=cid,
        plan_sequence=1,
        creation_command_id="create",
        plan=plan_request().plan,
    )
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter, preparation_store=preparations)
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    monkeypatch.setattr(runtime, "_schedule_notification_retry", lambda *_: None)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(tmp_path / cid),
                preparation_policy=PreparationPolicy.model_validate(
                    {"workflow_nodes": [{"id": "stage", "name": "stage"}]}
                ),
            ),
            context,
        )
        active = runtime._active[cid]
        store = runtime._store(cid)
        row = {
            "id": "data",
            "stage_id": "stage",
            "attempt": 1,
            "business_status": "failed",
        }
        (first,) = plan_executions(project, [row])
        old = first.model_copy(
            update={"platform_task_id": "old-job", "state": "preparing"}
        )
        runtime._record_execution(store, old)
        store.append(
            ProductEvent(
                conversation_id=cid,
                type="external_task.submitted",
                payload={
                    "task_id": "old-job",
                    "kind": "workflow_run",
                    "status": "running",
                    "submitted_at": "2026-11-30T00:00:00Z",
                    "updated_at": "2026-11-30T00:00:01Z",
                },
            )
        )
        plan = tmp_path / cid / PLAN_PATH
        plan.parent.mkdir(parents=True, exist_ok=True)

        def request_retry(attempt: int) -> None:
            pending = {**row, "attempt": attempt, "business_status": "pending"}
            plan.write_text(json.dumps({"tasks": [pending]}))

        store.append(
            ProductEvent(
                conversation_id=cid,
                type="external_task.completed",
                payload={
                    "task_id": "old-job",
                    "kind": "workflow_run",
                    "status": "failed",
                },
            )
        )
        if prepared_in_chat:
            preparing = {**row, "attempt": 2, "business_status": "in_progress"}
            plan.write_text(json.dumps({"tasks": [preparing]}))
            await runtime._capture_plan_progress(active, store)
            current = runtime._plan_attempt(store.load_snapshot(), project, "data")
            assert current and current.state == "preparing"
        request_retry(2)
        for _ in range(2):
            rows = await runtime._capture_plan_progress(active, store)
            assert rows
            runtime._advance_independent_steps(active, store, project, rows)
        snapshot = store.load_snapshot()
        assert snapshot.experiment_executions
        assert [
            (r.plan_attempt, r.platform_task_id) for r in snapshot.experiment_executions
        ] == [(1, "old-job"), (2, None)]
        assert [q["task_id"] for q in snapshot.experiment_queue or ()] == [
            "project-continue:2:p:data"
        ]
        await runtime._dispatch_queued_tasks(active, store)
        notification = adapter.external_task_notifications[-1][1]
        assert notification.correlation and notification.correlation.execution
        assert notification.correlation.execution.task_id == "data"
        assert notification.correlation.execution.attempt == 2
        await runtime._capture_plan_progress(active, store)
        latest = runtime._plan_attempt(store.load_snapshot(), project, "data")
        assert latest and latest.plan_attempt == 2
    finally:
        await runtime.close()
