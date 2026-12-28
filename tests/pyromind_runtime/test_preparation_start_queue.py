import asyncio
from dataclasses import replace

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.domain.commands import CreateProjectCommand
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_plans import PlanConflictError
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    PreparationBaseline,
    SetIterationPlan,
)
from pyromind_runtime.ports.harness import DelegatedRole, SessionSpec

from .fake_adapter import FakeAdapter
from .test_frozen_checkpoint_plan import frozen_plan as frozen_plan
from .test_initial_sft_eval import sft_request as sft_request
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)


@pytest.fixture
async def queued_preparation(preparation_setup, ready_request, tmp_path):
    preparation, owner, policy = preparation_setup
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test"
    )
    root = tmp_path / "conversations"
    runtime = ConversationRuntime(root, FakeAdapter(), preparation_store=preparation)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=owner.conversation_id,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(root),
                preparation_policy=policy,
                tool_allowlist=(
                    "set_preparation_plan",
                    "platform_agent",
                ),
                development_tool_allowlist=("read", "ask_user"),
                command_allowlist=("create_project",),
                delegated_roles=(DelegatedRole(name="eval"),),
            ),
            context,
        )
        before = preparation.get(owner)
        baseline = PreparationBaseline(
            run_id="baseline-1",
            task_id="2297",
            output_dir="/workspace/init/baseline-1",
            status="completed",
            purpose="training_plan",
            cluster="test",
            request=BaselineInputs(
                source_path="/workspace/eval.jsonl",
                dataset_path="/workspace/eval.jsonl",
                dataset_sha256="a" * 64,
                model_path="/workspace/models/base",
                task_prompt="Evaluate the confirmed sample",
                dataset_mapping={"user_prompt_field": "prompt"},
            ),
        )
        state = preparation.save(
            owner, before.model_copy(update={"baseline": baseline}), before.revision
        )
        store = runtime._store(owner.conversation_id)
        store.append(
            ProductEvent(
                conversation_id=owner.conversation_id,
                type="status.changed",
                run_id="baseline-callback",
                payload={"status": "running"},
            )
        )
        runtime._queue_task(
            store,
            owner.conversation_id,
            "preparation-evidence:baseline-1",
            "preparation_evidence",
            "The verified baseline is available.",
        )
        request = ready_request.model_copy(
            update={
                "baseline_run_id": baseline.run_id,
                "training_method": "sft",
                "route_evidence": "Use the completed baseline to prepare the Dataset.",
            }
        )
        yield (
            runtime,
            preparation,
            owner,
            replace(context, preparation_revision=state.revision),
            request,
        )
    finally:
        await runtime.close()


def test_sft_iteration_binds_one_fresh_init_without_renumbering(
    frozen_plan, sft_request, ready_request
):
    store, owner, policy = frozen_plan
    service = Preparations(store)
    first = service.set_plan(
        owner,
        sft_request.model_copy(update={"reward_approval_id": None}),
        policy,
        store.get(owner).revision,
        training_verifier=lambda _: {},
        require_checkpoint_eval=True,
    )
    original = store.activate(owner, first.revision, "first", cluster="test")
    assert original.sft_init_task_id is None
    body = ready_request.model_dump(mode="json")
    body["training_method"] = "sft"
    body["plan"]["stages"][0]["kind"] = "init"
    body["plan"]["tasks"][0]["kind"] = "bench"
    body["entry_task_id"] = body["plan"]["tasks"][0]["id"] = "rerun"
    with pytest.raises(ValueError, match="fixed validation dataset"):
        service.set_iteration_plan(
            owner, SetIterationPlan.model_validate(body), policy, first.revision
        )
    body["plan"]["resources"][0]["storage_path"] = "/workspace/test.jsonl"
    draft = service.set_iteration_plan(
        owner, SetIterationPlan.model_validate(body), policy, first.revision
    )
    assert store.project(owner).sft_init_task_id is None
    project = store.activate(owner, draft.revision, "second", cluster="test")
    assert project.sft_init_task_id == "rerun"
    assert project.baseline == original.baseline
    active = store.get(owner)
    stale_draft = active.model_copy(
        update={"phase": "ready", "plan_history": active.archive_active_plan()}
    )
    fresh = project.baseline.model_copy(
        update={
            "run_id": "baseline-2",
            "scoring": None,
            "purpose": "training_plan",
            "task_id": "2298",
            "output_dir": "/workspace/init/baseline-2",
            "predictions_sha256": "b" * 64,
            "evaluation_config_sha256": "c" * 64,
            "sample_ids": ("one",),
        }
    )
    with pytest.raises(PlanConflictError):
        store.save_sft_init(owner, original, fresh)
    with pytest.raises(ValueError, match="fresh"):
        store.save_sft_init(
            owner,
            project,
            fresh.model_copy(update={"run_id": original.baseline.run_id}),
        )
    store.save_sft_init(owner, project, fresh)
    store.save_sft_init(owner, project, fresh)
    with pytest.raises(PlanConflictError, match="baseline changed"):
        store.save_iteration(owner, stale_draft, active.revision)
    with pytest.raises(PlanConflictError):
        store.save_sft_init(
            owner, project, fresh.model_copy(update={"task_id": "2299"})
        )
    saved = store.project(owner)
    assert saved.sft_init_task_id is None
    assert saved.baseline == fresh
    assert saved.plan_history[-1].baseline == original.baseline
    assert saved.plan == project.plan
    assert saved.plan_sequence == store.get(owner).revision == draft.revision
    body["baseline_run_id"] = fresh.run_id
    body["entry_task_id"] = body["plan"]["tasks"][0]["id"] = "rerun_again"
    draft = service.set_iteration_plan(
        owner, SetIterationPlan.model_validate(body), policy, saved.plan_sequence
    )
    third = store.activate(owner, draft.revision, "third", cluster="test")
    assert third.sft_init_task_id == "rerun_again"
    assert third.baseline == third.plan_history[-1].baseline == fresh
    assert third.plan_history[-2].baseline == original.baseline


@pytest.mark.parametrize("from_baseline_callback", [True, False])
async def test_new_init_defers_evidence_unless_its_callback_already_handled_it(
    queued_preparation, from_baseline_callback
):
    runtime, _, owner, context, _ = queued_preparation
    scope = owner.conversation_id
    store = runtime._store(scope)
    active = runtime._active[scope]
    assert isinstance(active.adapter, FakeAdapter)
    runtime.register_external_task(
        scope,
        {
            "task_id": "new-init",
            "kind": "data_preparation",
            "run_id": "callback:2297:succeeded:turn"
            if from_baseline_callback
            else "user",
            "status": "running",
            "correlation": {
                "conversation_id": scope,
                "cluster": context.x_cluster,
                "task_kind": "evaluation",
            },
        },
    )
    store.append(
        ProductEvent(
            conversation_id=scope,
            type="status.changed",
            run_id="baseline-callback",
            payload={"status": "idle"},
        )
    )
    await runtime._resume_notifications(active, store)
    assert not active.adapter.external_task_notifications
    assert bool(store.load_snapshot().experiment_queue) is not from_baseline_callback
    await runtime.deliver_external_task_status(
        scope, task_id="new-init", status="Succeeded"
    )
    await runtime._resume_notifications(active, store)
    expected = ["new-init"]
    if not from_baseline_callback:
        expected.append("preparation-evidence:baseline-1")
    assert [
        n.task_id for _, n, _ in active.adapter.external_task_notifications
    ] == expected


async def test_adopted_baseline_notification_is_consumed_after_plan_saved(
    queued_preparation,
):
    runtime, preparation, owner, context, request = queued_preparation
    result = await runtime.preparation_call(
        owner.conversation_id,
        "set_preparation_plan",
        request.model_dump(mode="json"),
        context,
    )
    store = runtime._store(owner.conversation_id)
    events = store.replay()
    assert (
        len(
            [
                event
                for event in events
                if event.type == "task.dispatched"
                and event.payload.get("task_id") == "preparation-evidence:baseline-1"
            ]
        )
        == 1
    )
    assert not any(
        item.get("kind") == "preparation_evidence"
        for item in store.load_snapshot().experiment_queue or ()
    )
    assert result["phase"] == "ready"
    assert result["revision"] == context.preparation_revision + 1
    assert result["approval_required"] is True
    assert preparation.get(owner).plan is not None
    assert preparation.project(owner) is None
    assert not any(
        e.type == "task.queued" and e.payload.get("kind") == "project_start"
        for e in events
    )
    assert store.permits_tool("set_preparation_plan")
    assert not store.permits_tool("ask_user")
    assert not store.permits_tool("write")


async def test_plan_tool_returns_while_notification_dispatch_holds_lock(
    queued_preparation,
):
    runtime, preparation, owner, context, request = queued_preparation
    active = runtime._active[owner.conversation_id]
    async with active.notification_resume_lock:
        result = await asyncio.wait_for(
            runtime.preparation_call(
                owner.conversation_id,
                "set_preparation_plan",
                request.model_dump(mode="json"),
                context,
            ),
            timeout=2,
        )
    assert result["phase"] == "ready"
    assert result["approval_required"] is True
    assert preparation.project(owner) is None
    assert not runtime._store(owner.conversation_id).load_snapshot().experiment_queue


@pytest.mark.parametrize("kind", ["requirement", "chat_message", "unknown_internal"])
async def test_pending_work_preserves_saved_plan_and_blocks_execution(
    queued_preparation, kind
):
    runtime, preparation, owner, context, request = queued_preparation
    store = runtime._store(owner.conversation_id)
    store.append(
        ProductEvent(
            conversation_id=owner.conversation_id,
            type="status.changed",
            run_id="baseline-callback",
            payload={"status": "finished"},
        )
    )
    runtime._queue_task(
        store, owner.conversation_id, "pending-user-work", kind, "Review"
    )
    result = await runtime.preparation_call(
        owner.conversation_id,
        "set_preparation_plan",
        request.model_dump(mode="json"),
        context,
    )
    assert result["phase"] == "ready" and result["approval_required"] is True
    assert "Plan saved" in result["message"]
    assert preparation.get(owner).plan is not None
    assert preparation.project(owner) is None
    assert [
        (item.get("task_id"), item.get("kind"))
        for item in (store.load_snapshot().experiment_queue or ())
    ] == [("pending-user-work", kind)]
    with pytest.raises(ValueError, match="wait for queued requirements"):
        await runtime.submit_command(
            owner.conversation_id,
            CreateProjectCommand(
                command_id="create", expected_preparation_revision=result["revision"]
            ),
            context,
        )


@pytest.mark.parametrize("kind", ["input", "permission"])
async def test_questions_and_permissions_still_block_project_start(
    queued_preparation, kind
):
    runtime, preparation, owner, context, request = queued_preparation
    store = runtime._store(owner.conversation_id)
    payload: JsonObject = (
        {"request_id": "question", "questions": [{"id": "q", "prompt": "Confirm?"}]}
        if kind == "input"
        else {"permission_id": "authorization", "description": "Approve execution"}
    )
    store.append(
        ProductEvent(
            conversation_id=owner.conversation_id,
            type="input.requested" if kind == "input" else "permission.requested",
            run_id="baseline-callback",
            payload=payload,
        )
    )
    result = await runtime.preparation_call(
        owner.conversation_id,
        "set_preparation_plan",
        request.model_dump(mode="json"),
        context,
    )
    assert result["phase"] == "ready" and result["approval_required"] is True
    with pytest.raises(ValueError, match="wait for queued requirements"):
        await runtime.submit_command(
            owner.conversation_id,
            CreateProjectCommand(
                command_id="create", expected_preparation_revision=result["revision"]
            ),
            context,
        )
    saved = store.load_snapshot()
    assert (len(saved.pending_inputs), len(saved.pending_permissions)) == (
        (1, 0) if kind == "input" else (0, 1)
    )
    assert (
        preparation.get(owner).plan is not None and preparation.project(owner) is None
    )


@pytest.mark.parametrize(
    "overrides",
    [{"entry_task_id": "missing"}, {"start_execution": True}, {}],
    ids=["unknown-entry", "removed-flag", "stale-revision"],
)
async def test_failed_plan_submission_does_not_consume_baseline_notification(
    queued_preparation, overrides
):
    runtime, preparation, owner, context, request = queued_preparation
    before = preparation.get(owner)
    if not overrides:
        context = replace(
            context, preparation_revision=context.preparation_revision - 1
        )
    with pytest.raises(ValueError):
        await runtime.preparation_call(
            owner.conversation_id,
            "set_preparation_plan",
            {**request.model_dump(mode="json"), **overrides},
            context,
        )
    assert preparation.project(owner) is None
    assert preparation.get(owner) == before
    store = runtime._store(owner.conversation_id)
    assert [
        item.get("task_id") for item in store.load_snapshot().experiment_queue or ()
    ] == ["preparation-evidence:baseline-1"]
    assert not any(event.type == "task.dispatched" for event in store.replay())


@pytest.mark.parametrize(
    ("kind", "task_id", "prefix", "strip_prefix"),
    [
        ("project_start", "project-start:old", "The user approved this plan. ", True),
        (
            "requirement",
            "requirement:extension:old",
            "The user confirmed the existing Project plan. ",
            True,
        ),
        ("requirement", "requirement:user", "The user approved this plan. ", False),
    ],
)
async def test_recovered_notices_do_not_imply_user_approval(
    queued_preparation, kind, task_id, prefix, strip_prefix
):
    runtime, preparation, owner, context, request = queued_preparation
    cid = owner.conversation_id
    result = await runtime.preparation_call(
        cid,
        "set_preparation_plan",
        request.model_dump(mode="json"),
        context,
    )
    preparation.activate(
        owner, result["revision"], "previous-command", cluster=context.x_cluster
    )
    store = runtime._store(cid)
    store.append(
        ProductEvent(
            conversation_id=cid,
            type="status.changed",
            run_id="baseline-callback",
            payload={"status": "finished"},
        )
    )
    runtime._queue_task(store, cid, task_id, kind, prefix + "Keep the evidence.")
    active = runtime._active[cid]
    await runtime._dispatch_queued_tasks(active, store)
    ((_, notice, _),) = active.adapter.external_task_notifications
    assert notice.hidden_text == ("" if strip_prefix else prefix) + "Keep the evidence."


async def test_researcher_must_bind_the_verified_baseline_and_analysis(
    queued_preparation,
):
    runtime, preparation, owner, context, request = queued_preparation
    scope = owner.conversation_id
    evidence = await runtime.preparation_call(scope, "platform_agent", {}, context)
    assert evidence["evidence_id"] == "baseline-1"
    assert evidence["predictions"] == "/workspace/init/baseline-1/predictions.jsonl"
    with pytest.raises(PermissionError):
        await runtime.preparation_call(
            scope, "platform_agent", {}, replace(context, x_cluster="other")
        )
    before = preparation.get(owner)
    for invalid in ({"route_evidence": " "}, {"baseline_run_id": "other"}):
        with pytest.raises(ValueError, match="Analyze this baseline"):
            await runtime.preparation_call(
                scope,
                "set_preparation_plan",
                {**request.model_dump(mode="json"), **invalid},
                context,
            )
    assert preparation.get(owner) == before
    assert preparation.project(owner) is None
    assert before.baseline is not None
    diagnostic = preparation.save(
        owner,
        before.model_copy(
            update={
                "baseline": before.baseline.model_copy(
                    update={"purpose": "evaluation_only"}
                )
            }
        ),
        before.revision,
    )
    with pytest.raises(ValueError, match="Diagnostic predictions"):
        await runtime.preparation_call(
            scope,
            "set_preparation_plan",
            request.model_dump(mode="json"),
            replace(context, preparation_revision=diagnostic.revision),
        )
    assert preparation.get(owner) == diagnostic
    missing = preparation.save(
        owner, diagnostic.model_copy(update={"baseline": None}), diagnostic.revision
    )
    result = await runtime.preparation_call(
        scope,
        "set_preparation_plan",
        request.model_dump(mode="json"),
        replace(context, preparation_revision=missing.revision),
    )
    assert result["status"] == "missing_evidence"
    assert preparation.get(owner) == missing
    assert not any(
        e.type == "task.queued"
        and e.payload.get("kind") in {"preparation_init", "project_start"}
        for e in runtime._store(scope).replay()
    )


async def test_plan_preflight_never_consumes_evidence_or_starts(queued_preparation):
    runtime, preparation, owner, context, request = queued_preparation
    before = preparation.get(owner)
    store = runtime._store(owner.conversation_id)
    events = list(store.replay())
    arguments = request.model_dump(mode="json")

    async def check(actor):
        return await runtime.preparation_call(
            owner.conversation_id, "plan_validate", arguments, actor
        )

    assert not (await check(context))["issues"]
    stale = await check(replace(context, preparation_revision=before.revision - 1))
    assert stale["issues"][0]["code"] == "stale_revision"
    arguments.pop("entry_task_id")
    arguments["plan"]["tasks"][0]["kind"] = "wrong"
    result = await check(context)
    assert any("Allowed for" in issue["correction"] for issue in result["issues"])
    assert {issue["field"] for issue in result["issues"]} == {
        "entry_task_id",
        "plan.tasks[0].kind",
    }
    assert preparation.get(owner) == before
    assert preparation.project(owner) is None
    assert list(store.replay()) == events


async def test_unapproved_rl_recommends_current_round_without_auto_switch(
    queued_preparation, monkeypatch
):
    from pyromind_runtime.domain.preparation import PlanCorrectionRequired

    runtime, preparation, owner, context, request = queued_preparation
    before = preparation.get(owner)
    arguments = request.model_dump(mode="json")
    store = runtime._store(owner.conversation_id)
    policy = store.preparation_policy()
    assert policy
    modern = policy.model_copy(update={"allowed_roles": ()})
    monkeypatch.setattr(type(store), "preparation_policy", lambda self: modern)
    arguments.update(training_method="rubric_rl")
    result = await runtime.preparation_call(
        owner.conversation_id, "plan_validate", arguments, context
    )
    assert result["issues"][0]["code"] == "reward_required"
    with pytest.raises(PlanCorrectionRequired, match="training_method=sft"):
        await runtime.preparation_call(
            owner.conversation_id, "set_preparation_plan", arguments, context
        )
    assert preparation.get(owner) == before
    assert preparation.project(owner) is None


async def test_project_entry_keeps_execution_guidance_with_the_operator(
    queued_preparation,
):
    runtime, preparation, owner, context, request = queued_preparation
    cid = owner.conversation_id
    result = await runtime.preparation_call(
        cid, "set_preparation_plan", request.model_dump(mode="json"), context
    )
    view = await runtime.get_preparation(cid, context)
    project = preparation.activate(
        owner, result["revision"], "confirmed", cluster=context.x_cluster
    )
    store = runtime._store(cid)
    runtime._queue_project_entry(store, project, view, "project-start:new", None)
    queued = store.load_snapshot().experiment_queue[-1]
    assert "platform_agent" in queued["instruction"]
    assert request.plan.goal in queued["instruction"]
    assert "record_plan_task" not in queued["instruction"]
    assert "record_plan_task" in queued["delegated_instructions"]
    assert "workflowPLAN.json" in queued["delegated_instructions"]


@pytest.mark.parametrize(
    "retired",
    [
        {"action": "stage"},
        {"action": "read"},
        {"experiment": {"goal": "Train"}},
        {"draft_id": "old", "patch": {"goal": "Changed"}},
    ],
)
async def test_plan_tool_rejects_retired_edit_protocol(queued_preparation, retired):
    runtime, preparation, owner, context, request = queued_preparation
    before = preparation.get(owner)
    with pytest.raises(ValueError):
        await runtime.preparation_call(
            owner.conversation_id,
            "set_preparation_plan",
            {**request.model_dump(mode="json"), **retired},
            context,
        )
    assert preparation.get(owner) == before
    assert preparation.project(owner) is None


async def test_planner_reloads_only_saved_plan_with_evidence(queued_preparation):
    runtime, preparation, owner, context, request = queued_preparation
    scope = owner.conversation_id
    result = await runtime.preparation_call(
        scope, "set_preparation_plan", request.model_dump(mode="json"), context
    )
    latest = replace(context, preparation_revision=result["revision"])
    evidence = await runtime.preparation_call(scope, "platform_agent", {}, latest)
    assert "previous_plan" not in evidence
    planning = await runtime.preparation_call(
        scope, "platform_agent", {"include_plan": True}, latest
    )
    assert planning["previous_plan"]["plan"] == preparation.get(owner).plan.model_dump(
        mode="json"
    )
    assert planning["previous_plan"]["entry_task_id"] == request.entry_task_id
    for other in (
        replace(latest, user_id="other"),
        replace(latest, profile_id="other"),
        replace(latest, x_cluster="other"),
    ):
        with pytest.raises(PermissionError):
            await runtime.preparation_call(
                scope, "platform_agent", {"include_plan": True}, other
            )
    assert result["approval_required"] and preparation.project(owner) is None
