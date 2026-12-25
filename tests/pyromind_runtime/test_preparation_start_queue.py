import asyncio
from dataclasses import replace

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.commands import CreateProjectCommand
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.preparation import BaselineInputs, PreparationBaseline
from pyromind_runtime.ports.harness import DelegatedRole, SessionSpec

from .fake_adapter import FakeAdapter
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


async def test_rejected_draft_resumes_across_messages_and_only_one_edit_wins(
    queued_preparation,
):
    from pyromind_runtime.domain.experiment_plans import PlanConflictError
    from pyromind_runtime.domain.preparation import PlanCorrectionRequired
    from pyromind_runtime.infrastructure.sql_preparation import SQLPreparationStore

    runtime, db, owner, actor, request = queued_preparation
    cid = owner.conversation_id
    before = db.get(owner)
    args = request.model_dump(mode="json", exclude_none=True)
    body = args.pop("plan")
    body["tasks"][0]["kind"] = "wrong"
    body["resources"].append({"id": "extra", "name": "raw"})

    async def call(data, context=actor):
        return await runtime.preparation_call(
            cid, "set_preparation_plan", data, context
        )

    with pytest.raises(PlanCorrectionRequired) as error:
        await call({**args, "plan": body})
    token = error.value.draft_id
    assert token and db.get(owner) == before
    saved_draft = SQLPreparationStore(db.engine).get_draft(owner)
    assert saved_draft is not None and saved_draft.draft_id == token
    assert (await call({"action": "read"}))["draft_id"] == token
    assert (await call({"action": "read", "draft_id": token}))["plan"] == body
    for other in (
        replace(actor, user_id="other"),
        replace(actor, profile_id="other"),
        replace(actor, x_cluster="other"),
    ):
        with pytest.raises(PermissionError):
            await call({"action": "read", "draft_id": token}, other)
    revision = db.invalidate(owner, "another-user-message")
    latest = replace(actor, preparation_revision=revision)
    change = {
        "draft_id": token,
        "patch": {
            "tasks": {
                "first": {
                    "kind": "score",
                    "inputs": {"dataset": {"resource_id": "data"}},
                }
            },
            "resources": {"extra": None, "data": {"name": "verified"}},
        },
    }
    with pytest.raises(PlanConflictError):
        await call(change)
    check = await runtime.preparation_call(
        cid, "plan_validate", {**args, **change}, latest
    )
    assert not check["issues"]
    assert db.get_draft(owner).draft_id == token
    staged = await call({"action": "stage", **change}, latest)
    assert staged["status"] == "staged" and staged["draft_id"] != token
    assert db.get(owner).plan is None
    with pytest.raises(PlanConflictError):
        await call(change, latest)
    with pytest.raises(PlanConflictError):
        db.save(owner, db.get(owner), revision, draft_id=token)
    saved = await call({**args, "draft_id": staged["draft_id"]}, latest)
    assert saved["approval_required"] is True
    final = db.get(owner)
    assert final.phase == "ready" and final.project_id is None
    assert final.plan.tasks == request.plan.tasks
    assert len(final.plan.resources) == 1
    assert final.plan.resources[0].name == "verified"
    db.activate(owner, saved["revision"], "confirmed", cluster=actor.x_cluster)
    assert db.get_draft(owner) is None


async def test_working_draft_does_not_inherit_approvals_or_accept_secrets(
    queued_preparation,
):
    runtime, db, owner, actor, request = queued_preparation

    async def call(**data):
        return await runtime.preparation_call(
            owner.conversation_id, "set_preparation_plan", data, actor
        )

    raw = request.model_dump(mode="json")
    staged = await call(
        **{**raw, "reward_approval_id": "not-an-approval"}, action="stage"
    )
    draft = db.get_draft(owner)
    assert "not-an-approval" not in draft.model_dump_json()
    with pytest.raises(ValueError):
        await call(
            action="stage", draft_id=staged["draft_id"], patch={"cookie": "unsafe"}
        )
    with pytest.raises(ValueError):
        await call(action="stage", plan=raw["plan"], start_execution=True)
    assert db.get_draft(owner) == draft
    other = owner.model_copy(update={"conversation_id": "another"})
    db.initialize(other)
    assert db.get_draft(other) is None
    before = db.get(owner)
    db.save(owner, before.model_copy(update={"baseline": None}), before.revision)
    with pytest.raises(ValueError, match="expired"):
        await runtime.preparation_call(
            owner.conversation_id,
            "set_preparation_plan",
            {"draft_id": draft.draft_id},
            replace(actor, preparation_revision=before.revision + 1),
        )


@pytest.mark.parametrize("source", ["plan", "experiment"])
async def test_partial_source_can_be_built_incrementally(queued_preparation, source):
    runtime, db, owner, actor, request = queued_preparation

    async def call(**kwargs):
        return await runtime.preparation_call(
            owner.conversation_id, "set_preparation_plan", kwargs, actor
        )

    before = db.get(owner)
    staged = await call(action="stage", **{source: {"goal": "Inspect inputs"}})
    partial = await call(
        action="stage",
        draft_id=staged["draft_id"],
        patch={
            "resources": {
                "data": {
                    "name": "Existing data",
                    "storage_path": "/workspace/eval.jsonl",
                }
            }
        },
    )
    assert db.get(owner) == before
    compact = source == "experiment"
    graph = {
        "tasks": {
            "first": {
                "name": "Score",
                "kind": "score",
                "inputs": {"dataset": "data" if compact else {"resource_id": "data"}},
            }
        },
    }
    if not compact:
        graph["stages"] = {"stage": {"kind": "measure", "name": "Measure"}}
        graph["tasks"]["first"]["stage_id"] = "stage"
    result = await call(
        draft_id=partial["draft_id"],
        patch=graph,
        **({} if compact else {"entry_task_id": "first"}),
    )
    assert result["approval_required"] is True
    state = db.get(owner)
    assert state.project_id is None
    assert state.plan.resources[0].storage_path == "/workspace/eval.jsonl"
    assert state.plan.tasks[0].inputs[0].resource_id == "data"


async def test_compact_experiment_compiles_and_repairs_without_training_nodes(
    queued_preparation,
):
    from pyromind_runtime.domain.preparation import PlanCorrectionRequired

    runtime, db, owner, context, request = queued_preparation
    cid = owner.conversation_id
    source = {
        "goal": "Check existing data",
        "resources": {"data": "/workspace/eval.jsonl"},
        "tasks": {"first": {"kind": "score", "inputs": {"dataset": "missing"}}},
    }
    before = db.get(owner)
    call = runtime.preparation_call
    check = await call(cid, "plan_validate", {"experiment": source}, context)
    assert check["issues"][0]["code"] == "compile"
    assert not db.get_draft(owner)
    with pytest.raises(PlanCorrectionRequired, match="missing") as error:
        await call(cid, "set_preparation_plan", {"experiment": source}, context)
    draft_id = error.value.draft_id
    receipt = await call(cid, "platform_agent", {"include_draft": True}, context)
    assert receipt["previous_draft"] == {
        "draft_id": draft_id,
        "entry_task_id": None,
        "source": "experiment",
    }
    assert db.get(owner) == before
    patch = {
        "draft_id": draft_id,
        "patch": {"tasks": {"first": {"inputs": {"dataset": "data"}}}},
    }
    result = await call(cid, "set_preparation_plan", patch, context)
    assert result["approval_required"] and result["draft_id"] != draft_id
    final = db.get(owner)
    assert final.entry_task.request_id == "first"
    assert [stage.kind for stage in final.plan.stages] == ["measure"]
    assert [t.kind for t in final.plan.tasks] == ["score"]
    assert final.project_id is None
    latest = replace(context, preparation_revision=final.revision)
    with pytest.raises(PlanCorrectionRequired):
        await call(
            cid,
            "set_preparation_plan",
            {
                "draft_id": result["draft_id"],
                "patch": {"resources": {"data": None}},
            },
            latest,
        )
    assert db.get(owner) == final


@pytest.mark.parametrize("read_validation", [False, True])
async def test_compiler_builds_train_selection_comparison_with_existing_policy(
    queued_preparation,
    read_validation,
):
    from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
    from pyromind_runtime.application.experiment_compiler import compile_experiment
    from pyromind_runtime.application.preparation import Preparations
    from pyromind_runtime.domain.preparation import SetPreparationPlan

    _, db, owner, _, request = queued_preparation
    current = db.get(owner)
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    experiment = {
        "goal": "Compare frozen and tuned models on unseen groups",
        "resources": {
            name: f"/workspace/{name}.jsonl"
            for name in ("training", "heldout", "raw", "control")
        },
        "training": {
            "dataset": "training",
            "fields": {
                "image_field": "image",
                "user_prompt_field": "prompt",
                "assistant_response_field": "gt",
            },
            "description": "LoRA rank 8; one epoch",
            "selection": "Balanced accuracy",
        },
        "evaluations": {
            "compare": {
                "models": {"base": "@baseline", "lora": "select.selected_model"},
                "datasets": {"clean": "heldout", "raw": "raw", "control": "control"},
                "inputs": {"selection": "select.selection_report"},
                "report": "Compare matched examples and failures",
            }
        },
    }
    expected_files = {"train": "/workspace/training.jsonl"}
    if read_validation:
        experiment["training"]["dataset"] = {"train": "training", "val": "@validation"}
        expected_files["val"] = "/workspace/eval.jsonl"
    doc, entry = compile_experiment(experiment, policy, current.baseline)
    assert entry == "train"
    payload = request.model_dump(mode="json")
    payload.update(plan=doc, entry_task_id=entry)
    assembled = SetPreparationPlan.model_validate(payload)
    seen = []

    def verify(data):
        seen.append(data.splits)
        return {}

    result = Preparations(db).set_plan(
        owner,
        assembled,
        policy,
        current.revision,
        training_verifier=verify,
        require_checkpoint_eval=True,
    )
    assert seen == [expected_files]
    assert result.phase == "ready" and result.project_id is None
    assert result.plan is not None
    tasks = {t.id: t for t in result.plan.tasks}
    assert len(tasks) == 9
    assert len(tasks["compare"].inputs) == 6
    assert {(e.source, e.target) for e in result.plan.edges} == {("train", "eval")}
    assert {i.resource_id for i in tasks["train"].inputs} == {
        "training",
        "@validation",
        "@baseline",
    }
    assert {i.resource_id for i in tasks["select"].inputs} == {"@validation", None}
    assert (
        next(r.storage_path for r in result.plan.resources if r.id == "@validation")
        == "/workspace/eval.jsonl"
    )
    assert tasks["compare_lora_clean"].inputs[0].task_id == "select"


def test_generic_compilation_resolves_custom_dag_and_rejects_ambiguous_graphs():
    from pyromind_runtime.application.experiment_compiler import compile_experiment
    from pyromind_runtime.domain.preparation import PreparationPolicy

    policy = PreparationPolicy.model_validate(
        {
            "workflow_nodes": [
                {"id": "collect", "name": "Collect", "tasks": [{"id": "export"}]},
                {"id": "inspect", "name": "Inspect", "tasks": [{"id": "review"}]},
            ]
        }
    )
    source = {
        "goal": "Inspect two sources",
        "resources": {"data": "/workspace/inputs.jsonl"},
        "tasks": {
            "summary": {"kind": "review", "inputs": {"a": "first.items"}},
            "first": {
                "kind": "export",
                "inputs": {"batch": "data"},
                "outputs": {"items": "dataset"},
            },
        },
    }
    graph, entry = compile_experiment(source, policy, None)
    assert entry == "first"
    assert graph["edges"] == [{"source": "collect", "target": "inspect"}]
    source["tasks"]["second"] = source["tasks"]["first"].copy()
    with pytest.raises(ValueError, match="entry_task_id"):
        compile_experiment(source, policy, None)
    assert compile_experiment(source, policy, None, "second")[1] == "second"
    source["tasks"]["first"]["inputs"] = {"source": "first.items"}
    with pytest.raises(ValueError, match="cycle|acyclic"):
        compile_experiment(source, policy, None, "second")
