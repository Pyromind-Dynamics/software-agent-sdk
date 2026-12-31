import asyncio
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_common.platform.evaluation_jobs import sample_ids_digest
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.domain.commands import CreateProjectCommand
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_plans import PlanConflictError
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    PlanCorrectionRequired,
    PreparationBaseline,
    SetIterationPlan,
    SetPreparationPlan,
)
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
                tool_allowlist=("set_preparation_plan",),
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


def test_sft_iteration_binds_one_fresh_init_without_renumbering(queued_preparation):
    _, store, owner, context, request = queued_preparation
    service = Preparations(store)
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    body = request.model_dump(mode="json")
    body["plan"]["stages"][0]["kind"] = "init"
    body["plan"]["tasks"][0]["kind"] = "bench"
    first = service.set_plan(
        owner,
        SetPreparationPlan.model_validate(body),
        policy,
        context.preparation_revision,
    )
    original = store.activate(owner, first.revision, "first", cluster="test")
    assert original.sft_init_task_id is None
    body["entry_task_id"] = body["plan"]["tasks"][0]["id"] = "rerun"
    body["plan"]["resources"][0]["storage_path"] = "/workspace/test.jsonl"
    with pytest.raises(ValueError, match="fixed validation dataset"):
        service.set_iteration_plan(
            owner, SetIterationPlan.model_validate(body), policy, first.revision
        )
    body["plan"]["resources"][0]["storage_path"] = "/workspace/eval.jsonl"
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


@pytest.mark.parametrize("inline_ids", [True, False])
async def test_project_start_summarizes_baseline_ids_only_in_agent_context(
    queued_preparation, inline_ids
):
    runtime, preparation, owner, context, request = queued_preparation
    scope = owner.conversation_id
    state = preparation.get(owner)
    ids = tuple(f"example-{i}" for i in range(1000))
    digest = sample_ids_digest([{"id": item} for item in ids])
    baseline = state.baseline.model_copy(
        update={"sample_ids": ids}
        if inline_ids
        else {"sample_count": len(ids), "sample_ids_sha256": digest}
    )
    saved = preparation.save(
        owner, state.model_copy(update={"baseline": baseline}), state.revision
    )
    result = await runtime.preparation_call(
        scope,
        "set_preparation_plan",
        request.model_dump(mode="json"),
        replace(context, preparation_revision=saved.revision),
    )
    runtime._store(scope).append(
        ProductEvent(
            conversation_id=scope,
            type="status.changed",
            run_id="baseline-callback",
            payload={"status": "finished"},
        )
    )
    await runtime.submit_command(
        scope,
        CreateProjectCommand(
            command_id="create", expected_preparation_revision=result["revision"]
        ),
        context,
    )
    ((_, notice, _),) = runtime._active[scope].adapter.external_task_notifications
    assert notice.kind == "project_start"
    assert (
        f"Start confirmation is complete for plan {result['revision']}."
        in notice.hidden_text
    )
    payload = json.loads(notice.hidden_text.rsplit("\n", 1)[1])
    assert "plan" not in payload
    assert payload["task"]["id"] == request.entry_task_id
    assert [r["id"] for r in payload["resources"]] == ["data"]
    assert payload["route_evidence"] == request.route_evidence
    assert payload["plan_sequence"] == result["revision"]
    evidence = payload["completed_preparation_baseline"]
    assert "sample_ids" not in evidence
    assert evidence["sample_count"] == len(ids)
    assert evidence["sample_ids_sha256"] == digest
    assert evidence["manifest_path"] == "/workspace/init/baseline-1/run_manifest.json"
    assert evidence["request"]["dataset_sha256"] == baseline.request.dataset_sha256
    assert preparation.project(owner).baseline == baseline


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


@pytest.mark.parametrize(
    ("missing", "changed_init"),
    [("method", False), ("binding", False), ("both", False), ("both", True)],
)
async def test_training_plan_preview_and_save_offer_the_same_repairs(
    queued_preparation, monkeypatch, missing, changed_init
):
    runtime, preparation, owner, context, request = queued_preparation
    before = preparation.get(owner)
    store = runtime._store(owner.conversation_id)
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy
    monkeypatch.setattr(type(store), "preparation_policy", lambda self: policy)
    args = request.model_dump(mode="json", exclude_none=True)
    plan = args["plan"]
    plan["stages"][0]["kind"] = "train"
    task = plan["tasks"][0]
    task.update(
        kind="train_run",
        training_data={
            "splits": {"train": "/workspace/train.jsonl"},
            "train_fields": {"messages_field": "messages"},
        },
    )
    plan["resources"].append(
        {"id": "source", "name": "Training", "storage_path": "/workspace/train.jsonl"}
    )
    binding = {
        "name": "source_batch",
        "resource_id": "source",
        "training_split": "train",
    }
    expected = set()
    if missing in {"method", "both"}:
        args.pop("training_method")
        expected.add("training_method")
    if missing in {"binding", "both"}:
        expected.add("plan.tasks[0].inputs")
    else:
        task["inputs"].append(binding)

    async def call(name):
        return await runtime.preparation_call(
            owner.conversation_id, name, args, context
        )

    result = await call("plan_validate")
    assert {x["field"] for x in result["issues"]} == expected
    if changed_init:
        storage = Mock(spec=["file_sha256"])
        storage.file_sha256 = Mock(return_value="0" * 64)
        monkeypatch.setattr(
            runtime, "recorded_workflow_storage", Mock(return_value=storage)
        )
        monkeypatch.setattr(
            runtime, "dataset_replay_reader", AsyncMock(return_value=object())
        )
        with pytest.raises(PlanConflictError, match="Fixed Init dataset changed"):
            await call("set_preparation_plan")
        assert before.baseline is not None
        storage.file_sha256.assert_called_once_with(
            before.baseline.request.dataset_path
        )
        assert preparation.get(owner) == before
        return
    with pytest.raises(PlanCorrectionRequired) as failure:
        await call("set_preparation_plan")
    for issue in result["issues"]:
        assert issue["field"] in str(failure.value)
        if issue["field"] == "training_method":
            assert "top-level training_method" in issue["correction"]
            assert "sft" in issue["correction"]
        else:
            assert "training_split" in issue["correction"]
            assert "train" in issue["correction"]
    if "plan.tasks[0].inputs" in expected:
        task["inputs"].append(binding)
    args["training_method"] = "sft"
    assert not (await call("plan_validate"))["issues"]
    assert preparation.get(owner) == before
    assert preparation.project(owner) is None
