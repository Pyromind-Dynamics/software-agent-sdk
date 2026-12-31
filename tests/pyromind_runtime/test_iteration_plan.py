import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from pyromind_agent_server.profiles import (
    DEFAULT_PRODUCT_PROFILE,
    ECHOMIND_PRODUCT_PROFILE,
)
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.plan_execution import plan_executions
from pyromind_runtime.application.preparation import Preparations, plan_issues
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import CreateProjectCommand
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import PlanConflictError
from pyromind_runtime.domain.preparation import (
    PREPARATION_TOOLS,
    PlanExtensionRecord,
    SetIterationPlan,
)
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    TaskRunProgress,
    TimelineOperation,
)
from pyromind_runtime.infrastructure.sql_preparation import SQLPreparationStore
from pyromind_runtime.ports.harness import SessionSpec

from .fake_adapter import FakeAdapter
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)


def next_request(request):
    body = request.model_dump(mode="json")
    body["entry_task_id"] = "second"
    body["plan"]["tasks"][0]["id"] = "second"
    body["plan"]["tasks"][0]["stage_id"] = "evaluation2"
    body["plan"]["stages"][0]["id"] = "evaluation2"
    return SetIterationPlan.model_validate(body)


def test_next_plan_preserves_project_and_previous_plan(
    preparation_setup, ready_request
):
    store, owner, policy = preparation_setup
    service = Preparations(store)
    first = service.set_plan(owner, ready_request, policy, 0)
    original = store.activate(owner, first.revision, "first-start")
    updated = service.set_iteration_plan(
        owner, next_request(ready_request), policy, first.revision
    )
    assert updated.phase == "ready"
    assert store.project(owner) == original
    with pytest.raises(PlanConflictError):
        store.activate(owner, first.revision, "stale-confirmation")
    second = store.activate(owner, updated.revision, "second-start")
    assert second is not None
    assert second.project_id == original.project_id
    assert second.plan_sequence == original.plan_sequence + 1
    assert [t.id for t in second.plan.tasks] == ["second"]
    snapshot = ConversationSnapshot(
        conversation_id=owner.conversation_id, capabilities=HarnessCapabilities()
    )
    status = ConversationRuntime._iteration_status(snapshot, second, store.get(owner))
    assert status["reserved_task_ids"] == sorted([original.plan.tasks[0].id, "second"])
    assert status["reserved_task_ids_truncated"] is False
    assert updated.plan_history[0].plan == original.plan
    assert updated.plan_history[0].plan_sequence == original.plan_sequence
    assert updated.plan_history[0].entry_task == first.entry_task
    assert store.get(owner) == updated.model_copy(update={"phase": "active"})
    with pytest.raises(PlanConflictError):
        service.set_iteration_plan(
            owner, next_request(ready_request), policy, first.revision
        )
    with pytest.raises(ValueError, match="new task IDs.*Already used: second"):
        service.set_iteration_plan(
            owner, next_request(ready_request), policy, updated.revision
        )
    with pytest.raises(PlanConflictError):
        store.save(owner, updated, updated.revision)


def test_restart_requires_current_revision_cluster_and_fresh_task_ids(
    preparation_setup, ready_request
):
    store, owner, policy = preparation_setup
    plans = Preparations(store)
    first = plans.set_plan(owner, ready_request, policy, 0)
    original = store.activate(owner, first.revision, "first-start", cluster="test")
    identity = store.identity(owner)
    with pytest.raises(PermissionError, match="another cluster"):
        store.restart_preparation(owner, first.revision, cluster="other")
    with pytest.raises(ValueError, match="completed baseline"):
        store.restart_preparation(
            owner, first.revision, cluster="test", reuse_baseline=True
        )
    assert store.project(owner) == original
    draft = store.restart_preparation(owner, first.revision, cluster="test")
    assert store.project(owner) is None
    assert store.identity(owner) == identity
    with pytest.raises(PlanConflictError):
        store.restart_preparation(owner, first.revision, cluster="test")
    with pytest.raises(PlanConflictError):
        store.activate(owner, first.revision, "stale", cluster="test")
    with pytest.raises(ValueError, match="new task IDs"):
        plans.set_plan(owner, ready_request, policy, draft.revision)
    assert store.get(owner) == draft


@pytest.mark.parametrize(
    ("active", "history"),
    [
        (True, "none"),
        (False, "none"),
        (True, "retry"),
        (False, "retry"),
        (True, "superseded"),
        (False, "superseded"),
        (False, "restart"),
    ],
)
async def test_runtime_iteration_keeps_history_and_uses_new_context(
    preparation_setup, ready_request, tmp_path, monkeypatch, active, history
):
    store, owner, policy = preparation_setup
    policy = policy.model_copy(
        update={
            "allowed_roles": (),
            "workflow_nodes": tuple(
                n.model_copy(update={"roles": ()}) for n in policy.workflow_nodes
            ),
        }
    )
    first = Preparations(store).set_plan(owner, ready_request, policy, 0)
    if history == "superseded":
        first = store.save(
            owner,
            first.model_copy(
                update={
                    "plan_extension_version": 1,
                    "plan_extensions": (
                        PlanExtensionRecord(
                            request_id="replace-old-task",
                            extension_version=1,
                            payload_sha256="b" * 64,
                            supersedes_task_ids=("first",),
                            reason="Approved replacement of an obsolete task",
                        ),
                    ),
                }
            ),
            first.revision,
        )
    original = store.activate(owner, first.revision, "first-start", cluster="test")
    restart = history == "restart"
    revision = first.revision
    if restart:
        revision = store.restart_preparation(owner, revision, cluster="test").revision
    tool = "set_preparation_plan" if restart else "set_iteration_plan"
    context = RequestContext(
        user_id=owner.user_id,
        profile_id=owner.profile_id,
        x_cluster="test",
        preparation_revision=revision,
    )
    runtime = ConversationRuntime(
        tmp_path / "conversations", FakeAdapter(), preparation_store=store
    )
    monkeypatch.setattr(runtime, "_schedule_notification_retry", lambda _: None)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=owner.conversation_id,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(tmp_path / "conversations"),
                preparation_policy=policy,
                tool_allowlist=(tool,),
                command_allowlist=("enqueue_task",),
            ),
            context,
        )
        product = runtime._store(owner.conversation_id)
        old = ExperimentExecutionView(
            run_id=f"{original.project_id}:first:1",
            project_id=original.project_id,
            plan_sequence=original.plan_sequence,
            task_id="first",
            stage_id="evaluation",
            task_name="First",
            role_id="main",
            state="running" if active else "succeeded",
            report_state="pending" if active else "ready",
        )
        if history in {"retry", "superseded"}:
            old = old.model_copy(
                update={
                    "state": "needs_input",
                    "report_state": "not_started",
                    "platform_task_id": "old-platform-job",
                }
            )
            runtime.register_external_task(
                owner.conversation_id,
                {
                    "task_id": "old-platform-job",
                    "kind": "workflow_run",
                    "status": "running" if active else "failed",
                },
            )
        runtime._record_execution(product, old)
        if history == "retry":
            runtime._record_execution(
                product,
                old.model_copy(
                    update={
                        "run_id": f"{original.project_id}:first:2",
                        "plan_attempt": 2,
                        "platform_task_id": None,
                        "state": "succeeded",
                        "report_state": "ready",
                    }
                ),
            )
        body = next_request(ready_request).model_dump(mode="json", exclude_unset=True)
        if active:
            with pytest.raises(ValueError, match="settle"):
                await runtime.preparation_call(
                    owner.conversation_id, "set_iteration_plan", body, context
                )
            assert store.project(owner) == original
            return
        result = await runtime.preparation_call(
            owner.conversation_id, tool, body, context
        )
        assert result["phase"] == "ready"
        assert result["approval_required"] is True
        assert result["revision"] == revision + 1
        assert not product.load_snapshot().experiment_queue
        if restart:
            assert store.project(owner) is None
        else:
            assert result["project_id"] == original.project_id
            assert result["plan_sequence"] == result["revision"]
            assert store.project(owner) == original
            before = json.loads(
                (await runtime.platform_sdk_context(owner.conversation_id, context))[
                    "PYROMIND_PROJECT_EXECUTIONS"
                ]
            )
            assert all(row["task_id"] != "second" for row in before)
        monkeypatch.setattr(runtime, "_ensure_active", AsyncMock())
        assert isinstance(result["revision"], int)
        confirmation = CreateProjectCommand(
            command_id="confirm-next-plan",
            expected_preparation_revision=result["revision"],
        )
        receipt = await runtime._create_project(
            owner.conversation_id, confirmation, context
        )
        assert receipt.status == "completed"
        assert receipt == await runtime._create_project(
            owner.conversation_id, confirmation, context
        )
        assert receipt.response["project_id"] == original.project_id
        assert receipt.response["plan_sequence"] == result["revision"]
        assert store.get(owner).phase == "active"
        snapshot = product.load_snapshot()
        assert old in (snapshot.experiment_executions or ())
        assert any(
            r.task_id == "second" and r.plan_sequence == result["revision"]
            for r in snapshot.experiment_executions or ()
        )
        assert len(snapshot.experiment_queue or ()) == 1
        assert snapshot.experiment_queue is not None
        assert snapshot.experiment_queue[0]["task_id"] == (
            f"project-start:{original.project_id}:{result['revision']}"
        )
        project = store.project(owner)
        assert project is not None
        assert project.creation_command_id == original.creation_command_id
        assert (
            await runtime.get_preparation(owner.conversation_id, context)
        ).plan_history[0].plan == original.plan
        start_id = snapshot.experiment_queue[0]["task_id"]
        assert isinstance(start_id, str)
        reference = await runtime._project_turn_reference(
            project, snapshot, start_id, context
        )
        assert reference is not None and reference.task_id == "second"
        assert reference.plan_sequence == project.plan_sequence
        for previous in (
            f"project-start:{project.project_id}",
            f"project-start:{project.project_id}:{original.plan_sequence}",
        ):
            assert (
                await runtime._project_turn_reference(
                    project, snapshot, previous, context
                )
                is None
            )
        active_session = runtime._active[owner.conversation_id]
        active_session.project_user_turns["entry-model-turn"] = start_id
        monkeypatch.setattr(runtime, "_capture_plan_progress", AsyncMock())
        sdk = await runtime.platform_sdk_context(owner.conversation_id, context)
        (current,) = json.loads(sdk["PYROMIND_PROJECT_EXECUTIONS"])
        assert current["is_current_turn"] is True
        address = current["out_ids"]["data_preparation"]
        assert product.resolve_task_correlation(address).execution == reference

        # A signed SDK receipt must recover even before the entry turn writes a ledger.
        task = project.plan.tasks[0].model_copy(
            update={"requires_dataset_studio": True}
        )
        project = project.model_copy(
            update={
                "cluster": "test",
                "plan": project.plan.model_copy(
                    update={
                        "tasks": (task,),
                        "stages": (
                            project.plan.stages[0].model_copy(
                                update={"kind": "dataset"}
                            ),
                        ),
                    }
                ),
            }
        )
        receipt = {
            "task_id": "431",
            "workflow_id": "approved-workflow",
            "out_id": address,
        }
        snapshot = snapshot.model_copy(
            update={
                "task_runs": {
                    "entry-model-turn": TaskRunProgress(
                        task_id=start_id, status="idle", seq=snapshot.through_seq
                    )
                },
                "timeline": (
                    TimelineOperation(
                        item_id="iteration-validation",
                        started_seq=snapshot.through_seq,
                        status="completed",
                        name="validate_workflow_dsl",
                        details={"workflow_id": receipt["workflow_id"]},
                        run_id="entry-model-turn",
                    ),
                ),
            }
        )
        monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
        monkeypatch.setattr(
            runtime,
            "_accepted_workflow_reader",
            AsyncMock(return_value={"id": receipt["workflow_id"]}),
        )
        monkeypatch.setattr(
            active_session.adapter,
            "read_workspace_text",
            AsyncMock(return_value=json.dumps(receipt)),
        )
        monkeypatch.setattr(
            "pyromind_runtime.application.conversation_runtime.validated_init_graphs",
            lambda _: {receipt["workflow_id"]: {"nodes": []}},
        )
        output = (
            f"/workspace/.pyromind-agent/{owner.conversation_id}/public_data/dataset"
        )
        monkeypatch.setattr(
            "pyromind_runtime.application.conversation_runtime.matching_dataset_recipe",
            lambda *_: SimpleNamespace(
                output_directory=output, replay_of_task_id=None, assets=()
            ),
        )
        assert await runtime._recover_dataset_submissions(
            product, snapshot, project, [], context
        )
        recovered = product.load_snapshot()
        assert any(task.task_id == "431" for task in recovered.external_tasks)
        assert recovered.experiment_executions is not None
        second = next(
            r for r in recovered.experiment_executions if r.task_id == "second"
        )
        assert second.platform_task_id == "431"
        assert old in recovered.experiment_executions
        with pytest.raises(PermissionError):
            await runtime.preparation_call(
                owner.conversation_id,
                tool,
                body,
                replace(context, profile_id="different"),
            )
    finally:
        await runtime.close()


def test_iteration_tool_is_scoped_to_execution_profile():
    assert "set_iteration_plan" in (
        ECHOMIND_PRODUCT_PROFILE.development_tool_allowlist or ()
    )
    assert "set_iteration_plan" not in (ECHOMIND_PRODUCT_PROFILE.tool_allowlist or ())
    assert "set_iteration_plan" not in (DEFAULT_PRODUCT_PROFILE.tool_allowlist or ())


@pytest.mark.parametrize(
    ("changes", "external", "expected"),
    [
        ({}, (), True),
        ({"platform_task_id": "123"}, (), False),
        ({"platform_task_id": "123"}, ("running",), False),
        ({"platform_task_id": "123"}, ("failed",), True),
        ({"platform_task_ids": ("123", "124")}, ("failed", "running"), False),
        ({"state": "needs_input"}, (), True),
        ({"state": "needs_input", "platform_task_id": "123"}, ("running",), False),
        ({"state": "needs_input", "platform_task_id": "123"}, ("failed",), True),
        ({"state": "running"}, (), False),
        ({"report_state": "registering"}, (), False),
        ({"role_id": "other"}, (), False),
        ({"plan_attempt": 2}, (), False),
        ({"task_id": "another"}, (), False),
    ],
)
def test_previous_preparation_with_verified_retry(changes, external, expected):
    project: Any = SimpleNamespace(
        project_id="p", plan_sequence=3, superseded_task_ids=()
    )
    first = ExperimentExecutionView(
        run_id="p:t:1",
        project_id="p",
        plan_sequence=3,
        plan_attempt=1,
        task_id="t",
        task_name="Task",
        role_id="main",
        state="preparing",
        report_state="not_started",
    )
    retry = first.model_copy(
        update={
            "run_id": "p:t:2",
            "plan_attempt": 2,
            "state": "succeeded",
            "report_state": "ready",
        }
    )
    old = first.model_copy(update=changes)
    snapshot: Any = SimpleNamespace(
        experiment_executions=(retry, old),
        external_tasks=tuple(
            SimpleNamespace(task_id=str(123 + i), status=s)
            for i, s in enumerate(external)
        ),
    )
    check = ConversationRuntime._superseded_preparation
    assert check(snapshot, project, old) is expected
    for patch in (
        {"plan_sequence": 2},
        {"project_id": "other"},
        {"state": "running"},
        {"report_state": "registering"},
    ):
        snapshot.experiment_executions = (old, retry.model_copy(update=patch))
        assert not check(snapshot, project, old)


def test_revising_pending_iteration_keeps_the_approved_plan(
    preparation_setup, ready_request
):
    store, owner, policy = preparation_setup
    service = Preparations(store)
    first = service.set_plan(owner, ready_request, policy, 0)
    original = store.activate(owner, first.revision, "first-start")
    pending = service.set_iteration_plan(
        owner, next_request(ready_request), policy, first.revision
    )
    body = next_request(ready_request).model_dump(mode="json")
    body["plan"]["goal"] = "Revised experiment"
    revised = service.set_iteration_plan(
        owner, SetIterationPlan.model_validate(body), policy, pending.revision
    )
    assert len(revised.plan_history) == 1
    assert revised.plan_history[0].plan == original.plan
    assert store.project(owner) == original
    with pytest.raises(PlanConflictError):
        store.activate(owner, pending.revision, "old-draft")
    assert (
        store.activate(owner, revised.revision, "revised-start").plan.goal
        == "Revised experiment"
    )


def test_legacy_extensions_remain_readable_and_confirmable(
    preparation_setup, ready_request
):
    store, owner, policy = preparation_setup
    first = Preparations(store).set_plan(owner, ready_request, policy, 0)
    legacy = store.save(
        owner,
        first.model_copy(
            update={
                "plan_extension_version": 1,
                "plan_extensions": (
                    PlanExtensionRecord(
                        approved=False,
                        request_id="old-round",
                        extension_version=1,
                        payload_sha256="a" * 64,
                        added_task_ids=("first",),
                        reason="Existing draft",
                    ),
                ),
            }
        ),
        first.revision,
    )
    original = store.activate(owner, legacy.revision, "old-start")
    restarted = SQLPreparationStore(store.engine)
    assert restarted.get(owner).plan_extensions == legacy.plan_extensions
    assert restarted.project(owner) == original
    assert original.pending_task_ids == {"first"}
    with pytest.raises(PlanConflictError):
        restarted.approve_project_extension(owner, 2)
    restarted.approve_project_extension(owner, 1)
    project = restarted.project(owner)
    assert project is not None
    assert not project.pending_task_ids
    assert project.plan == original.plan
    assert project.plan_sequence == original.plan_sequence
    assert "extend_project_plan" not in PREPARATION_TOOLS


@pytest.mark.parametrize(
    "state", ["preparing", "needs_input", "running", "waiting_analysis"]
)
@pytest.mark.parametrize("external", [None, "running", "failed"])
def test_approved_replacement_keeps_live_or_unaccounted_jobs_blocking(state, external):
    project: Any = SimpleNamespace(
        project_id="p", plan_sequence=1, superseded_task_ids=("obsolete",)
    )
    old = ExperimentExecutionView(
        run_id="p:obsolete:1",
        project_id="p",
        plan_sequence=1,
        task_id="obsolete",
        task_name="Old task",
        role_id="main",
        state=state,
        report_state="not_started",
        platform_task_id="old-platform-job",
    )
    snapshot: Any = SimpleNamespace(
        experiment_executions=(old,),
        external_tasks=()
        if external is None
        else (SimpleNamespace(task_id="old-platform-job", status=external),),
    )
    expected = state in {"preparing", "needs_input"} and external == "failed"
    assert (
        ConversationRuntime._superseded_preparation(snapshot, project, old) is expected
    )


def test_same_round_replacement_is_reviewed_and_retains_original(
    preparation_setup, ready_request
):
    store, owner, policy = preparation_setup
    service = Preparations(store)
    first = service.set_plan(owner, ready_request, policy, 0)
    original = store.activate(owner, first.revision, "start")
    body = next_request(ready_request).model_dump()
    request = SetIterationPlan.model_validate({**body, "revise_current_round": True})
    draft = service.set_iteration_plan(owner, request, policy, first.revision)
    assert draft.phase == "ready"
    assert store.project(owner) == original
    assert draft.plan_history[-1].replaced_in_round
    # Editing the draft must not move the active plan into history twice.
    revised = service.set_iteration_plan(owner, request, policy, draft.revision)
    with pytest.raises(PlanConflictError):
        store.activate(owner, draft.revision, "stale")
    active = store.activate(owner, revised.revision, "confirmed")
    assert active.plan.tasks[0].id == "second"
    assert len(active.plan_history) == 1
    assert active.plan_history[0].plan == original.plan
    assert active.plan_history[0].replaced_in_round


def test_review_rebinds_frozen_train_and_validation_together(
    preparation_setup, ready_request
):
    from pyromind_runtime.domain.reward_bundle import RewardBundle
    from pyromind_runtime.domain.versions import SnapshotResult

    store, owner, policy = preparation_setup
    service = Preparations(store)
    first = service.set_plan(owner, ready_request, policy, 0)
    reward = RewardBundle(
        approval_id="approved",
        manifest_digest="a" * 64,
        snapshot=SnapshotResult(storage_ref="/.pyromind-agent/c/reward"),
        cluster="test",
    )
    saved = store.save(
        owner,
        first.model_copy(
            update={
                "approved_reward": reward,
                "training_method": "rubric_rl",
                "reward_approval_id": reward.approval_id,
            }
        ),
        first.revision,
    )
    original = store.activate(owner, saved.revision, "first", cluster="test")
    policy = type(policy).model_validate(
        {
            "allowed_roles": [],
            "workflow_nodes": [
                {"id": "train", "name": "Train", "tasks": [{"id": "train_run"}]},
                {"id": "eval", "name": "Eval", "tasks": [{"id": "model_eval"}]},
            ],
        }
    )
    body = {
        "revise_current_round": True,
        "training_method": "rubric_rl",
        "entry_task_id": "fresh_train",
        "plan": {
            "goal": "Check reward signal and validation accuracy",
            "resources": [
                {"id": key, "name": key, "storage_path": f"/workspace/{key}.jsonl"}
                for key in ("train", "val", "old")
            ],
            "stages": [
                {"id": key, "kind": key, "name": key} for key in ("train", "eval")
            ],
            "tasks": [
                {
                    "id": "fresh_train",
                    "name": "Train",
                    "stage_id": "train",
                    "kind": "train_run",
                    "inputs": [
                        {"name": "train_data", "resource_id": "train"},
                        {"name": "dev_data", "resource_id": "val"},
                    ],
                    "outputs": [{"name": "checkpoints", "kind": "model"}],
                    "validated_workflow_sha256": "b" * 64,
                    "grpo_zero_signal_steps": 5,
                    "training_data": {
                        "splits": {
                            "train": "/workspace/train.jsonl",
                            "val": "/workspace/val.jsonl",
                        },
                        "train_fields": {
                            "user_prompt_field": "question",
                            "assistant_response_field": "gt",
                        },
                        "split_unit": "record",
                    },
                },
                {
                    "id": "score_dev",
                    "kind": "model_eval",
                    "name": "Eval",
                    "stage_id": "eval",
                    "inputs": [
                        {
                            "name": "model",
                            "task_id": "fresh_train",
                            "output_name": "checkpoints",
                        },
                        {"name": "eval_dataset", "resource_id": "old"},
                    ],
                },
            ],
            "edges": [{"source": "train", "target": "eval"}],
        },
    }
    checks: JsonObject = {
        "splits": {"train": {"sha256": "d" * 64}, "val": {"sha256": "e" * 64}}
    }

    def propose():
        return service.set_iteration_plan(
            owner,
            SetIterationPlan.model_validate(body),
            policy,
            saved.revision,
            training_verifier=lambda _: checks,
        )

    with pytest.raises(ValueError, match="reviewed validation"):
        propose()
    body["plan"]["tasks"][1]["inputs"][1]["resource_id"] = "val"
    draft = propose()
    assert store.project(owner) == original
    assert draft.training_data_checks == {"fresh_train": checks}
    assert not store.project(owner).training_digests("fresh_train")
    activated = store.activate(owner, draft.revision, "confirmed", cluster="test")
    assert activated.reward_bundle == reward
    assert activated.plan.tasks[0].grpo_zero_signal_steps == 5
    assert activated.plan.tasks[0].validated_workflow_sha256 == "b" * 64
    assert activated.plan_history[-1].replaced_in_round
    assert store.get(owner).training_data_checks == draft.training_data_checks
    for current in (activated, store.project(owner)):
        assert current.training_digests("fresh_train") == {
            "train": "d" * 64,
            "val": "e" * 64,
        }
        assert "training_data_checks" not in current.model_dump()


def test_iteration_dependencies_follow_changed_inputs_across_new_ids(ready_request):
    from pyromind_runtime.application.preparation import iteration_dependencies
    from pyromind_runtime.domain.experiment_plans import PlanInput, PlanOutput

    def chained(plan):
        base = plan.tasks[0].model_copy(update={"outputs": (PlanOutput(name="data"),)})
        downstream = base.model_copy(
            update={
                "id": base.id + "-train",
                "inputs": (
                    PlanInput(name="rows", task_id=base.id, output_name="data"),
                ),
            }
        )
        return plan.model_copy(update={"tasks": (base, downstream)})

    original = chained(ready_request.plan)
    following = chained(next_request(ready_request).plan)
    assert iteration_dependencies(original, following)["second-train"] == {
        "same_declaration_as": "first-train"
    }
    changed = following.resources[0].model_copy(
        update={"storage_path": "/workspace/new"}
    )
    following = following.model_copy(update={"resources": (changed,)})
    assert iteration_dependencies(original, following)["second-train"] == {
        "changed_or_unknown": True
    }


@pytest.mark.parametrize("signed", [False, True])
async def test_dataset_revision_rechecks_before_switching(
    preparation_setup, ready_request, waiting_revision, monkeypatch, signed
):
    from pyromind_runtime.domain.events import ProductEvent
    from pyromind_runtime.domain.preparation import PreparationPolicy
    from pyromind_runtime.domain.task_correlation import (
        ProjectTaskReference,
        TaskCorrelation,
    )

    store, owner, _ = preparation_setup
    policy = PreparationPolicy.model_validate(
        {
            "workflow_nodes": [
                {
                    "id": "dataset",
                    "name": "Dataset",
                    "tasks": [{"id": "clean_label", "requires_dataset_studio": True}],
                }
            ]
        }
    )
    request = ready_request.model_dump(mode="json")
    request["plan"]["stages"][0]["kind"] = "dataset"
    request["plan"]["tasks"][0]["kind"] = "clean_label"
    ready = type(ready_request).model_validate(request)
    first = Preparations(store).set_plan(owner, ready, policy, 0)
    cid = owner.conversation_id
    async with waiting_revision(store, owner, policy, first) as session:
        runtime, project, context, lookup, waiting = session
        product = runtime._store(cid)
        body = next_request(ready).model_dump(mode="json")
        body["revise_current_round"] = True

        async def save():
            return await runtime.preparation_call(
                cid, "set_iteration_plan", body, context
            )

        def event(kind, **payload):
            product.append(
                ProductEvent(conversation_id=cid, type=kind, payload=payload)
            )

        with pytest.raises(ValueError, match="answered"):
            await save()
        event("operation.started", name="ask_user", operation_id="decision")
        event(
            "input.requested",
            operation_id="decision",
            request_id="dedup",
            questions=[{"id": "method", "prompt": "Which export?"}],
        )
        with pytest.raises(ValueError, match="settle"):
            await save()
        event(
            "input.resolved",
            request_id="dedup",
            outcome="answered",
            answers=[{"question_id": "method", "text": "dedup"}],
        )
        event("operation.completed", name="ask_user", operation_id="decision")
        event("status.changed", status="idle")
        body["revise_current_round"] = False
        with pytest.raises(ValueError, match="settle"):
            await save()
        body["revise_current_round"] = True
        ref = ProjectTaskReference(
            project_id=project.project_id,
            plan_sequence=project.plan_sequence,
            task_id="first",
            attempt=1,
        )

        def issue(turn):
            return product.issue_task_out_id(
                TaskCorrelation(
                    conversation_id=cid,
                    task_kind="data_preparation",
                    cluster="test",
                    execution=ref,
                    origin_run_id=turn,
                )
            )

        event("operation.started", name="terminal", operation_id="inspect")
        event(
            "operation.completed",
            name="terminal",
            operation_id="inspect",
            details={"execution_mode": "platform" if signed else "sdk_local"},
        )
        if signed:
            with pytest.raises(ValueError, match="Missing Studio address"):
                await save()
            addresses = {issue("entry"), issue("retry")}
            lookup.has_tasks_for_out_ids.side_effect = OSError("unavailable")
            with pytest.raises(ValueError, match="verify"):
                await save()
            lookup.has_tasks_for_out_ids.side_effect = None
            assert set(lookup.has_tasks_for_out_ids.call_args.args[0]) == addresses
        result = await save()
        assert result["approval_required"] and store.project(owner) == project
        assert (
            store.get(owner).plan_history[-1].replaced_waiting_run_id == waiting.run_id
        )
        assert not product.load_snapshot().experiment_queue
        revision = result["revision"]
        assert isinstance(revision, int)
        command = CreateProjectCommand(
            command_id="confirm", expected_preparation_revision=revision
        )
        monkeypatch.setattr(runtime, "_ensure_active", AsyncMock())
        if signed:

            def changed_during_check(*args):
                issue("new-context")
                return False

            lookup.has_tasks_for_out_ids.side_effect = changed_during_check
            with pytest.raises(ValueError, match="Dataset changed"):
                await runtime._create_project(cid, command, context)
            lookup.has_tasks_for_out_ids.side_effect = None
            lookup.has_tasks_for_out_ids.return_value = True
            with pytest.raises(ValueError, match="was submitted"):
                await runtime._create_project(cid, command, context)
            assert store.project(owner) == project
            return
        lookup.has_tasks_for_out_ids.assert_not_awaited()
        receipt = await runtime._create_project(cid, command, context)
        assert receipt.status == "completed"
        assert await runtime._create_project(cid, command, context) == receipt
        assert store.project(owner).plan_sequence == first.revision + 1
        snapshot = product.load_snapshot()
        assert waiting in (snapshot.experiment_executions or ())
        assert len(snapshot.experiment_queue or ()) == 1


@pytest.mark.parametrize("training_method", ["sft", "rule_rl"])
async def test_unsubmitted_training_revision_rechecks_before_switching(
    preparation_setup, ready_request, waiting_revision, monkeypatch, training_method
):
    from pyromind_runtime.domain.preparation import PreparationPolicy
    from pyromind_runtime.domain.task_correlation import (
        ProjectTaskReference,
        TaskCorrelation,
    )

    store, owner, _ = preparation_setup
    policy = PreparationPolicy.model_validate(
        {
            "workflow_nodes": [
                {"id": "train", "name": "Train", "tasks": [{"id": "train_run"}]}
            ]
        }
    )
    request = ready_request.model_dump(mode="json")
    request["training_method"] = training_method
    request["plan"]["stages"][0]["kind"] = "train"
    original = "/workspace/single.jsonl"
    request["plan"]["resources"][0]["storage_path"] = original
    request["plan"]["resources"].append(
        {"id": "val", "name": "Validation", "storage_path": "/workspace/fixed.jsonl"}
    )
    request["plan"]["tasks"][0]["inputs"].append(
        {"name": "training_validation", "resource_id": "val"}
    )
    request["plan"]["tasks"][0].update(
        kind="train_run",
        training_data={
            "splits": {"train": original},
            "train_fields": {"messages_field": "messages"},
        },
    )
    ready = type(ready_request).model_validate(request)
    first = Preparations(store).set_plan(
        owner, ready, policy, 0, training_verifier=lambda _: {}
    )
    cid = owner.conversation_id
    async with waiting_revision(store, owner, policy, first) as session:
        runtime, project, context, lookup, waiting = session
        product = runtime._store(cid)
        body = next_request(ready).model_dump(mode="json")
        body.update(revise_current_round=True)

        async def save():
            return await runtime.preparation_call(
                cid, "set_iteration_plan", body, context
            )

        verified = []

        def verify(spec):
            verified.append(spec.splits["train"])
            return {}

        monkeypatch.setattr(
            runtime,
            "dataset_replay_reader",
            AsyncMock(return_value=SimpleNamespace(verify_training_data=verify)),
        )
        data = body["plan"]["tasks"][0]["training_data"]
        data.pop("split_unit", None)
        paired = "/workspace/paired.jsonl"
        body["plan"]["resources"][0]["storage_path"] = paired
        data["splits"]["train"] = paired
        reason = {
            "status": "check_failed",
            "reason": "Need paired images",
            "evidence": "one image per row",
        }
        for invalid in [
            "paused",
            {**reason, "status": "submission_uncertain"},
            {**reason, "evidence": ""},
        ]:
            runtime._record_execution(
                product,
                waiting.model_copy(update={"waiting_reason": json.dumps(invalid)}),
            )
            with pytest.raises(ValueError, match="is waiting"):
                await save()
        assert runtime._failed_training_check(
            project, waiting.model_copy(update={"waiting_reason": json.dumps(reason)})
        )
        row = {
            "id": waiting.task_id,
            "stage_id": project.plan.tasks[0].stage_id,
            "attempt": 1,
            "business_status": "blocked",
            "next_action": reason,
        }
        [waiting] = plan_executions(project, [row])
        assert waiting.waiting_reason == reason["reason"]
        assert not runtime._failed_training_check(
            project, waiting.model_copy(update={"waiting_reason": "paused"})
        )
        for invalid in (
            {**reason, "status": "submission_uncertain", "reason": json.dumps(reason)},
            {**reason, "evidence": " "},
        ):
            [other] = plan_executions(project, [{**row, "next_action": invalid}])
            assert not runtime._failed_training_check(project, other)
        runtime._record_execution(product, waiting)
        product.apply_configuration(
            SessionPolicy(
                tool_allowlist=(
                    "sdk_query",
                    "terminal",
                    "set_iteration_plan",
                    "ask_user",
                ),
                command_allowlist=("enqueue_task",),
            )
        )
        scope = await runtime.platform_sdk_read_scope(
            cid, context, "sdk_query", "context", None
        )
        status = scope["iteration"]
        assert not status["can_revise"]
        [run] = scope["executions"]
        assert run["train_block"] == reason
        assert run["attempt"] == 1 and not run["platform_task_ids"]
        if training_method == "rule_rl":
            assert status["next_action"] == "check_training_inputs_and_receipts"
            assert "training_data_revision_requirements" not in status
            with pytest.raises(ValueError, match="same task and attempt"):
                await save()
            lookup.has_tasks_for_out_ids.assert_not_awaited()
            return
        assert status["next_action"] == "verify_training_data_revision"
        with pytest.raises(ValueError, match="start_execution"):
            await runtime.preparation_call(
                cid, "set_iteration_plan", {**body, "start_execution": True}, context
            )
        for field, value in [
            ("revise_current_round", False),
            ("training_method", "rule_rl"),
        ]:
            previous = body[field]
            body[field] = value
            with pytest.raises(ValueError, match="is waiting"):
                await save()
            body[field] = previous
        for splits in [
            {"train": original},
            {"train": paired, "val": "/workspace/new.jsonl"},
        ]:
            data["splits"] = splits
            with pytest.raises(ValueError, match="is waiting"):
                await save()
        data["splits"] = {"train": paired}
        validation = body["plan"]["resources"][1]
        validation["storage_path"] = "/workspace/other.jsonl"
        with pytest.raises(ValueError, match="is waiting"):
            await save()
        validation["storage_path"] = "/workspace/fixed.jsonl"
        with pytest.raises(ValueError, match="verify"):
            await save()
        ref = ProjectTaskReference(
            project_id=project.project_id,
            plan_sequence=project.plan_sequence,
            task_id="first",
            attempt=1,
        )

        address = product.issue_task_out_id(
            TaskCorrelation(
                conversation_id=cid,
                task_kind="workflow_run",
                cluster="test",
                execution=ref,
                origin_run_id="turn",
            )
        )
        lookup.has_tasks_for_out_ids.side_effect = OSError("unavailable")
        with pytest.raises(ValueError, match="verify"):
            await save()
        lookup.has_tasks_for_out_ids.side_effect = None
        lookup.has_tasks_for_out_ids.return_value = True
        with pytest.raises(ValueError, match="was submitted"):
            await save()
        assert not verified
        lookup.has_tasks_for_out_ids.return_value = False
        result = await save()
        assert verified == [paired]
        assert set(lookup.has_tasks_for_out_ids.call_args.args[0]) == {address}
        assert result["approval_required"] and store.project(owner) == project
        assert not product.load_snapshot().experiment_queue
        revision = result["revision"]
        assert isinstance(revision, int)
        command = CreateProjectCommand(
            command_id="confirm", expected_preparation_revision=revision
        )
        monkeypatch.setattr(runtime, "_ensure_active", AsyncMock())
        lookup.has_tasks_for_out_ids.return_value = True
        with pytest.raises(ValueError, match="was submitted"):
            await runtime._create_project(cid, command, context)
        assert store.project(owner) == project
        lookup.has_tasks_for_out_ids.return_value = False
        assert (
            await runtime._create_project(cid, command, context)
        ).status == "completed"
        assert store.project(owner).plan.tasks[0].id == "second"
        assert len(product.load_snapshot().experiment_queue or ()) == 1


@pytest.mark.parametrize("pending", [False, True])
def test_next_train_cannot_silently_inherit_sft(
    preparation_setup, ready_request, pending, monkeypatch
):
    store, owner, policy = preparation_setup
    service = Preparations(store)
    first = service.set_plan(owner, ready_request, policy, 0)
    store.activate(owner, first.revision, "first-start")
    current = store.get(owner)
    train = ready_request.plan.stages[0].model_copy(update={"kind": "train"})
    placeholder = train.model_copy(
        update={
            "id": "rl_after_sft",
            "enabled": False,
            "placeholder": True,
        }
    )
    parent = ready_request.plan.model_copy(update={"stages": (train, placeholder)})
    current = current.model_copy(update={"plan": parent, "training_method": "sft"})
    if pending:
        current = current.model_copy(
            update={
                "phase": "ready",
                "plan": ready_request.plan,
                "plan_history": current.archive_active_plan(),
            }
        )
    monkeypatch.setattr(store, "get", lambda _: current)
    request = next_request(ready_request)
    body = request.model_dump(mode="json")
    body["plan"]["stages"][0]["kind"] = "train"
    body["plan"]["tasks"][0]["kind"] = "train_run"
    body.pop("training_method", None)

    def missing():
        return any(
            issue["field"] == "training_method" and "rule_rl" in issue["correction"]
            for issue in plan_issues(body, policy, current, SetIterationPlan)
        )

    assert missing()
    with pytest.raises(ValueError, match="top-level training_method"):
        service.set_iteration_plan(
            owner, SetIterationPlan.model_validate(body), policy, current.revision
        )
    for method in ("rule_rl", "rubric_rl", "sft"):
        body["training_method"] = method
        assert not missing()
    assert not any(
        issue["field"] == "training_method"
        for issue in plan_issues(
            request.model_dump(mode="json"), policy, current, SetIterationPlan
        )
    )
