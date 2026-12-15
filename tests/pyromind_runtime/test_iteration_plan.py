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
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.domain.commands import CreateProjectCommand
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import PlanConflictError
from pyromind_runtime.domain.preparation import (
    PREPARATION_TOOLS,
    PlanExtensionRecord,
    SetIterationPlan,
)
from pyromind_runtime.domain.snapshot import TaskRunProgress, TimelineOperation
from pyromind_runtime.domain.task_correlation import TaskCorrelation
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
    body["start_execution"] = True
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
    assert updated.plan_history[0].plan == original.plan
    assert updated.plan_history[0].plan_sequence == original.plan_sequence
    assert updated.plan_history[0].entry_task == first.entry_task
    assert store.get(owner) == updated.model_copy(update={"phase": "active"})
    with pytest.raises(PlanConflictError):
        service.set_iteration_plan(
            owner, next_request(ready_request), policy, first.revision
        )
    with pytest.raises(ValueError, match="new task IDs"):
        service.set_iteration_plan(
            owner, next_request(ready_request), policy, updated.revision
        )
    with pytest.raises(PlanConflictError):
        store.save(owner, updated, updated.revision)


@pytest.mark.parametrize("active", [True, False])
async def test_runtime_iteration_keeps_history_and_uses_new_context(
    preparation_setup, ready_request, tmp_path, monkeypatch, active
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
    original = store.activate(owner, first.revision, "first-start", cluster="test")
    context = RequestContext(
        user_id=owner.user_id,
        profile_id=owner.profile_id,
        x_cluster="test",
        preparation_revision=first.revision,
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
                tool_allowlist=("set_iteration_plan",),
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
        runtime._record_execution(product, old)
        body = next_request(ready_request).model_dump(mode="json")
        if active:
            with pytest.raises(ValueError, match="settle"):
                await runtime.preparation_call(
                    owner.conversation_id, "set_iteration_plan", body, context
                )
            assert store.project(owner) == original
            return
        result = await runtime.preparation_call(
            owner.conversation_id, "set_iteration_plan", body, context
        )
        assert result["phase"] == "ready"
        assert result["approval_required"] is True
        assert result["project_id"] == original.project_id
        assert result["revision"] == original.plan_sequence + 1
        assert store.project(owner) == original
        assert not product.load_snapshot().experiment_queue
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
            f"project-start:{original.project_id}:{result['plan_sequence']}"
        )
        project = store.project(owner)
        assert project is not None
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
        assert TaskCorrelation.model_validate_json(address).execution == reference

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
        assert recovered.external_tasks[0].task_id == "431"
        assert recovered.experiment_executions is not None
        second = next(
            r for r in recovered.experiment_executions if r.task_id == "second"
        )
        assert second.platform_task_id == "431"
        assert old in recovered.experiment_executions
        with pytest.raises(PermissionError):
            await runtime.preparation_call(
                owner.conversation_id,
                "set_iteration_plan",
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
        ({"state": "running"}, (), False),
        ({"role_id": "other"}, (), False),
        ({"plan_attempt": 2}, (), False),
        ({"task_id": "another"}, (), False),
    ],
)
def test_previous_preparation_with_verified_retry(changes, external, expected):
    project: Any = SimpleNamespace(project_id="p", plan_sequence=3)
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
