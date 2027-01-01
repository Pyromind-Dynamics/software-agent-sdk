import json
from types import SimpleNamespace

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.echomind_notices import ready_plan_continuation
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.preparation import SetIterationPlan
from pyromind_runtime.domain.snapshot import TaskRunProgress
from pyromind_runtime.ports.harness import DelegatedRole, SessionSpec

from .fake_adapter import FakeAdapter
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)


@pytest.fixture
async def deferred_plan_case(preparation_setup, ready_request, tmp_path, monkeypatch):
    preparations, owner, policy = preparation_setup
    body = ready_request.model_dump(mode="json")
    body["plan"]["stages"].append(
        {
            "id": "future",
            "kind": "future",
            "name": "Later work",
            "enabled": False,
            "placeholder": True,
        }
    )
    first = body["plan"]["tasks"][0]
    first["outputs"] = [
        {"name": "result", "kind": "annotation"},
        {"name": "report", "kind": "report"},
    ]
    body["plan"]["tasks"].append({**first, "id": "prepare_reader"})
    request = ready_request.model_validate(body)
    saved = Preparations(preparations).set_plan(owner, request, policy, 0)
    project = preparations.activate(owner, saved.revision, "start", cluster="test")
    adapter = FakeAdapter()
    root = tmp_path / "conversations"
    runtime = ConversationRuntime(root, adapter, preparation_store=preparations)
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test"
    )
    await runtime.create_conversation(
        SessionSpec(
            conversation_id=owner.conversation_id,
            user_id=owner.user_id,
            profile_id=owner.profile_id,
            workspace_root=str(root / owner.conversation_id),
            preparation_policy=policy,
            delegated_roles=(DelegatedRole(name="eval"),),
            command_allowlist=("enqueue_task",),
        ),
        context,
    )
    monkeypatch.setattr(runtime, "_schedule_notification_retry", lambda _: None)
    store = runtime._store(owner.conversation_id)
    active = runtime._active[owner.conversation_id]
    runs = []
    for task in project.plan.tasks:
        run = ExperimentExecutionView(
            run_id=f"{project.project_id}:{task.id}:1",
            project_id=project.project_id,
            plan_sequence=project.plan_sequence,
            plan_attempt=1,
            task_id=task.id,
            task_name=task.name,
            stage_id=task.stage_id,
            role_id="main",
            state="succeeded",
            report_required=True,
            report_state="ready",
            execution_outputs={"result": f"/workspace/{task.id}/result.json"},
            delivery_outputs={"report": f"/workspace/{task.id}/report.json"},
            artifacts=({"artifact_id": f"report-{task.id}"},),
        )
        runtime._record_execution(store, run)
        runs.append(run)
    try:
        yield SimpleNamespace(
            runtime=runtime,
            store=store,
            active=active,
            project=project,
            runs=runs,
            owner=owner,
            policy=policy,
            preparations=preparations,
            adapter=adapter,
        )
    finally:
        await runtime.close()


def test_final_report_can_trigger_planning_after_an_earlier_stage_notice(
    deferred_plan_case,
):
    case = deferred_plan_case
    snapshot = case.store.load_snapshot().model_copy(
        update={
            "task_runs": {
                "old-notice": TaskRunProgress(
                    task_id="report-handoff:report-first", status="idle", seq=1
                )
            }
        }
    )
    result = ready_plan_continuation(snapshot, case.project)
    assert result is not None
    task_id, instruction = result
    assert str(case.project.plan_sequence) in task_id
    assert "set_iteration_plan" in instruction
    assert "Stop for user confirmation" in instruction
    assert "Do not submit platform jobs" in instruction
    evidence = json.loads(instruction.split("authorization:\n", 1)[1])
    assert [t["task_id"] for t in evidence["completed_tasks"]] == [
        "first",
        "prepare_reader",
    ]
    assert evidence["completed_tasks"][1]["report_ids"] == ["report-prepare_reader"]
    assert evidence["deferred_stages"][0]["id"] == "future"


@pytest.mark.parametrize(
    "blocked",
    [
        "registering",
        "registration_failed",
        "retry",
        "old_round",
        "foreign_project",
        "paused",
        "no_placeholder",
    ],
)
def test_planning_requires_current_complete_tasks_and_registered_reports(
    deferred_plan_case, blocked
):
    case = deferred_plan_case
    snapshot = case.store.load_snapshot()
    project = case.project
    runs = list(case.runs)
    if blocked in {"registering", "registration_failed"}:
        runs[-1] = runs[-1].model_copy(update={"report_state": blocked})
    elif blocked == "retry":
        runs.append(
            runs[-1].model_copy(
                update={"run_id": "retry", "plan_attempt": 2, "state": "preparing"}
            )
        )
    elif blocked == "old_round":
        runs[-1] = runs[-1].model_copy(
            update={"plan_sequence": project.plan_sequence - 1}
        )
    elif blocked == "foreign_project":
        runs[-1] = runs[-1].model_copy(update={"project_id": "foreign"})
    elif blocked == "paused":
        snapshot = snapshot.model_copy(update={"status": "paused"})
    elif blocked == "no_placeholder":
        project = project.model_copy(
            update={
                "plan": project.plan.model_copy(
                    update={
                        "stages": tuple(
                            s for s in project.plan.stages if not s.placeholder
                        )
                    }
                )
            }
        )
    snapshot = snapshot.model_copy(update={"experiment_executions": tuple(runs)})
    assert ready_plan_continuation(snapshot, project) is None


def test_sft_followup_requires_explicit_placeholder_and_final_selection(
    deferred_plan_case,
):
    case = deferred_plan_case
    plan = case.project.plan
    train = plan.stages[0].model_copy(update={"kind": "train"})
    evaluation = train.model_copy(update={"id": "select", "kind": "eval"})
    rl = train.model_copy(
        update={"id": "rl_after_sft", "enabled": False, "placeholder": True}
    )
    selected = plan.tasks[1].model_copy(update={"stage_id": "select"})
    plan = plan.model_copy(
        update={
            "tasks": (plan.tasks[0], selected),
            "stages": (train, evaluation),
            "next_steps": ("Review RL",),
        }
    )
    project = case.project.model_copy(update={"plan": plan})
    snapshot = case.store.load_snapshot()
    assert ready_plan_continuation(snapshot, project) is None
    without_rl = ready_plan_continuation(snapshot, project, review=True)
    assert without_rl and "rule_rl" not in without_rl[1]
    project = project.model_copy(
        update={"plan": plan.model_copy(update={"stages": (train, evaluation, rl)})}
    )
    run = case.runs[1].model_copy(update={"stage_id": "select"})
    pending = run.model_copy(update={"state": "waiting_analysis"})
    assert (
        ready_plan_continuation(
            snapshot.model_copy(
                update={"experiment_executions": (case.runs[0], pending)}
            ),
            project,
        )
        is None
    )
    result = ready_plan_continuation(
        snapshot.model_copy(update={"experiment_executions": (case.runs[0], run)}),
        project,
    )
    assert result is not None
    _, instruction = result
    dialogue = ready_plan_continuation(
        snapshot.model_copy(update={"experiment_executions": (case.runs[0], run)}),
        project,
        review=True,
    )
    assert dialogue and dialogue[0].startswith("iteration-review:")
    assert "hashing weight files unless" in dialogue[1]
    assert "Do not infer unique prompt coverage" in dialogue[1]
    for notice in (instruction, dialogue[1]):
        assert "top-level training_method" in notice
        assert "training_method=rule_rl" in notice and "rubric_rl" in notice
        assert "GRPO is the optimizer" in notice
        assert "needing only a chat summary" in notice
        assert "required deliverables, new analyses and independent tests" in notice
        assert "Stop for user confirmation" in notice
    assert "rubric-elicitation" not in instruction
    assert "get_project_reward" in instruction
    assert "confirmed deterministic implementation" in instruction
    assert "zero-reward risk are already accepted" in instruction
    assert "review_iteration_reward" in instruction
    assert "Stop for user confirmation" in instruction
    assert "set_iteration_plan" in instruction
    assert "report-prepare_reader" in instruction


@pytest.mark.parametrize("approved", [True, False])
async def test_continuation_uses_only_approved_iteration_reward(
    deferred_plan_case, approved
):
    from pyromind_runtime.domain.preparation import CaseReviewReceipt, IterationReward
    from pyromind_runtime.domain.reward_bundle import RewardBundle, RewardReview
    from pyromind_runtime.domain.versions import SnapshotResult

    case = deferred_plan_case
    state = case.preparations.get(case.owner)
    review = IterationReward(
        case_review=CaseReviewReceipt(
            request_id="cases",
            baseline_run_id="init",
            batch_digest="d" * 64,
            case_ids=("one",),
        ),
        reward_review=RewardReview(
            request_id="review",
            bundle=RewardBundle(
                approval_id="next-confirmed-rule",
                manifest_digest="e" * 64,
                snapshot=SnapshotResult(storage_ref="/rubric/approved"),
                cluster=case.project.cluster or "test",
            ),
        ),
        approved=approved,
    )
    case.preparations.save_iteration_review(case.owner, state, review)
    result = await case.runtime._deferred_plan_continuation(
        case.store, case.active.context
    )
    assert result
    assert ("next-confirmed-rule" in result[1]) is approved
    assert case.preparations.project(case.owner) == case.project


async def test_completed_round_returns_to_dialogue_once_without_a_user_turn(
    deferred_plan_case,
    monkeypatch,
):
    case = deferred_plan_case
    # A complete standalone plan has no placeholder for the next experiment.
    plan = case.project.plan
    project = case.project.model_copy(
        update={
            "plan": plan.model_copy(
                update={"stages": tuple(s for s in plan.stages if s.enabled)}
            ),
            "route_evidence": "Test the sampling assumption",
        }
    )

    async def current_project(*args):
        return project

    monkeypatch.setattr(case.runtime, "get_project", current_project)
    queue = case.runtime._queue_deferred_plan_continuation
    await queue(case.active, case.store)
    assert not case.store.load_snapshot().experiment_queue
    case.active.handle = case.active.handle.model_copy(
        update={"has_dialogue_session": True}
    )
    # Re-projecting a completed historical conversation cannot initiate a turn.
    await queue(case.active, case.store)
    assert not case.store.load_snapshot().experiment_queue
    last = case.runs[-1].model_copy(
        update={
            "metrics": {"recall": 0.75},
            "report_input_paths": ("/workspace/results.json",),
        }
    )
    case.runtime._record_execution(
        case.store,
        last.model_copy(update={"report_state": "registering"}),
        invalidate_report=True,
    )
    await queue(case.active, case.store)
    assert not case.store.load_snapshot().experiment_queue
    case.runtime._record_execution(case.store, last)
    await case.runtime._publish_artifacts(
        case.owner.conversation_id, case.active.context
    )
    await queue(case.active, case.store)
    (item,) = case.store.load_snapshot().experiment_queue
    assert item["kind"] == "iteration_review"
    assert "recall" not in item["instruction"]
    # The durable queue owns delivery from here on, including after a restart.
    case.active.completed_plan_tasks.clear()
    case.store.append(
        ProductEvent(
            type="message.completed",
            conversation_id=case.owner.conversation_id,
            task_id="report-handoff:report-prepare_reader",
            payload={
                "message_id": "published",
                "role": "assistant",
                "project_reply": "Reader scored 75%",
                "content": [{"type": "text", "text": "Reader scored 75%"}],
            },
        )
    )
    await case.runtime._dispatch_queued_tasks(case.active, case.store)
    ((_, notice, _),) = case.adapter.external_task_notifications
    assert notice.recipient == "dialogue"
    assert notice.origin == "scheduler"
    assert notice.visible_text is None
    assert "Test the sampling assumption" in notice.hidden_text
    assert (
        "recall" in notice.hidden_text
        and "/workspace/results.json" in notice.hidden_text
    )
    assert "report-prepare_reader" in notice.hidden_text
    assert "Reader scored 75%" in notice.hidden_text
    assert not case.store.load_snapshot().experiment_queue
    case.store.append(
        ProductEvent(
            type="status.changed",
            conversation_id=case.owner.conversation_id,
            task_id=notice.task_id,
            run_id="decision",
            payload={"status": "idle"},
        )
    )
    await queue(case.active, case.store)
    assert not case.store.load_snapshot().experiment_queue
    assert case.preparations.get(case.owner).phase == "active"


@pytest.mark.parametrize("blocked", ["pending", "paused", "foreign", "new_attempt"])
def test_dialogue_review_requires_complete_current_round(deferred_plan_case, blocked):
    case = deferred_plan_case
    snapshot = case.store.load_snapshot()
    runs = list(case.runs)
    if blocked == "pending":
        runs.pop()
    elif blocked == "paused":
        snapshot = snapshot.model_copy(update={"automatic_turns_suspended": True})
    elif blocked == "foreign":
        runs[-1] = runs[-1].model_copy(update={"project_id": "other"})
    else:
        runs.append(
            runs[-1].model_copy(update={"plan_attempt": 2, "state": "waiting_platform"})
        )
    snapshot = snapshot.model_copy(update={"experiment_executions": tuple(runs)})
    assert ready_plan_continuation(snapshot, case.project, review=True) is None


async def test_runtime_queues_once_after_last_report_and_dispatches_planning(
    deferred_plan_case,
):
    case = deferred_plan_case
    last = case.runs[-1]
    case.runtime._record_execution(
        case.store,
        last.model_copy(update={"report_state": "registering"}),
        invalidate_report=True,
    )
    await case.runtime._queue_deferred_plan_continuation(case.active, case.store)
    assert not case.store.load_snapshot().experiment_queue
    case.runtime._record_execution(case.store, last)
    await case.runtime._queue_deferred_plan_continuation(case.active, case.store)
    await case.runtime._queue_deferred_plan_continuation(case.active, case.store)
    queued = case.store.load_snapshot().experiment_queue
    assert len(queued or ()) == 1
    assert queued[0]["kind"] == "requirement"
    await case.runtime._dispatch_queued_tasks(case.active, case.store)
    assert len(case.adapter.external_task_notifications) == 1
    notification = case.adapter.external_task_notifications[0][1]
    assert notification.origin == "scheduler"
    assert "set_iteration_plan" in notification.hidden_text
    assert not case.store.load_snapshot().experiment_queue
    assert case.preparations.get(case.owner).phase == "active"
    assert all(not s.enabled for s in case.project.plan.stages if s.placeholder)


@pytest.mark.parametrize("confirm", [False, True])
@pytest.mark.parametrize("dialogue", [False, True])
async def test_pending_or_new_plan_discards_an_old_planning_notification(
    deferred_plan_case, ready_request, confirm, dialogue
):
    case = deferred_plan_case
    case.active.handle = case.active.handle.model_copy(
        update={"has_dialogue_session": dialogue}
    )
    last = case.runs[-1]
    case.runtime._record_execution(
        case.store, last.model_copy(update={"run_id": "retry", "plan_attempt": 2})
    )
    await case.runtime._queue_deferred_plan_continuation(case.active, case.store)
    assert case.store.load_snapshot().experiment_queue
    body = ready_request.model_dump(mode="json")
    body["plan"]["tasks"][0]["id"] = "new_task"
    body["entry_task_id"] = "new_task"
    next_plan = Preparations(case.preparations).set_iteration_plan(
        case.owner,
        SetIterationPlan.model_validate(body),
        case.policy,
        case.project.plan_sequence,
    )
    if confirm:
        case.preparations.activate(
            case.owner, next_plan.revision, "next", cluster="test"
        )
    await case.runtime._dispatch_queued_tasks(case.active, case.store)
    assert not case.store.load_snapshot().experiment_queue
    assert not case.adapter.external_task_notifications
    assert case.preparations.get(case.owner).revision == next_plan.revision


async def test_training_continuation_keeps_data_receipts_and_checks_local_evidence(
    deferred_plan_case,
    monkeypatch,
):
    from pyromind_runtime.application.plan_execution import (
        delivery_rows,
        pending_preflight_report,
        plan_evidence_instruction,
    )
    from pyromind_runtime.domain.experiment_plans import ExperimentContext
    from pyromind_runtime.domain.preparation import ProjectPlanRevision

    case = deferred_plan_case
    previous = case.project.plan.model_dump(mode="json")
    previous["stages"][0]["kind"] = "dataset"
    previous["stages"][1]["kind"] = "train"
    history = ProjectPlanRevision(
        plan_sequence=case.project.plan_sequence,
        plan=ExperimentContext.model_validate(previous),
        entry_task=case.preparations.get(case.owner).entry_task,
    )
    check = dict(
        id="check",
        stage_id="checks",
        kind="clean_label",
        name="Capacity",
        outputs=[
            dict(name="result", kind="config"),
            dict(name="report", kind="report"),
        ],
    )
    mapping = dict(
        check,
        id="mapping",
        name="Export",
        outputs=[dict(name="result", kind="dataset")],
    )
    train = dict(
        id="fit",
        stage_id="training",
        kind="train_run",
        name="Fit",
        inputs=[
            dict(task_id=t["id"], output_name="result", name=t["id"])
            for t in (check, mapping)
        ],
    )
    body = dict(
        goal="Train",
        stages=[
            dict(id="checks", kind="dataset", name="Prepare"),
            dict(id="training", kind="train", name="Train"),
        ],
        tasks=[check, mapping, train],
        edges=[dict(source="checks", target="training")],
    )
    request = SetIterationPlan.model_validate(dict(plan=body, entry_task_id="check"))
    plan = request.plan.model_copy(
        update={
            "tasks": tuple(
                t.model_copy(
                    update={"requires_dataset_studio": t.kind == "clean_label"}
                )
                for t in request.plan.tasks
            )
        }
    )
    project = case.project.model_copy(
        update={
            "plan_history": (history,),
            "plan_sequence": history.plan_sequence + 1,
            "plan": plan,
        }
    )
    preflight, export, fit = plan.tasks
    assert not project.needs_dataset_studio(preflight)
    assert project.needs_dataset_studio(export)
    assert project.model_copy(update={"plan_history": ()}).needs_dataset_studio(
        preflight
    )
    assert preflight.requires_dataset_studio
    instructions = plan_evidence_instruction(project)
    assert "['check']" in instructions
    assert "Pending does not request a report" in instructions

    async def current_project(*args):
        return project

    monkeypatch.setattr(case.runtime, "get_project", current_project)
    main_policy = case.policy.model_copy(update={"allowed_roles": ()})
    monkeypatch.setattr(
        type(case.store), "preparation_policy", lambda self: main_policy
    )
    monkeypatch.setattr(
        type(case.store), "access_policy", lambda self: {"delegated_roles": ()}
    )
    sdk = await case.runtime.platform_sdk_context(
        project.conversation_id,
        RequestContext(
            user_id=case.owner.user_id,
            profile_id=case.owner.profile_id,
            x_cluster="test",
        ),
    )
    entries = {e["task_id"]: e for e in json.loads(sdk["PYROMIND_PROJECT_EXECUTIONS"])}
    assert entries["check"]["outputs"] == check["outputs"]
    assert entries["mapping"]["requires_dataset_studio"]
    assert "dataset_preflight" not in entries["mapping"]
    runs = tuple(
        case.runs[0].model_copy(
            update={
                "task_id": task.id,
                "stage_id": task.stage_id,
                "run_id": f"{project.project_id}:{task.id}:1",
                "plan_sequence": project.plan_sequence,
            }
        )
        for task in (preflight, export)
    )
    snapshot = case.store.load_snapshot().model_copy(
        update={"experiment_executions": runs}
    )
    record = dict(
        id=preflight.id,
        stage_id=preflight.stage_id,
        attempt=1,
        business_status="pending",
        verified_outputs=runs[0].execution_outputs,
        evidence_paths=["/workspace/check/evidence.json"],
    )
    queued = runs[0].model_copy(
        update={
            "state": "queued",
            "report_state": "not_started",
            "artifacts": (),
            "delivery_outputs": {},
        }
    )
    submitted = queued.model_copy(
        update={
            "task_id": fit.id,
            "stage_id": fit.stage_id,
            "run_id": f"{project.project_id}:{fit.id}:1",
            "platform_task_id": "42",
            "state": "cancelled",
        }
    )
    assert pending_preflight_report(project, preflight, queued, record, (submitted,))
    assert not pending_preflight_report(project, preflight, queued, record, ())
    assert not pending_preflight_report(
        project,
        preflight,
        queued,
        record,
        (submitted.model_copy(update={"plan_sequence": history.plan_sequence}),),
    )
    assert not pending_preflight_report(
        project,
        preflight,
        queued.model_copy(update={"execution_outputs": {}}),
        record,
        (submitted,),
    )
    assert not pending_preflight_report(
        project, preflight, queued, {**record, "evidence_paths": []}, (submitted,)
    )
    assert not pending_preflight_report(project, export, queued, record, (submitted,))
    ready = runs[0].model_copy(update={"stage_snapshot": {"kind": "dataset"}})
    assert (
        delivery_rows(project, [record], (ready,))[0]["business_status"] == "completed"
    )
    assert case.runtime._submission_prerequisites(
        case.store, snapshot, project, fit
    ) == ["mapping"]
    assert case.runtime._submission_prerequisites(
        case.store, case.store.load_snapshot(), project, fit
    ) == ["check", "mapping"]

    for missing in (
        {"execution_outputs": {}},
        {"report_state": "running"},
        {"state": "preparing"},
    ):
        incomplete = snapshot.model_copy(
            update={
                "experiment_executions": (runs[0].model_copy(update=missing), runs[1])
            }
        )
        assert case.runtime._submission_prerequisites(
            case.store, incomplete, project, fit
        ) == ["check", "mapping"]

    # A new draft must put config checks in Train, without changing the active plan.
    state = case.preparations.get(case.owner).model_copy(update={"plan": history.plan})
    monkeypatch.setattr(case.preparations, "get", lambda owner: state)
    service = Preparations(case.preparations)
    with pytest.raises(ValueError, match="inside Train"):
        service.set_iteration_plan(case.owner, request, case.policy, state.revision)


def test_review_timing_requires_a_matching_workflow_attempt(deferred_plan_case):
    from pyromind_runtime.domain.snapshot import ExternalTaskState

    case = deferred_plan_case
    run = case.runs[0].model_copy(update={"platform_task_id": "4888"})
    snap = case.store.load_snapshot()
    task = ExternalTaskState.model_validate(
        {
            "task_id": "4888",
            "x_cluster": "test",
            "kind": "workflow_run",
            "status": "succeeded",
            "submitted_at": "2027-01-01T01:00:00+08:00",
            "updated_at": "2026-12-31T17:01:01Z",
            "correlation": {
                "type": "main",
                "task_kind": "workflow_run",
                "cluster": "test",
                "conversation_id": snap.conversation_id,
                "execution": {
                    "project_id": run.project_id,
                    "plan_sequence": run.plan_sequence,
                    "task_id": run.task_id,
                    "attempt": 1,
                },
            },
        }
    )
    for expected, change in [
        (True, {}),
        (False, {"plan_attempt": 2}),
        (False, {"platform_task_id": "4889"}),
    ]:
        result = ready_plan_continuation(
            snap.model_copy(
                update={
                    "external_tasks": (
                        task,
                        task.model_copy(update={"x_cluster": "wrong"}),
                    ),
                    "experiment_executions": (
                        run.model_copy(update=change),
                        case.runs[1],
                    ),
                }
            ),
            case.project,
            review=True,
        )
        assert result
        evidence = json.loads(result[1].split("\n", 1)[1])
        assert evidence.get("workflow_timings", []) == (
            [
                {
                    "task_id": run.task_id,
                    "studio_task_id": "4888",
                    "plan_sequence": run.plan_sequence,
                    "submission_to_observation_ms": 61000,
                }
            ]
            if expected
            else []
        )


@pytest.mark.parametrize(
    "cluster, status, visible",
    [
        ("test", "completed", True),
        ("other", "completed", False),
        ("test", "submitted", False),
    ],
)
async def test_iteration_review_includes_only_bound_init_elapsed(
    deferred_plan_case, cluster, status, visible
):
    from pyromind_runtime.domain.preparation import PreparationBaseline
    from pyromind_runtime.domain.snapshot import ExternalTaskState

    case = deferred_plan_case
    task = ExternalTaskState(
        task_id="4912",
        x_cluster=cluster,
        kind="workflow_run",
        status="succeeded",
        submitted_at="2027-01-01T04:00:00Z",
        updated_at="2027-01-01T04:03:04Z",
    )
    init = PreparationBaseline.model_validate(
        dict(
            task_id=task.task_id,
            run_id="init",
            status=status,
            cluster=cluster,
            output_dir="/workspace/init",
            request=dict(
                source_path="/workspace/source",
                dataset_path="/workspace/val.jsonl",
                dataset_sha256="a" * 64,
                model_path="/workspace/model",
                task_prompt="detect",
                dataset_mapping={},
            ),
        )
    )
    snap = case.store.load_snapshot().model_copy(update={"external_tasks": (task,)})
    project = case.project.model_copy(update={"baseline": init})
    result = ready_plan_continuation(snap, project, review=True)
    assert result
    evidence = json.loads(result[1].split("\n", 1)[1])
    assert ("baseline_timing" in evidence) == visible
    if visible:
        assert evidence["baseline_timing"]["submission_to_observation_ms"] == 184000
