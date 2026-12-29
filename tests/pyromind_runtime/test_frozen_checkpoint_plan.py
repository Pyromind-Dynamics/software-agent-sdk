import hashlib
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_eval_tasks,
    checkpoint_watch_task,
    uses_managed_checkpoint_eval,
)
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.commands import CreateProjectCommand, InputResponseCommand
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import PlanInput
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    BaselineScore,
    CaseReviewReceipt,
    IterationReward,
    PreparationBaseline,
    PreparationState,
    PreparationView,
    SetIterationPlan,
    SetPreparationPlan,
)
from pyromind_runtime.domain.reward_bundle import RewardBundle, RewardReview
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    TaskCorrelation,
)
from pyromind_runtime.domain.versions import SnapshotResult
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)
from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore
from pyromind_runtime.ports.harness import SessionSpec
from pyromind_runtime.ports.storage import EvaluationStorage

from .fake_adapter import FakeAdapter
from .test_model_evaluation_plan import _post_training_project
from .test_preparation import preparation_setup as preparation_setup


@pytest.fixture
def frozen_plan(preparation_setup):
    store, owner, _ = preparation_setup
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    reward = RewardBundle(
        approval_id="review",
        manifest_digest="a" * 64,
        snapshot=SnapshotResult(storage_ref="/reward"),
        cluster="test",
    )
    baseline = PreparationBaseline(
        run_id="init",
        task_id="100",
        output_dir="/init",
        status="completed",
        cluster="test",
        predictions_sha256="b" * 64,
        sample_ids=("first", "second"),
        scoring=BaselineScore(
            run_id="score",
            output_dir="/init/score",
            status="completed",
            reward_directory="/reward",
            reward_manifest_sha256=reward.manifest_digest,
        ),
        request=BaselineInputs(
            source_path="/workspace/raw",
            dataset_path="/workspace/test.jsonl",
            dataset_sha256="d" * 64,
            model_path="/workspace/model",
            task_prompt="Identify the object",
            dataset_mapping={},
        ),
    )
    state = PreparationState(baseline=baseline, approved_reward=reward)
    store.save(owner, state, 0)
    return store, owner, policy


def _request(*sources):
    plan = _post_training_project("final_model", sources).plan
    data, *other = plan.resources
    data = data.model_copy(update={"storage_path": "/workspace/test.jsonl"})
    return SetPreparationPlan(
        training_method="rubric_rl",
        entry_task_id="train",
        plan=plan.model_copy(
            update={"goal": "Improve accuracy", "resources": (data, *other)}
        ),
    )


@pytest.mark.parametrize("sources", [(), ("validation",), ("validation", "holdout")])
def test_one_frozen_selection_per_train_and_only_explicit_holdout(frozen_plan, sources):
    store, owner, policy = frozen_plan
    request = _request(*sources)
    saved = Preparations(store).set_plan(
        owner, request, policy, 1, require_checkpoint_eval=True
    )
    project = store.activate(owner, saved.revision, "start", cluster="test")
    assert uses_managed_checkpoint_eval(project)
    train, selection, *tests = project.plan.tasks
    assert selection.kind == "analysis"
    assert selection.inputs[0].name == "checkpoint_source"
    assert selection.inputs[1].resource_id == train.inputs[0].resource_id
    assert {o.name for o in selection.outputs} == {"selected_model", "selection_report"}
    assert checkpoint_eval_tasks(project, policy) == {selection.id: train.id}
    if sources:
        assert selection.id == "validation"
    if "holdout" in sources:
        [test] = tests
        assert test.inputs[0].task_id == selection.id
        assert test.inputs[0].output_name == "selected_model"
    else:
        assert not tests
    config = {
        "node_id": selection.id,
        "sample_data": "/workspace/test.jsonl",
        "managed": True,
    }
    watch = {"training_node": train.id, "config": config}
    assert checkpoint_watch_task(project, policy, watch) is None
    frozen = project.reward_bundle.approval_result()["frozen_reward"]
    config["frozen_reward"] = frozen
    assert checkpoint_watch_task(project, policy, watch) == selection
    ordinary = project.model_copy(update={"reward_bundle": None})
    assert checkpoint_watch_task(ordinary, policy, watch) is None
    config["frozen_reward"] = {**frozen, "manifest_sha256": "b" * 64}
    assert checkpoint_watch_task(project, policy, watch) is None
    config["managed"] = False
    assert checkpoint_watch_task(project, policy, watch) == selection


def test_validation_alias_does_not_generate_a_second_test(frozen_plan):
    store, owner, policy = frozen_plan
    request = _request("subset")
    data, alias, holdout = request.plan.resources
    alias = alias.model_copy(update={"storage_path": data.storage_path})
    plan = request.plan.model_copy(update={"resources": (data, alias, holdout)})
    saved = Preparations(store).set_plan(
        owner,
        request.model_copy(update={"plan": plan}),
        policy,
        1,
        require_checkpoint_eval=True,
    )
    assert saved.plan is not None
    train, selection = saved.plan.tasks
    assert selection.id == "subset"
    assert selection.inputs[1].resource_id == train.inputs[0].resource_id


@pytest.mark.parametrize("overlap", [False, True])
def test_frozen_validation_must_match_init_and_stay_out_of_train(frozen_plan, overlap):
    store, owner, policy = frozen_plan
    request = _request()
    [train] = request.plan.tasks
    inputs = (
        (*train.inputs, PlanInput(name="train_data", resource_id="validation"))
        if overlap
        else (PlanInput(name="training_validation", resource_id="subset"),)
    )
    train = train.model_copy(update={"inputs": inputs})
    plan = request.plan.model_copy(update={"tasks": (train,)})
    with pytest.raises(
        ValueError, match="training_validation" if overlap else "test.jsonl"
    ):
        Preparations(store).set_plan(
            owner,
            request.model_copy(update={"plan": plan}),
            policy,
            1,
            require_checkpoint_eval=True,
        )
    assert store.get(owner).plan is None


@pytest.mark.parametrize("method", ["sft", "rule_rl"])
def test_other_training_routes_use_the_same_init_file(frozen_plan, method):
    store, owner, policy = frozen_plan
    request = _request().model_copy(update={"training_method": method})
    spec = TrainingDataSpec(
        splits={"train": "/workspace/subset.jsonl"},
        train_fields={"messages_field": "messages"},
        split_unit="record",
    )

    def submit(dataset):
        [train] = request.plan.tasks
        inputs = (
            PlanInput(name="train_data", resource_id="subset"),
            PlanInput(name="training_validation", resource_id=dataset),
        )
        train = train.model_copy(
            update={
                "inputs": inputs,
                "training_data": spec if method == "sft" else None,
            }
        )
        plan = request.plan.model_copy(update={"tasks": (train,)})
        return Preparations(store).set_plan(
            owner,
            request.model_copy(update={"plan": plan}),
            policy,
            1,
            training_verifier=lambda _: {},
            require_checkpoint_eval=True,
        )

    with pytest.raises(ValueError, match="baseline dataset /workspace/test.jsonl"):
        submit("holdout")
    assert submit("validation").phase == "ready"


@pytest.mark.parametrize("missing", [False, True])
def test_frozen_plan_requires_matching_init_scores(frozen_plan, missing):
    store, owner, policy = frozen_plan
    state = store.get(owner)
    baseline = state.baseline
    assert baseline and baseline.scoring
    stale = baseline.scoring.model_copy(update={"reward_manifest_sha256": "f" * 64})
    baseline = baseline.model_copy(update={"scoring": None if missing else stale})
    store.save(owner, state.model_copy(update={"baseline": baseline}), 1)
    with pytest.raises(ValueError, match="Missing verified baseline scores"):
        Preparations(store).set_plan(
            owner, _request(), policy, 2, require_checkpoint_eval=True
        )
    assert store.get(owner).plan is None


def test_frozen_iteration_keeps_approved_studio_plan_in_history(frozen_plan):
    store, owner, policy = frozen_plan
    preparations = Preparations(store)
    request = _request("validation")
    old = preparations.set_plan(owner, request, policy, 1)
    original = store.activate(owner, old.revision, "start", cluster="test")
    assert not uses_managed_checkpoint_eval(original)
    train = request.plan.tasks[0].model_copy(update={"id": "train_again"})
    plan = _request().plan.model_copy(update={"tasks": (train,)})
    iteration = preparations.set_iteration_plan(
        owner,
        SetIterationPlan(plan=plan, entry_task_id=train.id),
        policy,
        old.revision,
        require_checkpoint_eval=True,
    )
    assert iteration.plan_history[0].plan == original.plan == request.plan
    assert iteration.plan_history[0].baseline == original.baseline
    assert iteration.plan_history[0].reward_bundle == original.reward_bundle
    assert iteration.phase == "ready" and store.project(owner) == original
    store.activate(owner, iteration.revision, "confirm", cluster=original.cluster)
    assert uses_managed_checkpoint_eval(store.project(owner))


@pytest.mark.parametrize("reuse_baseline", [True, False])
def test_restart_archives_frozen_evidence_but_never_reuses_scores(
    frozen_plan, reuse_baseline
):
    store, owner, policy = frozen_plan
    first = Preparations(store).set_plan(owner, _request("validation"), policy, 1)
    project = store.activate(owner, first.revision, "start", cluster="test")
    assert project.baseline and project.baseline.scoring and project.reward_bundle
    draft = store.restart_preparation(
        owner, first.revision, cluster="test", reuse_baseline=reuse_baseline
    )
    assert store.get(owner) == draft
    assert draft.phase == "collecting"
    assert draft.approved_reward is draft.reward_approval_id is None
    assert draft.plan is draft.entry_task is None
    assert draft.training_method is None
    if reuse_baseline:
        assert draft.baseline == project.baseline.model_copy(update={"scoring": None})
    else:
        assert draft.baseline is None
    [previous] = draft.plan_history
    assert previous.plan_sequence == project.plan_sequence
    assert previous.baseline == project.baseline
    assert previous.reward_bundle == project.reward_bundle
    assert previous.training_method == "rubric_rl"
    view = PreparationView.from_state(draft, policy)
    assert view.plan_history[0].reward_bundle is None
    assert view.plan_history[0].plan == project.plan


async def test_revised_reward_switches_only_with_verified_init(
    frozen_plan, tmp_path, monkeypatch
):
    store, owner, policy = frozen_plan
    scope = owner.conversation_id
    ctx = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test"
    )
    raw = b'{"id":"first","prediction":"ok"}\n{"id":"second","prediction":"bad"}\n'
    digest = hashlib.sha256(raw).hexdigest()
    state = store.get(owner)
    baseline = state.baseline.model_copy(update={"predictions_sha256": digest})
    store.save(owner, state.model_copy(update={"baseline": baseline}), state.revision)
    first = Preparations(store).set_plan(
        owner, _request(), policy, 2, require_checkpoint_eval=True
    )
    original = store.activate(owner, first.revision, "start", cluster="test")
    snapshots = FileArtifactSnapshots(tmp_path / "artifacts")
    storage = Mock(spec=EvaluationStorage)
    storage.read.side_effect = lambda path: snapshots.path(path, ctx).read_bytes()
    adapter = FakeAdapter()
    adapter.capabilities = adapter.capabilities.model_copy(
        update={"user_input_reply": True}
    )
    runtime = ConversationRuntime(
        tmp_path / "conversations",
        adapter,
        preparation_store=store,
        versions=Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots),
        evaluation_storage_factory=lambda _: storage,
    )
    runtime.checkpoint_evaluations = CheckpointEvaluations(tmp_path)
    monkeypatch.setattr(runtime, "_schedule_notification_retry", lambda _: None)
    tool = "review_iteration_reward"
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=scope,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(tmp_path / "conversations" / scope),
                user_input_enabled=True,
                preparation_policy=policy,
                tool_allowlist=(tool, "set_iteration_plan", "run_checkpoint_eval"),
            ),
            ctx,
        )
        await runtime._ensure_active(scope, ctx)
        folder = tmp_path / "conversations" / scope / "public_data/rubric_work"
        folder.mkdir(parents=True, exist_ok=True)
        html = "<p>ok</p>"
        (folder / "case.html").write_text(html)
        (folder / "task_prompt.md").write_text(baseline.request.task_prompt)
        (folder / "rubric.json").write_text(
            '{"items":[{"criterion":"exact"}],"aggregation":"mean"}'
        )
        (folder / "reward.py").write_text(
            "def parse_record(row): return row\n"
            "def score_case(case, response): return float(response == 'ok')\n"
            "def studio_reward(completions, **kw):\n"
            "    return [score_case({}, c) for c in completions]"
        )
        batch = json.dumps(
            dict(
                baseline_run_id=baseline.run_id,
                predictions_sha256=digest,
                cases=[
                    {
                        "case_id": "first",
                        "overall_score": 1,
                        "html_artifact": {
                            "path": "public_data/rubric_work/case.html",
                            "sha256": hashlib.sha256(html.encode()).hexdigest(),
                        },
                        "criteria": [
                            dict(
                                id="exact",
                                label="exact",
                                levels=["0", "1"],
                                machine_level="1",
                                reason="ok",
                            )
                        ],
                    }
                ],
            )
        )
        (folder / "batch.json").write_text(batch)
        args: JsonObject = dict(
            batch_path="public_data/rubric_work/batch.json",
            batch_sha256=hashlib.sha256(batch.encode()).hexdigest(),
            candidate_directory=".",
        )
        with pytest.raises(PermissionError):
            await runtime.preparation_review(
                scope, tool, args, "foreign", replace(ctx, profile_id="other")
            )
        card = await runtime.preparation_review(scope, tool, args, "r2", ctx)
        assert card.request and not store.get(owner).next_reward
        assert store.project(owner) == original
        product = runtime._store(scope)
        product.append(
            ProductEvent(
                conversation_id=scope,
                type="input.requested",
                payload={"request_id": "r2", **card.request.model_dump(mode="json")},
            )
        )
        await runtime.submit_command(
            scope,
            InputResponseCommand.model_validate(
                dict(
                    request_id="r2",
                    command_id="approve",
                    status="answered",
                    answers=[
                        dict(question_id="first", option_id="correct"),
                        dict(question_id="reward_bundle", option_id="approve"),
                    ],
                )
            ),
            ctx,
        )
        approved = store.get(owner)
        reward = approved.next_reward
        assert reward and reward.approval_result() == card.accepted_result
        assert store.project(owner) == original
        env = await runtime.platform_sdk_context(scope, ctx)
        assert env["PYROMIND_EVAL_SUBAGENT_ONLY"] == "1"
        contexts = json.loads(env["PYROMIND_TASK_CONTEXTS"])
        assert "evaluation" not in contexts
        correlation = product.resolve_task_correlation(contexts["baseline_score"])
        ctx = replace(ctx, preparation_revision=approved.revision)
        request = _request().plan.model_dump(mode="json")
        request["tasks"][0]["id"] = "second_train"
        body: JsonObject = dict(
            plan=request,
            entry_task_id="second_train",
            reward_approval_id=reward.approval_id,
        )

        async def advance():
            return await runtime.preparation_call(
                scope, "set_iteration_plan", body, ctx
            )

        with pytest.raises(ValueError, match="baseline_score"):
            await advance()
        run_id = str(uuid4())
        output = f"/agent-runs/{scope}/scores/{run_id}"
        body["baseline_score"] = dict(run_id=run_id, task_id="200", output_dir=output)
        with pytest.raises(ValueError, match="callback"):
            await advance()
        await runtime.deliver_external_task_status(
            scope,
            task_id="200",
            status="succeeded",
            correlation=correlation,
            trusted_platform=True,
            auto_run=False,
        )
        folder = snapshots.path(output, ctx)
        (folder / "steps/0").mkdir(parents=True)
        source = snapshots.path("/init/predictions.jsonl", ctx)
        source.parent.mkdir()
        source.write_bytes(raw)
        (folder / "steps/0/predictions.jsonl").write_bytes(
            raw.replace(b'"}', b'","overall_score":1}')
        )
        result = dict(
            run_id=run_id,
            reward_manifest_sha256="a" * 64,
            steps=[
                dict(
                    role="baseline",
                    metrics=dict(
                        source_sha256=digest, request_count=0, completed_scores=2
                    ),
                )
            ],
        )
        (folder / "batch_result.json").write_text(json.dumps(result))
        with pytest.raises(ValueError, match="differs from the approved"):
            await advance()
        assert store.project(owner) == original
        result["reward_manifest_sha256"] = reward.manifest_digest
        (folder / "batch_result.json").write_text(json.dumps(result))
        await advance()
        proposed = store.get(owner)
        assert proposed.phase == "ready" and store.project(owner) == original
        store.activate(owner, proposed.revision, "confirm", cluster=original.cluster)
        project = store.project(owner)
        assert project.project_id == original.project_id
        assert project.plan_sequence == original.plan_sequence + 1
        assert project.reward_bundle == reward
        assert uses_managed_checkpoint_eval(project)
        assert project.baseline.scoring.run_id == run_id
        binding = await runtime.evaluation_reward(scope, ctx)
        assert binding and binding["manifest_sha256"] == reward.manifest_digest
        final = store.get(owner)
        assert not final.next_reward
        assert final.plan_history[0].baseline_score == baseline.scoring
        assert (
            final.plan_history[0].reward_approval_id
            == original.reward_bundle.approval_id
        )
    finally:
        await runtime.close()


def test_resume_legacy_iteration_review_keeps_active_reward_separate(frozen_plan):
    store, owner, _ = frozen_plan
    state = store.get(owner)
    current = state.approved_reward
    candidate = current.model_copy(update={"approval_id": "next"})
    legacy = state.model_copy(
        update={
            "project_id": "project",
            "training_method": "rubric_rl",
            "active_plan_sequence": 2,
            "revision": 4,
            "reward_approval_id": current.approval_id,
            "next_reward_approval_id": candidate.approval_id,
            "case_review": CaseReviewReceipt(
                request_id="next",
                baseline_run_id="init",
                batch_digest="a" * 64,
                case_ids=("first",),
            ),
            "reward_review": RewardReview(request_id="next", bundle=candidate),
        }
    )
    restored = PreparationState.model_validate_json(legacy.model_dump_json())
    request = SetIterationPlan.model_validate(
        {**_request().model_dump(), "reward_approval_id": "next"}
    )
    assert restored.plan_sequence == 2
    assert restored.iteration_bundle(request) == candidate
    assert restored.reward_for_plan() == current
    reuse = request.model_copy(update={"reward_approval_id": current.approval_id})
    assert restored.iteration_bundle(reuse) is None
    unapproved = restored.model_copy(update={"next_reward_approval_id": None})
    with pytest.raises(ValueError, match="reward_approval_id"):
        unapproved.iteration_bundle(request)


@pytest.mark.parametrize("reader_revision", [False, True])
async def test_same_round_reward_revision_rechecks_unsubmitted_training(
    frozen_plan, tmp_path, monkeypatch, reader_revision
):
    store, owner, policy = frozen_plan
    scope = owner.conversation_id
    body = _request().model_dump(mode="json")
    plan = body["plan"]
    plan["resources"].append(
        {"id": "export", "name": "Export", "storage_path": "/workspace/train.jsonl"}
    )
    train = plan["tasks"][0]
    train["inputs"].append({"name": "training_data", "resource_id": "export"})
    train["training_data"] = {
        "splits": {"train": "/workspace/train.jsonl"},
        "train_fields": {"messages_field": "messages"},
    }
    data_file = tmp_path / "train.jsonl"
    data_file.write_text('{"gt": "A"}\n')
    media = tmp_path / "sample.jpg"
    media.write_bytes(b"original")
    if reader_revision:
        train["validated_workflow_sha256"] = "a" * 64
        plan["constraints"] = ["Keep development and test data separate"]
        train["description"] = "Check a sample before training"
        train["completion_conditions"] = [
            {"kind": "check", "description": "Verify inputs"}
        ]

    def verify_inputs(spec):
        return {
            "splits": {
                "train": {"sha256": hashlib.sha256(data_file.read_bytes()).hexdigest()}
            },
            "media_sha256": hashlib.sha256(media.read_bytes()).hexdigest(),
        }

    initial = Preparations(store).set_plan(
        owner,
        SetPreparationPlan.model_validate(body) if reader_revision else _request(),
        policy,
        1,
        require_checkpoint_eval=True,
        training_verifier=verify_inputs,
    )
    original = store.activate(owner, initial.revision, "start", cluster="test")
    current = store.get(owner)
    candidate = original.reward_bundle.model_copy(
        update={
            "approval_id": "updated",
            "manifest_digest": "c" * 64,
        }
    )
    store.save_iteration_review(
        owner,
        current,
        IterationReward(
            approved=True,
            case_review=CaseReviewReceipt(
                request_id="new",
                baseline_run_id="init",
                batch_digest="d" * 64,
                case_ids=("first",),
            ),
            reward_review=RewardReview(request_id="new", bundle=candidate),
        ),
    )
    view = PreparationView.from_state(store.get(owner), policy)
    assert view.next_reward_approval_id == "updated"
    assert view.reward_approval_id == "review"
    assert view.iteration_reward is None
    context = RequestContext(
        user_id=owner.user_id,
        profile_id=owner.profile_id,
        x_cluster="test",
        preparation_revision=current.revision,
    )
    lookup = AsyncMock()
    runtime = ConversationRuntime(
        tmp_path / "conversations",
        FakeAdapter(),
        preparation_store=store,
        external_task_query=lookup,
    )
    runtime.checkpoint_evaluations = CheckpointEvaluations(tmp_path)
    monkeypatch.setattr(runtime, "_ensure_active", AsyncMock())
    monkeypatch.setattr(runtime, "_register_project_reward", Mock())
    monkeypatch.setattr(runtime, "_schedule_notification_retry", lambda _: None)
    monkeypatch.setattr(
        runtime,
        "dataset_replay_reader",
        AsyncMock(return_value=Mock(verify_training_data=verify_inputs)),
    )
    score = original.baseline.scoring.model_copy(
        update={
            "run_id": "rescored",
            "task_id": "3248",
            "reward_manifest_sha256": candidate.manifest_digest,
        }
    )
    if not reader_revision:
        monkeypatch.setattr(
            runtime, "_iteration_reward_score", AsyncMock(return_value=score)
        )
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=scope,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(tmp_path / "conversations"),
                preparation_policy=policy,
                tool_allowlist=("set_iteration_plan", "run_checkpoint_eval"),
                command_allowlist=("enqueue_task",),
            ),
            context,
        )
        product = runtime._store(scope)
        waiting = ExperimentExecutionView(
            run_id=f"{original.project_id}:train:1",
            project_id=original.project_id,
            plan_sequence=current.revision,
            task_id="train",
            stage_id="train",
            task_name="Train",
            role_id="main",
            state="needs_input",
            report_state="not_started",
        )
        if reader_revision:
            waiting = ExperimentExecutionView.model_validate(
                {
                    **waiting.model_dump(),
                    "waiting_reason": "Reader failed preflight",
                    "train_block": {
                        "status": "required_check",
                        "reason": "Reader failed preflight",
                        "evidence": "Check a sample before training",
                    },
                }
            )
        runtime._record_execution(product, waiting)
        snapshot = product.load_snapshot()
        if reader_revision:
            status = runtime._iteration_status(snapshot, original)
            requirements = status["training_reader_revision_requirements"]
            assert isinstance(requirements, dict)
            assert requirements["reward_approval_id"] == "review"
            sft = original.model_copy(update={"training_method": "sft"})
            status = runtime._iteration_status(snapshot, sft)
            assert "training_reader_revision_requirements" not in status
            assert "reward_revision_requirements" not in status
        for changes in (
            {"state": "preparing"},
            {"state": "running"},
            {"platform_task_id": "active"},
            {"platform_task_ids": ("active",)},
            {"recovered_training_task_id": "restored"},
            {"report_state": "queued"},
            {"role_id": "worker"},
        ):
            updated = snapshot.model_copy(
                update={"experiment_executions": (waiting.model_copy(update=changes),)}
            )
            assert runtime._waiting_training(updated, original) is None
        ref = ProjectTaskReference(
            project_id=original.project_id,
            plan_sequence=current.revision,
            task_id="train",
            attempt=1,
        )
        expected = {
            product.issue_task_out_id(
                TaskCorrelation(
                    conversation_id=scope,
                    task_kind="workflow_run",
                    cluster="test",
                    execution=ref,
                    origin_run_id=turn,
                )
            )
            for turn in ("first", "resumed")
        }
        product.issue_task_out_id(
            TaskCorrelation(
                conversation_id=scope,
                task_kind="workflow_run",
                cluster="test",
                execution=ref.model_copy(update={"attempt": 2}),
            )
        )
        body.update(entry_task_id="fixed", reward_approval_id="review")
        train["id"] = "fixed"
        if not reader_revision:
            body.update(
                reward_approval_id="updated",
                baseline_score={
                    "run_id": str(uuid4()),
                    "task_id": "3248",
                    "output_dir": "/rescored",
                },
            )
        train["training_data"]["train_fields"] = {"assistant_response_field": "gt"}

        async def save():
            return await runtime.preparation_call(
                scope, "set_iteration_plan", body, context
            )

        with pytest.raises(
            ValueError, match="reader fix" if reader_revision else "settle"
        ):
            await save()
        body["revise_current_round"] = True
        if reader_revision:
            data = train["training_data"]
            validation, source = train["inputs"]
            source.update(name="source_batch", training_split="train")
            validation.update(name="held_out", training_split="val")
            for obj, key, value in (
                (plan, "constraints", []),
                (train, "description", "Train the model"),
                (train, "completion_conditions", []),
                (train, "validated_workflow_sha256", None),
                (source, "training_split", "val"),
                (validation, "training_split", "train"),
                (source, "resource_id", "validation"),
                (data, "train_fields", {"messages_field": "messages"}),
                (data, "splits", {"train": "/workspace/other.jsonl"}),
                (plan["resources"][0], "storage_path", "/workspace/other.jsonl"),
            ):
                old = obj[key]
                obj[key] = value
                with pytest.raises(ValueError, match="reader fix"):
                    await save()
                obj[key] = old
            lookup.has_tasks_for_out_ids.assert_not_called()
            train["inputs"].reverse()
            data["splits"]["train"] = "/train.jsonl"
            source.pop("training_split")  # Inferred from the unchanged train file.
        lookup.has_tasks_for_out_ids.side_effect = TimeoutError()
        with pytest.raises(ValueError, match="Could not verify"):
            await save()
        lookup.has_tasks_for_out_ids.side_effect = None
        lookup.has_tasks_for_out_ids.return_value = False
        if reader_revision:
            for file, key in ((data_file, "train"), (media, "media")):
                original_bytes = file.read_bytes()
                file.write_bytes(b"changed")
                with pytest.raises(ValueError, match=f"{key} changed since approval"):
                    await save()
                assert store.get(owner).phase == "active"
                file.write_bytes(original_bytes)
            train["name"] = "Corrected reader"
            train["description"] += " using the revised reader."
        draft = await save()
        assert draft["approval_required"] is True
        if reader_revision:
            pending = store.get(owner)
            no_checks = pending.model_copy(update={"training_data_checks": {}})
            with pytest.raises(ValueError, match="train changed since approval"):
                runtime._training_reader_revision(
                    snapshot, original, waiting, no_checks
                )
            legacy = original.model_copy(update={"training_data_checks": {}})
            assert runtime._training_reader_revision(snapshot, legacy, waiting, pending)
            assert not runtime._training_reader_revision(
                snapshot,
                original,
                waiting.model_copy(update={"train_block": None}),
                store.get(owner),
            )
        assert set(lookup.has_tasks_for_out_ids.await_args.args[0]) == expected
        assert store.project(owner) == original
        assert (
            store.get(owner).plan_history[-1].replaced_waiting_run_id == waiting.run_id
        )
        revision = draft["revision"]
        assert isinstance(revision, int)
        command = CreateProjectCommand(
            command_id="confirm-revision",
            expected_preparation_revision=revision,
        )
        lookup.has_tasks_for_out_ids.return_value = True
        with pytest.raises(ValueError, match="was submitted"):
            await runtime._create_project(scope, command, context)
        assert store.project(owner) == original

        def resume_during_lookup(addresses, context):
            product.issue_task_out_id(
                TaskCorrelation(
                    conversation_id=scope,
                    task_kind="workflow_run",
                    cluster="test",
                    execution=ref,
                    origin_run_id="late-resume",
                )
            )
            return False

        lookup.has_tasks_for_out_ids.side_effect = resume_during_lookup
        with pytest.raises(ValueError, match="Training changed"):
            await runtime._create_project(scope, command, context)
        assert store.project(owner) == original
        lookup.has_tasks_for_out_ids.side_effect = None
        lookup.has_tasks_for_out_ids.return_value = False
        await runtime._create_project(scope, command, context)
        await runtime._create_project(scope, command, context)
        assert len(lookup.has_tasks_for_out_ids.await_args.args[0]) == 3
        project = store.project(owner)
        assert project.project_id == original.project_id
        assert project.baseline.run_id == original.baseline.run_id
        if reader_revision:
            assert project.baseline == original.baseline
            assert project.reward_bundle == original.reward_bundle
            assert project.plan.tasks[0].training_data.train_fields == {
                "assistant_response_field": "gt"
            }
        else:
            assert project.baseline.scoring.task_id == "3248"
            assert project.reward_bundle == candidate
        assert project.plan_history[-1].reward_bundle == original.reward_bundle
        activated = product.load_snapshot()
        assert waiting in (activated.experiment_executions or ())
        assert len(activated.experiment_queue or ()) == 1
    finally:
        await runtime.close()
