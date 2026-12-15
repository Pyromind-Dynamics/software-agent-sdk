import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_eval_tasks,
    checkpoint_watch_task,
    uses_managed_checkpoint_eval,
)
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.domain.experiment_plans import PlanInput
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    BaselineScore,
    PreparationBaseline,
    PreparationState,
    SetIterationPlan,
    SetPreparationPlan,
)
from pyromind_runtime.domain.reward_bundle import RewardBundle
from pyromind_runtime.domain.versions import SnapshotResult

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
    assert uses_managed_checkpoint_eval(store.project(owner))
