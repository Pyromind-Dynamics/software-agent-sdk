import pytest

from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.application.model_evaluation_plan import checkpoint_watch_task
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.domain.experiment_plans import PlanInput

from .test_frozen_checkpoint_plan import _request, frozen_plan as frozen_plan
from .test_preparation import preparation_setup as preparation_setup


@pytest.fixture
def sft_request():
    request = _request("validation")
    train, evaluation = request.plan.tasks
    spec = TrainingDataSpec(
        splits={"train": "/workspace/subset.jsonl", "val": "/workspace/test.jsonl"},
        train_fields={
            "image_field": "images",
            "user_prompt_field": "user_prompt",
            "assistant_response_field": "gt",
        },
        split_unit="media",
    )
    train = train.model_copy(
        update={
            "inputs": (
                *train.inputs,
                PlanInput(name="train_data", resource_id="subset"),
            ),
            "training_data": spec,
        }
    )
    return request.model_copy(
        update={
            "training_method": "sft",
            "reward_approval_id": "review",
            "plan": request.plan.model_copy(update={"tasks": (train, evaluation)}),
        }
    )


def test_initial_sft_persists_frozen_checkpoint_eval(frozen_plan, sft_request):
    store, owner, policy = frozen_plan
    saved = Preparations(store).set_plan(
        owner,
        sft_request,
        policy,
        1,
        training_verifier=lambda _: {"image_validation": "decoded"},
        require_checkpoint_eval=True,
    )
    project = store.activate(owner, saved.revision, "start", cluster="test")
    assert store.project(owner) == project
    assert saved.training_method == "sft"
    assert saved.training_data_checks["train"]["image_validation"] == "decoded"
    assert project.training_data_checks == saved.training_data_checks
    assert not project.training_digests("train")
    assert "training_data_checks" not in project.model_dump()
    assert project.reward_bundle == saved.approved_reward
    train, selection = project.plan.tasks
    assert train.training_data == sft_request.plan.tasks[0].training_data
    assert selection.kind == "analysis"
    config = {
        "node_id": selection.id,
        "sample_data": "/workspace/test.jsonl",
        "managed": True,
    }
    watch = {"training_node": train.id, "config": config}
    assert checkpoint_watch_task(project, policy, watch) is None
    config["frozen_reward"] = project.reward_bundle.approval_result()["frozen_reward"]
    assert checkpoint_watch_task(project, policy, watch) == selection


def test_initial_sft_requires_explicit_approval(frozen_plan, sft_request):
    store, owner, policy = frozen_plan
    saved = Preparations(store).set_plan(
        owner,
        sft_request.model_copy(update={"reward_approval_id": None}),
        policy,
        1,
        training_verifier=lambda _: {},
        require_checkpoint_eval=True,
    )
    assert saved.reward_for_plan() is None


@pytest.mark.parametrize("problem", ["approval", "score", "unmanaged"])
def test_initial_sft_rejects_unverified_binding(frozen_plan, sft_request, problem):
    store, owner, policy = frozen_plan
    state = store.get(owner)
    if problem == "approval":
        sft_request = sft_request.model_copy(update={"reward_approval_id": "other"})
    if problem == "score":
        score = state.baseline.scoring.model_copy(
            update={"reward_manifest_sha256": "b" * 64}
        )
        baseline = state.baseline.model_copy(update={"scoring": score})
        state = store.save(owner, state.model_copy(update={"baseline": baseline}), 1)
    with pytest.raises(ValueError, match="reward_approval_id|verified baseline scores"):
        Preparations(store).set_plan(
            owner,
            sft_request,
            policy,
            state.revision,
            training_verifier=lambda _: {},
            require_checkpoint_eval=problem != "unmanaged",
        )
    assert store.get(owner).plan is None
