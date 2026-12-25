from copy import deepcopy

import pytest

from pyromind_runtime.domain.echomind_resources import recommend_tracer_batch
from pyromind_runtime.domain.training_strategy import TrainingRecipe


@pytest.fixture
def acceptance_workflow():
    nodes = [
        (
            "trainer",
            "ModelTrainGRPONode",
            {"gpu_count": 1, "output_path": "/workspace/out"},
        ),
        (
            "dataset_config",
            "DatasetConfigBuilderNode",
            {"train_data_path": "/workspace/train.jsonl"},
        ),
        (
            "training_config",
            "TrainingConfigBuilderNode",
            {
                "batch_size": 1,
                "grad_accum": 8,
                "save_steps": 120,
                "num_epochs": 3,
            },
        ),
        (
            "grpo_extra_config",
            "GRPOTrainingExtraConfigBuilderNode",
            {
                "num_generations": 4,
                "max_steps": 960,
                "temperature": 0.7,
            },
        ),
    ]
    return {
        "nodes": [
            {"id": key, "data": {"nodeType": kind, "config": config}}
            for key, kind, config in nodes
        ],
        "edges": [
            {
                "source": port,
                "sourceHandle": port,
                "target": "trainer",
                "targetHandle": port,
            }
            for port, _, _ in nodes[1:]
        ],
    }


def test_acceptance_uses_connected_trainer_and_preserves_rollout(acceptance_workflow):
    workflow = acceptance_workflow
    unused = deepcopy(workflow["nodes"][2])
    unused["id"] = "other_settings"
    workflow["nodes"].insert(0, unused)
    recipe = TrainingRecipe.from_workflow(workflow)
    full = recipe.plan(20, "published", filtered=False)
    assert (full.steps, full.save_steps, full.checkpoints) == (960, 120, 8)
    plan = recipe.plan(20, "quick", filtered=False)
    assert (plan.steps, plan.save_steps, plan.checkpoints) == (10, 10, 1)
    recipe.apply(plan)
    assert unused["data"]["config"]["save_steps"] == 120
    assert recipe.training["save_steps"] == 10
    assert recipe.grpo == {"num_generations": 4, "max_steps": 10, "temperature": 0.7}


def test_sft_uses_one_epoch_including_partial_batch(acceptance_workflow):
    workflow = acceptance_workflow
    workflow["nodes"][0]["data"]["nodeType"] = "ModelTrainSFTNode"
    workflow["nodes"][0]["data"]["config"]["gpu_count"] = 2
    workflow["edges"].pop()
    recipe = TrainingRecipe.from_workflow(workflow)
    plan = recipe.plan(17, "quick", filtered=True)
    recipe.apply(plan)
    assert recipe.training["num_epochs"] == 1
    assert recipe.training["save_steps"] == 2
    assert "max_steps" not in recipe.training
    assert workflow["nodes"][3]["data"]["config"]["max_steps"] == 960


@pytest.mark.parametrize(
    ("save_steps", "sample_limit", "expected"),
    [(121, 0, 328), (120, 100, 100), (6000, 0, 10_000)],
)
def test_sealed_batch_estimate_respects_first_save_and_sample_limits(
    acceptance_workflow, save_steps, sample_limit, expected
):
    workflow = acceptance_workflow
    workflow["nodes"][0]["data"]["nodeType"] = "ModelTrainSFTNode"
    workflow["nodes"][2]["data"]["config"]["save_steps"] = save_steps
    workflow["nodes"][3]["data"] = {
        "nodeType": "DatasetExtraConfigBuilderNode",
        "config": {"train_max_samples": sample_limit},
    }
    workflow["edges"][-1].update(
        target="dataset_config", targetHandle="dataset_extra_config"
    )
    recommendation = recommend_tracer_batch(
        TrainingRecipe.from_workflow(workflow), filtered=True
    )
    assert recommendation.batch_size == expected
    if save_steps == 121:
        assert "预计训练 123 步" in recommendation.reason
        assert "无法恰好对齐保存间隔" in recommendation.reason
    else:
        assert "不能保证产出 checkpoint" in recommendation.reason
    assert "Dataset" in recommendation.reason


def test_acceptance_validates_counts_and_does_not_extend_training(acceptance_workflow):
    config = acceptance_workflow["nodes"][3]["data"]["config"]
    config["max_steps"] = 2
    recipe = TrainingRecipe.from_workflow(acceptance_workflow)
    assert recipe.plan(20, "quick", filtered=True).steps == 2
    assert recipe.plan(1, "quick", filtered=True).steps == 1
    with pytest.raises(ValueError, match="训练记录数"):
        recipe.plan(0, "quick", filtered=True)
    config["num_generations"] = 3
    with pytest.raises(ValueError, match="整除"):
        TrainingRecipe.from_workflow(acceptance_workflow)
