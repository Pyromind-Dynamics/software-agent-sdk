import pytest

from pyromind_runtime.application.model_evaluation_plan import (
    validate_evaluation_inputs,
)
from pyromind_runtime.application.sdk_execution_metadata import _train_graph_outputs
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    ExperimentTask,
    PlanInput,
)
from pyromind_runtime.domain.preparation import ProjectView


def test_grpo_graph_returns_bound_base_and_output():
    graph = {
        "nodes": [
            {
                "id": "m",
                "data": {
                    "nodeType": "ModelConfigBuilderNode",
                    "config": {"model_path": "/workspace/base"},
                },
            },
            {
                "id": "t",
                "data": {
                    "nodeType": "ModelTrainGRPONode",
                    "config": {"output_path": "/workspace/run"},
                },
            },
        ],
        "edges": [
            {
                "source": "m",
                "target": "t",
                "sourceHandle": "model_config",
                "targetHandle": "model_config",
            }
        ],
    }
    result = _train_graph_outputs(graph)
    assert result is not None
    assert result.output_root == "/workspace/run"
    assert result.base == "/workspace/base"
    graph["nodes"].append({"id": "other", "data": {"nodeType": "ModelTrainSFTNode"}})
    assert _train_graph_outputs(graph) is None


@pytest.mark.parametrize(
    "model,valid",
    [
        ("/workspace/run/checkpoint-60", True),
        ("/workspace/other/checkpoint-60", False),
        ("/workspace/run/checkpoint-60/unrelated", False),
        ("/workspace/run/checkpoint-tmp", False),
    ],
)
def test_only_declared_collection_accepts_child_checkpoint(model, valid):
    project = ProjectView(
        project_id="project",
        conversation_id="conversation",
        plan_sequence=1,
        creation_command_id="start",
        plan=ExperimentContext(),
    )
    ref = PlanInput(name="model", task_id="train", output_name="checkpoints")
    task = ExperimentTask(
        id="validate", stage_id="eval", name="Validate", inputs=(ref,)
    )
    rows = [{"id": "train", "verified_outputs": {"checkpoints": "/workspace/run"}}]

    def check():
        validate_evaluation_inputs(project, task, rows, model, "/workspace/dev")

    if valid:
        check()
    else:
        with pytest.raises(ValueError, match="requires model"):
            check()
    rows[0]["verified_outputs"]["selected_checkpoint"] = "/workspace/run/checkpoint-2"
    with pytest.raises(ValueError, match="requires model"):
        check()
