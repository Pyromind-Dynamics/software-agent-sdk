from copy import deepcopy

import pytest

from pyromind_common.platform.training_replay import training_replay_declaration
from pyromind_common.platform.workflow_replay import (
    detach_replay_declaration,
    prepare_replay_binding,
    render_replay_workflow,
)
from pyromind_common.platform.workflows import submit_workflow


@pytest.fixture
def training_graph():
    return {
        "name": "standard-sft",
        "nodes": [
            {
                "id": "dataset",
                "data": {
                    "nodeType": "DatasetConfigBuilderNode",
                    "config": {
                        "train_data_path": "/workspace/data/train.jsonl",
                        "val_data_path": "/workspace/data/fixed-val.jsonl",
                    },
                },
            },
            {
                "id": "model",
                "data": {
                    "nodeType": "ModelConfigBuilderNode",
                    "config": {"model_path": "/workspace/models/base"},
                },
            },
            {
                "id": "lora",
                "data": {"nodeType": "LoraConfigBuilderNode", "config": {}},
            },
            {
                "id": "train",
                "data": {
                    "nodeType": "ModelTrainSFTNode",
                    "config": {"output_path": "/workspace/models/development"},
                },
            },
        ],
        "edges": [
            {
                "source": identity,
                "sourceHandle": port,
                "target": "train",
                "targetHandle": port,
            }
            for identity, port in (
                ("dataset", "dataset_config"),
                ("model", "model_config"),
                ("lora", "lora_config"),
            )
        ],
    }


def join_training_input(workflow):
    del workflow["nodes"][0]["data"]["config"]["train_data_path"]
    workflow["nodes"].append(
        {
            "id": "path",
            "data": {
                "nodeType": "PathJoinNode",
                "config": {"base_path": "/workspace/", "subpath": "data/train.jsonl"},
            },
        }
    )
    workflow["edges"].append(
        {
            "source": "path",
            "sourceHandle": "joined_path",
            "target": "dataset",
            "targetHandle": "train_data_path",
        }
    )


@pytest.mark.parametrize("joined", [False, True])
def test_standard_sft_declaration_replays_only_training_inputs(training_graph, joined):
    if joined:
        join_training_input(training_graph)
    original = deepcopy(training_graph)

    declaration = training_replay_declaration(training_graph)

    assert declaration is not None
    assert "workflow_sha256" not in declaration
    assert declaration["artifact_selection"] == "lora_adapter"
    assert declaration["output_node_id"] == "train"
    assert declaration["output_parameter"] == "output_path"
    assert "{graph_run_id}" in declaration["output_uri"]
    assert "{stage_run_id}" in declaration["output_uri"]
    binding = prepare_replay_binding(training_graph, **declaration)
    assert binding.input_names() == {"train_dataset", "output_uri"}
    assert (
        render_replay_workflow(training_graph, binding, binding.original_inputs)
        == original
    )

    rendered = render_replay_workflow(
        training_graph,
        binding,
        {
            "train_dataset": "/workspace/next/train.jsonl",
            "output_uri": "/workspace/next/graph/stage/train",
        },
    )

    expected = deepcopy(original)
    if joined:
        expected["nodes"][4]["data"]["config"]["subpath"] = "next/train.jsonl"
    else:
        expected["nodes"][0]["data"]["config"]["train_data_path"] = (
            "/workspace/next/train.jsonl"
        )
    expected["nodes"][3]["data"]["config"]["output_path"] = (
        "/workspace/next/graph/stage/train"
    )
    assert rendered == expected
    assert training_graph == original


@pytest.fixture
def grpo_graph(training_graph):
    training_graph["nodes"][3]["data"]["nodeType"] = "ModelTrainGRPONode"
    for output, kind, target, port in (
        (
            "reward_item",
            "RewardItemBuilderCustomNode",
            "reward_config",
            "reward_item_1",
        ),
        ("reward_config", "RewardConfigBuilderNode", "train", "reward_config"),
        (
            "grpo_extra_config",
            "GRPOTrainingExtraConfigBuilderNode",
            "train",
            "grpo_extra_config",
        ),
    ):
        config = (
            {"entry": "/workspace/reward/studio_entry.py:studio_reward", "weight": 1}
            if output == "reward_item"
            else {}
        )
        training_graph["nodes"].append(
            {"id": output, "data": {"nodeType": kind, "config": config}}
        )
        training_graph["edges"].append(
            {
                "source": output,
                "sourceHandle": output,
                "target": target,
                "targetHandle": port,
            }
        )
    return training_graph


@pytest.mark.parametrize("validation", [False, True])
def test_grpo_replay_preserves_reward_and_binds_model_and_data(grpo_graph, validation):
    if not validation:
        del grpo_graph["nodes"][0]["data"]["config"]["val_data_path"]
    original = deepcopy(grpo_graph)
    declaration = training_replay_declaration(grpo_graph)
    assert declaration is not None
    binding = prepare_replay_binding(grpo_graph, **declaration)
    values = {
        "train_dataset": "/workspace/next/train.jsonl",
        "base_model": "/workspace/models/promoted",
        "output_uri": "/workspace/next/output",
    }
    expected = deepcopy(original)
    nodes = expected["nodes"]
    nodes[0]["data"]["config"]["train_data_path"] = values["train_dataset"]
    nodes[1]["data"]["config"]["model_path"] = values["base_model"]
    nodes[3]["data"]["config"]["output_path"] = values["output_uri"]
    if validation:
        values["validation_dataset"] = "/workspace/fixed/validation.jsonl"
        nodes[0]["data"]["config"]["val_data_path"] = values["validation_dataset"]
    assert binding.input_names() == set(values)
    assert render_replay_workflow(grpo_graph, binding, values) == expected
    assert grpo_graph == original


@pytest.mark.parametrize(
    ("target", "port"),
    [("model", "model_path"), ("dataset", "val_data_path"), ("train", "reward_config")],
)
def test_grpo_replay_rejects_overridden_inputs(grpo_graph, target, port):
    grpo_graph["edges"].append(
        {
            "source": "grpo_extra_config",
            "sourceHandle": "grpo_extra_config",
            "target": target,
            "targetHandle": port,
        }
    )
    assert training_replay_declaration(grpo_graph) is None


def test_grpo_replay_skips_unfrozen_reward(grpo_graph):
    item = grpo_graph["nodes"][4]["data"]["config"]
    item["entry"] = "/workspace/experimental.py:score"
    assert training_replay_declaration(grpo_graph) is None


def test_sdk_submission_carries_generated_binding_without_changing_source(
    training_graph, studio_http, direct_sdk
):
    original = deepcopy(training_graph)
    studio_http.responses.append(
        (200, {"data": {"task_id": "111", "name": "training", "status": "Pending"}})
    )
    assert submit_workflow(direct_sdk, training_graph, out_id="signed").task_id == "111"
    assert len(studio_http.requests) == 1
    sent = studio_http.requests[0][1]["workflow"]
    graph, declaration = detach_replay_declaration(sent)
    assert declaration is not None
    assert graph == {**original, "execution_argos": [{"out_id": "signed"}]}
    assert training_graph == original
    prepare_replay_binding(graph, **declaration)


@pytest.mark.parametrize(
    "case", ["multiple_train", "custom", "merge", "overridden_output", "shared_path"]
)
def test_ambiguous_or_custom_training_graph_is_not_declared(training_graph, case):
    if case == "multiple_train":
        training_graph["nodes"].append(
            {**deepcopy(training_graph["nodes"][3]), "id": "another-train"}
        )
    elif case == "custom":
        training_graph["nodes"][2]["data"]["nodeType"] = "CustomCommandCPUNode"
    elif case == "merge":
        training_graph["nodes"].append(
            {
                "id": "merge",
                "data": {
                    "nodeType": "ModelMergeLoraNode",
                    "config": {"output_path": "/workspace/models/old-merged"},
                },
            }
        )
        training_graph["edges"].append(
            {
                "source": "train",
                "sourceHandle": "model_output_path",
                "target": "merge",
                "targetHandle": "lora_path",
            }
        )
    else:
        join_training_input(training_graph)
        training_graph["edges"].append(
            {
                "source": "path",
                "sourceHandle": "joined_path",
                "target": "train" if case == "overridden_output" else "dataset",
                "targetHandle": "output_path"
                if case == "overridden_output"
                else "val_data_path",
            }
        )
    original = deepcopy(training_graph)

    assert training_replay_declaration(training_graph) is None
    assert training_graph == original
