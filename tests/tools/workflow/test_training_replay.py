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
