import shlex
from copy import deepcopy

import pytest

from pyromind_common.platform.workflow_replay import (
    attach_replay_declaration,
    detach_replay_declaration,
    prepare_replay_binding,
    render_replay_workflow,
    replay_runtime_config,
    validate_replay_binding,
)


@pytest.fixture
def replay_graph():
    return {
        "nodes": [
            {
                "id": "worker",
                "data": {
                    "nodeType": "CustomModelNode",
                    "config": {
                        "model_path": "/workspace/model",
                        "command": "python3 -u /workspace/eval.py "
                        "--model /workspace/model --out /workspace/results/original",
                        "output_path": "/workspace/results/original",
                        "nested": {"count": 2},
                    },
                },
            }
        ],
        "edges": [],
    }


@pytest.fixture
def binding_fields():
    return {
        "workflow_bindings": {"nodes[0].data.config.model_path": "candidate_model"},
        "command_binding_path": "nodes[0].data.config.command",
        "command_template": "python3 -u /workspace/eval.py "
        "--model {candidate_model} --out {output_uri}",
        "original_inputs": {
            "candidate_model": "/workspace/model",
            "output_uri": "/workspace/results/original",
        },
        "output_uri": "/workspace/results/{graph_run_id}/{stage_run_id}",
        "output_node_id": "worker",
    }


def test_replay_restores_original_and_changes_only_declared_fields(
    replay_graph, binding_fields
):
    original = deepcopy(replay_graph)
    binding = prepare_replay_binding(replay_graph, **binding_fields)
    validate_replay_binding(replay_graph, binding)
    rendered = render_replay_workflow(
        replay_graph,
        binding,
        {"candidate_model": "/workspace/new-model", "output_uri": "/workspace/new-run"},
    )
    config = rendered["nodes"][0]["data"]["config"]
    assert config["command"] == (
        "python3 -u /workspace/eval.py --model /workspace/new-model "
        "--out /workspace/new-run"
    )
    assert config["model_path"] == "/workspace/new-model"
    assert config["output_path"] == "/workspace/new-run"
    assert config["nested"] == {"count": 2}
    assert replay_graph == original
    runtime = replay_runtime_config(replay_graph, binding)
    assert runtime["workflow"] == original
    assert runtime["replay_binding"] == binding.model_dump(mode="json")
    assert "original_inputs" not in runtime


def test_generated_declaration_round_trip_preserves_graph_and_extra(
    replay_graph, binding_fields
):
    replay_graph["extra"] = {"label": "custom"}
    original = deepcopy(replay_graph)
    annotated = attach_replay_declaration(replay_graph, binding_fields)
    clean, declaration = detach_replay_declaration(annotated)
    assert declaration is not None
    assert declaration == binding_fields
    assert clean == original == replay_graph
    assert "workflow_sha256" not in declaration
    binding = prepare_replay_binding(clean, **declaration)
    validate_replay_binding(clean, binding)


def test_generated_declaration_rejects_unrestorable_metadata(
    replay_graph, binding_fields
):
    binding_fields["original_inputs"]["candidate_model"] = "/workspace/wrong"
    with pytest.raises(ValueError, match="restore"):
        attach_replay_declaration(replay_graph, binding_fields)


def test_shell_quoted_replay_arguments_are_safe_and_restore_exactly(
    replay_graph, binding_fields
):
    original_path = "/workspace/user's model $(private)"
    binding_fields["original_inputs"]["candidate_model"] = original_path
    replay_graph["nodes"][0]["data"]["config"]["model_path"] = original_path
    replay_graph["nodes"][0]["data"]["config"]["command"] = (
        "python3 -u /workspace/eval.py --model "
        + shlex.quote(original_path)
        + " --out /workspace/results/original"
    )
    binding_fields["command_template"] = (
        "python3 -u /workspace/eval.py --model {candidate_model!q} --out {output_uri!q}"
    )
    binding = prepare_replay_binding(replay_graph, **binding_fields)
    rendered = render_replay_workflow(
        replay_graph,
        binding,
        {"candidate_model": original_path, "output_uri": "/workspace/new run"},
    )
    assert shlex.split(rendered["nodes"][0]["data"]["config"]["command"])[-3:] == [
        original_path,
        "--out",
        "/workspace/new run",
    ]


@pytest.mark.parametrize(
    "path",
    [
        "nodes[0].id",
        "nodes[0].data.nodeType",
        "nodes[0].data.config.missing",
        "nodes[2].data.config.model_path",
        "nodes[0].data.config.nested",
        "nodes[0].data.config.command",
        "nodes[0].data.config.output_path",
    ],
)
def test_replay_rejects_nonleaf_missing_and_overlapping_paths(
    replay_graph, binding_fields, path
):
    binding_fields["workflow_bindings"] = {path: "candidate_model"}
    with pytest.raises(ValueError):
        prepare_replay_binding(replay_graph, **binding_fields)


def test_replay_rejects_config_overridden_by_edges(replay_graph, binding_fields):
    replay_graph["edges"] = [
        {"source": "other", "target": "worker", "targetHandle": "model_path"}
    ]
    with pytest.raises(ValueError, match="overridden by an incoming edge"):
        prepare_replay_binding(replay_graph, **binding_fields)


def test_replay_preserves_explicit_output_parameter_template(
    replay_graph, binding_fields
):
    replay_graph["nodes"][0]["data"]["config"]["output_path"] += "/checkpoints"
    binding_fields["workflow_templates"] = {
        "nodes[0].data.config.output_path": "{output_uri}/checkpoints"
    }
    binding = prepare_replay_binding(replay_graph, **binding_fields)
    rendered = render_replay_workflow(
        replay_graph,
        binding,
        {"candidate_model": "/workspace/model", "output_uri": "/workspace/new-run"},
    )
    assert rendered["nodes"][0]["data"]["config"]["output_path"] == (
        "/workspace/new-run/checkpoints"
    )


@pytest.mark.parametrize("change", ["original", "graph", "unused", "output"])
def test_replay_rejects_changed_source_and_unbound_claims(
    replay_graph, binding_fields, change
):
    binding = prepare_replay_binding(replay_graph, **binding_fields)
    if change == "graph":
        replay_graph["nodes"][0]["data"]["config"]["nested"]["count"] = 3
    elif change == "output":
        binding = binding.model_copy(
            update={
                "output_node_id": None,
                "command_template": binding_fields["command_template"].replace(
                    "{output_uri}", "/workspace/results/original"
                ),
                "original_inputs": {"candidate_model": "/workspace/model"},
            }
        )
    else:
        values = dict(binding.original_inputs)
        values["candidate_model" if change == "original" else "unused"] = "different"
        binding = binding.model_copy(update={"original_inputs": values})
    with pytest.raises(ValueError, match="restore|digest|not bound|connect output_uri"):
        validate_replay_binding(replay_graph, binding)


def test_replay_preserves_path_join_and_uses_only_controlled_projections(replay_graph):
    graph = {
        "nodes": [
            {
                "id": "join",
                "data": {
                    "nodeType": "PathJoinNode",
                    "config": {
                        "base_path": "/workspace/data",
                        "subpath": "train.jsonl",
                    },
                },
            }
        ],
        "edges": [],
    }
    fields = {
        "workflow_templates": {
            "nodes[0].data.config.base_path": "{train_dataset.parent}",
            "nodes[0].data.config.subpath": "{train_dataset.name}",
        },
        "original_inputs": {
            "train_dataset": "/workspace/data/train.jsonl",
            "output_uri": "/workspace/results/original",
        },
        "output_node_id": "worker",
        "output_uri": "/workspace/runs/{graph_run_id}",
    }
    graph["nodes"].extend(replay_graph["nodes"])
    binding = prepare_replay_binding(graph, **fields)
    rendered = render_replay_workflow(
        graph,
        binding,
        {
            "train_dataset": "/workspace/other/new.jsonl",
            "output_uri": "/workspace/results/new",
        },
    )
    assert rendered["nodes"][0]["data"]["config"] == {
        "base_path": "/workspace/other",
        "subpath": "new.jsonl",
    }
    fields["workflow_templates"]["nodes[0].data.config.base_path"] = (
        "{train_dataset.__class__}"
    )
    with pytest.raises(ValueError, match="Unsupported workflow template"):
        prepare_replay_binding(graph, **fields)


def test_replay_storage_relative_preserves_fixed_mount_and_nested_subpath(replay_graph):
    graph = {
        "nodes": [
            {
                "id": "join",
                "data": {
                    "nodeType": "PathJoinNode",
                    "config": {
                        "base_path": "/workspace",
                        "subpath": ".pyromind-agent/source/train.jsonl",
                    },
                },
            }
        ],
        "edges": [],
    }
    graph["nodes"].extend(replay_graph["nodes"])
    binding = prepare_replay_binding(
        graph,
        workflow_templates={
            "nodes[0].data.config.subpath": "{train_dataset.storage_relative}"
        },
        original_inputs={
            "train_dataset": "/workspace/.pyromind-agent/source/train.jsonl",
            "output_uri": "/workspace/results/original",
        },
        output_node_id="worker",
        output_uri="/workspace/runs/{graph_run_id}",
    )
    rendered = render_replay_workflow(
        graph,
        binding,
        {
            "train_dataset": "/workspace/new/batch/train.jsonl",
            "output_uri": "/workspace/results/new",
        },
    )
    assert rendered["nodes"][0]["data"]["config"] == {
        "base_path": "/workspace",
        "subpath": "new/batch/train.jsonl",
    }
    with pytest.raises(ValueError, match="storage_relative requires"):
        render_replay_workflow(graph, binding, {"train_dataset": "/tmp/train.jsonl"})
