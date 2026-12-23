"""Recognize replay inputs of standard LoRA SFT and frozen Reward GRPO graphs."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any


_TRAINERS = {"ModelTrainSFTNode", "ModelTrainGRPONode"}
_GRPO_NODES = {
    "RewardItemBuilderCustomNode",
    "RewardConfigBuilderNode",
    "GRPOTrainingExtraConfigBuilderNode",
}
_STANDARD_NODES = {
    *_TRAINERS,
    *_GRPO_NODES,
    "DatasetConfigBuilderNode",
    "DatasetConfigBuilderTextNode",
    "DatasetConfigBuilderMessageNode",
    "DatasetConfigBuilderVisionNode",
    "DatasetExtraConfigBuilderNode",
    "ModelConfigBuilderNode",
    "LoraConfigBuilderNode",
    "TrainingConfigBuilderNode",
    "AccelerateConfigBuilderNode",
    "PyroMindWandbConfigBuilderNode",
    "PathJoinNode",
}


@dataclass(frozen=True)
class _Node:
    index: int
    identity: str
    kind: str
    config: Mapping[str, Any]

    def field(self, name: str) -> str:
        return f"nodes[{self.index}].data.config.{name}"


@dataclass(frozen=True)
class _Graph:
    nodes: dict[str, _Node]
    edges: list[dict[str, Any]]

    def incoming(self, target: str, port: str) -> list[dict[str, Any]]:
        return [
            edge
            for edge in self.edges
            if str(edge.get("target")) == target and edge.get("targetHandle") == port
        ]

    def source(self, target: str, port: str, kind: str, output: str) -> _Node | None:
        incoming = self.incoming(target, port)
        if len(incoming) != 1 or incoming[0].get("sourceHandle") != output:
            return None
        node = self.nodes.get(str(incoming[0].get("source")))
        return node if node is not None and node.kind == kind else None


def _graph(workflow: Mapping[str, Any]) -> _Graph | None:
    nodes, edges = workflow.get("nodes"), workflow.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return None
    graph: dict[str, _Node] = {}
    for index, node in enumerate(nodes):
        if not isinstance(node, dict) or not isinstance(data := node.get("data"), dict):
            return None
        identity, kind, config = (
            node.get("id"),
            data.get("nodeType"),
            data.get("config"),
        )
        if (
            not isinstance(identity, (str, int))
            or isinstance(identity, bool)
            or not str(identity)
            or str(identity) in graph
            or not isinstance(kind, str)
            or kind not in _STANDARD_NODES
            or not isinstance(config, dict)
        ):
            return None
        graph[str(identity)] = _Node(index, str(identity), kind, config)
    if any(
        not isinstance(edge, dict)
        or str(edge.get("source")) not in graph
        or str(edge.get("target")) not in graph
        for edge in edges
    ):
        return None
    return _Graph(graph, edges)


def _storage_path(value: Any) -> str | None:
    if not isinstance(value, str) or not value.startswith("/workspace/"):
        return None
    path = PurePosixPath(value)
    if (
        str(path) != value
        or ".." in path.parts
        or any(marker in value for marker in ("{", "}", "$", "[redacted]"))
    ):
        return None
    return value


def _training_input(
    graph: _Graph, dataset: _Node
) -> tuple[str, dict[str, str], dict[str, str]] | None:
    port = "train_data_path"
    incoming = graph.incoming(dataset.identity, port)
    if not incoming:
        value = _storage_path(dataset.config.get(port))
        return (value, {dataset.field(port): "train_dataset"}, {}) if value else None
    join = graph.source(dataset.identity, port, "PathJoinNode", "joined_path")
    if (
        join is None
        or dataset.config.get(port)
        or join.config.get("base_path") not in ("/workspace", "/workspace/")
        or graph.incoming(join.identity, "base_path")
        or graph.incoming(join.identity, "subpath")
        or sum(str(edge.get("source")) == join.identity for edge in graph.edges) != 1
    ):
        return None
    subpath = join.config.get("subpath")
    if not isinstance(subpath, str) or subpath.startswith("/"):
        return None
    value = _storage_path("/workspace/" + subpath)
    if value is None:
        return None
    return value, {}, {join.field("subpath"): "{train_dataset.storage_relative}"}


def _has_frozen_rewards(graph: _Graph, reward: _Node) -> bool:
    items = {
        n.identity: n
        for n in graph.nodes.values()
        if n.kind == "RewardItemBuilderCustomNode"
    }
    connected = {
        str(edge["source"])
        for edge in graph.edges
        if str(edge["target"]) == reward.identity
        and edge.get("sourceHandle") == "reward_item"
        and re.fullmatch(r"reward_item_[1-9][0-9]*", str(edge.get("targetHandle")))
    }
    if not items or items.keys() != connected:
        return False
    for item in items.values():
        entry = item.config.get("entry")
        if (
            not isinstance(entry, str)
            or not entry.endswith(":studio_reward")
            or item.config.get("kwargs")
        ):
            return False
    return True


def _grpo_inputs(
    graph: _Graph, train: _Node, dataset: _Node
) -> dict[str, tuple[str, str]] | None:
    reward = graph.source(
        train.identity, "reward_config", "RewardConfigBuilderNode", "reward_config"
    )
    model = graph.source(
        train.identity, "model_config", "ModelConfigBuilderNode", "model_config"
    )
    if (
        reward is None
        or model is None
        or train.config.get("model_config")
        or train.config.get("reward_config")
        or graph.incoming(model.identity, "model_path")
        or graph.incoming(dataset.identity, "val_data_path")
    ):
        return None
    if not _has_frozen_rewards(graph, reward):
        return None
    base = _storage_path(model.config.get("model_path"))
    if not base:
        return None
    inputs = {"base_model": (model.field("model_path"), base)}
    if validation := dataset.config.get("val_data_path"):
        path = _storage_path(validation)
        if not path:
            return None
        inputs["validation_dataset"] = (dataset.field("val_data_path"), path)
    return inputs


def training_replay_declaration(workflow: Mapping[str, Any]) -> dict[str, Any] | None:
    """Describe standard LoRA leaves without hashing or changing the graph."""
    graph = _graph(workflow)
    if graph is None:
        return None
    trainers = [node for node in graph.nodes.values() if node.kind in _TRAINERS]
    if len(trainers) != 1:
        return None
    train = trainers[0]
    dataset = graph.source(
        train.identity, "dataset_config", "DatasetConfigBuilderNode", "dataset_config"
    )
    lora = graph.source(
        train.identity, "lora_config", "LoraConfigBuilderNode", "lora_config"
    )
    output = _storage_path(train.config.get("output_path"))
    if (
        dataset is None
        or lora is None
        or train.config.get("dataset_config")
        or train.config.get("lora_config")
        or output is None
        or graph.incoming(train.identity, "output_path")
        or any(str(edge.get("source")) == train.identity for edge in graph.edges)
    ):
        return None
    training = _training_input(graph, dataset)
    if training is None:
        return None
    train_path, bindings, templates = training
    original = {"train_dataset": train_path, "output_uri": output}
    if train.kind == "ModelTrainGRPONode":
        inputs = _grpo_inputs(graph, train, dataset)
        if inputs is None:
            return None
        for name, (field, value) in inputs.items():
            bindings[field] = name
            original[name] = value
    elif any(node.kind in _GRPO_NODES for node in graph.nodes.values()):
        return None
    return {
        "workflow_bindings": bindings,
        "workflow_templates": {**templates, train.field("output_path"): "{output_uri}"},
        "original_inputs": original,
        "output_uri": (
            "/workspace/echomind/{project_id}/{graph_run_id}/{stage_run_id}/train"
        ),
        "artifact_selection": "lora_adapter",
        "output_node_id": train.identity,
        "output_parameter": "output_path",
    }
