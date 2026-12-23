from __future__ import annotations

import json
import re

from pyromind_common.platform.reward_worker import REWARD_FACTORY_FILENAME
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.reward_bundle import RewardBundle
from pyromind_runtime.domain.sft_reader import archived_sft_input


def training_workflow(workflow: JsonObject) -> bool:
    return any(
        isinstance(node_type, str) and node_type.startswith("ModelTrain")
        for node_type in (data.get("nodeType") for data in _nodes(workflow).values())
    )


def validate_reward_workflow(workflow: JsonObject, bundle: RewardBundle) -> None:
    nodes = _nodes(workflow)
    edges = workflow.get("edges")
    trainers = [
        key
        for key, node in nodes.items()
        if str(node.get("nodeType", "")).startswith("ModelTrain")
    ]
    if not trainers or not isinstance(edges, list):
        raise ValueError("Training must consume the project's frozen Reward")

    # A supervised warm-up uses labelled responses. Its checkpoint Eval still
    # uses the frozen project Reward, which has no input port on an SFT trainer.
    if len(trainers) == 1 and nodes[trainers[0]].get("nodeType") == "ModelTrainSFTNode":
        reader = archived_sft_input(workflow)
        config = nodes[trainers[0]].get("config")
        rl_ports = ("reward_config", "grpo_extra_config")
        if (
            reader
            and reader["reader"] == "DatasetConfigBuilderVisionNode"
            and isinstance(config, dict)
            and not any(port in config for port in rl_ports)
            and not any(
                isinstance(edge, dict) and edge.get("targetHandle") in rl_ports
                for edge in edges
            )
        ):
            return

    def sources(target: str, port: str, input_pattern: str):
        for edge in edges:
            if not isinstance(edge, dict) or edge.get("target") != target:
                continue
            source, handle = edge.get("source"), edge.get("targetHandle")
            if (
                isinstance(source, str)
                and isinstance(handle, str)
                and edge.get("sourceHandle") == port
                and re.fullmatch(input_pattern, handle)
            ):
                yield source

    for trainer in trainers:
        configs = sources(trainer, "reward_config", "reward_config")
        items = (
            nodes.get(item, {})
            for config in configs
            if nodes.get(config, {}).get("nodeType") == "RewardConfigBuilderNode"
            for item in sources(config, "reward_item", r"reward_item_[1-9][0-9]*")
        )
        for item in items:
            config = item.get("config")
            if item.get("nodeType") != "RewardItemBuilderCustomNode" or not isinstance(
                config, dict
            ):
                continue
            entry = config.get("entry")
            if isinstance(entry, str) and entry.endswith(
                f"/{REWARD_FACTORY_FILENAME}:build_reward"
            ):
                try:
                    parameters = json.loads(str(config.get("kwargs", "")))
                except ValueError:
                    parameters = None
                if isinstance(parameters, dict):
                    entry = parameters.get("entry")
            if entry == bundle.studio_entry:
                weight = config.get("weight", 1)
                if (
                    isinstance(weight, (int, float))
                    and not isinstance(weight, bool)
                    and weight > 0
                ):
                    break
        else:
            raise ValueError(
                f"Reward Custom Entry must be {bundle.studio_entry} "
                "with positive weight on the training reward input. "
                f"The current Reward {bundle.approval_id} is approved. "
                "A different entry requires a reviewed bundle and confirmed "
                "same-round plan revision; reuse the original Init predictions."
            )


def _nodes(workflow: JsonObject) -> dict[str, JsonObject]:
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        return {}
    result: dict[str, JsonObject] = {}
    for node in nodes:
        if isinstance(node, dict):
            identity, data = node.get("id"), node.get("data")
            if isinstance(identity, str) and isinstance(data, dict):
                result[identity] = data
    return result
