"""Identify a checkpoint producer from the validated Studio graph."""

import hashlib
from dataclasses import dataclass
from typing import Literal

from pyromind_common.platform.paths import to_agent_storage_path


_TRAINERS = {"ModelTrainSFTNode", "ModelTrainDPONode", "ModelTrainGRPONode"}
TRAIN_SUBMISSION_DIRECTORY = ".studio-train-submissions"
TRAIN_SUBMISSION_ENVIRONMENT = "PYROMIND_TRAIN_SUBMISSION_DIRECTORY"


def train_submission_filename(training_run: str) -> str:
    return hashlib.sha256(training_run.encode()).hexdigest() + ".json"


@dataclass(frozen=True)
class CheckpointProducer:
    directory: str
    kind: Literal["full", "lora"]
    base_model: str | None = None
    model_type: str | None = None


def _trainer_connections(
    workflow: dict, *, node_id: str | None = None
) -> tuple[dict, dict]:
    nodes = {str(node["id"]): node["data"] for node in workflow["nodes"]}
    trainers = [
        key
        for key, node in nodes.items()
        if node["nodeType"] in _TRAINERS and (node_id is None or key == node_id)
    ]
    if len(trainers) != 1:
        raise ValueError("Checkpoint evaluation needs exactly one supported trainer")
    [trainer] = trainers
    config = nodes[trainer].get("config") or {}
    incoming = {
        edge["targetHandle"]: nodes[str(edge["source"])]
        for edge in workflow["edges"]
        if str(edge["target"]) == trainer and str(edge["source"]) in nodes
    }
    return config, incoming


def retain_checkpoints_for_evaluation(workflow: dict) -> None:
    """Disable trainer rotation while managed Eval consumes every saved step."""
    _, incoming = _trainer_connections(workflow)
    builder = incoming.get("training_config")
    if not builder or builder["nodeType"] != "TrainingConfigBuilderNode":
        raise ValueError(
            "Connect TrainingConfigBuilderNode.training_config to managed training "
            "so every saved checkpoint remains available for Eval"
        )
    # Transformers interprets zero as unlimited retention.
    builder.setdefault("config", {})["save_total_limit"] = 0


def checkpoint_producer(
    workflow: dict, *, node_id: str | None = None
) -> CheckpointProducer:
    config, incoming = _trainer_connections(workflow, node_id=node_id)
    output = config.get("output_path")
    if not isinstance(output, str) or not output.startswith("/workspace/"):
        raise ValueError("The trainer needs a fixed checkpoint output_path in Storage")
    directory = to_agent_storage_path(output)
    if "lora_config" not in incoming and not config.get("lora_config"):
        return CheckpointProducer(directory, "full")
    model_config = incoming.get("model_config", {}).get("config") or {}
    base = model_config.get("model_path")
    if not isinstance(base, str) or not base.startswith("/workspace/"):
        raise ValueError(
            "LoRA checkpoint evaluation needs the training base model in Storage"
        )
    return CheckpointProducer(
        directory, "lora", to_agent_storage_path(base), model_config.get("model_type")
    )
