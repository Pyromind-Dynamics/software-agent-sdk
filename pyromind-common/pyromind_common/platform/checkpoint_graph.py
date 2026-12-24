"""Identify a checkpoint producer from the validated Studio graph."""

import hashlib
from dataclasses import dataclass
from typing import Literal

from pyromind_common.platform.paths import to_agent_storage_path


CHECKPOINT_TRAINER_TYPES = frozenset(
    {"ModelTrainSFTNode", "ModelTrainDPONode", "ModelTrainGRPONode"}
)
TRAIN_SUBMISSION_DIRECTORY = ".studio-train-submissions"
TRAIN_SUBMISSION_ENVIRONMENT = "PYROMIND_TRAIN_SUBMISSION_DIRECTORY"
EVAL_SUBMISSION_SAVED = "Workflow submission: evaluation receipt saved"


def train_submission_filename(training_run: str) -> str:
    return hashlib.sha256(training_run.encode()).hexdigest() + ".json"


def evaluation_submission_filename(run_id: str) -> str:
    return "eval-" + train_submission_filename(run_id)


def has_checkpoint_trainer(workflow: dict) -> bool:
    return any(
        node.get("data", {}).get("nodeType") in CHECKPOINT_TRAINER_TYPES
        for node in workflow.get("nodes", [])
    )


@dataclass(frozen=True)
class CheckpointProducer:
    directory: str
    kind: Literal["full", "lora"]
    base_model: str | None = None
    model_type: str | None = None


def _trainer_connections(
    workflow: dict, *, node_id: str | None = None
) -> tuple[str, dict, dict]:
    nodes = {str(node["id"]): node["data"] for node in workflow["nodes"]}
    trainers = [
        key
        for key, node in nodes.items()
        if node["nodeType"] in CHECKPOINT_TRAINER_TYPES
        and (node_id is None or key == node_id)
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
    return trainer, config, incoming


def retain_checkpoints_for_evaluation(workflow: dict) -> None:
    """Disable trainer rotation while managed Eval consumes every saved step."""
    _, _, incoming = _trainer_connections(workflow)
    builder = incoming.get("training_config")
    if not builder or builder["nodeType"] != "TrainingConfigBuilderNode":
        raise ValueError(
            "Connect TrainingConfigBuilderNode.training_config to managed training "
            "so every saved checkpoint remains available for Eval"
        )
    # Transformers interprets zero as unlimited retention.
    builder.setdefault("config", {})["save_total_limit"] = 0


def training_base_model_binding(workflow: dict) -> tuple[str, str] | None:
    trainer, _, incoming = _trainer_connections(workflow)
    model = incoming.get("model_config")
    if not model or model.get("nodeType") != "ModelConfigBuilderNode":
        return None
    model_connections = [
        edge
        for edge in workflow["edges"]
        if str(edge.get("target")) == trainer
        and edge.get("targetHandle") == "model_config"
    ]
    if (
        len(model_connections) != 1
        or model_connections[0].get("sourceHandle") != "model_config"
    ):
        return None
    source = str(model_connections[0]["source"])
    sources = [
        index
        for index, node in enumerate(workflow["nodes"])
        if str(node["id"]) == source
    ]
    if len(sources) != 1 or any(
        str(edge.get("target")) == source and edge.get("targetHandle") == "model_path"
        for edge in workflow["edges"]
    ):
        return None
    model_path = _model_config(incoming).get("model_path")
    if not isinstance(model_path, str) or not model_path.startswith("/workspace/"):
        return None
    return f"nodes[{sources[0]}].data.config.model_path", model_path


def checkpoint_producer(
    workflow: dict, *, node_id: str | None = None
) -> CheckpointProducer:
    _, config, incoming = _trainer_connections(workflow, node_id=node_id)
    output = config.get("output_path")
    if not isinstance(output, str) or not output.startswith("/workspace/"):
        raise ValueError("The trainer needs a fixed checkpoint output_path in Storage")
    directory = to_agent_storage_path(output)
    if "lora_config" not in incoming and not config.get("lora_config"):
        return CheckpointProducer(directory, "full")
    model_config = _model_config(incoming)
    base = _storage_model_path(model_config)
    if base is None:
        raise ValueError(
            "LoRA checkpoint evaluation needs the training base model in Storage. "
            "Set ModelConfigBuilderNode.model_path directly to the verified "
            "/workspace/ base directory, not a registry ID or download edge. "
            "Revalidate the corrected DSL before submission"
        )
    return CheckpointProducer(directory, "lora", base, model_config.get("model_type"))


def _model_config(incoming: dict) -> dict:
    return incoming.get("model_config", {}).get("config") or {}


def _storage_model_path(model_config: dict) -> str | None:
    path = model_config.get("model_path")
    if isinstance(path, str) and path.startswith("/workspace/"):
        return to_agent_storage_path(path)
    return None
