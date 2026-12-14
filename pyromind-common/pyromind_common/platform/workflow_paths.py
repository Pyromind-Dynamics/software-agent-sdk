"""Storage paths used by platform workflow definitions."""

import shlex
from collections.abc import Iterator
from pathlib import PurePosixPath

from pyromind_common.platform.paths import WORKSPACE_ROOT, to_agent_storage_path


def _scorer_commands(nodes: object, script: str) -> Iterator[list[str]]:
    if not isinstance(nodes, list):
        return
    for node in nodes:
        data = node.get("data") if isinstance(node, dict) else None
        if not isinstance(data, dict) or data.get("nodeType") != "CustomCommandCPUNode":
            continue
        config = data.get("config")
        command = config.get("command") if isinstance(config, dict) else None
        if not isinstance(command, str) or script not in command:
            continue
        arguments = shlex.split(command)
        if (
            len(arguments) >= 2
            and arguments[0] == "python3"
            and PurePosixPath(arguments[1]).name == script
        ):
            yield arguments


def has_prediction_scorer(nodes: object) -> bool:
    return any(_scorer_commands(nodes, "evaluate_predictions.py"))


def inference_runtime_paths(nodes: object) -> tuple[str, ...]:
    """Read the frozen file arguments of the built-in inference scorer."""
    required = ("--dataset-config", "--evaluation-config")
    optional = ("--report-spec", "--frozen-reward", "--business-scoring")
    paths = []
    for arguments in _scorer_commands(nodes, "evaluate_inference.py"):
        paths.append(arguments[1])
        for flag in (*required, *optional):
            if flag in optional and flag not in arguments:
                continue
            if (
                arguments.count(flag) != 1
                or arguments.index(flag) == len(arguments) - 1
            ):
                raise ValueError(
                    f"Inference scorer requires one Storage path for {flag}"
                )
            paths.append(arguments[arguments.index(flag) + 1])
    for path in paths:
        if not path.startswith(f"{WORKSPACE_ROOT}/"):
            raise ValueError(
                f"Inference scorer requires a /workspace Storage path: {path}"
            )
    return tuple(dict.fromkeys(to_agent_storage_path(path) for path in paths))


_PERSISTENT_OUTPUT_PATH_FIELDS = {
    "CloneAndCacheDataset": ("target_path",),
    "CloneAndCacheModel": ("target_path",),
    "DataPreprocessLabelNode": ("output_path",),
    "DataPreprocessMergeNode": ("output_path",),
    "DataPreprocessPromptExpandNode": ("output_path",),
    "DataPreprocessReasoningNode": ("output_path",),
    "DataPreprocessSplitNode": ("output_path",),
    "DownloadAndCacheDataset": ("cache_dir",),
    "DownloadAndCacheModel": ("cache_dir",),
    "DownloadURLNode": ("output_path",),
    "ModelEvalApiNode": ("output_path",),
    "ModelMergeLoraNode": ("output_path",),
    "ModelTrainDPONode": ("output_path",),
    "ModelTrainGRPONode": ("output_path",),
    "ModelTrainOPDNode": ("output_path",),
    "ModelTrainSFTNode": ("output_path",),
    "PythonFileProcessorNode": ("output_file_path",),
}


def validate_persistent_output_paths(nodes: object) -> None:
    if not isinstance(nodes, list):
        return
    for node in nodes:
        if not isinstance(node, dict):
            continue
        data = node.get("data")
        if not isinstance(data, dict):
            continue
        node_type = data.get("nodeType")
        if not isinstance(node_type, str):
            continue
        fields = _PERSISTENT_OUTPUT_PATH_FIELDS.get(node_type)
        if fields is None:
            continue
        config = data.get("config")
        if not isinstance(config, dict):
            continue
        for field in fields:
            output_path = config.get(field)
            if not isinstance(output_path, str) or not output_path.strip():
                continue
            normalized = PurePosixPath(output_path.strip())
            if (
                not normalized.is_absolute()
                or normalized.parts[:2] != ("/", "workspace")
                or len(normalized.parts) < 3
                or ".." in normalized.parts
            ):
                node_id = node.get("id", "unknown")
                raise ValueError(
                    f"Node {node_id} {field} must be under /workspace/ so its "
                    "output persists in user Storage."
                )
