"""Storage paths used by platform workflow definitions."""

import re
import shlex
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath
from uuid import UUID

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
        if arguments and arguments[0].startswith("{{pyromind.runtime:"):
            arguments = arguments[1:]
        if (
            len(arguments) >= 2
            and arguments[0] == "python3"
            and PurePosixPath(arguments[1]).name == script
        ):
            yield arguments


def prediction_scorers(nodes: object) -> Iterator[list[str]]:
    return _scorer_commands(nodes, "evaluate_predictions.py")


def has_prediction_scorer(nodes: object) -> bool:
    return any(prediction_scorers(nodes))


@dataclass(frozen=True)
class InitInference:
    run_id: str
    output_dir: str
    input_path: str

    def receipt(
        self,
        definition: object,
        task_id: str,
        purpose: str = "training_plan",
        *,
        task_prompt: str | None = None,
    ) -> dict[str, str]:
        if not isinstance(definition, dict):
            raise ValueError("Expected a staged Init definition")
        config = definition.get("evaluation_config")
        source = definition.get("input_path")
        if (
            definition.get("run_id") != self.run_id
            or not isinstance(source, str)
            or to_agent_storage_path(source) != self.input_path
            or not isinstance(config, dict)
            or config.get("mode") not in ("baseline_predictions", "agent_rubric")
            or definition.get("frozen_reward") is not None
            or purpose not in {"training_plan", "evaluation_only"}
        ):
            raise ValueError("Init definition differs from the submitted workflow")
        # Scored Init stores the task description outside EvaluationConfig.
        prompt = (
            task_prompt
            if config["mode"] == "agent_rubric"
            else config.get("task_prompt")
        )
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "Init requires the original task prompt. For agent_rubric, pass "
                "init_task_prompt to submit_validated_workflow."
            )
        return {
            "run_id": self.run_id,
            "task_id": task_id,
            "output_dir": self.output_dir,
            "source_path": self.input_path,
            "task_prompt": prompt,
            "purpose": purpose,
        }


def init_inference(
    nodes: object, conversation_id: str, *, frozen: bool = False
) -> InitInference | None:
    """Recognize one built-in Init command scoped to this conversation."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", conversation_id):
        return None
    try:
        (command,) = _scorer_commands(nodes, "evaluate_inference.py")
        flags = command[2::2]
        args = dict(zip(flags, command[3::2], strict=True))
        run_id = str(UUID(args["--run-id"]))
        output = args["--output-dir"]
        source = to_agent_storage_path(args["--dataset-path"])
        if output != to_agent_storage_path(output):
            return None
    except (ValueError, KeyError):
        return None
    public = f"{WORKSPACE_ROOT}/.pyromind-agent/{conversation_id}/public_data"
    baseline = f"{WORKSPACE_ROOT}/agent-runs/{conversation_id}/baseline/{run_id}"
    # The staging root is caller-selected. The leaf identifies the run.
    path = PurePosixPath(output)
    if output != baseline and not (path.is_relative_to(public) and path.name == run_id):
        return None
    if (
        len(args) != len(flags)
        or args.get("--endpoint") != "$param"
        or not args.get("--model-reference")
        or ("--frozen-reward" in args) != frozen
        or (frozen and args["--frozen-reward"] != f"{output}/frozen_reward.json")
        or "--business-scoring" in args
        or args["--run-id"] != run_id
        or command[1] != f"{output}/evaluate_inference.py"
        or args["--dataset-path"] != source
        or args.get("--dataset-config") != f"{output}/dataset_config.json"
        or args.get("--evaluation-config") != f"{output}/evaluation_config.json"
        or args.get("--report-assets-dir", output) != output
    ):
        return None
    return InitInference(run_id=run_id, output_dir=output, input_path=source)


def iteration_inference(
    graph: dict, conversation_id: str, *, frozen: bool = True
) -> InitInference | None:
    """Only the built-in, two-node validation graph may create an iteration Init."""
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    if (
        not isinstance(nodes, list)
        or len(nodes) != 2
        or not isinstance(edges, list)
        or len(edges) != 1
        or not isinstance(edges[0], dict)
        or any(
            not isinstance(n, dict)
            or not n.get("id")
            or not isinstance(n.get("data"), dict)
            or not n["data"].get("nodeType")
            for n in nodes
        )
    ):
        return None
    serving, scoring = sorted(
        nodes, key=lambda n: n["data"]["nodeType"] != "VLLMInference"
    )
    edge = edges[0]
    if (
        serving["data"]["nodeType"] != "VLLMInference"
        or scoring["data"]["nodeType"] != "CustomCommandCPUNode"
        or edge.get("source") != serving["id"]
        or edge.get("target") != scoring["id"]
        or edge.get("sourceHandle") != "endpoint"
        or edge.get("targetHandle") != "param"
    ):
        return None
    try:
        return init_inference(nodes, conversation_id, frozen=frozen)
    except ValueError:
        return None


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
