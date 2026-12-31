"""Prepare frozen evaluation inputs in a terminal's execution environment."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
from filelock import FileLock

from pyromind_common.platform.credentials import (
    dataflow_environment,
    frozen_judge_profile,
    runtime_environment_prefix,
)
from pyromind_common.platform.evaluation_core import (
    _PREFLIGHT,
    INFERENCE_RUNTIME_FILENAMES,
    DatasetMapping,
    EvaluationConfig,
    EvaluationOptions,
    EvaluationProductsOptions,
    GenerationOptions,
    InferenceOptions,
    PredictionEvaluationOptions,
    ResponseParser,
    ValidationSelection,
    _validate_report_ui_bundle,
    build_inference_dsl,
    build_prediction_evaluation_dsl,
    build_products_dsl,
    evaluation_reward_binding,
    inference_command_template,
    model_reference,
    prepare_definition,
    prepare_products,
    read_evaluation_config,
    storage_path,
)
from pyromind_common.platform.evaluation_html import validate_report_fragment
from pyromind_common.platform.paths import WORKSPACE_ROOT, to_agent_storage_path
from pyromind_common.platform.preparation import (
    LocalFiles,
    StagedWorkflow,
    StagingDirectory,
)
from pyromind_common.platform.scene_core import validate_pipeline_topology
from pyromind_common.platform.token_budget import InitImageBatch
from pyromind_common.platform.workflow_replay import bind_node_replay, workflow_sha256
from pyromind_common.platform.workflows import (
    matches_iteration_baseline,
    prepare_workflow,
    require_baseline_score,
)


def staged_evaluation_digest(assets: dict[str, Path]) -> str:
    return hashlib.sha256(
        "".join(
            name + hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in sorted(assets.items())
        ).encode()
    ).hexdigest()


def _scoring_preflight(definition: dict[str, Any], runtime_dir: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="evaluation-preflight-") as directory:
        archive = Path(directory) / "preflight.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as files:
            for name in ("evaluate_predictions.py", "evaluate_inference.py"):
                files.write(runtime_dir / name, name)
            files.writestr("__main__.py", _PREFLIGHT)
            files.writestr("score_eval.py", definition["scoring_script"])
            files.writestr("spec.json", json.dumps(definition["scoring_spec"]))
        result = subprocess.run(
            [sys.executable, str(archive)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            raise ValueError("Scoring validation examples failed: " + result.stderr)


@dataclass(frozen=True)
class StagedEvaluation(StagedWorkflow):
    frozen_files: tuple[Path, ...]
    requires_inference: bool
    replay_declaration: dict[str, Any] = field(default_factory=dict)
    replay_declaration_path: Path | None = None


def bind_evaluation_replay(
    workflow: dict[str, Any], prepared: StagedEvaluation | Path
) -> dict[str, Any]:
    """Attach producer-declared bindings to the actual validated graph."""
    declaration = (
        json.loads(prepared.read_text(encoding="utf-8"))
        if isinstance(prepared, Path)
        else prepared.replay_declaration
    )
    return bind_node_replay(workflow, declaration)


def _evaluation_replay_declaration(
    definition: dict[str, Any],
    staging: StagingDirectory,
    run_id: UUID,
    frozen_files: list[Path],
) -> dict[str, Any]:
    source = EvaluationConfig.model_validate(
        definition["evaluation_config"]
    ).model_source
    if source.type not in {"storage", "checkpoint"}:
        return {}
    lora = source.type == "checkpoint" and source.kind == "lora"
    candidate = to_agent_storage_path(
        model_reference(definition["inference"]["model_path"], source)
    )
    node_templates = {
        "2": {"command": inference_command_template(definition, staging.storage_path())}
    }
    if lora:
        node_templates["3"] = {"output_path": "{output_uri.parent}/merged-model"}
    return {
        "node_bindings": {
            "3" if lora else "1": {
                "lora_path" if lora else "model_path": "candidate_model"
            }
        },
        "node_templates": node_templates,
        "original_inputs": {
            "candidate_model": candidate,
            "output_uri": to_agent_storage_path(staging.storage_path("report.json")),
            "graph_run_id": str(run_id),
        },
        "output_uri": (
            "/workspace/echomind/{project_id}/{graph_run_id}/{stage_run_id}/eval/report.json"
        ),
        "artifact_selection": "evaluation_report",
        "assets": {
            to_agent_storage_path(
                staging.storage_path(
                    path.relative_to(staging.local.resolve()).as_posix()
                )
            ): (hashlib.sha256(path.read_bytes()).hexdigest())
            for path in frozen_files
        },
    }


def _score_environment(reward: dict[str, Any], mount_path: Path) -> str | None:
    profile = frozen_judge_profile(mount_path, reward["manifest_sha256"])
    if profile is None:
        return None
    return runtime_environment_prefix(
        sorted(dataflow_environment(profile)), profile=profile
    )


def _small_dense_vision_model(model: Path, mount: Path = Path("/workspace")) -> bool:
    """Conservative eligibility for dedicated single-GPU vision inference."""
    try:
        base = model.resolve(strict=True)
        config = (base / "config.json").resolve(strict=True)
        if not base.is_relative_to(mount.resolve()) or not config.is_relative_to(base):
            return False
        if not config.is_file() or config.stat().st_size > 1024 * 1024:
            return False
        metadata = json.loads(config.read_bytes())
        if not isinstance(metadata, dict) or metadata.get("model_type") != "qwen3_vl":
            return False
        text = metadata.get("text_config")
        if (
            not isinstance(text, dict)
            or metadata.get("quantization_config")
            or text.get("quantization_config")
        ):
            return False
        limits = {
            "hidden_size": 2560,
            "num_hidden_layers": 36,
            "num_key_value_heads": 8,
        }
        return all(
            type(text.get(key)) is int and 0 < text[key] <= limit
            for key, limit in limits.items()
        )
    except (OSError, ValueError, RuntimeError):
        return False


def _init_workspace() -> Path:
    """Use the terminal's original session directory even after a script changes cwd."""
    configured = os.environ.get("PYROMIND_SESSION_ROOT")
    if configured is None:
        return Path.cwd()
    root = Path(configured)
    base = root / "public_data" / "init"
    if (
        root.parent != Path(WORKSPACE_ROOT) / ".pyromind-agent"
        or not root.is_dir()
        or any(path.resolve() != path for path in (base / "inputs", base / "runs"))
    ):
        raise ValueError("Invalid or redirected Init session directory")
    return root


def _mounted_init_source(root: Path, source_path: str) -> str:
    """Resolve a chat-local manifest without publishing it into user datasets."""
    path = Path(source_path)
    if path.is_absolute():
        return source_path
    if (
        not path.parts
        or path.parts[0] != "public_data"
        or len(path.parts) < 2
        or ".." in path.parts
        or any(ord(c) < 32 for c in source_path)
        or source_path.strip() != source_path
    ):
        raise ValueError("Use an absolute mounted file or public_data/<manifest>")
    public = root / "public_data"
    resolved = (root / path).resolve(strict=True)
    if (
        public.resolve(strict=True) != public
        or not resolved.is_relative_to(public)
        or not resolved.is_file()
    ):
        raise ValueError("Init manifest must remain in this workspace's public_data")
    return str(resolved)


def stage_prediction_init(
    *,
    source_path: str,
    mapping: dict[str, Any],
    model_path: str,
    model_source: dict[str, Any],
    task_prompt: str,
    gpu_product: str,
    gpu_count: int,
    generation: dict[str, Any] | None = None,
    max_model_len: int | Literal["auto"] | None = None,
    port: int | None = None,
    cpu: int | None = None,
    memory: int | None = None,
    reasoning_parser_env: dict[str, str] | None = None,
    report_html: str | None = None,
    expected_dataset_sha256: str | None = None,
    report_reference_field: str | None = None,
) -> dict[str, str]:
    """Stage a prediction-only Init. Use "auto" to size the context during staging."""
    if not isinstance(task_prompt, str) or not task_prompt.strip():
        raise ValueError(
            "Prediction Init requires a nonempty task_prompt even with "
            "system_prompt_field. Use the agreed task instruction. If the "
            "mapped system text is uniform and matches that instruction, "
            "pass it unchanged and keep the field mapping."
        )
    auto_context = max_model_len == "auto"
    root = _init_workspace()
    source_path = _mounted_init_source(root, source_path)
    run = uuid4()
    base = root / "public_data" / "init"
    inputs = base / "inputs" / str(run)
    staging = StagingDirectory.mounted(base / "runs" / str(run))
    dataset = DatasetMapping.model_validate(mapping)
    if dataset.reference_field is not None:
        raise ValueError("Prediction Init takes inputs only. Omit reference_field")
    with Path(source_path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected_dataset_sha256 is not None and digest != expected_dataset_sha256:
        raise ValueError(
            "Validation manifest changed after split audit. Recheck inputs."
        )
    config = EvaluationConfig.model_validate(
        {
            "mode": "baseline_predictions",
            "task_prompt": task_prompt,
            "baseline_dataset_sha256": digest,
            "model_source": model_source,
            **({"generation": generation} if generation is not None else {}),
        }
    )
    inputs.mkdir(parents=True)
    options = EvaluationOptions.model_validate(
        {
            "operation": "inference",
            "input_path": source_path,
            "model_path": model_path,
            "gpu_product": gpu_product,
            "gpu_count": gpu_count,
            "max_model_len": None if auto_context else max_model_len,
            "port": port,
            "cpu": cpu,
            "memory": memory,
            "reasoning_parser_env": reasoning_parser_env,
            "dataset_config_path": str(
                (inputs / "dataset_config.json").relative_to(root)
            ),
            "evaluation_config_path": str(
                (inputs / "evaluation_config.json").relative_to(root)
            ),
        }
    )
    for name, obj in (("dataset_config", dataset), ("evaluation_config", config)):
        (inputs / f"{name}.json").write_text(obj.model_dump_json(), encoding="utf-8")
    # Only select new defaults here. Replay, user-specified controls and
    # checkpoint evaluation must use the original, frozen generation verbatim.
    batch = None
    if (
        generation is None
        and gpu_count == 1
        and gpu_product in {"NVIDIA-H20", "H20"}
        and config.model_source.type == "storage"
        and dataset.media_field
        and not dataset.messages_field
        and _small_dense_vision_model(Path(to_agent_storage_path(model_path)))
    ):
        batch = InitImageBatch()
    staged = stage_evaluation(
        options,
        report_html=report_html,
        report_reference_field=report_reference_field,
        files=LocalFiles(root),
        staging=staging,
        run_id=run,
        _init_batch=batch,
        _auto_context=auto_context,
        runtime_dir=root / ".agents/skills/inference-evaluation/scripts",
    )
    if staged.replay_declaration_path is None:
        raise ValueError("Missing staged replay declaration")
    if batch is not None and batch.fits_eight_requests:
        (inputs / "evaluation_config.json").write_bytes(
            (staging.local / "evaluation_config.json").read_bytes()
        )
    context = {}
    if auto_context:
        frozen = json.loads((staging.local / "evaluation-definition.json").read_bytes())
        context = {
            "max_model_len": str(frozen["inference"]["max_model_len"]),
            "context_source": (
                "measured" if "measured_input_tokens" in frozen else "estimated"
            ),
        }
    return {
        **context,
        "run_id": str(run),
        "name": staged.name,
        "workflow_path": str(staged.workflow_path.relative_to(root)),
        "replay_declaration_path": str(staged.replay_declaration_path),
    }


def _repair_file(path: Path) -> Path:
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Init repair files must not be redirected")
    return path


def _repair_proposal(run: Path) -> dict[str, Any]:
    report = json.loads(_repair_file(run / "report.json").read_bytes())
    raw = _repair_file(run / "response_repair.json").read_bytes()
    if (
        report["run_id"] != run.name
        or report["status"] != "failed"
        or report["response_repair_sha256"] != hashlib.sha256(raw).hexdigest()
    ):
        raise ValueError("Missing or changed Init repair evidence")
    evidence = json.loads(raw)
    metrics = report["metrics"]
    failed = metrics["failed_predictions"]
    verified = evidence["verified_samples"]
    counts = [metrics["successful_predictions"], failed, metrics["skipped_predictions"]]
    if (
        type(evidence["version"]) is not int
        or evidence["version"] != 1
        or evidence["run_id"] != run.name
        or any(
            type(n) is not int or n < 0 for n in [*counts, verified, metrics["total"]]
        )
        or sum(counts) != metrics["total"]
        or not failed
        or verified > failed
    ):
        raise ValueError("Invalid Init repair coverage")
    proposal = {
        key: evidence[key]
        for key in ("version", "run_id", "status", "reason", "verified_samples")
    }
    if evidence["status"] == "ready":
        if evidence["reason"] != "verified_mapping" or verified != failed:
            raise ValueError("Unverified Init response mapping")
        parser = ResponseParser.model_validate(evidence["response_parser"])
        proposal["response_parser"] = parser.model_dump(exclude_none=True)
    elif evidence["status"] != "blocked" or evidence["reason"] not in {
        "truncated",
        "unrecognized_or_missing",
        "conflicting_formats",
        "already_repaired",
    }:
        raise ValueError("Unknown Init repair status")
    return proposal


def _init_repair(run_id: str) -> tuple[dict[str, Any], dict[str, Any], Path]:
    if not isinstance(run_id, str) or str(UUID(run_id)) != run_id:
        raise ValueError("Expected a canonical Init run UUID")
    root = _init_workspace()
    run = root / "public_data" / "init" / "runs" / run_id
    if run.resolve(strict=True) != run:
        raise ValueError("Unexpected Init directory redirection")
    proposal = _repair_proposal(run)
    definition_bytes = _repair_file(run / "evaluation-definition.json").read_bytes()
    definition = json.loads(definition_bytes)
    replay = json.loads(_repair_file(run / "replay-declaration.json").read_bytes())
    asset = StagingDirectory.mounted(run).storage + "/evaluation-definition.json"
    manifest = json.loads(_repair_file(run / "run_manifest.json").read_bytes())
    mapping = json.loads(_repair_file(run / "dataset_config.json").read_bytes())
    config = json.loads(_repair_file(run / "evaluation_config.json").read_bytes())
    generation = EvaluationConfig.model_validate(config).generation
    inference = definition["inference"]
    if (
        replay["assets"][asset] != hashlib.sha256(definition_bytes).hexdigest()
        or definition["run_id"] != run_id
        or manifest["run_id"] != run_id
        or definition.get("test_source")
        or definition.get("frozen_reward")
        or config["mode"] != "baseline_predictions"
        or not generation.chat_template_kwargs
        or not generation.chat_template_kwargs.enable_thinking
        or not generation.require_reasoning
        or (generation.response_parser is not None and proposal["status"] != "blocked")
        or generation.limit
        or definition["evaluation_config"] != config
        or manifest["evaluation_config"] != config
        or manifest["evaluation_config_sha256"] != workflow_sha256(config)
        or manifest["generation"] != config["generation"]
        or definition["dataset_config"] != mapping
        or manifest["dataset_config"] != mapping
        or manifest["model_reference"] != inference["model_path"]
        or manifest["model"] != inference["served_model_name"]
        or manifest["dataset_sha256"] != config["baseline_dataset_sha256"]
        or not isinstance(definition["input_path"], str)
    ):
        raise ValueError("Init repair requires the original failed Thinking run")
    source = Path(WORKSPACE_ROOT) / storage_path(definition["input_path"]).lstrip("/")
    files = {**manifest["media_sha256"], str(source): manifest["dataset_sha256"]}
    for filename, digest in files.items():
        path = Path(filename)
        relative = path.relative_to(WORKSPACE_ROOT)
        if ".." in relative.parts or (
            relative.parts[0] == ".pyromind-agent"
            and not path.is_relative_to(root / "public_data")
        ):
            raise ValueError("Init data is outside this workspace")
        with _repair_file(path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Init validation inputs changed")
    return proposal, definition, source


def _verified_init_repair(run_id: str) -> tuple[dict[str, Any], dict[str, Any], Path]:
    try:
        return _init_repair(run_id)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError):
        raise ValueError("Invalid or changed Init response repair evidence") from None


def inspect_init_response_repair(*, run_id: str) -> dict[str, Any]:
    """Return the verified mapping or blocked reason, never the model response."""
    proposal, _, _ = _verified_init_repair(run_id)
    return proposal


def stage_init_response_repair(
    *, run_id: str, response_parser: dict[str, str]
) -> dict[str, str]:
    """Stage one fresh Init with only the verified response mapping changed."""
    proposal, definition, source = _verified_init_repair(run_id)
    if proposal["status"] != "ready" or proposal["response_parser"] != response_parser:
        raise ValueError("Use the exact verified response parser of a repairable Init")
    base = _init_workspace() / "public_data" / "init"
    inputs = base / "inputs"
    if inputs.resolve() != inputs:
        raise ValueError("Unexpected Init input directory redirection")
    marker = base / "runs" / run_id / "response_repair_run_id"
    lock = marker.with_suffix(".lock")
    if marker.is_symlink() or lock.is_symlink():
        raise ValueError("Unexpected Init repair claim redirection")
    with FileLock(str(lock)):
        if marker.exists():
            prior = UUID(_repair_file(marker).read_text(encoding="ascii"))
            raise ValueError(
                f"Init repair already staged as {prior}. Check its Studio task "
                "and iteration-init.json before continuing."
            )
        staged = _stage_repaired_init(definition, source, proposal["response_parser"])
        with tempfile.NamedTemporaryFile(dir=marker.parent, delete=False) as claim:
            claim.write(staged["run_id"].encode("ascii"))
        Path(claim.name).replace(marker)
    return staged


def _stage_repaired_init(
    definition: dict[str, Any], source: Path, parser: dict[str, str]
) -> dict[str, str]:
    config = definition["evaluation_config"]
    inference = definition["inference"]
    return stage_prediction_init(
        source_path=str(source),
        mapping=definition["dataset_config"],
        model_path=inference["model_path"],
        model_source=config["model_source"],
        task_prompt=config["task_prompt"],
        gpu_product=inference["gpu_product"],
        gpu_count=inference["gpu_count"],
        max_model_len=inference.get("max_model_len"),
        reasoning_parser_env=inference.get("reasoning_parser_env"),
        port=inference["port"],
        cpu=definition["cpu"],
        memory=definition["memory"],
        report_html=definition.get("report_html"),
        report_reference_field=definition.get("report_reference_field"),
        generation={**config["generation"], "response_parser": parser},
    )


def stage_iteration_score(*, approval_id: str) -> dict[str, str]:
    """Stage only the bound Init predictions. Never validate or submit a workflow."""
    binding = json.loads(os.environ.get("PYROMIND_ITERATION_BASELINE", "{}"))
    if (
        not approval_id
        or binding.get("approval_id") != approval_id
        or not binding.get("frozen_reward")
        or not binding.get("validation")
    ):
        raise PermissionError("A matching approved iteration baseline is required")
    root = Path.cwd()
    source = Path(to_agent_storage_path(binding["predictions_path"]))
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != binding.get(
            "predictions_sha256"
        ):
            raise ValueError("Init predictions changed after approval")
    original = json.loads(source.with_name("run_manifest.json").read_bytes())
    generation = original.get("generation")
    if (
        original.get("run_id") != binding.get("baseline_run_id")
        or original.get("dataset_sha256") != binding["validation"]["sha256"]
        or not isinstance(generation, dict)
        or not GenerationOptions().model_dump().keys() <= generation.keys()
    ):
        raise ValueError("Init manifest lacks matching generation evidence")
    GenerationOptions.model_validate(generation, strict=True)
    run = uuid4()
    staging = StagingDirectory.mounted(root / "public_data/init/scores" / str(run))
    manifest = {
        "schema_version": 2,
        "datasets": {"validation": binding["validation"]},
        "evaluations": [
            {
                "role": "baseline",
                "step": 0,
                "dataset_role": "validation",
                "record_format": "inference_prediction",
                "generation": generation,
                "path": binding["predictions_path"],
                "sha256": binding["predictions_sha256"],
            }
        ],
    }
    # Match the scoring worker's config digest even for byte-level readers.
    canonical = json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    local = staging.write("source_manifest.json", canonical)
    staged = stage_evaluation(
        EvaluationOptions(
            operation="score",
            input_path=binding["predictions_path"],
            source_manifest_path=str(local.relative_to(root)),
        ),
        files=LocalFiles(root),
        staging=staging,
        runtime_dir=root / ".agents/skills/inference-evaluation/scripts",
        run_id=run,
        frozen_reward=binding["frozen_reward"],
    )
    if staged.replay_declaration_path is None:
        raise ValueError("Missing staged replay declaration")
    return {
        "run_id": str(run),
        "name": staged.name,
        "workflow_path": str(staged.workflow_path.relative_to(root)),
        "replay_declaration_path": str(staged.replay_declaration_path),
        "output_dir": staging.storage,
    }


def stage_evaluation(
    options: EvaluationOptions,
    *,
    files: LocalFiles,
    staging: StagingDirectory,
    runtime_dir: Path,
    run_id: UUID,
    frozen_reward: dict[str, Any] | None = None,
    selection: ValidationSelection | None = None,
    report_html: str | None = None,
    report_reference_field: str | None = None,
    _init_batch: InitImageBatch | None = None,
    _auto_context: bool = False,
) -> StagedEvaluation:
    """Freeze evaluation inputs and write DSL without HTTP validation or submission.

    Run this in the terminal execution environment: scoring validation executes
    the supplied examples in a subprocess of that environment. Project callers
    must supply the already-authorized frozen Reward; this function does not
    create Project runs or authorize held-out checkpoint selection. A held-out
    run uses the caller's already-authorized ValidationSelection evidence.
    Omitted resources reuse the initial frozen definition. To inherit a later
    allocation, the caller supplies its Project's latest CPU and memory values.
    """
    frozen_reward = evaluation_reward_binding(frozen_reward)
    request = options.request()
    if report_reference_field is not None and (
        options.operation != "inference"
        or not isinstance(report_reference_field, str)
        or not report_reference_field.strip()
        or len(report_reference_field) > 256
    ):
        raise ValueError("Use a single reference column for the Init report")
    if report_html is not None:
        if options.operation != "inference" or len(report_html) > 12288:
            raise ValueError(
                "An Init report layout requires inference and at most 12288 characters"
            )
        report_html = validate_report_fragment(report_html)
    prior = None
    if options.operation == "resume":
        if options.resume_run_id != run_id:
            raise ValueError("resume_run_id must match the original evaluation")
        prior = json.loads((staging.local / "evaluation-definition.json").read_text())
        if prior.get("run_id") != str(run_id):
            raise ValueError("Evaluation staging directory belongs to another run")
        if prior["input_path"] != storage_path(request.input_path):
            raise ValueError("Evaluation input changed; use a new full run")
        if prior.get("frozen_reward") != frozen_reward:
            raise ValueError("Evaluation Reward changed; use a new full run")
        if prior.get("test_source"):
            frozen_selection = ValidationSelection.model_validate_json(
                (staging.local / "validation-selection.json").read_text()
            )
            if selection is not None and selection != frozen_selection:
                raise ValueError("Validation selection changed; use a new full run")
            selection = frozen_selection
    kind = prior.get("kind") if prior else None
    prediction = isinstance(request.options, PredictionEvaluationOptions) or (
        kind == "prediction_evaluation"
    )
    managed_score = prediction and os.environ.get("PYROMIND_EVAL_SUBAGENT_ONLY") == "1"
    if (
        managed_score
        and not os.environ.get("PYROMIND_ITERATION_BASELINE")
        and (
            not frozen_reward
            or not json.loads(os.environ.get("PYROMIND_TASK_CONTEXTS", "{}")).get(
                "baseline_score"
            )
        )
    ):
        raise PermissionError(
            "Use run_checkpoint_eval for every saved checkpoint. "
            "Training predictions cannot replace platform Eval."
        )
    products = isinstance(request.options, EvaluationProductsOptions) or kind in {
        "badcase_review",
        "evaluation_products",
    }
    final_test = bool(
        isinstance(request.options, InferenceOptions)
        and request.options.selection_run_id
        or prior
        and prior.get("test_source")
    )
    if final_test and selection is None:
        raise ValueError("Held-out evaluation requires its frozen ValidationSelection")
    if selection is not None and not final_test:
        raise ValueError("ValidationSelection only applies to held-out inference")
    assets = {name: runtime_dir / name for name in INFERENCE_RUNTIME_FILENAMES}
    if prediction or products or final_test or frozen_reward is not None:
        assets["evaluate_predictions.py"] = runtime_dir / "evaluate_predictions.py"
        assets["training_artifacts.py"] = (
            runtime_dir.parent.parent
            / "training-analysis/scripts/training_artifacts.py"
        )
    if products:
        assets["evaluation_products.py"] = runtime_dir / "evaluation_products.py"
    if frozen_reward is not None:
        assets["frozen_reward.py"] = runtime_dir / "frozen_reward.py"
    _validate_report_ui_bundle(runtime_dir)
    runtime_hash = staged_evaluation_digest(assets)
    if prior is not None:
        definition = prior
        if definition["runtime_sha256"] != runtime_hash:
            raise ValueError("Evaluation runtime changed; use a new full run")
    elif isinstance(request.options, EvaluationProductsOptions):
        definition = prepare_products(
            request.options,
            files,
            runtime_hash,
            input_path=request.input_path,
            cpu=request.cpu,
            memory=request.memory,
        )
    elif isinstance(request.options, PredictionEvaluationOptions):
        definition = prepare_definition(
            request.options,
            files,
            runtime_hash,
            input_path=request.input_path,
            cpu=request.cpu,
            memory=request.memory,
            evaluation_reward=frozen_reward,
        )
        if frozen_reward is None:
            _scoring_preflight(definition, runtime_dir)
    elif isinstance(request.options, InferenceOptions):
        inference = request.options
        dataset = DatasetMapping.model_validate_json(
            files.read_text(inference.dataset_config_path)
        ).model_dump(exclude_none=True)
        evaluation = read_evaluation_config(
            files,
            inference.evaluation_config_path,
            frozen_reward=frozen_reward is not None,
        )
        if evaluation.mode == "baseline_predictions":
            if selection is not None or inference.selection_run_id:
                raise ValueError(
                    "baseline generation cannot use the held-out test selection"
                )
        elif frozen_reward is None and not dataset.get("reference_field"):
            raise ValueError("dataset config requires reference_field")
        inference_config = inference.model_dump(
            exclude={
                "dataset_config_path",
                "evaluation_config_path",
                "report_spec_path",
            },
            exclude_none=True,
        )
        inference_config["model_path"] = model_reference(
            inference.model_path, evaluation.model_source
        )
        report_spec = (
            files.read_text(inference.report_spec_path)
            if inference.report_spec_path
            else None
        )
        if report_spec:
            json.loads(report_spec)
        definition = {
            "inference": inference_config,
            "dataset_config": dataset,
            "evaluation_config": evaluation.model_dump(exclude_none=True),
            "report_spec": report_spec,
            **({"report_html": report_html} if report_html else {}),
            **(
                {"report_reference_field": report_reference_field}
                if report_reference_field
                else {}
            ),
            "input_path": storage_path(request.input_path),
            "cpu": request.cpu,
            "memory": request.memory,
            "runtime_sha256": runtime_hash,
            **({"frozen_reward": frozen_reward} if frozen_reward is not None else {}),
        }
    else:
        raise ValueError("Evaluation options are required for a new run")
    if managed_score:
        if os.environ.get(
            "PYROMIND_ITERATION_BASELINE"
        ) and not matches_iteration_baseline(definition):
            raise PermissionError("Only approved Init rescoring is allowed here")
        require_baseline_score(definition)
    if selection is not None:
        definition = selection.apply(definition)
    definition["run_id"] = str(run_id)
    if frozen_reward and frozen_reward.get("directory") and prior is None:
        manifest_path = (
            Path(to_agent_storage_path(frozen_reward["directory"])) / "manifest.json"
        )
        if staging.local.is_relative_to("/workspace") or manifest_path.is_file():
            prefix = _score_environment(frozen_reward, manifest_path)
            if prefix:
                definition["reward_environment"] = prefix
    execution_definition = dict(definition)
    if "cpu" in request.resource_overrides:
        execution_definition["cpu"] = request.cpu
    if "memory" in request.resource_overrides:
        execution_definition["memory"] = request.memory
    output = staging.storage_path()
    if products:
        dsl = build_products_dsl(execution_definition, output, str(run_id))
    elif prediction:
        dsl = build_prediction_evaluation_dsl(execution_definition, output, str(run_id))
    else:
        batch = (
            _init_batch
            if prior is None
            and (definition["evaluation_config"]["mode"] == "baseline_predictions")
            else None
        )
        dsl = build_inference_dsl(
            execution_definition,
            output,
            str(run_id),
            files,
            init_batch=batch,
            auto_context=_auto_context and prior is None,
        )
        if prior is None and "measured_input_tokens" in execution_definition:
            definition["measured_input_tokens"] = execution_definition[
                "measured_input_tokens"
            ]
        if batch is not None and batch.fits_eight_requests:
            # DSL reads the frozen file. Update its source before writing any
            # artifacts, so replay, Init and every checkpoint share one setting.
            definition["evaluation_config"]["generation"]["workers"] = 8
    frozen_files = []
    artifacts = {
        "evaluation-definition.json": definition,
        "dataset_config.json": definition["dataset_config"],
        "evaluation_config.json": definition["evaluation_config"],
    }
    if frozen_reward is not None:
        artifacts["frozen_reward.json"] = {
            **frozen_reward,
            **({"test_source": definition["test_source"]} if final_test else {}),
        }
    if selection is not None:
        artifacts["validation-selection.json"] = selection.model_dump()
    if definition.get("business_scoring"):
        artifacts["business_scoring.json"] = {
            **definition["business_scoring"],
            "test_source": definition["test_source"],
        }
    if prediction:
        artifacts["prediction_evaluation.json"] = {
            "source_manifest": definition["source_manifest"],
            **(
                {"frozen_reward": frozen_reward}
                if frozen_reward is not None
                else {"scoring_spec": definition["scoring_spec"]}
            ),
        }
        if frozen_reward is None:
            frozen_files.append(
                staging.write("score_eval.py", definition["scoring_script"].encode())
            )
    if products:
        artifacts["products_definition.json"] = definition
        if definition.get("extraction_script"):
            frozen_files.append(
                staging.write(
                    "extract_dataset.py", definition["extraction_script"].encode()
                )
            )
    if definition.get("report_spec"):
        frozen_files.append(
            staging.write("report_spec.json", definition["report_spec"].encode())
        )
    for name, document in artifacts.items():
        frozen_files.append(
            staging.write(
                name, json.dumps(document, ensure_ascii=False, sort_keys=True).encode()
            )
        )
    for name, source in assets.items():
        frozen_files.append(staging.freeze(source, name))
    replay_declaration = (
        _evaluation_replay_declaration(
            execution_definition, staging, run_id, frozen_files
        )
        if not (prediction or products)
        else {}
    )
    replay_declaration_path = staging.write(
        "replay-declaration.json",
        json.dumps(replay_declaration, ensure_ascii=False, sort_keys=True).encode(),
    )
    frozen_files.append(replay_declaration_path)
    frozen_files.append(
        staging.write(
            f"workflows/{hashlib.sha256(dsl.encode()).hexdigest()}.py", dsl.encode()
        )
    )
    return StagedEvaluation(
        name=f"agent-evaluation-{str(run_id)[:8]}",
        dsl=dsl,
        workflow_path=staging.write_workflow(dsl),
        frozen_files=tuple(frozen_files),
        requires_inference=not (prediction or products),
        replay_declaration=replay_declaration,
        replay_declaration_path=replay_declaration_path,
    )


def prepare_evaluation(
    options: EvaluationOptions,
    *,
    files: LocalFiles,
    staging: StagingDirectory,
    runtime_dir: Path,
    run_id: UUID,
    validator: httpx.Client,
    frozen_reward: dict[str, Any] | None = None,
    selection: ValidationSelection | None = None,
) -> dict[str, Any]:
    """Stage inputs, then validate with the caller's separately authenticated client.

    SDK-only callers use stage_evaluation, the retained validation Tool, then
    submit its actual validated graph with the SDK.
    """
    prepared = stage_evaluation(
        options,
        files=files,
        staging=staging,
        runtime_dir=runtime_dir,
        run_id=run_id,
        frozen_reward=frozen_reward,
        selection=selection,
    )
    workflow = prepare_workflow(validator, dsl=prepared.dsl, name=prepared.name)
    validate_pipeline_topology(workflow, require_inference=prepared.requires_inference)
    return bind_evaluation_replay(workflow, prepared)
