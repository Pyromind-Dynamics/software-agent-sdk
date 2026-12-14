"""Prepare frozen evaluation inputs in a terminal's execution environment."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZipFile

import httpx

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
    InferenceOptions,
    PredictionEvaluationOptions,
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
from pyromind_common.platform.paths import to_agent_storage_path
from pyromind_common.platform.preparation import LocalFiles, StagingDirectory
from pyromind_common.platform.scene_core import validate_pipeline_topology
from pyromind_common.platform.workflow_replay import attach_replay_declaration
from pyromind_common.platform.workflows import prepare_workflow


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
class StagedEvaluation:
    name: str
    dsl: str
    workflow_path: Path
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
        else deepcopy(prepared.replay_declaration)
    )
    if not isinstance(declaration, dict):
        raise ValueError("Evaluation replay declaration must be an object")
    if not declaration:
        return deepcopy(workflow)
    positions = {}
    for index, node in enumerate(workflow["nodes"]):
        node_id = str(node["id"])
        if node_id in positions:
            raise ValueError("Evaluation workflow has duplicate node IDs")
        positions[node_id] = index
    for source, target in (
        ("node_bindings", "workflow_bindings"),
        ("node_templates", "workflow_templates"),
    ):
        fields = declaration.pop(source, {})
        if fields.keys() - positions.keys():
            raise ValueError(
                "Evaluation replay node is missing from the validated graph"
            )
        declaration[target] = {
            f"nodes[{positions[node_id]}].data.config.{parameter}": value
            for node_id, parameters in fields.items()
            for parameter, value in parameters.items()
        }
    return attach_replay_declaration(workflow, declaration)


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


def stage_evaluation(
    options: EvaluationOptions,
    *,
    files: LocalFiles,
    staging: StagingDirectory,
    runtime_dir: Path,
    run_id: UUID,
    frozen_reward: dict[str, Any] | None = None,
    selection: ValidationSelection | None = None,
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
    if prediction and os.environ.get("PYROMIND_EVAL_SUBAGENT_ONLY") == "1":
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
            "input_path": storage_path(request.input_path),
            "cpu": request.cpu,
            "memory": request.memory,
            "runtime_sha256": runtime_hash,
            **({"frozen_reward": frozen_reward} if frozen_reward is not None else {}),
        }
    else:
        raise ValueError("Evaluation options are required for a new run")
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
        dsl = build_inference_dsl(execution_definition, output, str(run_id), files)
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
    workflow_path = staging.local / "workflow.py"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=staging.local, delete=False
    ) as generated:
        generated.write(dsl)
        temporary = Path(generated.name)
    try:
        temporary.replace(workflow_path)
    finally:
        temporary.unlink(missing_ok=True)
    return StagedEvaluation(
        name=f"agent-evaluation-{str(run_id)[:8]}",
        dsl=dsl,
        workflow_path=workflow_path,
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
