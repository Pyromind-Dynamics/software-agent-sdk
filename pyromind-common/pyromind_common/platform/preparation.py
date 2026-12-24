"""Freeze business inputs and generate Studio DSL without executing a Tool."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any, Literal, TypedDict
from uuid import UUID

import yaml
from pydantic import BaseModel, Field
from pyromind_sdk.client.workflow import DslConverter

from pyromind_common.platform.credentials import (
    dataflow_environment,
    dataset_key_parameter,
)
from pyromind_common.platform.llm_config import (
    LLMConfigOptions,
    dataflow_command_node,
    dataflow_llm_config,
    llm_config_profile,
)
from pyromind_common.platform.paths import (
    WORKSPACE_ROOT,
    to_agent_storage_path,
    to_storage_api_path,
)
from pyromind_common.platform.recipe import (
    LOCAL_DATASET_STAGE_LOG,
    RECIPE_INPUT,
    RECIPE_OUTPUT,
    VERIFIED_DATASET_SAMPLE,
    compose_recipe,
    dataset_public_profile,
    dataset_recipe_fingerprint,
    read_prepared_dataset_recipe,
    recipe_asset,
)
from pyromind_common.platform.scene_core import (
    AGGREGATE_FILENAME,
    CLEANING_RUNTIME_FILENAMES,
    DATAFLOW_REQUIREMENTS_FILENAME,
    DATAFLOW_RUNTIME_FILENAMES,
    MAX_CLEANING_SCRIPT_BYTES,
    RENDER_FILENAME,
    RENDER_REQUIREMENTS,
    RENDER_TEMPLATE_FILENAME,
    SFT_CONVERTER_FILENAME,
    SLIME_CONVERTER_FILENAME,
    _build_cleaning_command,
    _build_dataflow_command,
    _check_column_refs,
    _collect_column_refs,
    build_aggregate_command,
    build_command_dsl,
    build_render_command,
    prepare_pillow_runtime,
    runtime_bundle_fingerprint,
    runtime_public_names,
    validate_cleaning_script,
    validate_managed_image_pipeline,
)
from pyromind_common.platform.scene_options import (
    AggregateOptions,
    BatchLabelSource,
    CleaningOptions,
    OutputSchema,
    PipelineOptions,
    RenderOptions,
    ReuseAssessment,
)


@dataclass(frozen=True)
class LocalFiles:
    root: Path

    def resolve(self, path: str) -> tuple[Path, str]:
        root = self.root.resolve(strict=True)
        candidate = (root / path).resolve(strict=True)
        relative = candidate.relative_to(root)
        if not candidate.is_file():
            raise ValueError(f"Not a file: {path}")
        return candidate, str(relative)

    def read_text(self, path: str) -> str:
        return self.resolve(path)[0].read_text(encoding="utf-8")


@dataclass(frozen=True)
class StagedWorkflow:
    name: str
    dsl: str
    workflow_path: Path


@dataclass(frozen=True)
class StagingDirectory:
    """A local directory paired with its eventual platform Storage location.

    On a Storage mount the caller can use the actual mounted directory. On an
    OS backend the caller must publish the frozen files before submitting.
    """

    local: Path
    storage: str

    @classmethod
    def mounted(cls, path: str | Path) -> StagingDirectory:
        """Use one directory on the mounted /workspace disk for frozen assets."""
        storage = to_agent_storage_path(str(path))
        if PurePosixPath(str(path)) != PurePosixPath(storage):
            raise ValueError("Mounted staging must use an absolute /workspace/... path")
        return cls(local=Path(storage), storage=storage)

    def storage_path(self, name: str = "") -> str:
        if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:
            raise ValueError("Frozen filename must stay inside the staging directory")
        return str(PurePosixPath(to_storage_api_path(self.storage), name))

    def write(self, name: str, content: bytes) -> Path:
        self.storage_path(name)
        self.local.mkdir(parents=True, exist_ok=True)
        root = self.local.resolve(strict=True)
        target = (root / name).resolve()
        target.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != content:
                raise ValueError(
                    f"Frozen input changed: {name} at {target}; "
                    "keep source configurations outside the staging output directory. "
                    "To change frozen assets, use a new local staging directory "
                    "and Storage path."
                )
            return target
        try:
            with target.open("xb") as destination:
                destination.write(content)
                destination.flush()
                os.fsync(destination.fileno())
        except FileExistsError:
            if target.read_bytes() != content:
                raise ValueError(
                    f"Frozen input changed concurrently: {name} at {target}"
                ) from None
        return target

    def freeze(self, source: Path, name: str | None = None) -> Path:
        return self.write(name or source.name, source.read_bytes())

    def write_workflow(self, dsl: str) -> Path:
        # Resuming can change a command without changing the frozen inputs.
        path = self.local / "workflow.py"
        generated = tempfile.NamedTemporaryFile(dir=self.local, delete=False)
        temporary = Path(generated.name)
        try:
            with generated:
                generated.write(dsl.encode("utf-8"))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def stage_command(
        self,
        name: str,
        *,
        command: str,
        cpu: int,
        memory: int,
        llm_config: dict[str, str] | None = None,
    ) -> StagedWorkflow:
        dsl = build_command_dsl(
            command=command, cpu=cpu, memory=memory, llm_config=llm_config
        )
        return StagedWorkflow(
            name=name, dsl=dsl, workflow_path=self.write_workflow(dsl)
        )


def prepare_cleaning(
    options: CleaningOptions,
    *,
    files: LocalFiles,
    staging: StagingDirectory,
    runtime_dir: Path,
    run_id: UUID,
) -> StagedWorkflow:
    """Preflight and freeze a cleaning script; never create or register a task."""
    if options.resume_run_id is not None:
        if options.resume_run_id != run_id:
            raise ValueError("resume_run_id must match the original run")
        script = staging.local / "clean_script.py"
    elif options.script_path is not None:
        script = files.resolve(options.script_path)[0]
    else:
        raise ValueError("A script is required for a new cleaning run")
    if script.suffix != ".py" or script.stat().st_size > MAX_CLEANING_SCRIPT_BYTES:
        raise ValueError("Cleaning script must be a Python file within the size limit")
    validate_cleaning_script(
        script.read_text(encoding="utf-8-sig"), runtime_dir / "cleaning_utils.py"
    )
    for name in CLEANING_RUNTIME_FILENAMES:
        staging.freeze(runtime_dir / name)
    staging.freeze(script, "clean_script.py")
    staging.write(
        "cleaning-input.json",
        json.dumps(
            {
                "run_id": str(run_id),
                "input_path": to_storage_api_path(options.input_path),
                "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                "runtime_sha256": runtime_bundle_fingerprint(
                    runtime_dir, CLEANING_RUNTIME_FILENAMES
                ),
            },
            sort_keys=True,
        ).encode(),
    )
    output = staging.storage_path()
    command = _build_cleaning_command(
        input_path=to_storage_api_path(options.input_path),
        script_path=staging.storage_path("clean_script.py"),
        output_root=str(PurePosixPath(output).parent),
        output_dir=output,
        limit=options.limit,
        resumed=options.resume_run_id is not None,
        frozen_script_ready=True,
    )
    return staging.stage_command(
        f"agent-data-clean-{run_id.hex[:8]}",
        command=command,
        cpu=options.cpu,
        memory=options.memory,
    )


class _PipelineInputs(BaseModel):
    run_id: UUID
    execution_revision: int
    input_path: str
    script_file: str
    script_sha256: str
    runtime_directory: str
    runtime_sha256: str
    pillow_requirement: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    model_profile: Literal["none", "text", "vision"]
    llm_config: LLMConfigOptions | None = None
    model_sha256: str
    output_schema: OutputSchema | None
    prompt_fingerprint: str | None
    support_file: str | None
    support_sha256: str | None
    recipe_inputs: dict[str, str]
    fixed_validation_path: str | None
    batch_label_source: BatchLabelSource | None
    reuse_assessment: ReuseAssessment | None


def _pipeline_prior(staging: StagingDirectory) -> _PipelineInputs:
    revisions = sorted((staging.local / "pipeline-revisions").glob("*.json"))
    manifest = revisions[-1] if revisions else staging.local / "pipeline-inputs.json"
    return _PipelineInputs.model_validate_json(manifest.read_text(encoding="utf-8"))


def _pipeline_command(
    options: PipelineOptions,
    staging: StagingDirectory,
    inputs: _PipelineInputs,
    *,
    local_python: str | None = None,
) -> str:
    has_recipe = options.sft_export_script_path is not None
    return _build_dataflow_command(
        input_path=RECIPE_INPUT if has_recipe else inputs.input_path,
        output_dir=RECIPE_OUTPUT if has_recipe else staging.storage_path(),
        llm_env={},
        convert_format=options.convert_format,
        frozen_script_name=inputs.script_file,
        execution_revision=inputs.execution_revision,
        runtime_dir_name=inputs.runtime_directory,
        runtime_storage_dir=staging.storage_path(inputs.runtime_directory),
        runtime_fingerprint=inputs.runtime_sha256,
        resumed=options.mode == "resume",
        output_schema=inputs.output_schema,
        reuse_assessment=inputs.reuse_assessment.model_dump()
        if inputs.reuse_assessment is not None
        else None,
        support_file_name=inputs.support_file,
        local_python=local_python,
        pillow_requirement=inputs.pillow_requirement,
        runtime_prepared=bool(
            inputs.pillow_requirement and options.prepare_script_path
        ),
        llm_config_binding=inputs.model_profile != "none",
    )


def _validate_pipeline_resume(prior: _PipelineInputs, current: _PipelineInputs) -> None:
    if current.run_id != prior.run_id or current.input_path != prior.input_path:
        raise ValueError("Frozen input changed: resume must use the original run/input")
    if prior.recipe_inputs:
        raise ValueError("Replay a Dataset recipe with full mode and a fresh directory")
    if current.output_schema != prior.output_schema and "structured" in {
        current.output_schema,
        prior.output_schema,
    }:
        raise ValueError("Cannot change structured output contract on resume")
    dimensions = {
        "pipeline": (prior.script_sha256, current.script_sha256),
        "prompt": (prior.prompt_fingerprint, current.prompt_fingerprint),
        "model": (
            (prior.model_profile, prior.model_sha256),
            (current.model_profile, current.model_sha256),
        ),
        "schema": (
            (prior.output_schema, prior.support_sha256),
            (current.output_schema, current.support_sha256),
        ),
        "runtime": (prior.runtime_sha256, current.runtime_sha256),
    }
    changed = {name for name, (before, after) in dimensions.items() if before != after}
    assessed = (
        set(current.reuse_assessment.changed_dimensions)
        if current.reuse_assessment is not None
        else set()
    )
    if missing := changed - assessed:
        raise ValueError(
            "Resume changes require reuse_assessment for: " + ", ".join(sorted(missing))
        )


def prepare_pipeline(
    options: PipelineOptions,
    *,
    files: LocalFiles,
    staging: StagingDirectory,
    runtime_dir: Path,
    run_id: UUID,
    train_fields: Mapping[str, str] | None = None,
    source_fields: Mapping[str, str] | None = None,
    message_media: Literal["inline", "top_level"] = "inline",
    train_uses_validation: bool = True,
) -> StagedWorkflow:
    """Freeze a pipeline revision; bind worker credentials only during submission."""
    if options.fixed_validation_path and not train_uses_validation:
        raise ValueError("A Train run without validation cannot bind fixed validation")
    resumed = options.mode == "resume"
    if resumed and options.resume_run_id != run_id:
        raise ValueError("resume_run_id must match the original run")
    prior = _pipeline_prior(staging) if resumed else None
    revision = prior.execution_revision + 1 if prior is not None else 1
    model_profile = options.model_profile or (
        prior.model_profile if prior is not None else "text"
    )
    has_recipe = options.sft_export_script_path is not None
    settings = (
        options.llm_config
        or (prior.llm_config if prior is not None else None)
        or LLMConfigOptions()
    )
    base_profile = (
        dataflow_environment(model_profile) if model_profile != "none" else {}
    )
    llm_env = (
        dataset_public_profile(llm_config_profile(base_profile, settings))
        if model_profile != "none"
        else {}
    )
    uses_gateway = model_profile != "none"
    output_schema = options.output_schema or (
        prior.output_schema if prior is not None else None
    )
    prompt_fingerprint = (
        options.prompt_fingerprint
        if options.prompt_fingerprint is not None
        else prior.prompt_fingerprint
        if prior is not None
        else None
    )
    effective_runtime = runtime_dir
    if options.script_path is None:
        if prior is None:
            raise ValueError("script_path is required for a new pipeline")
        script = staging.local / prior.script_file
        effective_runtime = staging.local / prior.runtime_directory
    else:
        script = files.resolve(options.script_path)[0]
    if script.suffix != ".py":
        raise ValueError("Pipeline script must be a Python file")
    ast.parse(script.read_text(encoding="utf-8-sig"), filename=str(script))
    if model_profile == "vision":
        validate_managed_image_pipeline(
            script, runtime_public_names(effective_runtime / "image_utils.py")
        )
    runtime_hash = runtime_bundle_fingerprint(
        effective_runtime, DATAFLOW_RUNTIME_FILENAMES
    )
    pillow_requirement = None
    if options.python_only:
        requirements = (effective_runtime / DATAFLOW_REQUIREMENTS_FILENAME).read_text()
        pins = re.findall(r"^Pillow==[0-9]+(?:\.[0-9]+)+$", requirements, re.M)
        if len(pins) != 1:
            raise ValueError("The Python-only Dataset runtime requires a pinned Pillow")
        pillow_requirement = pins[0]
    script_hash = hashlib.sha256(script.read_bytes()).hexdigest()
    script_file = "pipeline.py"
    runtime_directory = "runtime"
    if prior is not None:
        script_file = (
            prior.script_file
            if script_hash == prior.script_sha256
            else f"pipeline-r{revision}.py"
        )
        runtime_directory = (
            prior.runtime_directory
            if runtime_hash == prior.runtime_sha256
            else f"runtime-r{revision}"
        )
    support = None
    if options.support_file_path:
        support = files.resolve(options.support_file_path)[0]
    elif prior is not None and prior.support_file is not None:
        support = staging.local / prior.support_file
    support_hash = None
    support_file = None
    if support is not None:
        json.loads(support.read_text(encoding="utf-8"))
        support_hash = hashlib.sha256(support.read_bytes()).hexdigest()
        support_file = (
            prior.support_file
            if prior is not None and support_hash == prior.support_sha256
            else f"job-spec-r{revision}.json"
            if resumed
            else "job-spec.json"
        )
    fixed_validation_path = (
        to_agent_storage_path(
            options.fixed_validation_path, field="fixed_validation_path"
        )
        if options.fixed_validation_path
        else None
    )
    recipe_inputs = {
        role: hashlib.sha256(files.resolve(path)[0].read_bytes()).hexdigest()
        for role, path in (
            ("prepare", options.prepare_script_path),
            ("export", options.sft_export_script_path),
        )
        if path is not None
    }
    inputs = _PipelineInputs(
        run_id=run_id,
        execution_revision=revision,
        input_path=to_storage_api_path(options.input_path),
        runtime_directory=runtime_directory,
        runtime_sha256=runtime_hash,
        pillow_requirement=pillow_requirement,
        script_file=script_file,
        script_sha256=script_hash,
        model_profile=model_profile,
        llm_config=settings if uses_gateway else None,
        model_sha256=hashlib.sha256(
            json.dumps(
                {
                    "source": settings.source,
                    **{
                        name: value
                        for name, value in llm_env.items()
                        if name != "DF_API_KEY"
                    },
                },
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        output_schema=output_schema,
        prompt_fingerprint=prompt_fingerprint,
        support_file=support_file,
        support_sha256=support_hash,
        recipe_inputs=recipe_inputs,
        fixed_validation_path=fixed_validation_path,
        batch_label_source=options.batch_label_source,
        reuse_assessment=options.reuse_assessment,
    )
    if prior is not None:
        _validate_pipeline_resume(prior, inputs)
    for name in DATAFLOW_RUNTIME_FILENAMES:
        staging.freeze(effective_runtime / name, f"{runtime_directory}/{name}")
    staging.freeze(script, script_file)
    if support is not None and support_file is not None:
        staging.freeze(support, support_file)
    command = _pipeline_command(options, staging, inputs)
    if has_recipe:
        assert options.sft_export_script_path is not None
        sources: dict[
            Literal["prepare", "pipeline", "export", "support_file", "verifier"], Path
        ] = {
            "pipeline": script,
            "export": files.resolve(options.sft_export_script_path)[0],
            "verifier": runtime_dir / "verify_training_splits.py",
        }
        if options.prepare_script_path:
            sources["prepare"] = files.resolve(options.prepare_script_path)[0]
        if options.support_file_path:
            sources["support_file"] = files.resolve(options.support_file_path)[0]
        assets = []
        for role, source in sources.items():
            asset = recipe_asset(role, source, staging.storage_path("recipe-assets"))
            relative = PurePosixPath(to_storage_api_path(asset.path)).relative_to(
                staging.storage_path()
            )
            staging.freeze(source, str(relative))
            assets.append(asset)
        recipe, command = compose_recipe(
            input_path=to_storage_api_path(options.input_path),
            output_dir=staging.storage_path(),
            assets=tuple(assets),
            dataflow_command=command,
            llm_env=llm_env,
            fixed_validation_path=fixed_validation_path,
            replay_of_task_id=options.replay_of_task_id,
            batch_label_source=options.batch_label_source,
            prepared_gateway=uses_gateway,
            llm_config_binding=uses_gateway,
            train_fields=train_fields,
            source_fields=source_fields,
            message_media=message_media,
            train_uses_validation=train_uses_validation,
            allow_train_oversampling=options.allow_train_oversampling,
            runtime_setup=(
                prepare_pillow_runtime(inputs.pillow_requirement)
                if inputs.pillow_requirement and options.prepare_script_path
                else None
            ),
        )
        staging.write(
            "dataset-recipe.json",
            json.dumps(
                recipe.model_dump(), ensure_ascii=False, sort_keys=True
            ).encode(),
        )
    builder = None
    if model_profile != "none":
        builder = {
            "source": settings.source,
            "endpoint": llm_env["DF_API_BASE_URL"],
            "model": llm_env["DF_MODEL_NAME"],
            "api_key": "Auto-fill"
            if settings.source == "TokenPlan"
            else dataset_key_parameter(model_profile, base_profile),
        }
    staging.write(
        f"pipeline-revisions/{revision:08d}.json"
        if resumed
        else "pipeline-inputs.json",
        inputs.model_dump_json().encode(),
    )
    return staging.stage_command(
        f"agent-data-prep-{run_id.hex[:8]}",
        command=command,
        cpu=options.cpu,
        memory=options.memory,
        llm_config=builder,
    )


def _verify_local_train_splits(
    directory: Path,
    *,
    uses_validation: bool,
    fields: Mapping[str, str],
) -> None:
    receipt = json.loads((directory / "verification.json").read_bytes())
    for split, required in (("train", True), ("val", uses_validation)):
        path = directory / f"{split}_messages.jsonl"
        if not path.exists() and not path.is_symlink():
            if required:
                raise ValueError(f"{path.name} must be nonempty")
            if receipt[f"{split}_rows"] != 0 or (
                receipt[f"{split}_sha256"]
                not in (None, hashlib.sha256(b"").hexdigest())
            ):
                raise ValueError(f"{path.name} changed after Dataset verification")
            continue
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"{path.name} must be a regular file in the replay output")
        with path.open("rb") as stream:
            raw = stream.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError(f"{path.name} exceeds the Train reader probe size limit")
        rows = [line for line in raw.splitlines() if line.strip()]
        if len(rows) != receipt[f"{split}_rows"] or (
            hashlib.sha256(raw).hexdigest() != receipt[f"{split}_sha256"]
        ):
            raise ValueError(f"{path.name} changed after Dataset verification")
        if bool(rows) != required:
            expectation = "nonempty" if required else "empty"
            raise ValueError(f"{path.name} must be {expectation}")
        for number, line in enumerate(rows, 1):
            row = json.loads(line)
            for role, name in fields.items():
                if role in {"user_prompt_field", "system_prompt_field"} and not name:
                    continue
                value = row.get(name)
                if role == "messages_field":
                    valid = isinstance(value, list) and bool(value)
                elif role == "image_field":
                    valid = isinstance(value, list) and bool(value)
                else:
                    valid = isinstance(value, str) and (
                        role != "assistant_response_field" or bool(value.strip())
                    )
                if not valid:
                    raise ValueError(f"{path.name} line {number} cannot read {name}")


class LocalDatasetRun(TypedDict):
    output_dir: str
    train_path: str
    validation_path: str | None
    recipe: dict[str, Any]
    workflow_path: str


LOCAL_DATASET_STAGE_TIMEOUT = 900
_LOCAL_DATASET_STAGES = (
    "asset_verification",
    "input_preparation",
    "processing",
    "export",
    "verification",
    "export_contract",
)


class LocalDatasetExecutionError(ValueError):
    """A local Dataset command failed or exceeded its time budget."""

    def __init__(
        self,
        stage: str,
        directory: Path,
        *,
        exit_code: int | None = None,
        diagnostic: str | None = None,
    ) -> None:
        self.stage = stage
        self.exit_code = exit_code
        self.output_dir = str(directory)
        failure = (
            f"failed at {stage} with exit {exit_code}"
            if exit_code is not None
            else f"timed out at {stage} after {LOCAL_DATASET_STAGE_TIMEOUT} seconds"
        )
        super().__init__(
            f"Local Dataset execution {failure}. "
            + (f"{diagnostic}. " if diagnostic else "")
            + f"Check the artifacts and logs under {directory}."
        )


def _local_dataset_progress(
    stage: str, started: float, directory: Path, detail: str = ""
) -> None:
    print(
        f"PYROMIND_DATASET_PROGRESS stage={stage} "
        f"elapsed_seconds={time.monotonic() - started:.1f} "
        f"logs_dir={directory}{detail}",
        file=sys.stderr,
        flush=True,
    )


def _local_dataset_stage_signals(directory: Path) -> list[str]:
    try:
        with (directory / LOCAL_DATASET_STAGE_LOG).open("rb") as progress:
            markers = progress.read(512).decode("ascii", errors="ignore").splitlines()
    except FileNotFoundError:
        return []
    return [stage for stage in _LOCAL_DATASET_STAGES if stage in markers]


def _exit_local_dataset_on_signal(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


@contextmanager
def _local_dataset_process(
    args: list[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    stdout: int | IO[bytes],
    stderr: int | IO[bytes],
) -> Iterator[subprocess.Popen[bytes]]:
    # A foreground terminal normally cancels the SDK with SIGTERM. Unwind the
    # context so its separate child group is cleaned up before the SDK exits.
    handle_term = (
        threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    )
    if handle_term:
        signal.signal(signal.SIGTERM, _exit_local_dataset_on_signal)
    try:
        process = subprocess.Popen(
            args,
            cwd=cwd,
            env=environment,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        completed = False
        try:
            yield process
            completed = process.returncode == 0
        finally:
            if not completed:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=2)
    finally:
        if handle_term:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _run_local_dataset_command(
    command: str,
    *,
    cwd: Path,
    environment: Mapping[str, str],
    directory: Path,
    started: float,
) -> tuple[subprocess.CompletedProcess[str], str]:
    args = ["sh", "-c", command]
    deadline = time.monotonic() + LOCAL_DATASET_STAGE_TIMEOUT
    stage = "execution"
    reported = set()
    # The recipe only logs fixed stage names. Raw command output stays private.
    with (
        tempfile.TemporaryFile() as stderr,
        _local_dataset_process(
            args,
            cwd=cwd,
            environment=environment,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
        ) as process,
    ):
        while True:
            try:
                code = process.wait(timeout=min(1, max(0, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                code = None
            for marker in _local_dataset_stage_signals(directory):
                if marker not in reported:
                    stage = marker
                    reported.add(marker)
                    _local_dataset_progress(marker, started, directory)
            if code is not None:
                break
            if time.monotonic() >= deadline:
                raise LocalDatasetExecutionError(stage, directory) from None
        stderr.seek(0, os.SEEK_END)
        stderr.seek(max(0, stderr.tell() - 65536))
        diagnostics = stderr.read().decode("utf-8", errors="replace")
    return subprocess.CompletedProcess(args, code, "", diagnostics), stage


def _prepare_local_dataset_runtime(
    *, runtime_dir: Path, cwd: Path, environment: Mapping[str, str], directory: Path
) -> str:
    with (
        tempfile.TemporaryFile() as stdout,
        _local_dataset_process(
            [sys.executable, str(runtime_dir / "sandbox_sample.py"), "--prepare"],
            cwd=cwd,
            environment=environment,
            stdout=stdout,
            stderr=subprocess.DEVNULL,
        ) as process,
    ):
        try:
            code = process.wait(timeout=LOCAL_DATASET_STAGE_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise LocalDatasetExecutionError("runtime_preparation", directory) from None
        if code != 0:
            raise LocalDatasetExecutionError(
                "runtime_preparation",
                directory,
                exit_code=code,
                diagnostic="The sandbox could not prepare its CPU DataFlow runtime",
            )
        stdout.seek(0)
        try:
            runtime = json.loads(stdout.read())
        except ValueError:
            runtime = None
    if (
        not isinstance(runtime, dict)
        or not runtime.get("ready")
        or not isinstance(runtime.get("interpreter"), str)
    ):
        raise ValueError("The sandbox did not return a prepared DataFlow interpreter")
    return runtime["interpreter"]


def _local_dataset_failure(
    result: subprocess.CompletedProcess[str],
    directory: Path,
    fields: Mapping[str, str],
    last_stage: str,
) -> LocalDatasetExecutionError:
    stages = re.findall(
        r"^PYROMIND_DATASET_FAILURE stage="
        r"(asset_verification|input_preparation|processing|export|verification|"
        r"export_contract) "
        r"exit=\d+$",
        result.stderr,
        re.MULTILINE,
    )
    stage = stages[-1] if stages else last_stage
    diagnostics = (
        "Replay requires 1-5 manifest rows",
        "Replay needs at least 2 rows for the train/validation split",
        "Missing messages",
        "Missing user prompt or assistant supervision",
        "Empty message supervision or prompt",
        "Message image placeholders do not match top-level images",
        "Message images do not match training media order",
        "The Message Train reader requires",
        "Vision image placeholders do not match training media",
        "Incompatible Train reader types",
        "Sample does not identify one source record",
        "Source image",
        "Source user_prompt_template",
        "Source records_path",
        "Source directory contains record manifests",
        "Fixed validation conversion requires",
        "Invalid source fields",
        "Expected a local Storage media path",
        "must contain a string prompt",
        "missing source",
        "Sample duplicated across training or validation",
        "Prepared manifest dropped source records",
        "Empty training split",
        "Fixed train-time validation has changed",
        "Fixed validation overlaps with this batch",
        "Media resolves outside Storage",
        "Missing relative image in the input manifest",
        "Missing required Storage file",
        "Expected a regular Storage file without symlinks",
        "Pillow is required to decode training images",
        "Train reader cannot load exported JSONL",
        "Optional-field export check failed",
        *(f"cannot read {name}" for name in fields.values()),
    )
    reason = next((text for text in diagnostics if text in result.stderr), None)
    if reason in {
        "Sample does not identify one source record",
        "Replay requires 1-5 manifest rows",
        "Prepared manifest dropped source records",
        "Source image",
        "Source user_prompt_template",
        "Source records_path",
        "Source directory contains record manifests",
        "Fixed validation conversion requires",
        "Invalid source fields",
        "Expected a local Storage media path",
        "must contain a string prompt",
        "missing source",
    }:
        detail = next(
            (line for line in reversed(result.stderr.splitlines()) if reason in line),
            reason,
        )
        reason = detail.removeprefix("ValueError: ")
    if reason == "Missing relative image in the input manifest":
        reason += (
            "; resolve relative image paths against the original dataset directory"
        )
    if reason == "The Message Train reader requires":
        match = re.search(
            r"The Message Train reader requires (?:an (?:image|image_url) field "
            r"on each image block|inline image blocks)",
            result.stderr,
        )
        if match:
            reason = match[0]
    if reason == "Incompatible Train reader types":
        match = re.search(
            r"Incompatible Train reader types in [A-Za-z0-9_.\[\]-]{1,160}: "
            r"(?:dict|list|str|number|bool) and (?:dict|list|str|number|bool)",
            result.stderr,
        )
        if match:
            reason = match[0]
    if reason is None:
        for report_path in (
            directory / "report.json",
            directory / "logs" / "report.json",
        ):
            if not report_path.is_file():
                continue
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            validation = report.get("validation") if isinstance(report, dict) else None
            if (
                isinstance(validation, dict)
                and isinstance(error := validation.get("error"), str)
                and error.strip()
            ):
                schema = validation.get("schema")
                prefix = (
                    f"schema={schema}: " if isinstance(schema, str) and schema else ""
                )
                reason = f"Dataset validation failed ({prefix}{error.strip()[:300]})"
                break
    return LocalDatasetExecutionError(
        stage, directory, exit_code=result.returncode, diagnostic=reason
    )


def _check_local_sample_source(
    input_path: str, source_fields: Mapping[str, str] | None
) -> None:
    root = Path(WORKSPACE_ROOT).resolve()
    source = (root / to_storage_api_path(input_path).lstrip("/")).resolve(strict=True)
    source.relative_to(root)
    if source.is_dir():
        records = (source_fields or {}).get("records_path", "train.jsonl")
        manifest = (source / records).resolve()
        if Path(records).is_absolute() or not manifest.is_relative_to(source):
            raise ValueError(
                "Source records_path must stay inside the source directory"
            )
        source = manifest
    if source.suffix.lower() != ".jsonl" or not source.is_file():
        return
    count = 0
    with source.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            count += 1
            if count > 5:
                break
    if not 1 <= count <= 5:
        raise ValueError(
            "Local Dataset input requires 1-5 manifest rows before prepare. "
            "Pass a separate sample as input_path and remove any row limit "
            "from the shared prepare script."
        )


def run_pipeline_locally(
    options: PipelineOptions,
    *,
    files: LocalFiles,
    staging: StagingDirectory,
    runtime_dir: Path,
    run_id: UUID,
    train_uses_validation: bool = True,
    train_fields: Mapping[str, str] | None = None,
    source_fields: Mapping[str, str] | None = None,
    message_media: Literal["inline", "top_level"] = "inline",
) -> LocalDatasetRun:
    """Execute a bounded, frozen Dataset sample in the mounted sandbox."""
    result, _ = _run_pipeline_locally(
        options,
        files=files,
        staging=staging,
        runtime_dir=runtime_dir,
        run_id=run_id,
        train_uses_validation=train_uses_validation,
        train_fields=train_fields,
        source_fields=source_fields,
        message_media=message_media,
    )
    return result


def _run_pipeline_locally(
    options: PipelineOptions,
    *,
    files: LocalFiles,
    staging: StagingDirectory,
    runtime_dir: Path,
    run_id: UUID,
    train_uses_validation: bool,
    train_fields: Mapping[str, str] | None,
    source_fields: Mapping[str, str] | None,
    message_media: Literal["inline", "top_level"],
) -> tuple[LocalDatasetRun, dict[str, Any]]:
    if options.mode != "full" or not options.sft_export_script_path:
        raise ValueError("Local Dataset execution requires full mode and an exporter")
    if options.fixed_validation_path and not train_uses_validation:
        raise ValueError(
            "A Train run without validation must export the batch for training"
        )
    workspace = files.root.resolve(strict=True)
    if (
        StagingDirectory.mounted(staging.local) != staging
        or staging.local.name != str(run_id)
        or staging.local.resolve() != staging.local
        or not Path(WORKSPACE_ROOT).is_dir()
    ):
        raise ValueError("Local Dataset execution needs a fresh mounted run directory")
    if options.prepare_script_path:
        _check_local_sample_source(options.input_path, source_fields)
    staging.local.mkdir(parents=True)
    started = time.monotonic()
    _local_dataset_progress("recipe_preparation", started, staging.local)
    staged = prepare_pipeline(
        options,
        files=files,
        staging=staging,
        runtime_dir=runtime_dir,
        run_id=run_id,
        train_fields=train_fields,
        source_fields=source_fields,
        message_media=message_media,
        train_uses_validation=train_uses_validation,
    )
    graph = DslConverter().from_python(staged.dsl, name=staged.name)
    graph["id"] = str(run_id)
    _, config = dataflow_command_node(graph)
    recipe = read_prepared_dataset_recipe(config["command"])
    raw_recipe = (staging.local / "dataset-recipe.json").read_bytes()
    if recipe is None or recipe.model_dump(mode="json") != json.loads(raw_recipe):
        raise ValueError("Frozen Dataset recipe differs from the prepared workflow")

    inputs = _pipeline_prior(staging)
    environment = dict(os.environ)
    environment.pop("PYROMIND_DATAFLOW_PROFILES", None)
    environment.pop("DF_API_KEY", None)
    environment.pop("param", None)
    _local_dataset_progress("runtime_preparation", started, staging.local)
    python = _prepare_local_dataset_runtime(
        runtime_dir=runtime_dir,
        cwd=workspace,
        environment=environment,
        directory=staging.local,
    )
    profile = (
        llm_config_profile(
            dataflow_environment(inputs.model_profile),
            inputs.llm_config or LLMConfigOptions(),
        )
        if inputs.model_profile != "none"
        else {}
    )
    if recipe.uses_labeling_gateway:
        if not profile.get("DF_API_KEY"):
            raise ValueError("Local Dataset execution requires its model profile key")
        environment["param"] = yaml.safe_dump(
            {
                "source": (inputs.llm_config or LLMConfigOptions()).source,
                "endpoint": profile["DF_API_BASE_URL"],
                "model": profile["DF_MODEL_NAME"],
                "api_key": profile["DF_API_KEY"],
            }
        )
    _, command = compose_recipe(
        input_path=inputs.input_path,
        output_dir=staging.storage_path(),
        assets=recipe.assets,
        dataflow_command=_pipeline_command(
            options, staging, inputs, local_python=python
        ),
        llm_env=dataset_public_profile(profile),
        fixed_validation_path=recipe.fixed_validation_path,
        replay_of_task_id=recipe.replay_of_task_id,
        batch_label_source=recipe.batch_label_source,
        prepared_gateway=recipe.uses_labeling_gateway,
        llm_config_binding=inputs.model_profile != "none",
        local_python=python,
        require_batch_split=(
            train_uses_validation and recipe.fixed_validation_path is None
        ),
        train_fields=train_fields,
        source_fields=source_fields,
        message_media=recipe.message_media,
        train_uses_validation=recipe.train_uses_validation,
        allow_train_oversampling=recipe.allow_train_oversampling,
        runtime_setup=recipe.runtime_setup,
    )
    exporter = next(asset for asset in recipe.assets if asset.role == "export")
    probe = [
        python,
        str(runtime_dir / "verify_export_contract.py"),
        "--exporter",
        exporter.path,
        "--output-dir",
        str(staging.local),
    ]
    if recipe.fixed_validation_path:
        probe.extend(["--fixed-validation", recipe.fixed_validation_path])
    command += (
        "\ndataset_stage=export_contract\n"
        "printf '%s\\n' export_contract >> "
        + shlex.quote(str(staging.local / LOCAL_DATASET_STAGE_LOG))
        + "\n"
        + shlex.join(probe)
    )
    execution, last_stage = _run_local_dataset_command(
        command,
        cwd=workspace,
        environment=environment,
        directory=staging.local,
        started=started,
    )
    environment.pop("param", None)
    if execution.returncode != 0:
        raise _local_dataset_failure(
            execution, staging.local, train_fields or {}, last_stage
        )
    _verify_local_train_splits(
        staging.local, uses_validation=train_uses_validation, fields=train_fields or {}
    )
    staging.write(
        VERIFIED_DATASET_SAMPLE, dataset_recipe_fingerprint(recipe).encode("ascii")
    )
    counts = re.findall(
        r"^PYROMIND_DATASET_COUNTS source=[0-9]+ retained=[0-9]+ "
        r"train=[0-9]+ val=[0-9]+ unconsumed=[0-9]+$",
        execution.stderr,
        re.MULTILINE,
    )
    if counts:
        print(counts[-1], file=sys.stderr, flush=True)
    _local_dataset_progress("completed", started, staging.local, " exit=0")
    return {
        "output_dir": str(staging.local),
        "train_path": str(staging.local / "train_messages.jsonl"),
        "validation_path": (
            str(staging.local / "val_messages.jsonl") if train_uses_validation else None
        ),
        "recipe": recipe.model_dump(mode="json"),
        "workflow_path": str(staged.workflow_path),
    }, graph


def verify_pipeline_locally(
    options: PipelineOptions,
    *,
    files: LocalFiles,
    staging: StagingDirectory,
    runtime_dir: Path,
    run_id: UUID,
    train_uses_validation: bool = True,
    train_fields: Mapping[str, str] | None = None,
    source_fields: Mapping[str, str] | None = None,
    message_media: Literal["inline", "top_level"] = "inline",
) -> str:
    """Execute a Dataset replay and publish its proof for consolidation."""
    if (
        options.mode != "full"
        or not options.replay_of_task_id
        or not options.sft_export_script_path
    ):
        raise ValueError(
            "Local Dataset verification requires an original task and exporter"
        )
    result, graph = _run_pipeline_locally(
        options,
        files=files,
        staging=staging,
        runtime_dir=runtime_dir,
        run_id=run_id,
        train_uses_validation=train_uses_validation,
        train_fields=train_fields,
        source_fields=source_fields,
        message_media=message_media,
    )
    recipe = result["recipe"]
    builder = dataflow_llm_config(graph)
    if builder is not None and builder.get("source") == "Custom":
        builder.pop("api_key", None)
    temporary = staging.write(
        ".local-replay.json.tmp",
        json.dumps(
            {
                "schema_version": 1,
                "run_id": str(run_id),
                "recipe": recipe,
                "workflow": graph,
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode(),
    )
    receipt = staging.local / "local-replay.json"
    temporary.replace(receipt)
    return str(receipt)


def prepare_edp_render(
    options: RenderOptions,
    *,
    files: LocalFiles,
    staging: StagingDirectory,
    runtime_dir: Path,
    run_id: UUID,
    source_schema: Any = None,
) -> StagedWorkflow:
    """Freeze a render template and preserve the existing column preflight."""
    template = files.resolve(options.template_path)[0]
    document = json.loads(template.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("Render template must be a JSON object")
    if source_schema is not None:
        errors = _check_column_refs(
            source_schema, _collect_column_refs(document.get("fields") or {})
        )
        if errors:
            raise ValueError("Render template preflight failed: " + "; ".join(errors))
    staging.write(
        "render-inputs.json",
        json.dumps(
            {
                "run_id": str(run_id),
                "data_source": to_storage_api_path(options.data_source),
                "shard_size": options.shard_size,
                "limit": options.limit,
            },
            sort_keys=True,
        ).encode(),
    )
    staging.freeze(template, RENDER_TEMPLATE_FILENAME)
    staging.freeze(runtime_dir / RENDER_FILENAME)
    staging.freeze(runtime_dir / "pod_runtime" / RENDER_REQUIREMENTS)
    command = build_render_command(
        output_dir=staging.storage_path(),
        data_source=to_storage_api_path(options.data_source),
        shard_size=options.shard_size,
        limit=options.limit,
    )
    return staging.stage_command(
        f"agent-edp-render-{run_id.hex[:8]}",
        command=command,
        cpu=options.cpu,
        memory=options.memory,
    )


def prepare_edp_aggregate(
    options: AggregateOptions,
    *,
    staging: StagingDirectory,
    runtime_dir: Path,
    run_id: UUID,
) -> StagedWorkflow:
    """Freeze aggregation code; finished-shard selection remains caller-owned."""
    if to_storage_api_path(options.out_dir) != staging.storage_path():
        raise ValueError("Aggregate out_dir must match its staging Storage directory")
    for name in (AGGREGATE_FILENAME, SLIME_CONVERTER_FILENAME, SFT_CONVERTER_FILENAME):
        staging.freeze(runtime_dir / name)
    command = build_aggregate_command(
        out_dir=staging.storage_path(),
        run_dirs=[to_storage_api_path(path) for path in options.run_dirs],
        protocol=options.protocol,
        min_reward=options.min_reward,
        system_prompt=options.system_prompt,
        limit=options.limit,
    )
    return staging.stage_command(
        f"agent-edp-aggregate-{run_id.hex[:8]}",
        command=command,
        cpu=options.cpu,
        memory=options.memory,
    )
