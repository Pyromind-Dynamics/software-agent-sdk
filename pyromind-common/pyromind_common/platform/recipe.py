"""Frozen positional Dataset recipe assembly, independent of product persistence."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from string import Formatter
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from pyromind_common.platform.llm_config import LLM_CONFIG_RUNNER
from pyromind_common.platform.paths import to_agent_storage_path
from pyromind_common.platform.scene_options import BatchLabelSource


DATASET_COMMAND_TEMPLATE_MAX_LENGTH = 64 * 1024


class RecipeAsset(BaseModel):
    role: Literal["prepare", "pipeline", "export", "support_file", "verifier"]
    path: str
    sha256: str


class RecipeReceipt(BaseModel):
    schema_version: Literal[1] = 1
    source_path: str
    output_directory: str
    command_template: str = Field(
        min_length=1, max_length=DATASET_COMMAND_TEMPLATE_MAX_LENGTH
    )
    assets: tuple[RecipeAsset, ...]
    batch_label_source: BatchLabelSource | None = None
    fixed_validation_path: str | None = None
    replay_of_task_id: str | None = None
    uses_labeling_gateway: bool
    train_uses_validation: bool = Field(default=True, exclude_if=lambda value: value)
    allow_train_oversampling: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    source_fields: dict[str, str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    train_fields: dict[str, str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    message_media: Literal["inline", "top_level"] = Field(
        default="inline", exclude_if=lambda value: value == "inline"
    )
    runtime_setup: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


RECIPE_INPUT = "/__pyromind_recipe_input__"


RECIPE_OUTPUT = "/__pyromind_recipe_output__"


LOCAL_DATASET_STAGE_LOG = "local-stages.log"
VERIFIED_DATASET_SAMPLE = "dataset-sample-verified.sha256"


def dataset_submission_filename(project_attempt: str) -> str:
    digest = hashlib.sha256(project_attempt.encode()).hexdigest()
    return f"dataset-{digest}.json"


def dataset_recipe_fingerprint(receipt: RecipeReceipt) -> str:
    """Identify the pipeline and reader contract across separate input/output runs."""
    template = receipt.command_template
    output_suffix = receipt.output_directory.removeprefix("/workspace")
    for mount in ("/workspace", "/target-workspace"):
        template = template.replace(f"{mount}{output_suffix}/", "$recipe_output/")
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


_RECIPE_COMMENT = "# pyromind-dataset-recipe-v1 "
_GATEWAY_EXPORT = 'export DF_API_KEY="$param"'
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"\b(?:DF_API_KEY|PYROMIND_API_KEY|PYROMIND_AUTH_TOKEN|LLM_AUTH_TOKEN|WANDB_API_KEY)\s*="
)
_REPLAY_LIMIT = (
    "awk 'NF { ++n } END { if (n < 1 || n > 5) { "
    'printf "Replay requires 1-5 manifest rows (got %d); '
    'sample the prepared manifest before processing\\n", n > "/dev/stderr"; '
    "exit 1 } }' "
    '"$recipe_input"'
)
_LEGACY_REPLAY_LIMIT = (
    "awk 'NF && ++n > 5 { exit 1 } END { if (!n) exit 1 }' "
    '"$recipe_input"'
    ' || { echo "Replay requires 1-5 manifest rows" >&2; exit 1; }'
)
_REPLAY_SPLIT_MINIMUM = (
    "awk 'NF { ++n } END { if (n < 2) exit 1 }' "
    '"$recipe_input"'
    ' || { echo "Replay needs at least 2 rows for the train/validation split"'
    " >&2; exit 1; }"
)


def dataset_public_profile(values: Mapping[str, str]) -> dict[str, str]:
    return {
        name: values[name]
        for name in ("DF_API_URL", "DF_API_BASE_URL", "DF_MODEL_NAME")
        if values.get(name)
    }


def dataset_gateway_exports(public_profile: Mapping[str, str]) -> list[str]:
    return [
        "unset DF_API_KEY DF_API_URL DF_API_BASE_URL DF_MODEL_NAME",
        *(
            f"export {name}={shlex.quote(value)}"
            for name, value in public_profile.items()
        ),
    ]


def _development_command(
    receipt: RecipeReceipt,
    *,
    local_sample: bool = False,
    require_batch_split: bool = False,
) -> str:
    fields = []
    for _, field, spec, conversion in Formatter().parse(receipt.command_template):
        if field is None:
            continue
        if field not in {"source_batch", "output_uri"} or spec or conversion:
            raise ValueError("Invalid Dataset recipe template field")
        fields.append(field)
    if set(fields) != {"source_batch", "output_uri"}:
        raise ValueError("Missing Dataset recipe inputs")
    command = receipt.command_template.format(
        source_batch=shlex.quote(receipt.source_path),
        output_uri=shlex.quote(receipt.output_directory),
    )
    if local_sample or receipt.replay_of_task_id:
        # A development replay checks up to five rows before DataFlow calls the model.
        before, pipeline_start, rest = command.partition("\n(\n")
        if not pipeline_start:
            raise ValueError("Replay recipe has no pipeline step")
        checks = [_REPLAY_LIMIT]
        if require_batch_split:
            checks.append(_REPLAY_SPLIT_MINIMUM)
        return before + "\n" + "\n".join(checks) + pipeline_start + rest
    return command


def matches_dataset_command(
    command: str, expected: str, receipt: RecipeReceipt
) -> bool:
    """Accept the exact row-limit guard embedded in older frozen SDK replays."""
    if command == expected:
        return True
    if not receipt.replay_of_task_id:
        return False
    before, pipeline, rest = expected.partition("\n(\n")
    guard = "\n" + _REPLAY_LIMIT
    if not pipeline or not before.endswith(guard):
        return False
    legacy = before.removesuffix(guard) + "\n" + _LEGACY_REPLAY_LIMIT
    return command == legacy + pipeline + rest


def read_prepared_dataset_recipe(command: str) -> RecipeReceipt | None:
    if not command.startswith(_RECIPE_COMMENT):
        return None
    header, newline, body = command.partition("\n")
    metadata = header.removeprefix(_RECIPE_COMMENT)
    try:
        receipt = RecipeReceipt.model_validate_json(metadata)
        rendered = _development_command(receipt)
    except (AttributeError, IndexError, KeyError, ValueError) as exc:
        if isinstance(exc, ValidationError) and any(
            error["loc"] == ("command_template",) and error["type"] == "string_too_long"
            for error in exc.errors(include_input=False)
        ):
            raise ValueError(
                "Dataset command template exceeds "
                f"{DATASET_COMMAND_TEMPLATE_MAX_LENGTH} characters. "
                "Move embedded scripts into recipe assets."
            ) from None
        raise ValueError("Invalid SDK Dataset recipe declaration") from None
    if (
        not newline
        or metadata != receipt.model_dump_json()
        or not matches_dataset_command(body, rendered, receipt)
    ):
        raise ValueError("Dataset command does not match its declared recipe")
    allowed = _GATEWAY_EXPORT + "\n"
    builder_binding = shlex.quote(LLM_CONFIG_RUNNER) in rendered
    if rendered.count(allowed) != int(
        receipt.uses_labeling_gateway and not builder_binding
    ) or _CREDENTIAL_ASSIGNMENT.search(rendered.replace(allowed, "")):
        raise ValueError("Dataset recipes can only refer to the worker credential")
    return receipt


def recipe_asset(
    role: Literal["prepare", "pipeline", "export", "support_file", "verifier"],
    local: Path,
    asset_root: str,
) -> RecipeAsset:
    with local.open("rb") as source:
        digest = hashlib.sha256(source.read()).hexdigest()
    filename = "support.json" if role == "support_file" else f"{role}.py"
    return RecipeAsset(
        role=role,
        path=to_agent_storage_path(str(PurePosixPath(asset_root, digest, filename))),
        sha256=digest,
    )


def compose_recipe(
    *,
    input_path: str,
    output_dir: str,
    assets: tuple[RecipeAsset, ...],
    dataflow_command: str,
    llm_env: dict[str, str],
    fixed_validation_path: str | None,
    replay_of_task_id: str | None,
    batch_label_source: BatchLabelSource | None = None,
    development_environment: str | None = None,
    prepared_gateway: bool | None = None,
    local_python: str | None = None,
    require_batch_split: bool = False,
    train_fields: Mapping[str, str] | None = None,
    source_fields: Mapping[str, str] | None = None,
    message_media: Literal["inline", "top_level"] = "inline",
    train_uses_validation: bool = True,
    allow_train_oversampling: bool = False,
    runtime_setup: str | None = None,
    verify_prepared_manifest: bool = True,
    llm_config_binding: bool = False,
) -> tuple[RecipeReceipt, str]:
    if fixed_validation_path and not train_uses_validation:
        raise ValueError("A Train run without validation cannot bind fixed validation")
    source_path = to_agent_storage_path(input_path)
    output_directory = to_agent_storage_path(output_dir)
    key = llm_env.get("DF_API_KEY")
    gateway = bool(key) if prepared_gateway is None else prepared_gateway
    public_profile = dataset_public_profile(llm_env)
    if gateway and not all(
        public_profile.get(k) for k in ("DF_API_URL", "DF_MODEL_NAME")
    ):
        raise ValueError("Dataset replay needs a stable DataFlow endpoint and model")
    if any(
        "?" in url or "@" in url
        for name, url in public_profile.items()
        if "URL" in name
    ):
        raise ValueError(
            "Dataset replay requires an endpoint without embedded credentials"
        )
    prefix = [
        f"export {name}={shlex.quote(value)}" for name, value in public_profile.items()
    ]
    if prepared_gateway is not None and public_profile:
        prefix = dataset_gateway_exports(public_profile)
    if gateway and not llm_config_binding:
        prefix += [_GATEWAY_EXPORT, "unset param"]

    paths = {}
    checks = {}
    storage_mount = "/workspace" if local_python is not None else "/target-workspace"
    runtime_python = shlex.quote(local_python or "/tmp/df-venv/bin/python")
    prepare_python = (
        runtime_python if local_python is not None or runtime_setup else "python3"
    )
    body = [
        "dataset_stage=asset_verification",
        'trap \'dataset_exit=$?; if [ "$dataset_exit" -ne 0 ]; then '
        'printf "\\nPYROMIND_DATASET_FAILURE stage=%s exit=%s\\n" '
        '"$dataset_stage" "$dataset_exit" >&2; fi\' 0',
        f"recipe_mount={storage_mount}",
    ]
    if local_python is None:
        # Use the public Storage path in recipe scripts when both mounts show
        # the same directory. Cross-user executions still need the target mount.
        body.append(
            'if [ /workspace -ef "$recipe_mount" ]; then recipe_mount=/workspace; fi'
        )
    body += [
        'recipe_source="$recipe_mount${source_path#/workspace}"',
        'recipe_output="$recipe_mount${output_path#/workspace}"',
        'mkdir -p "$recipe_output"',
    ]
    local_stage_signal = (
        "printf '%s\\n' "
        f'"$dataset_stage" >> "$recipe_output/{LOCAL_DATASET_STAGE_LOG}"'
        if local_python is not None
        else ""
    )
    if local_stage_signal:
        body.append(local_stage_signal)
    for asset in assets:
        mounted = storage_mount + asset.path.removeprefix("/workspace")
        path = shlex.quote(mounted)
        paths[asset.role] = path
        checks[asset.role] = f'test "$(sha256sum {path} | cut -c1-64)" = {asset.sha256}'
        body.append(checks[asset.role])
    body.append(f'cp {paths["pipeline"]} "$recipe_output/pipeline.py"')
    if "support_file" in paths:
        body.append(f'cp {paths["support_file"]} "$recipe_output/job-spec.json"')

    def stage(name: str, command: str) -> str:
        if local_stage_signal:
            return f"dataset_stage={name}\n{local_stage_signal}\n{command}"
        return f"dataset_stage={name}\n{command}"

    if runtime_setup and local_python is None:
        body.append(stage("runtime_preparation", runtime_setup))
    if "prepare" in paths:
        body += [
            'recipe_input="$recipe_output/manifest.jsonl"',
            stage(
                "input_preparation",
                f'{prepare_python} {paths["prepare"]} "$recipe_source" "$recipe_input"',
            ),
        ]
    else:
        body.append('recipe_input="$recipe_source"')
    pipeline = dataflow_command.replace(
        f"{storage_mount}{RECIPE_OUTPUT}", '"$recipe_output"'
    ).replace(f"{storage_mount}{RECIPE_INPUT}", '"$recipe_input"')
    pipeline_step = f"(\n{pipeline}\n)"
    body.append(stage("processing", pipeline_step))
    fixed = ""
    if fixed_validation_path:
        fixed = '"$recipe_mount"' + shlex.quote(
            fixed_validation_path.removeprefix("/workspace")
        )
    body.append(
        stage(
            "export",
            f"{runtime_python} {paths['export']} "
            '"$recipe_output/processed.jsonl" "$recipe_output"'
            + (f" {fixed}" if fixed else ""),
        )
    )
    body.append(stage("verification", checks["verifier"]))
    body.append(
        f"{runtime_python} {paths['verifier']} "
        '--source-batch "$recipe_source" '
        '--output-dir "$recipe_output"'
        + (
            ' --prepared-manifest "$recipe_input"'
            if "prepare" in paths and verify_prepared_manifest
            else ""
        )
        + (f" --fixed-validation {fixed}" if fixed else "")
        + ("" if train_uses_validation else " --train-only")
        + (" --allow-train-oversampling" if allow_train_oversampling else "")
        + (" --message-media top_level" if message_media == "top_level" else "")
        + (
            " --source-fields "
            + shlex.quote(json.dumps(dict(source_fields), sort_keys=True))
            if source_fields is not None
            else ""
        )
        + (
            " --train-fields "
            + shlex.quote(json.dumps(dict(train_fields), sort_keys=True))
            if train_fields
            else ""
        )
    )

    def escape(text: str) -> str:
        return text.replace("{", "{{").replace("}", "}}")

    template = (
        escape("\n".join([*prefix, "set -eu"]))
        + "\nsource_path={source_batch}\n"
        + "output_path={output_uri}\n"
        + escape("\n".join(body))
    )
    receipt = RecipeReceipt(
        source_path=source_path,
        output_directory=output_directory,
        command_template=template,
        batch_label_source=batch_label_source,
        assets=assets,
        fixed_validation_path=fixed_validation_path,
        uses_labeling_gateway=gateway,
        replay_of_task_id=replay_of_task_id,
        train_uses_validation=train_uses_validation,
        allow_train_oversampling=allow_train_oversampling,
        train_fields=dict(train_fields) if train_fields else None,
        source_fields=dict(source_fields) if source_fields is not None else None,
        message_media=message_media,
        runtime_setup=runtime_setup,
    )
    development = _development_command(
        receipt,
        local_sample=local_python is not None,
        require_batch_split=require_batch_split,
    )
    if prepared_gateway is not None:
        return receipt, _RECIPE_COMMENT + receipt.model_dump_json() + "\n" + development
    if key:
        development = development.replace(
            'export DF_API_KEY="$param"',
            development_environment
            if development_environment is not None
            else f"export DF_API_KEY={shlex.quote(key)}",
            1,
        )
    elif development_environment is not None:
        development = development_environment + "\n" + development
    return receipt, development
