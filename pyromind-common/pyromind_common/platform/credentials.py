"""Bind execution environment values immediately before a Studio request."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from pyromind_common.platform.llm_config import dataflow_llm_config
from pyromind_common.platform.recipe import (
    RecipeReceipt,
    dataset_gateway_exports,
    dataset_public_profile,
    read_prepared_dataset_recipe,
)


_ENVIRONMENT_NAMES = frozenset(
    {
        "PYROMIND_API_KEY",
        "PYROMIND_BASE_URL",
        "LLM_BASE_URL",
        "LLM_AUTH_TOKEN",
        "LLM_MODEL",
        "DF_API_KEY",
        "DF_API_URL",
        "DF_API_BASE_URL",
        "DF_MODEL_NAME",
    }
)
_BINDING = re.compile(
    r"\{\{pyromind\.runtime:(environment|text|vision):([A-Z_,]+)(?::([a-f0-9]{64}))?\}\}"
)

_DATASET_KEY = re.compile(r"\{\{pyromind\.dataset-key:(text|vision):([a-f0-9]{64})\}\}")
WORB_API_KEY_ENV = "WANDB_API_KEY"
_WORB_KEY_REFERENCES = frozenset(
    {WORB_API_KEY_ENV, "$WANDB_API_KEY", "${WANDB_API_KEY}"}
)
_WORB_API_KEY = r"(?:wandb_[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{40})"
_WORB_ASSIGNMENT = re.compile(
    rf"\b{WORB_API_KEY_ENV}[ \t]*(?:[=:：]|[,，][ \t]*(?:直接)?填写)"
    rf"[ \t]*[\"']?({_WORB_API_KEY})(?![A-Za-z0-9_-])"
)

_URL_QUERY = re.compile(r"(https?://[^\s\"'<>?]+)\?[^\s\"'<>]+", re.IGNORECASE)
_URL_CREDENTIAL = re.compile(r"([a-z][\w+.-]*://)[^\s/'\"@]+@", re.IGNORECASE)
_AUTH_HEADER = re.compile(r"(\b(?:authorization|cookie)[\"']?\s*[:=]\s*).*", re.I)
_CREDENTIAL = re.compile(
    r"(\b[\w.-]*(?:api[_-]?key|access[_-]?key|secret(?:[_-]?key)?|password|"
    r"token)[\"']?\s*[:=]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;]+)",
    re.IGNORECASE,
)
_KNOWN_TOKEN = re.compile(
    r"\b(?:Bearer\s+[\w.+/=-]+|wandb_[\w-]{20,}|"
    r"sk-[\w-]{16,}|eyJ[\w-]+\.[\w-]+\.[\w-]+|[0-9a-fA-F]{40})\b",
    re.IGNORECASE,
)


def redact_failure_text(text: str, secrets: Iterable[str | None] = ()) -> str:
    for value in secrets:
        if value:
            text = text.replace(value, "[redacted]")
    text = _URL_QUERY.sub(r"\1?[redacted]", text)
    text = _URL_CREDENTIAL.sub(r"\1[redacted]@", text)
    text = _AUTH_HEADER.sub(r"\1[redacted]", text)
    text = _CREDENTIAL.sub(r"\1[redacted]", text)
    return _KNOWN_TOKEN.sub("[redacted]", text)


def is_dataset_key_parameter(value: str) -> bool:
    return _DATASET_KEY.fullmatch(value) is not None


def supplied_worb_key(text: str) -> str | None:
    """Read an explicit WORB credential assignment from a user message."""
    match = _WORB_ASSIGNMENT.search(text)
    return match[1] if match else None


def dataset_key_parameter(
    profile: Literal["text", "vision"], values: Mapping[str, str]
) -> str:
    public = dataset_public_profile(values)
    return (
        "{{pyromind.dataset-key:"
        + profile
        + ":"
        + _public_model_fingerprint(public)
        + "}}"
    )


def _public_model_fingerprint(values: Mapping[str, str]) -> str:
    public = {name: value for name, value in values.items() if name != "DF_API_KEY"}
    return hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()


def dataflow_environment(
    profile: Literal["text", "vision"],
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    environment = os.environ if environ is None else environ
    try:
        profiles = json.loads(environment.get("PYROMIND_DATAFLOW_PROFILES", "{}"))
        values = profiles[profile]
        if not isinstance(values, dict) or not all(
            name in _ENVIRONMENT_NAMES and isinstance(value, str) and "\0" not in value
            for name, value in values.items()
        ):
            raise ValueError
        if not all(values.get(name) for name in ("DF_API_URL", "DF_MODEL_NAME")):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            f"The terminal has no usable {profile} model profile"
        ) from None
    return values


def frozen_judge_profile(
    manifest_path: Path, manifest_sha256: str
) -> Literal["vision", "text"] | None:
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != manifest_sha256:
        raise ValueError("Frozen Reward manifest changed before staging")
    manifest = json.loads(manifest_bytes)
    if manifest["judge_kind"] == "code":
        return None
    calibration = json.loads(manifest_path.with_name("calibration.json").read_bytes())
    config = calibration[0] if calibration else {}
    model = config.get("judge_model")
    requested = config.get("judge_profile")
    if not model and not requested:
        return None
    profiles: tuple[Literal["vision", "text"], ...] = ("vision", "text")
    for name in profiles:
        if requested and name != requested:
            continue
        try:
            values = dataflow_environment(name)
        except ValueError:
            continue
        if (
            not model
            or values["DF_MODEL_NAME"].rsplit("/", 1)[-1] == model.rsplit("/", 1)[-1]
        ):
            return name
    if requested or "DF_MODEL_NAME" in manifest.get("requirements", ""):
        raise ValueError("No configured worker profile matches the frozen Judge")
    return None


def runtime_environment_prefix(
    names: Sequence[str], *, profile: Literal["text", "vision"] | None = None
) -> str:
    selected = tuple(dict.fromkeys(names))
    if not selected or any(name not in _ENVIRONMENT_NAMES for name in selected):
        raise ValueError("Unsupported worker environment names")
    fingerprint = (
        ":" + _public_model_fingerprint(dataflow_environment(profile))
        if profile is not None
        else ""
    )
    return (
        "{{pyromind.runtime:"
        + (profile or "environment")
        + ":"
        + ",".join(selected)
        + fingerprint
        + "}}"
    )


def matches_bound_profile_command(declared: str, accepted: str) -> bool:
    """Verify the canonical transport expansion without retaining any credentials."""
    match = _BINDING.match(declared)
    if not match or match[1] not in {"text", "vision"} or not match[3]:
        return False
    command = declared[match.end() :]
    if not command or command[0] not in " \t\r\n":
        return False
    prefix = "true && unset DF_API_KEY DF_API_URL DF_API_BASE_URL DF_MODEL_NAME && "
    suffix = " &&" + command
    if not accepted.startswith(prefix) or not accepted.endswith(suffix):
        return False
    assignments = accepted[len(prefix) : -len(suffix)]
    try:
        tokens = shlex.split(assignments)
    except ValueError:
        return False
    # Re-render with the submission binder. Equality also checks shell quoting,
    # command boundaries, the public model fingerprint and the allowed names.
    values = dict(token.split("=", 1) for token in tokens if "=" in token)
    graph = {"nodes": [{"data": {"config": {"command": declared}}}]}
    try:
        prepared = materialize_runtime_environment(
            graph, {"PYROMIND_DATAFLOW_PROFILES": json.dumps({match[1]: values})}
        )
    except ValueError:
        return False
    return prepared["nodes"][0]["data"]["config"]["command"] == accepted


def _bind_dataset_key(
    param: str, recipe: RecipeReceipt, environment: Mapping[str, str]
) -> str:
    match = _DATASET_KEY.fullmatch(param)
    if not match or not recipe.uses_labeling_gateway:
        raise ValueError("Invalid Dataset gateway credential binding")
    profile: Literal["text", "vision"] = "text" if match[1] == "text" else "vision"
    values = dataflow_environment(profile, environment)
    if dataset_key_parameter(profile, values) != param:
        raise ValueError("Model configuration changed after workflow preparation")
    prefix = "\n".join(
        [
            *dataset_gateway_exports(dataset_public_profile(values)),
            'export DF_API_KEY="$param"',
            "unset param",
            "set -eu",
            "",
        ]
    )
    if not recipe.command_template.startswith(
        prefix.replace("{", "{{").replace("}", "}}")
    ):
        raise ValueError("Dataset recipe does not match the selected model profile")
    if not values.get("DF_API_KEY"):
        raise ValueError("Required Dataset gateway credential is unavailable")
    return values["DF_API_KEY"]


def materialize_runtime_environment(
    workflow: dict[str, Any], environ: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Copy the validated graph and bind its declared runtime credentials.

    The returned graph is a transport payload, not a persistable artifact.
    Studio receives the same command environment as the existing workers.
    """
    environment = os.environ if environ is None else environ

    def bind(match: re.Match[str]) -> str:
        profile = match[1]
        if profile == "text":
            values = dataflow_environment("text", environment)
        elif profile == "vision":
            values = dataflow_environment("vision", environment)
        else:
            values = environment
        if match[3] and _public_model_fingerprint(values) != match[3]:
            raise ValueError("Model configuration changed after workflow preparation")
        names = match[2].split(",")
        if any(name not in _ENVIRONMENT_NAMES for name in names):
            raise ValueError("Unsupported worker environment names")
        if any(not values.get(name) or "\0" in values[name] for name in names):
            raise ValueError("Required worker environment is unavailable")
        reset = (
            "unset DF_API_KEY DF_API_URL DF_API_BASE_URL DF_MODEL_NAME && "
            if profile in {"text", "vision"}
            else ""
        )
        return (
            "true && "
            + reset
            + " && ".join(
                f"export {name}={shlex.quote(values[name])}" for name in names
            )
            + " &&"
        )

    prepared = deepcopy(workflow)
    for node in prepared.get("nodes", []):
        data = node.get("data", {})
        config = data.get("config", {})
        if data.get("nodeType") == "LLMConfigBuilderNode":
            reference = config.get("api_key")
            match = (
                _DATASET_KEY.fullmatch(reference)
                if isinstance(reference, str)
                else None
            )
            if config.get("source") == "Custom" and match:
                profile = "vision" if match[1] == "vision" else "text"
                values = dataflow_environment(profile, environment)
                if dataset_key_parameter(profile, values) != reference:
                    raise ValueError(
                        "Model configuration changed after workflow preparation"
                    )
                if not values.get("DF_API_KEY"):
                    raise ValueError("Required Custom LLM credential is unavailable")
                config["api_key"] = values["DF_API_KEY"]
        if data.get("nodeType") == "PyroMindWandbConfigBuilderNode":
            key = config.get("wandb_api_key")
            if isinstance(key, str) and key in _WORB_KEY_REFERENCES:
                value = environment.get(WORB_API_KEY_ENV, "")
                if not re.fullmatch(_WORB_API_KEY, value):
                    raise ValueError(
                        "The approved Train turn has no valid WORB API key"
                    )
                config["wandb_api_key"] = value
        command = config.get("command")
        if not isinstance(command, str):
            continue
        param = config.get("param")
        recipe = read_prepared_dataset_recipe(command)
        if recipe is not None:
            builder = dataflow_llm_config(prepared)
            if builder is not None:
                if param not in ("", None):
                    raise ValueError("LLM Config Builder must supply CPU.param")
            elif recipe.uses_labeling_gateway:
                if not isinstance(param, str):
                    raise ValueError("Missing Dataset gateway credential binding")
                config["param"] = _bind_dataset_key(param, recipe, environment)
            elif param not in ("", None):
                raise ValueError("Unexpected Dataset gateway parameter")
            continue
        if isinstance(param, str) and param.startswith("{{pyromind.dataset-key:"):
            raise ValueError("Dataset credential binding requires a prepared recipe")
        config["command"] = _BINDING.sub(bind, command)
        if "{{pyromind.runtime:" in config["command"]:
            raise ValueError("Invalid worker environment declaration")
    return prepared
