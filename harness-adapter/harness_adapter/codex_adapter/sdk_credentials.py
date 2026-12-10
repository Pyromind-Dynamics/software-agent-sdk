from __future__ import annotations

from copy import deepcopy

from pydantic import BaseModel, JsonValue, SecretStr, field_validator

from pyromind_common.sdk.utils.pydantic_secrets import validate_secret
from pyromind_common.tools.utils.training_source import WANDB_BUILDER_NODE_TYPE
from pyromind_runtime.domain.content import JsonObject


WANDB_CREDENTIAL_REFERENCE = "WANDB_API_KEY"


class _Default(BaseModel):
    default: SecretStr | None = None

    _validate_default = field_validator("default", mode="before")(validate_secret)


class _Inputs(BaseModel):
    required: dict[str, tuple[JsonValue, _Default]]


class _Node(BaseModel):
    name: str
    input: _Inputs


class _Nodes(BaseModel):
    nodes: list[_Node]


class _Metadata(BaseModel):
    data: _Nodes


def _wandb_configs(payload: JsonObject) -> list[JsonObject]:
    workflow = payload.get("workflow")
    if not isinstance(workflow, dict):
        return []
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        return []
    configs = []
    for node in nodes:
        if not isinstance(node, dict) or not isinstance(data := node.get("data"), dict):
            continue
        if data.get("nodeType") == "WandbConfigBuilderNode":
            raise PermissionError("Use PyroMindWandbConfigBuilderNode")
        if data.get("nodeType") != WANDB_BUILDER_NODE_TYPE:
            continue
        config = data.get("config")
        if (
            not isinstance(config, dict)
            or config.get("wandb_api_key") != WANDB_CREDENTIAL_REFERENCE
        ):
            raise PermissionError("W&B credentials require the WANDB_API_KEY reference")
        configs.append(config)
    return configs


def requires_wandb_credential(payload: JsonObject) -> bool:
    return bool(_wandb_configs(payload))


def platform_wandb_credential(metadata: JsonObject) -> SecretStr:
    nodes = _Metadata.model_validate(metadata).data.nodes
    for node in nodes:
        if node.name != WANDB_BUILDER_NODE_TYPE:
            continue
        secret = node.input.required["wandb_api_key"][1].default
        if secret is not None:
            return secret
    raise ValueError("The platform W&B credential is unavailable")


def bind_wandb_credential(payload: JsonObject, secret: SecretStr) -> JsonObject:
    result = deepcopy(payload)
    for config in _wandb_configs(result):
        config["wandb_api_key"] = secret.get_secret_value()
    return result
