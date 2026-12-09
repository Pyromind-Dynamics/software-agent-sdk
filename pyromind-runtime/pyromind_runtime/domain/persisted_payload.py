"""Reject request credentials at durable execution boundaries."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlsplit


_CREDENTIAL_KEYS = frozenset(
    {
        "cookie",
        "setcookie",
        "authorization",
        "proxyauthorization",
        "accesstoken",
        "refreshtoken",
        "authtoken",
        "apikey",
        "password",
        "xamzsignature",
        "xamzcredential",
        "xgoogsignature",
        "signature",
    }
)


def _public_key_schema(value: object, *, dynamic_enum: bool) -> bool:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or value[0] != "STRING"
        or not isinstance(value[1], dict)
    ):
        return False
    options = value[1]
    return (
        options.keys() == {"default", "enum", "skip_enum"}
        and options["default"] == "Auto-fill"
        and options["skip_enum"] is True
        and (
            options["enum"] == ["Auto-fill"]
            or (dynamic_enum and options["enum"] == "{{api_key_select}}")
        )
    )


def without_platform_key_references(value: dict) -> dict:
    node_type = value.get("nodeType")
    if node_type not in {"LLMConfigBuilderNode", "PyroMindWandbConfigBuilderNode"}:
        return value
    llm = node_type == "LLMConfigBuilderNode"
    key_name = "api_key" if llm else "wandb_api_key"
    result = value
    config = value.get("config")
    if (
        isinstance(config, dict)
        and (not llm or config.get("source") == "TokenPlan")
        and config.get(key_name) == "Auto-fill"
    ):
        result = {
            **result,
            "config": {key: item for key, item in config.items() if key != key_name},
        }
    definition = value.get("nodeDefinition")
    if not isinstance(definition, dict) or not isinstance(
        inputs := definition.get("input"), dict
    ):
        return result
    required = inputs.get("required")
    if isinstance(required, dict) and _public_key_schema(
        required.get(key_name), dynamic_enum=llm
    ):
        result = {
            **result,
            "nodeDefinition": {
                **definition,
                "input": {
                    **inputs,
                    "required": {
                        key: item for key, item in required.items() if key != key_name
                    },
                },
            },
        }
    return result


def validate_persisted_payload(value: object, *, path: str | None = None) -> None:
    if isinstance(value, dict):
        value = without_platform_key_references(value)
        for key, item in value.items():
            child = None if path is None else f"{path}.{key}" if path else str(key)
            normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
            if normalized in _CREDENTIAL_KEYS:
                location = f" at {child}" if child else ""
                raise ValueError(f"request credentials cannot be persisted{location}")
            validate_persisted_payload(item, path=child)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            validate_persisted_payload(
                item, path=None if path is None else f"{path}[{index}]"
            )
    elif isinstance(value, str) and "://" in value:
        url = urlsplit(value)
        location = f" at {path}" if path else ""
        if url.username or url.password:
            raise ValueError(f"credential-bearing URLs cannot be persisted{location}")
        for key, _ in parse_qsl(url.query):
            if re.sub(r"[^a-z0-9]", "", key.lower()) in _CREDENTIAL_KEYS:
                raise ValueError(f"signed URLs cannot be persisted{location}")
