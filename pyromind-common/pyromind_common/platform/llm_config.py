"""LLM configuration passed from a platform Builder to its CPU consumer."""

from __future__ import annotations

import shlex
from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field


class LLMConfigOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["TokenPlan", "Custom"] = "TokenPlan"
    endpoint: str | None = Field(default=None, min_length=1)
    model: str | None = Field(default=None, min_length=1)


def llm_config_profile(
    values: Mapping[str, str], options: LLMConfigOptions
) -> dict[str, str]:
    profile = dict(values)
    endpoint = (
        options.endpoint
        or profile.get("DF_API_BASE_URL")
        or profile["DF_API_URL"].removesuffix("/chat/completions")
    ).rstrip("/")
    model = options.model or profile["DF_MODEL_NAME"]
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or any(c in endpoint + model for c in "'\r\n\0")
    ):
        raise ValueError("LLM Config Builder requires a public endpoint and model")
    profile.update(
        DF_API_BASE_URL=endpoint,
        DF_API_URL=endpoint + "/chat/completions",
        DF_MODEL_NAME=model,
    )
    return profile


LLM_CONFIG_RUNNER = """import os
import runpy
import sys
import yaml

try:
    config = yaml.safe_load(os.environ.pop('param', ''))
except yaml.YAMLError:
    raise SystemExit('Invalid LLM Config Builder output') from None
if not isinstance(config, dict) or any(
    not isinstance(config.get(name), str) or not config[name].strip()
    for name in ('endpoint', 'model', 'api_key')
):
    raise SystemExit('LLM Config Builder output requires endpoint, model and api_key')
if config['api_key'] in ('Auto-fill', 'DF_API_KEY'):
    raise SystemExit('LLM Config Builder did not resolve the API key')
endpoint = config['endpoint'].rstrip('/')
os.environ.update({
    'DF_API_KEY': config['api_key'], 'DF_API_BASE_URL': endpoint,
    'DF_API_URL': endpoint + '/chat/completions', 'DF_MODEL_NAME': config['model'],
})
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def llm_config_runner_command(python: str, script: str, args: list[str]) -> str:
    return shlex.join([python, "-c", LLM_CONFIG_RUNNER, script, *args])


def _dataflow_nodes(
    workflow: Mapping[str, Any],
) -> tuple[int, dict[str, Any], dict[str, Any] | None]:
    nodes, edges = workflow.get("nodes"), workflow.get("edges", [])
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("Invalid DataFlow workflow")
    cpu = [
        (index, node)
        for index, node in enumerate(nodes)
        if isinstance(node, dict)
        and isinstance(node.get("data"), dict)
        and node["data"].get("nodeType") == "CustomCommandCPUNode"
    ]
    if len(cpu) != 1:
        raise ValueError("DataFlow requires one CPU command node")
    index, worker = cpu[0]
    config = worker["data"].get("config")
    if not isinstance(config, dict):
        raise ValueError("Invalid DataFlow command config")
    if len(nodes) == 1 and not edges:
        return index, config, None
    builders = [
        node
        for node in nodes
        if isinstance(node, dict)
        and isinstance(node.get("data"), dict)
        and node["data"].get("nodeType") == "LLMConfigBuilderNode"
    ]
    adapters = [
        node
        for node in nodes
        if isinstance(node, dict)
        and isinstance(node.get("data"), dict)
        and node["data"].get("nodeType") == "AnythingToString"
    ]
    if len(nodes) != 3 or len(builders) != 1 or len(adapters) != 1 or len(edges) != 2:
        raise ValueError(
            "DataFlow requires LLM Config Builder -> AnythingToString -> CPU"
        )
    builder = builders[0]
    adapter = adapters[0]
    builder_config = builder["data"].get("config")
    if (
        not isinstance(builder_config, dict)
        or any(
            not isinstance(node.get("id"), (str, int)) or not str(node["id"])
            for node in (builder, adapter, worker)
        )
        or len({str(node["id"]) for node in (builder, adapter, worker)}) != 3
        or any(
            not isinstance(edge, dict)
            or not isinstance(edge.get("sourceHandle"), str)
            or not isinstance(edge.get("targetHandle"), str)
            for edge in edges
        )
    ):
        raise ValueError("Invalid DataFlow LLM configuration nodes or edges")
    expected = {
        (str(builder["id"]), str(adapter["id"]), "llm_config", "anything"),
        (str(adapter["id"]), str(worker["id"]), "string", "param"),
    }
    actual = {
        (
            str(edge.get("source")),
            str(edge.get("target")),
            edge.get("sourceHandle"),
            edge.get("targetHandle"),
        )
        for edge in edges
    }
    if actual != expected:
        raise ValueError(
            "Connect LLM Config Builder.llm_config -> AnythingToString.anything "
            "and AnythingToString.string -> CPU.param"
        )
    return index, config, builder_config


def dataflow_command_node(workflow: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    index, config, _ = _dataflow_nodes(workflow)
    return index, config


def dataflow_llm_config(workflow: Mapping[str, Any]) -> dict[str, Any] | None:
    return _dataflow_nodes(workflow)[2]
