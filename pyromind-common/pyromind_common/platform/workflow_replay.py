"""Explicit parameter bindings for an archived, successfully executed workflow."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Mapping
from copy import deepcopy
from pathlib import PurePosixPath
from string import Formatter
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


_JSON_PATH_TOKEN = re.compile(r"(?:^|\.)([^.[\]]+)|\[(\d+)\]")
_RUNTIME_FIELDS = {
    "project_id",
    "release_id",
    "graph_run_id",
    "stage_run_id",
    "node_id",
}
_Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
REPLAY_DECLARATION_KEY = "pyromind_replay"


def json_path_tokens(path: str) -> tuple[str | int, ...]:
    tokens: list[str | int] = []
    position = 0
    for match in _JSON_PATH_TOKEN.finditer(path):
        if match.start() != position:
            raise ValueError(f"Invalid workflow binding path: {path}")
        key, index = match.groups()
        tokens.append(int(index) if index is not None else str(key))
        position = match.end()
    if position != len(path) or not tokens:
        raise ValueError(f"Invalid workflow binding path: {path}")
    return tuple(tokens)


def _child(current: Any, token: str | int, path: str) -> Any:
    if isinstance(token, int):
        if not isinstance(current, list) or token >= len(current):
            raise ValueError(f"Workflow binding path is out of range: {path}")
        return current[token]
    if not isinstance(current, dict) or token not in current:
        raise ValueError(f"Workflow binding path does not exist: {path}")
    return current[token]


def get_json_path(target: Any, path: str) -> Any:
    current = target
    for token in json_path_tokens(path):
        current = _child(current, token, path)
    return current


def set_json_path(target: Any, path: str, value: Any) -> None:
    tokens = json_path_tokens(path)
    current = target
    for token in tokens[:-1]:
        current = _child(current, token, path)
    token = tokens[-1]
    _child(current, token, path)
    current[token] = value


def _template_fields(template: str) -> set[str]:
    fields = set()
    for _, name, spec, conversion in Formatter().parse(template):
        if name is not None:
            if spec or conversion not in (None, "q"):
                raise ValueError("Unsupported workflow template placeholder")
            fields.add(_template_reference(name)[0])
    return fields


def _template_reference(name: str) -> tuple[str, str | None]:
    match = re.fullmatch(
        r"([A-Za-z_][A-Za-z_0-9-]*)(?:\.(parent|name|storage_relative))?", name
    )
    if match is None:
        raise ValueError("Unsupported workflow template placeholder")
    return match[1], match[2]


def render_workflow_template(template: str, *, values: Mapping[str, str]) -> str:
    """Render values and controlled parent/name/storage_relative path projections."""
    try:
        rendered = []
        for literal, field, spec, conversion in Formatter().parse(template):
            rendered.append(literal)
            if field is None:
                continue
            name, projection = _template_reference(field)
            value = values[name]
            if projection is not None:
                path = PurePosixPath(value)
                if projection == "storage_relative":
                    if not value.startswith("/workspace/") or ".." in path.parts:
                        raise ValueError("storage_relative requires a /workspace/ path")
                    value = value.removeprefix("/workspace/")
                else:
                    value = str(path.parent) if projection == "parent" else path.name
            if conversion == "q":
                value = shlex.quote(value)
            elif conversion is not None:
                value = {"s": str, "r": repr, "a": ascii}[conversion](value)
            rendered.append(format(value, spec or ""))
        return "".join(rendered)
    except (IndexError, KeyError, ValueError) as exc:
        raise ValueError(f"Workflow template is invalid: {exc}") from exc


class ReplayBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    schema_version: Literal[1] = 1
    workflow_sha256: _Digest
    assets: dict[str, _Digest] = Field(default_factory=dict)
    workflow_bindings: dict[str, str] = Field(default_factory=dict)
    workflow_templates: dict[str, str] = Field(default_factory=dict)
    original_inputs: dict[str, JsonValue]
    output_uri: str = Field(min_length=1, max_length=4000)
    artifact_uri: str | None = Field(default=None, max_length=4000)
    artifact_selection: (
        Literal[
            "latest_lora_checkpoint",
            "lora_adapter",
            "merged_model",
            "evaluation_report",
        ]
        | None
    ) = None
    output_node_id: str | None = Field(default=None, min_length=1, max_length=128)
    output_parameter: str = Field(default="output_path", min_length=1, max_length=128)
    command_template: str | None = Field(default=None, max_length=20000)
    command_binding_path: str | None = Field(default=None, max_length=4000)

    def input_names(self) -> frozenset[str]:
        """Return inputs explicitly referenced by bindings and templates."""
        names = set(self.workflow_bindings.values())
        for template in self.workflow_templates.values():
            names.update(_template_fields(template))
        if self.command_template is not None:
            names.update(_template_fields(self.command_template))
        return frozenset(names)

    @model_validator(mode="after")
    def validate_templates(self) -> ReplayBinding:
        if (self.command_template is None) != (self.command_binding_path is None):
            raise ValueError("command_template and command_binding_path must be paired")
        if self.artifact_selection == "lora_adapter" and not self.output_node_id:
            raise ValueError("LoRA adapter selection requires the Train node ID")
        for template in (self.output_uri, self.artifact_uri):
            if template is not None and _template_fields(template) - _RUNTIME_FIELDS:
                raise ValueError("Output URI templates require runtime identifiers")
        if not _template_fields(self.output_uri) & {"graph_run_id", "stage_run_id"}:
            raise ValueError("output_uri must identify an independent execution run")
        return self


def workflow_sha256(workflow: Mapping[str, Any]) -> str:
    raw = json.dumps(
        workflow, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def strip_studio_out_id(workflow: Mapping[str, Any]) -> dict[str, Any]:
    graph = dict(workflow)
    execution_argos = graph.get("execution_argos")
    if not isinstance(execution_argos, list):
        return graph
    arguments = []
    for item in execution_argos:
        if isinstance(item, dict) and "out_id" in item:
            item = {key: value for key, value in item.items() if key != "out_id"}
            if not item:
                continue
        arguments.append(item)
    if arguments:
        graph["execution_argos"] = arguments
    else:
        graph.pop("execution_argos")
    return graph


def _output_path(workflow: Mapping[str, Any], binding: ReplayBinding) -> str | None:
    if binding.output_node_id is None:
        return None
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError("Workflow definition has no nodes")
    matches = [
        index
        for index, node in enumerate(nodes)
        if isinstance(node, dict) and str(node.get("id")) == binding.output_node_id
    ]
    if len(matches) != 1:
        raise ValueError("output_node_id must identify exactly one archived node")
    return f"nodes[{matches[0]}].data.config.{binding.output_parameter}"


def _assignments(workflow: Mapping[str, Any], binding: ReplayBinding) -> dict[str, str]:
    paths = dict(binding.workflow_bindings)
    for path in binding.workflow_templates:
        if path in paths:
            raise ValueError(f"Overlapping workflow binding paths: {path}")
        paths[path] = ""
    if binding.command_binding_path is not None:
        if binding.command_binding_path in paths:
            raise ValueError("Overlapping workflow command binding path")
        paths[binding.command_binding_path] = ""
    output_path = _output_path(workflow, binding)
    if output_path is not None:
        paths.setdefault(output_path, "")
    return paths


def render_replay_workflow(
    workflow: Mapping[str, Any], binding: ReplayBinding, inputs: Mapping[str, JsonValue]
) -> dict[str, Any]:
    rendered = deepcopy(dict(workflow))
    for path, name in binding.workflow_bindings.items():
        if name not in inputs:
            raise ValueError(f"Workflow binding input is missing: {name}")
        set_json_path(rendered, path, inputs[name])
    values = {
        name: str(value).lower() if isinstance(value, bool) else str(value)
        for name, value in inputs.items()
        if isinstance(value, (str, bool, int, float))
    }
    templates = dict(binding.workflow_templates)
    if binding.command_binding_path is not None:
        assert binding.command_template is not None
        templates[binding.command_binding_path] = binding.command_template
    for path, template in templates.items():
        set_json_path(rendered, path, render_workflow_template(template, values=values))
    output_path = _output_path(workflow, binding)
    if (
        output_path is not None
        and output_path not in templates
        and (output_path not in binding.workflow_bindings)
    ):
        if not isinstance(output_uri := inputs.get("output_uri"), str):
            raise ValueError("original_inputs requires the original output_uri")
        set_json_path(rendered, output_path, output_uri)
    return rendered


def validate_replay_binding(
    workflow: Mapping[str, Any], binding: ReplayBinding
) -> None:
    if workflow_sha256(workflow) != binding.workflow_sha256:
        raise ValueError("Replay binding does not match the archived workflow digest")
    used = set(binding.input_names())
    explicit_paths = set(binding.workflow_bindings) | binding.workflow_templates.keys()
    if binding.command_binding_path is not None:
        explicit_paths.add(binding.command_binding_path)
    output_path = _output_path(workflow, binding)
    if output_path is not None and output_path not in explicit_paths:
        used.add("output_uri")
    if "output_uri" not in used:
        raise ValueError("Replay binding must connect output_uri to the workflow")
    if unused := binding.original_inputs.keys() - used:
        raise ValueError(f"Original replay input is not bound: {sorted(unused)[0]}")
    seen: list[tuple[str | int, ...]] = []
    for path in _assignments(workflow, binding):
        tokens = json_path_tokens(path)
        if (
            len(tokens) < 5
            or tokens[0] != "nodes"
            or not isinstance(tokens[1], int)
            or tokens[2:4] != ("data", "config")
            or not isinstance(tokens[4], str)
        ):
            raise ValueError(f"Bindings must target node.data.config leaves: {path}")
        if any(
            tokens[: len(old)] == old or old[: len(tokens)] == tokens for old in seen
        ):
            raise ValueError(f"Overlapping workflow binding paths: {path}")
        seen.append(tokens)
        value = get_json_path(workflow, path)
        if isinstance(value, (dict, list)):
            raise ValueError(f"Bindings must target a scalar config field: {path}")
        node = get_json_path(workflow, f"nodes[{tokens[1]}]")
        if any(
            isinstance(edge, dict)
            and str(edge.get("target")) == str(node.get("id"))
            and edge.get("targetHandle") == tokens[4]
            for edge in workflow.get("edges", [])
        ):
            raise ValueError(
                f"Workflow binding is overridden by an incoming edge: {path}"
            )
    restored = render_replay_workflow(workflow, binding, binding.original_inputs)
    if restored != workflow:
        raise ValueError("Original replay inputs must restore the archived workflow")


def prepare_replay_binding(workflow: Mapping[str, Any], **fields: Any) -> ReplayBinding:
    binding = ReplayBinding.model_validate(
        {**fields, "workflow_sha256": workflow_sha256(workflow)}
    )
    validate_replay_binding(workflow, binding)
    return binding


def detach_replay_declaration(
    workflow: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    graph = deepcopy(dict(workflow))
    extra = graph.get("extra")
    if not isinstance(extra, dict) or REPLAY_DECLARATION_KEY not in extra:
        return graph, None
    declaration = extra.pop(REPLAY_DECLARATION_KEY)
    if not isinstance(declaration, dict) or "workflow_sha256" in declaration:
        raise ValueError("Invalid generated workflow replay declaration")
    if not extra:
        graph.pop("extra")
    return graph, declaration


def bind_node_replay(
    workflow: dict[str, Any], declaration: dict[str, Any]
) -> dict[str, Any]:
    """Resolve node IDs against the exact definition returned by validation."""
    if not isinstance(declaration, dict):
        raise ValueError("Evaluation replay declaration must be an object")
    if not declaration:
        return deepcopy(workflow)
    declaration = declaration.copy()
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


def attach_replay_declaration(
    workflow: Mapping[str, Any], declaration: Mapping[str, Any]
) -> dict[str, Any]:
    """Carry producer bindings with the graph; pin its digest after archiving."""
    graph, _ = detach_replay_declaration(workflow)
    if "workflow_sha256" in declaration:
        raise ValueError("Replay declarations must not contain a workflow digest")
    prepare_replay_binding(graph, **declaration)
    extra = graph.setdefault("extra", {})
    if not isinstance(extra, dict):
        raise ValueError("Workflow extra must be an object")
    extra[REPLAY_DECLARATION_KEY] = deepcopy(dict(declaration))
    return graph


def replay_runtime_config(
    workflow: Mapping[str, Any], binding: ReplayBinding
) -> dict[str, Any]:
    validate_replay_binding(workflow, binding)
    return {
        "workflow": deepcopy(dict(workflow)),
        **binding.model_dump(
            mode="json",
            exclude={"schema_version", "workflow_sha256", "original_inputs", "assets"},
            exclude_none=True,
        ),
        "replay_binding": binding.model_dump(mode="json"),
    }
