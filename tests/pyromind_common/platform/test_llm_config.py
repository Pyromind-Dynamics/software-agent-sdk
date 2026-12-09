import json
import os
import subprocess
import sys
from uuid import uuid4

import pytest
import yaml
from pyromind_sdk.client.workflow import DslConverter

from pyromind_common.platform.llm_config import (
    LLMConfigOptions,
    dataflow_command_node,
    llm_config_profile,
    llm_config_runner_command,
)
from pyromind_common.platform.scene_core import _build_dataflow_workflow
from pyromind_common.platform.scene_options import PipelineOptions
from pyromind_common.platform.workflows import _check_dataset_sample


def test_builder_runner_sets_environment_and_preserves_script_arguments(tmp_path):
    script = tmp_path / "pipeline.py"
    script.write_text(
        "import os, sys, json\n"
        "assert os.environ['DF_API_KEY'] == 'test-only-key'\n"
        "assert 'param' not in os.environ\n"
        "print(json.dumps({'model': os.environ['DF_MODEL_NAME'], "
        "'url': os.environ['DF_API_URL'], 'args': sys.argv[1:]}))\n"
    )
    command = llm_config_runner_command(sys.executable, str(script), ["a b", "c"])
    environment = {
        **os.environ,
        "param": yaml.safe_dump(
            {
                "source": "TokenPlan",
                "api_key": "test-only-key",
                "endpoint": "https://models.test/v1/",
                "model": "configured-model",
            }
        ),
    }
    result = subprocess.run(
        ["bash", "-c", command], env=environment, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "model": "configured-model",
        "url": "https://models.test/v1/chat/completions",
        "args": ["a b", "c"],
    }
    assert "test-only-key" not in result.stdout + result.stderr + command


@pytest.mark.parametrize(
    "value",
    [
        "api_key: test-only-key\nmodel: x\n",
        "api_key: Auto-fill\nendpoint: https://models.test\nmodel: x\n",
        "api_key: DF_API_KEY\nendpoint: https://models.test\nmodel: x\n",
        "api_key: test-only-key\ninvalid: [\n",
    ],
)
def test_builder_runner_rejects_missing_unresolved_or_malformed_config(tmp_path, value):
    script = tmp_path / "pipeline.py"
    script.write_text("raise AssertionError('pipeline should not execute')")
    result = subprocess.run(
        ["bash", "-c", llm_config_runner_command(sys.executable, str(script), [])],
        env={**os.environ, "param": value},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "LLM Config Builder" in result.stderr
    assert "test-only-key" not in result.stdout + result.stderr
    assert "pipeline should not execute" not in result.stderr


def test_explicit_public_settings_override_profile_without_changing_its_key():
    profile = {
        "DF_API_KEY": "test-only-key",
        "DF_API_URL": "https://original.test/v1/chat/completions",
        "DF_MODEL_NAME": "original",
    }
    result = llm_config_profile(
        profile,
        LLMConfigOptions(endpoint="https://override.test/v1", model="requested"),
    )
    assert result["DF_API_BASE_URL"] == "https://override.test/v1"
    assert result["DF_MODEL_NAME"] == "requested"
    assert result["DF_API_KEY"] == profile["DF_API_KEY"]
    assert profile["DF_MODEL_NAME"] == "original"


def test_builder_topology_requires_the_declared_output_and_existing_ids():
    graph = {
        "nodes": [
            {"id": "cpu", "data": {"nodeType": "CustomCommandCPUNode", "config": {}}},
            {"id": "llm", "data": {"nodeType": "LLMConfigBuilderNode", "config": {}}},
            {"id": "text", "data": {"nodeType": "AnythingToString", "config": {}}},
        ],
        "edges": [
            {
                "source": "llm",
                "target": "text",
                "sourceHandle": "llm_config",
                "targetHandle": "anything",
            },
            {
                "source": "text",
                "target": "cpu",
                "sourceHandle": "string",
                "targetHandle": "param",
            },
        ],
    }
    assert dataflow_command_node(graph) == (0, {})
    graph["edges"][0]["sourceHandle"] = "api_key"
    with pytest.raises(ValueError, match="llm_config"):
        dataflow_command_node(graph)


def test_generated_workflow_preserves_platform_string_adapter_in_dsl():
    workflow = _build_dataflow_workflow(
        PipelineOptions(input_path="/workspace/input.jsonl", script_path="pipeline.py"),
        uuid4(),
        "echo prepared",
        llm_config={
            "source": "TokenPlan",
            "endpoint": "https://models.test/v1",
            "model": "configured-model",
            "api_key": "Auto-fill",
        },
    )
    converter = DslConverter()
    restored = converter.from_python(converter.to_python(workflow))
    assert [node["data"]["nodeType"] for node in restored["nodes"]] == [
        "LLMConfigBuilderNode",
        "AnythingToString",
        "CustomCommandCPUNode",
    ]
    index, config = dataflow_command_node(restored)
    assert index == 2 and config["command"] == "echo prepared"
    assert [
        (edge["sourceHandle"], edge["targetHandle"]) for edge in restored["edges"]
    ] == [
        ("llm_config", "anything"),
        ("string", "param"),
    ]


def test_submission_explains_missing_string_adapter():
    workflow = {
        "nodes": [
            {"id": "llm", "data": {"nodeType": "LLMConfigBuilderNode", "config": {}}},
            {"id": "cpu", "data": {"nodeType": "CustomCommandCPUNode", "config": {}}},
        ],
        "edges": [
            {
                "source": "llm",
                "target": "cpu",
                "sourceHandle": "llm_config",
                "targetHandle": "param",
            }
        ],
    }
    with pytest.raises(ValueError, match="topology.*AnythingToString"):
        _check_dataset_sample(workflow, None)
