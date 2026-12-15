from typing import Any

from pyromind_common.tools.workflow.dsl_to_xyflow import (
    convert_dsl_to_xyflow,
    convert_xyflow_to_dsl,
)


class _FakeDslConverter:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[tuple[str, str]] = []
        self.workflows: list[dict[str, Any]] = []

    def from_python(self, code: str, *, name: str) -> Any:
        self.calls.append((code, name))
        return self.result

    def to_python(self, workflow: dict[str, Any]) -> Any:
        self.workflows.append(workflow)
        self.calls.append(("xyflow", workflow["name"]))
        return self.result


class _FakeBadXyflowConverter:
    def to_python(self, workflow: dict[str, Any]) -> Any:
        return {"not": "dsl"}


def test_convert_dsl_to_xyflow_normalizes_minimal_sdk_xyflow() -> None:
    xyflow = {
        "name": "demo",
        "nodes": [
            {
                "id": "1",
                "data": {
                    "nodeType": "CloneAndCacheDataset",
                    "config": {
                        "dataset": "pyromind/self-cognition",
                        "target_path": "/workspace/datasets/",
                    },
                },
            },
            {
                "id": "2",
                "data": {"nodeType": "LoadDatasetFile", "config": {}},
            },
        ],
        "edges": [
            {
                "source": "1",
                "target": "2",
                "sourceHandle": "dataset",
                "targetHandle": "dataset",
            }
        ],
    }

    normalized = convert_dsl_to_xyflow(
        "# workflow: demo\n",
        name="demo",
        converter_factory=lambda: _FakeDslConverter(xyflow),
    )

    first_node = normalized["nodes"][0]
    assert first_node["type"] == "default"
    assert first_node["data"]["nodeDefinition"] == {
        "input": {
            "required": {},
            "optional": {
                "dataset": {},
                "target_path": {},
            },
        },
        "output_name": ["dataset"],
    }
    second_node = normalized["nodes"][1]
    assert second_node["type"] == "default"
    assert second_node["data"]["nodeDefinition"]["input"]["optional"] == {"dataset": {}}
    assert "type" not in xyflow["nodes"][0]


def test_convert_xyflow_to_dsl_uses_sdk_converter() -> None:
    converter = _FakeDslConverter("# workflow: demo\n")

    dsl = convert_xyflow_to_dsl(
        {"name": "demo", "nodes": [], "edges": []},
        converter_factory=lambda: converter,
    )

    assert dsl == "# workflow: demo\n"
    assert converter.calls == [("xyflow", "demo")]


def test_convert_xyflow_to_dsl_normalizes_before_sdk_converter() -> None:
    xyflow = {
        "name": "demo",
        "nodes": [
            {
                "id": "1",
                "data": {
                    "nodeType": "CloneAndCacheDataset",
                    "config": {
                        "dataset": "pyromind/self-cognition",
                        "target_path": "/workspace/datasets/",
                    },
                },
            }
        ],
        "edges": [],
    }
    converter = _FakeDslConverter("# workflow: demo\n")

    convert_xyflow_to_dsl(xyflow, converter_factory=lambda: converter)

    normalized = converter.workflows[0]
    assert normalized["nodes"][0]["type"] == "default"
    assert normalized["nodes"][0]["data"]["nodeDefinition"]["input"]["optional"] == {
        "dataset": {},
        "target_path": {},
    }
    assert "type" not in xyflow["nodes"][0]


def test_convert_xyflow_to_dsl_rejects_non_string_result() -> None:
    try:
        convert_xyflow_to_dsl(
            {"name": "demo"},
            converter_factory=lambda: _FakeBadXyflowConverter(),
        )
    except TypeError as exc:
        assert "expected str" in str(exc)
    else:
        raise AssertionError("Expected TypeError")


def test_convert_xyflow_to_dsl_rejects_invalid_python_result() -> None:
    try:
        convert_xyflow_to_dsl(
            {"name": "demo", "nodes": [], "edges": []},
            converter_factory=lambda: _FakeDslConverter("n1 = (id=1)"),
        )
    except SyntaxError:
        pass
    else:
        raise AssertionError("Expected SyntaxError")


def test_dsl_to_xyflow_rejects_non_object_converter_result() -> None:
    try:
        convert_dsl_to_xyflow(
            "# workflow: demo\n",
            name="demo",
            converter_factory=lambda: _FakeDslConverter(["not", "a", "dict"]),
        )
    except TypeError as exc:
        assert "expected dict" in str(exc)
    else:
        raise AssertionError("Expected TypeError")
