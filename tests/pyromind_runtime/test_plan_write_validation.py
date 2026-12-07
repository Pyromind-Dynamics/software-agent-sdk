import json

import pytest

from pyromind_runtime.application.plan_execution import validate_plan_write


@pytest.mark.parametrize(
    "document",
    [
        {"plan": {"tasks": [{"id": "evaluate"}]}},
        {
            "plan": {"tasks": [{"id": "evaluate"}]},
            "runtime": {"tasks": {}},
        },
        {"tasks": [{"plan_task_id": "evaluate", "business_status": "pending"}]},
        {
            "project_plan": {"tasks": [{"id": "evaluate"}]},
            "task_states": {"evaluate": {"business_status": "completed"}},
        },
        {"task_records": {"evaluate": {"business_status": "pending"}}},
        {"runtime": {"tasks": {"evaluate": {"business_status": "pending"}}}},
        {"tasks": {"evaluate": {"business_status": "pending"}}},
        {"plan": {"tasks": {"evaluate": {"business_status": "pending"}}}},
        {"runtime": {"tasks": [{"task_id": "evaluate", "business_status": "pending"}]}},
    ],
)
def test_plan_write_accepts_supported_task_collections(document):
    validate_plan_write(json.dumps(document))


@pytest.mark.parametrize(
    "document",
    [
        {},
        {"task_id": "evaluate", "business_status": "completed"},
        {"tasks": []},
        {"plan": {"tasks": []}, "runtime": {"tasks": {}}},
        {"plan": {"tasks": {}}},
    ],
)
def test_plan_write_rejects_flat_or_empty_ledgers_with_update_guidance(document):
    with pytest.raises(ValueError, match=r"runtime\.tasks\[evaluate\]") as error:
        validate_plan_write(json.dumps(document))
    assert "Preserve the whole plan" in str(error.value)


@pytest.mark.parametrize(
    ("invalid", "field", "expected"),
    [
        ({"tasks": "invalid"}, "tasks", "an array or object"),
        ({"plan": {"tasks": None}}, "plan.tasks", "an array or object"),
        ({"project_plan": {"tasks": None}}, "project_plan.tasks", "an array or object"),
        ({"runtime": {"tasks": "invalid"}}, "runtime.tasks", "an object"),
        ({"task_states": []}, "task_states", "an object"),
        ({"task_records": None}, "task_records", "an object"),
        ({"runtime": None}, "runtime", "an object"),
        ({"project_plan": []}, "project_plan", "an object"),
    ],
)
def test_valid_collection_does_not_hide_malformed_collections(invalid, field, expected):
    document = {"plan": {"tasks": [{"id": "evaluate"}]}, **invalid}
    with pytest.raises(ValueError, match=rf"{field} must be {expected}"):
        validate_plan_write(json.dumps(document))


@pytest.mark.parametrize(
    "invalid",
    [
        {"tasks": [None]},
        {"plan": {"tasks": ["evaluate"]}},
        {"project_plan": {"tasks": [[]]}},
        {"runtime": {"tasks": {"evaluate": None}}},
        {"task_states": {"evaluate": "completed"}},
        {"task_records": {"evaluate": []}},
    ],
)
def test_plan_write_rejects_non_object_records_in_every_collection(invalid):
    document = {"plan": {"tasks": [{"id": "evaluate"}]}, **invalid}
    with pytest.raises(ValueError, match="records must be objects"):
        validate_plan_write(json.dumps(document))


@pytest.mark.parametrize(
    "document",
    [
        {"tasks": [{}]},
        {"tasks": [{"id": ""}]},
        {"tasks": [{"plan_task_id": 1}]},
        {"runtime": {"tasks": {" ": {}}}},
    ],
)
def test_plan_write_requires_task_id_or_mapping_key(document):
    with pytest.raises(ValueError, match="non-empty task ID"):
        validate_plan_write(json.dumps(document))
