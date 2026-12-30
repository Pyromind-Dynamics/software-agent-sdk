from jsonschema import Draft202012Validator

from harness_adapter.pi_adapter.focused_reads import catalog
from pyromind_runtime.domain.preparation import SetPreparationPlan


def test_repair_allows_section_patches_only_for_rejected_drafts() -> None:
    save, preview = catalog(
        [
            {
                "name": "set_preparation_plan",
                "description": "Save a draft",
                "input_schema": SetPreparationPlan.model_json_schema(),
            }
        ]
    )
    validator = Draft202012Validator(save["input_schema"])
    patch = {"entry_task_id": "train", "plan": {}, "repair_id": "draft"}
    assert validator.is_valid(patch)
    assert validator.is_valid({**patch, "plan": {"goal": "Updated"}})
    assert not validator.is_valid({"plan": {}, "entry_task_id": "train"})
    assert not validator.is_valid({**patch, "repair_id": ""})
    assert not validator.is_valid({**patch, "plan": {"tasks": [123]}})
    assert not validator.is_valid({**patch, "plan": {"unknown": 1}})
    assert not Draft202012Validator(preview["input_schema"]).is_valid({"plan": {}})
