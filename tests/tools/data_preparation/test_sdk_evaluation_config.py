import json

import pytest
from pydantic import ValidationError

from pyromind_common.platform.evaluation_core import (
    EvaluationConfig,
    EvaluationConfigurationError,
    read_evaluation_config,
)


EVALUATOR_CASES = [
    (
        {
            "type": "exact_match",
            "prediction_path": "result",
            "reference_path": "expected.result",
            "case_sensitive": True,
        },
        {"min": None},
    ),
    ({"type": "json_valid", "prediction_path": "payload"}, {"case_sensitive": False}),
    (
        {"type": "required_fields", "prediction_paths": ["result", "confidence"]},
        {"prediction_path": ""},
    ),
    (
        {
            "type": "field_equals",
            "prediction_path": "result",
            "reference_path": "expected.result",
        },
        {"prediction_paths": []},
    ),
    ({"type": "non_empty", "prediction_path": "text"}, {"reference_path": ""}),
    (
        {"type": "number_range", "prediction_path": "confidence", "min": 0, "max": 1},
        {"iou_threshold": 0.5},
    ),
    (
        {
            "type": "list_count_match",
            "prediction_path": "boxes",
            "reference_path": "boxes",
        },
        {"max": None},
    ),
    (
        {
            "type": "bbox_iou",
            "prediction_path": "boxes",
            "reference_path": "boxes",
            "iou_threshold": 0.7,
        },
        {"case_sensitive": False},
    ),
]


def _configuration(evaluator):
    return {
        "mode": "agent_rubric",
        "rubrics": [
            {
                "name": "business_rule",
                "criterion": "Apply the confirmed business rule",
                "weight": 1,
                "evaluator": evaluator,
            }
        ],
    }


@pytest.mark.parametrize(
    "evaluator", [case[0] for case in EVALUATOR_CASES], ids=lambda item: item["type"]
)
def test_typed_evaluation_config_round_trips_through_strict_reader(
    sdk_files, evaluator
):
    config = EvaluationConfig.model_validate(_configuration(evaluator))
    path = sdk_files.root / "evaluation.json"
    path.write_text(config.model_dump_json())

    loaded = read_evaluation_config(sdk_files, path.name)

    assert loaded == config
    assert json.loads(path.read_text()) == config.model_dump(mode="json")
    assert loaded.rubrics[0].evaluator.model_dump().items() >= evaluator.items()


@pytest.mark.parametrize(
    ("evaluator", "invalid"),
    EVALUATOR_CASES,
    ids=[case[0]["type"] for case in EVALUATOR_CASES],
)
def test_explicit_wrong_evaluator_fields_are_rejected_even_at_default_values(
    sdk_files, evaluator, invalid
):
    raw = _configuration({**evaluator, **invalid})
    with pytest.raises(ValidationError, match="unsupported fields") as typed:
        EvaluationConfig.model_validate(raw)
    assert next(iter(invalid)) in str(typed.value)
    path = sdk_files.root / "invalid.json"
    path.write_text(json.dumps(raw))

    with pytest.raises(
        EvaluationConfigurationError, match="unsupported fields"
    ) as error:
        read_evaluation_config(sdk_files, path.name)

    assert "rubrics.0.evaluator rubric='business_rule'" in str(error.value)
    assert next(iter(invalid)) in str(error.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [("task_prompt", "Read the image"), ("baseline_dataset_sha256", "a" * 64)],
)
def test_agent_rubric_identifies_the_actual_baseline_only_field(
    sdk_files, field, value
):
    raw = {**_configuration({"type": "json_valid"}), field: value}
    path = sdk_files.root / "invalid_mode.json"
    path.write_text(json.dumps(raw))

    with pytest.raises(
        EvaluationConfigurationError,
        match=f"{field} is only supported for baseline_predictions",
    ):
        read_evaluation_config(sdk_files, path.name)


def test_agent_rubric_reports_both_prediction_only_fields_together():
    raw = _configuration({"type": "exact_match"})
    with pytest.raises(ValidationError) as exc:
        EvaluationConfig.model_validate(
            {**raw, "task_prompt": "Classify", "baseline_dataset_sha256": "a" * 64}
        )
    assert {error["loc"] for error in exc.value.errors()} == {
        ("task_prompt",),
        ("baseline_dataset_sha256",),
    }
