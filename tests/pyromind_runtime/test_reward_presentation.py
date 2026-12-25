import json

import pytest

from pyromind_runtime.application.reward_reviews import (
    combined_reward_review,
    prepare_reward_snapshot,
)
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.reward_bundle import RewardCandidate
from pyromind_runtime.domain.user_input import UserInputRequest


def _review(rubric, prelude=""):
    return prepare_reward_snapshot(
        RewardCandidate(
            candidate_directory="candidate", judge_kind="code", requirements="Python"
        ),
        {
            "task_prompt.md": "定位并分类图中全部缺陷",
            "rubric.json": json.dumps(rubric),
            "reward.py": prelude
            + (
                "def parse_record(row): return row\n"
                "def score_case(case, response): return 1.0\n"
                "def studio_reward(completions, **kwargs): return []"
            ),
            "calibration_review.json": json.dumps(
                [{"case_id": "x", "score": 0.5, "summary": "漏检一处"}]
            ),
        },
    )


def test_review_shows_output_and_scoring_rationale_from_frozen_rubric():
    rubric = {
        "expected_output": "每处缺陷的类别和框",
        "rationale": "优先减少漏检，允许框边缘轻微偏移",
        "items": [
            {"criterion": "类别正确", "weight": 2, "hard_constraint": True},
            {"criterion": "框与标注重叠", "weight": 1},
        ],
        "aggregation": "按权重计算均分",
    }
    source, digest, request = _review(rubric)
    assert source.files and request.presentation
    frozen = json.loads(source.files["rubric.json"])
    preview = request.presentation.rubric_preview
    assert preview and preview.model_dump(mode="json") == frozen
    assert request.questions[-1].review_revision == digest
    text = "\n".join(
        item.text
        for item in request.presentation.content
        if isinstance(item, TextContent)
    )
    assert source.files["task_prompt.md"] in text
    assert frozen["expected_output"] in text
    assert frozen["rationale"] in text
    assert frozen["aggregation"] in text
    assert "权重 2 · 硬约束" in text and "权重 1" in text
    assert all(item["criterion"] in text for item in frozen["items"])
    assert digest in text


def test_single_criterion_without_explanations_keeps_legacy_snapshot():
    rubric = {
        "items": [{"id": "one", "criterion": "检出全部缺陷"}],
        "aggregation": "完全检出得一分",
    }
    source, _, request = _review(rubric)
    assert source.files and request.presentation
    assert set(json.loads(source.files["rubric.json"])) == {"items", "aggregation"}
    preview = request.presentation.rubric_preview
    assert preview and set(preview.model_dump()) == {"items", "aggregation"}
    with pytest.raises(ValueError, match="cannot be blank"):
        _review({**rubric, "rationale": "   "})


def test_combined_preview_uses_only_unambiguous_matching_labels():
    _, _, confirmation = _review(
        {
            "items": [
                {"id": "a", "criterion": "类别正确", "label": "原始维度"},
                {"id": "b", "criterion": "区域匹配"},
                {"id": "c", "criterion": "无遗漏"},
                {"id": "d", "criterion": "无重复"},
            ],
            "aggregation": "等权平均",
        }
    )

    def field(key, label):
        return dict(
            id=key, label=label, levels=["正确"], machine_level="正确", reason="匹配"
        )

    cases = UserInputRequest.model_validate(
        {
            "questions": [
                dict(
                    id="one",
                    prompt="样本一",
                    review_fields=[
                        field("c", "覆盖"),
                        field("a", "别名"),
                        field("x", "无关"),
                    ],
                ),
                dict(
                    id="two",
                    prompt="样本二",
                    review_fields=[field("b", "定位"), field("c", "冲突")],
                ),
            ]
        }
    )
    combined = combined_reward_review(cases, confirmation)
    assert combined.presentation and combined.presentation.rubric_preview
    assert [item.label for item in combined.presentation.rubric_preview.items] == [
        "原始维度",
        "定位",
        None,
        None,
    ]
    assert UserInputRequest.model_validate_json(combined.model_dump_json()) == combined


def test_ordinary_ask_user_cannot_attach_a_rubric_preview():
    schema = json.dumps(UserInputRequest.tool_json_schema())
    assert "rubric_preview" not in schema and "RubricPreview" not in schema
    ordinary = {
        "presentation": {"content": [{"type": "text", "text": "任务"}]},
        "questions": [{"id": "q", "prompt": "确认？"}],
    }
    assert (
        "rubric_preview"
        not in UserInputRequest.model_validate(ordinary).model_dump_json()
    )
    _, _, confirmation = _review(
        {"items": [{"criterion": "正确"}], "aggregation": "正确得一分"}
    )
    with pytest.raises(ValueError, match="host review revision"):
        UserInputRequest.model_validate(
            {**ordinary, "presentation": confirmation.presentation}
        )


def test_review_rejects_unfrozen_reward_dependency():
    rubric = {"items": [{"criterion": "matches"}], "aggregation": "mean"}
    script = (
        "from pathlib import Path\n"
        'def refs(): return Path(__file__).with_name("{}").read_text()\n'
    )
    with pytest.raises(ValueError, match="outside the frozen bundle"):
        _review(rubric, script.format("references.json"))
    _review(rubric, script.format("rubric.json"))
