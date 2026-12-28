import hashlib
import json
from unittest.mock import Mock

import pytest

from pyromind_common.platform.evaluation_html import (
    preview_references,
    render_evaluation,
    validate_report_fragment,
)
from pyromind_common.platform.evaluation_jobs import (
    CheckpointEvalRequest,
    _report_evidence,
    _report_rubric,
)


@pytest.mark.parametrize(
    "invalid",
    [
        '<script>fetch("x")</script>',
        '<div data-eval="prediction" onclick="alert(1)"></div>',
        '<img src="https://example.com">',
        '<div data-eval="comparison" data-scale="0"></div>',
        '<div data-eval="comparison"></div>' * 2,
        '<div data-eval="media"></div><div data-eval="comparison"></div>',
        '<div data-eval="media"></div>',
        '<span data-eval="scores">100</span>',
        '<div data-eval="prediction"/>',
        "<section>没有样本绑定</section>",
    ],
)
def test_project_layout_rejects_active_or_ambiguous_markup(invalid):
    with pytest.raises(ValueError):
        validate_report_fragment(invalid)


def test_aggregate_metrics_are_individual_slots_without_data_metrics():
    valid = '<div data-eval="comparison"></div><div data-eval="metrics"></div>'
    with pytest.raises(ValueError, match="Remove data-metrics.*aggregate.FIELD"):
        validate_report_fragment(
            valid.replace(
                'data-eval="metrics"',
                'data-eval="metrics" data-metrics="aggregate.micro_f1"',
            )
        )
    valid += '<span data-eval="aggregate.micro_f1"></span>'
    assert validate_report_fragment(valid) == valid


def test_preview_labels_require_unique_verified_evidence():
    rows = [{"id": "b", "prediction": "B"}, {"id": "a", "prediction": "A"}]
    preview = [
        {
            "atif": {
                "trajectory_id": "a",
                "steps": [{"role": "assistant", "content": "A"}],
            }
        }
    ]
    samples = [
        {"id": "b", "answer": "hidden"},
        {"id": "a", "answer": [{"content": "A1"}]},
    ]
    assert preview_references(preview, samples, rows, "answer") == {"a": "A1"}
    assert not preview_references(preview, samples * 2, rows, "answer")
    assert not preview_references(preview * 2, samples, rows, "answer")
    rows[1]["prediction"] = "wrong"
    assert not preview_references(preview, samples, rows, "answer")


def test_project_layout_uses_verified_data_in_local_and_hosted_reports():
    label = "</script><script>bad()</script>"
    source = json.dumps(
        [{"id": "a", "answer": label}, {"id": "b", "answer": "hidden-label"}]
    ).encode()
    storage = Mock()
    storage.read.return_value = source
    fragment = (
        '<h2>单据识别</h2><div data-eval="media"></div><section class="columns">'
        '<div data-eval="reference"></div>'
        '<div data-eval="prediction"></div></section>'
    )
    request = CheckpointEvalRequest.model_validate(
        {
            "training_run": "train",
            "node_id": "eval",
            "recipe": "forms",
            "rubric": "exact",
            "checkpoint": "/workspace/train/checkpoint-10",
            "step": 10,
            "model_path": "/workspace/train/checkpoint-10",
            "gpu_product": "H20",
            "sample_data": json.dumps(
                {
                    "dataset_path": "/workspace/data.json",
                    "dataset_mapping": {"reference_field": "answer"},
                }
            ),
            "report_html": fragment,
        }
    )
    rows = [{"id": "a", "prediction": "A"}, {"id": "b", "prediction": "B"}]
    records = [
        {
            "atif": {
                "trajectory_id": "a",
                "steps": [{"role": "assistant", "content": "A"}],
            }
        }
    ]
    metrics = {"num_samples": 2, "mean_overall_score": 0.5, "pass_rate": 0.5}
    state = {"dataset_sha256": hashlib.sha256(source).hexdigest()}
    evidence = _report_evidence(storage, request, state, records, rows, metrics)
    assert evidence == {"metrics": metrics, "step": 10, "references": {"a": label}}
    for hosted in (True, False):
        html = render_evaluation(
            "single-turn",
            records,
            hosted=hosted,
            report_html=fragment,
            evidence=evidence,
        )
        assert fragment in html and "hidden-label" not in html and label not in html
        assert '<template id="eval-layout">' in html
        assert "window.TrajPresentation =" in html
    storage.read.return_value = b"[]"
    assert "references" not in _report_evidence(
        storage, request, state, records, rows, metrics
    )
    fallback = render_evaluation("single-turn", records, hosted=True)
    assert '<template id="eval-layout">' not in fallback
    assert "window.TrajPresentation =" not in fallback


def test_preview_uses_external_gt_only_if_proof_and_predictions_match():
    storage = Mock()
    request = Mock(step=44, frozen_reward=None)
    labels = {"a": "标签 1", "b": "标签 2"}
    preview = hashlib.sha256(
        json.dumps(labels, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    state = {
        "dataset_sha256": "dataset",
        "preflight": {
            "dataset_sha256": "dataset",
            "references_sha256": "all",
            "preview_references_sha256": preview,
        },
    }
    records = [
        {
            "atif": {
                "trajectory_id": key,
                "extra": {"eval": {"reference": labels[key]}},
                "steps": [{"role": "assistant", "content": key}],
            }
        }
        for key in ("b", "a")
    ]
    rows = [{"id": k, "prediction": k} for k in ("a", "b", "c")]
    metrics = {"references_sha256": "all"}

    def read(preview_records):
        return _report_evidence(
            storage, request, state, preview_records, rows, metrics
        ).get("references")

    assert read(records) == labels
    assert not read(records[:1])
    assert not read(records * 2)
    metrics["references_sha256"] = "different"
    assert not read(records)
    metrics["references_sha256"] = "all"
    rows[0]["prediction"] = "changed"
    assert not read(records)
    rows[0]["prediction"] = "a"
    records[0]["atif"]["extra"]["eval"]["reference"] = "forged"
    assert not read(records)
    records[0]["atif"]["extra"] = None
    assert not read(records)
    storage.read.assert_not_called()


def test_only_verified_rubric_supplies_criterion_labels_and_limits():
    raw = json.dumps(
        {
            "items": [{"id": "word", "criterion": "词义", "weight": 1}],
            "aggregation": "按词义",
        }
    ).encode()
    manifest = json.dumps(
        {"files": {"rubric.json": hashlib.sha256(raw).hexdigest()}}
    ).encode()
    binding = {
        "directory": "/reward",
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
    }
    files = {"/reward/manifest.json": manifest, "/reward/rubric.json": raw}
    storage = Mock()
    storage.read.side_effect = files.__getitem__
    assert _report_rubric(storage, binding) == {
        "criteria": {"word": {"label": "词义", "max": 100}},
        "aggregation": "按词义",
    }
    files["/reward/rubric.json"] += b" "
    assert _report_rubric(storage, binding) == {}
