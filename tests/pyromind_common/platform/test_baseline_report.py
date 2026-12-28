import json
import os
import re
from pathlib import Path

import pytest

from pyromind_common.platform.baseline_report import (
    baseline_layout,
    render_baseline_report,
)
from pyromind_common.platform.evaluation_html import (
    stored_report_inputs,
    validate_report_fragment,
)


IMAGE = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwC"
    "AAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def evidence(html: str):
    match = re.search(
        r'<script type="application/json" id="config">(.*?)</script>', html
    )
    assert match
    return json.loads(match[1])["evidence"]


def test_prediction_preview_preserves_input_and_never_invents_a_score():
    markup = "</script><script>bad()</script>"
    row = {
        "id": "a",
        "prediction": markup,
        "sample": {
            "turns": [
                {"role": "system", "content": "hidden system"},
                {"role": "user", "content": [{"type": "text", "text": "question"}]},
                {"role": "assistant", "content": "hidden history"},
            ],
            "answer": "hidden answer",
        },
        "passed": None,
        "overall_score": None,
    }
    html, fragment = render_baseline_report(
        [row], {"total": 245}, dataset_config={"messages_field": "turns"}
    )
    assert fragment == validate_report_fragment(baseline_layout({}))
    assert 'data-eval="comparison"' not in fragment
    assert 'data-eval="scores"' in fragment and "待评分" in html
    assert all(
        text not in html
        for text in (markup, "hidden answer", "hidden history", "hidden system")
    )
    data = evidence(html)
    assert data["unscored"] is True
    assert data["references"] == {"a": None}
    assert data["metrics"] == {"num_samples": 245, "total": 245}
    _, records = stored_report_inputs(html)
    atif = records[0]["atif"]
    assert atif["steps"][0]["content"] == [{"type": "text", "text": "question"}]
    assert atif["steps"][1]["content"] == markup
    assert atif["extra"]["eval"] == {}


def test_media_preview_reuses_layout_on_rescore_and_keeps_passed_samples():
    row = {
        "id": "b",
        "sample": {"q": "read", "label": "ok"},
        "media": ["missing.png", "test.png"],
        "prediction": "ok",
    }
    original, layout = render_baseline_report(
        [row],
        {"total": 1},
        dataset_config={"user_prompt_field": "q", "reference_field": "label"},
        media_urls={"test.png": IMAGE},
    )
    assert layout == baseline_layout({"media_field": "images"})
    assert 'data-eval="comparison"' in layout
    assert evidence(original)["references"] == {"b": "ok"}
    assert "missing.png" not in original
    assets, records = stored_report_inputs(original)
    assert assets == {"image-1": IMAGE}
    record = records[0]["atif"]
    assert record["steps"][0]["content"] == [
        {"type": "text", "text": "read"},
        {"type": "missing_image", "path": ""},
        {"type": "image", "path": "image-1"},
    ]
    repeated, _ = render_baseline_report(
        [row, {**row, "id": "c"}], {}, media_urls=dict.fromkeys(row["media"], IMAGE)
    )
    assert repeated.count(IMAGE) == 1
    score = {
        "overall_score": 1,
        "passed": True,
        "rubric_results": [{"name": "match", "score": 1}],
        "metrics": {"accuracy": 1},
    }
    fragment = "<h2>识别结果</h2>" + layout
    html, used = render_baseline_report(
        [{**row, "reference": "ok", **score}],
        {
            "total": 1,
            "pass_rate": 1,
            "mean_overall_score": 1,
            "criteria": {"match": {"label": "匹配", "max": 100}},
            "aggregation": "按分值求和",
            "dataset_path": "/private/unused-path",
            "aggregate_metrics": {"accuracy": 1},
        },
        report_html=fragment,
    )
    assert used == fragment and used in html
    summary = evidence(html)
    assert summary["unscored"] is False
    assert summary["metrics"]["accuracy"] == 1
    assert summary["criteria"]["match"]["max"] == 100
    assert summary["aggregation"] == "按分值求和"
    assert "unused-path" not in html
    assert stored_report_inputs(html)[1][0]["atif"]["extra"]["eval"] == score


def test_report_draws_overlays_only_for_spatial_comparisons():
    playwright = pytest.importorskip("playwright.sync_api")
    box = [{"bbox": [10, 10, 100, 100]}]
    rows = [
        {"id": "choice", "media": ["img"], "reference": "A", "prediction": "B"},
        {
            "id": "box",
            "media": ["img"],
            "reference": box,
            "prediction": box,
            "pairs": [{"reference": 1, "prediction": 1}],
        },
    ]

    def report(layout=None):
        return render_baseline_report(
            rows, {}, report_html=layout, media_urls={"img": IMAGE}
        )[0]

    with playwright.sync_playwright() as client:
        executable = os.environ.get("PYROMIND_REPORT_CHROMIUM")
        if not executable and not Path(client.chromium.executable_path).is_file():
            pytest.skip("Chromium is not installed")
        browser = client.chromium.launch(executable_path=executable)
        page = browser.new_page()
        page.set_content(report())
        view = page.locator("#view")
        assert view.locator("img").count() == 1
        assert view.locator("svg, .ev-focus, .ev-legend").count() == 0
        assert view.locator('[data-eval="reference"]').inner_text() == "A"
        assert view.locator('[data-eval="prediction"]').inner_text() == "B"
        page.select_option("#eval-sample", index=1)
        assert view.locator("svg rect").count() == 2
        view.locator(".ev-gt button").click()
        assert "GT 1 ↔ 预测 1" in view.inner_text()
        for media in ('<div data-eval="media"></div>', ""):
            page.set_content(report(media + '<div data-eval="prediction"></div>'))
            page.select_option("#eval-sample", index=1)
            assert view.locator("img").count() == 1
            assert view.locator("svg, .ev-focus, .ev-legend").count() == 0
        browser.close()


def test_baseline_rejects_ambiguous_samples_and_unsafe_layout_or_image():
    row = {"id": "sample", "media": ["img"]}
    with pytest.raises(ValueError, match="unique"):
        render_baseline_report([row, row], {})
    with pytest.raises(ValueError, match="embedded"):
        render_baseline_report(
            [row], {}, media_urls={"img": "https://example.invalid/a.png"}
        )
    with pytest.raises(ValueError, match="Unsupported"):
        render_baseline_report([row], {}, report_html="<script>bad()</script>")
