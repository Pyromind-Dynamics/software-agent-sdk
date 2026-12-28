"""Render sampled Init predictions with the same presentation slots as a Watch."""

from __future__ import annotations

import math
import re

from pyromind_common.platform.evaluation_html import render_evaluation


BASELINE_MEDIA_LIMIT = 8 * 1024 * 1024
_IMAGE = re.compile(r"data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/]+={0,2}")


def baseline_layout(dataset_config: dict, *, has_media: bool = False) -> str:
    """Use a reusable layout even before the first scoring pass is available."""
    comparison = (
        '<div data-eval="comparison"></div>'
        if has_media or dataset_config.get("media_field")
        else (
            '<section class="columns">'
            '<div class="panel"><h3>参考答案</h3>'
            '<div data-eval="reference"></div></div>'
            '<div class="panel"><h3>模型预测</h3>'
            '<div data-eval="prediction"></div></div>'
            "</section>"
        )
    )
    return (
        '<div class="panel"><h3>输入</h3><div data-eval="input"></div></div>'
        + comparison
        + '<section class="columns">'
        '<div class="panel"><div data-eval="scores"></div></div>'
        '<div class="panel"><h3>评分依据</h3><div data-eval="criteria"></div></div>'
        '<div class="panel"><h3>分项指标</h3><div data-eval="metrics"></div></div>'
        "</section>"
    )


def _user_text(sample: dict, config: dict) -> str:
    field = config.get("user_prompt_field")
    messages_field = config.get("messages_field")
    messages = sample.get(messages_field or "messages")
    if isinstance(messages, list) and (messages_field or not field):
        text = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str):
                text.append(content)
            elif isinstance(content, list):
                text.extend(
                    part["text"]
                    for part in content
                    if isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                )
        return "\n".join(text)
    fields = (field,) if field else ("user_prompt", "prompt", "input", "question")
    return next((str(sample[k]) for k in fields if sample.get(k) is not None), "")


def _score(row: dict) -> dict:
    if row.get("error"):
        return {"error": True}
    result = {
        k: row[k]
        for k in ("overall_score", "passed", "metrics", "rubric_results")
        if row.get(k) is not None
    }
    details = row.get("details") or {}
    for key in ("components", "pairs"):
        if key in row or key in details:
            result[key] = row.get(key, details.get(key))
    return result


def render_baseline_report(
    rows: list[dict],
    metrics: dict,
    *,
    report_html: str | None = None,
    dataset_config: dict | None = None,
    media_urls: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Return a standalone preview and the inert layout to retain for later runs."""
    if not 1 <= len(rows) <= 50:
        raise ValueError("A baseline preview requires 1 to 50 predictions")
    config = dataset_config or {}
    urls = media_urls or {}
    asset_ids: dict[str, str] = {}
    remaining = BASELINE_MEDIA_LIMIT
    references = {}
    records = []
    has_media = False
    scored = False
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key or key in references:
            raise ValueError("Baseline preview requires unique sample IDs")
        sample = row.get("sample") or {}
        reference = row.get("reference")
        if reference is None and config.get("reference_field"):
            reference = sample.get(config["reference_field"])
        references[key] = reference
        content = [{"type": "text", "text": _user_text(sample, config)}]
        for path in row.get("media") or []:
            has_media = True
            url = urls.get(path, "") if isinstance(path, str) else ""
            if url and url not in asset_ids and len(url) <= remaining:
                if not _IMAGE.fullmatch(url):
                    raise ValueError("Expected an embedded baseline image")
                asset_ids[url] = f"image-{len(asset_ids) + 1}"
                remaining -= len(url)
            # Keep missing images in position so image_index still identifies the
            # right drawing when just one image of a pair is unavailable.
            asset = asset_ids.get(url, "")
            content.append(
                {"type": "image" if asset else "missing_image", "path": asset}
            )
        score = _score(row)
        scored |= "overall_score" in score or "passed" in score
        records.append(
            {
                "atif": {
                    "trajectory_id": key,
                    "steps": [
                        {"role": "user", "content": content},
                        {"role": "assistant", "content": row.get("prediction")},
                    ],
                    "extra": {"eval": score},
                }
            }
        )
    summary = {
        key: value
        for key, value in {**metrics.get("aggregate_metrics", {}), **metrics}.items()
        if type(value) in (float, int) and math.isfinite(value)
    }
    if "total" in summary:
        summary["num_samples"] = summary["total"]
    fragment = (
        baseline_layout(config, has_media=has_media)
        if report_html is None
        else report_html
    )
    if not fragment.strip():
        raise ValueError("Empty baseline report layout")
    rules = {k: metrics[k] for k in ("criteria", "aggregation") if k in metrics}
    html = render_evaluation(
        "multimodal" if has_media else "single-turn",
        records,
        hosted=False,
        storage_assets={asset: url for url, asset in asset_ids.items()},
        report_html=fragment,
        evidence={
            **rules,
            "baseline": True,
            "unscored": not scored,
            "metrics": summary,
            "references": references,
        },
    )
    return html, fragment
