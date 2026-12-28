"""Build a standalone report using the pinned trajectory_viewer layout assets."""

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal, get_args
from xml.etree import ElementTree


Layout = Literal[
    "single-turn", "multi-turn", "multimodal", "pcb", "defect", "web-agent"
]
VIEWER = Path(__file__).with_name("trajectory_viewer")
SCRIPTS = (
    "base/page.js",
    "js/registry.js",
    "js/schema.js",
    "js/normalize.js",
    "js/adapters/to_atif.js",
    "js/adapters/atif.js",
    "js/stage/mutations.js",
    "js/fallback.js",
    "js/plugins/chat.js",
    "js/plugins/file_tree.js",
    "js/shell.js",
    "base/scene.js",
)


def report_error_kind(error: str) -> str:
    detail = error.casefold()
    if any(
        tag in detail
        for tag in (
            "playwright is unavailable",
            "chromium is unavailable",
            "could not initialize",
            "sandbox fonts",
            "javascript validator could not start",
            "browser executable",
            "browser runtime",
        )
    ):
        return "browser_environment"
    if any(
        tag in detail
        for tag in ("message media", "message image", "visible image", "image asset")
    ):
        return "report_media"
    if any(
        tag in detail
        for tag in (
            "sandbox",
            "workspace",
            "timed out",
            "timeout",
            "connection",
            "http",
        )
    ):
        return "browser_transport"
    return "report_content"


class InvalidEvaluationHtml(ValueError):
    pass


@dataclass(frozen=True)
class EvaluationHtml:
    hosted: str
    local: str | None = None
    records: list[dict] = field(default_factory=list)
    storage_root: str | None = None
    storage_assets: dict[str, str] = field(default_factory=dict)
    hosted_asset_paths: dict[str, str] = field(default_factory=dict)
    # The report may contain only a preview of the samples in the run manifest.
    scored_sample_count: int | None = None
    standalone: bool = False


class _ReportDocument(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.doctype = False
        self.elements: dict[str, list[str]] = {}
        self.scripts: list[tuple[dict[str, str | None], str]] = []
        self.script_attributes: dict[str, str | None] | None = None
        self.script_parts: list[str] = []

    def handle_decl(self, decl: str) -> None:
        self.doctype = decl.lower() == "doctype html"

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if element_id := attributes.get("id"):
            self.elements.setdefault(element_id, []).append(tag)
        if tag == "script":
            self.script_attributes = attributes

    def handle_data(self, data: str) -> None:
        if self.script_attributes is not None:
            self.script_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self.script_attributes is not None:
            self.scripts.append((self.script_attributes, "".join(self.script_parts)))
            self.script_attributes = None
            self.script_parts.clear()


@lru_cache(maxsize=12)
def _check_report_javascript(source: str) -> None:
    try:
        result = subprocess.run(
            ["node", "--check", "-"],
            input=source,
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
            env={"PATH": os.environ.get("PATH", os.defpath)},
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise InvalidEvaluationHtml("JavaScript validator could not start") from error
    if result.returncode != 0:
        detail = next(
            (
                line
                for line in result.stderr.splitlines()
                if line.startswith("SyntaxError:")
            ),
            "JavaScript checker rejected the bundled template",
        )
        raise InvalidEvaluationHtml(detail)


def stored_report_inputs(html: str) -> tuple[dict, list[dict]]:
    """Recover only the inert JSON blocks from an authenticated local report."""
    document = _ReportDocument()
    document.feed(html)
    document.close()
    blocks = {
        attrs["id"]: json.loads(content)
        for attrs, content in document.scripts
        if attrs.get("type") == "application/json"
        and attrs.get("id") in ("config", "records")
    }
    return blocks["config"]["storageAssets"], blocks["records"]


def validate_evaluation_html(
    html: str,
    layout: Layout,
    *,
    hosted: bool,
    records: list[dict],
    placeholder: bool = False,
) -> None:
    document = _ReportDocument()
    document.feed(html)
    document.close()
    if (
        not document.doctype
        or document.elements.get("view") != ["div"]
        or document.elements.get("eval-sample") != ["select"]
        or document.elements.get("config") != ["script"]
        or document.elements.get("records") != ["script"]
        or document.script_attributes is not None
        or len(document.scripts) != 3
    ):
        raise InvalidEvaluationHtml("Report is missing a unique viewer or script block")

    (
        (config_attrs, config_data),
        (records_attrs, report_data),
        (script_attrs, script),
    ) = document.scripts
    if (
        config_attrs != {"id": "config", "type": "application/json"}
        or records_attrs != {"id": "records", "type": "application/json"}
        or script_attrs
        or not script.strip()
    ):
        raise InvalidEvaluationHtml("Invalid report script blocks")
    try:
        configuration = json.loads(config_data)
        embedded = json.loads(report_data)
    except ValueError as error:
        raise InvalidEvaluationHtml("Report contains invalid JSON") from error
    if (
        not isinstance(configuration, dict)
        or configuration.get("layout") != layout
        or configuration.get("hosted") is not hosted
        or configuration.get("placeholder") is not placeholder
        or not isinstance(configuration.get("storageAssets"), dict)
        or embedded != ([] if hosted else records)
    ):
        raise InvalidEvaluationHtml(
            "Report configuration or embedded ATIF data differs"
        )
    _check_report_javascript(script)


_REPORT_TAGS = {"section", "div", "h2", "h3", "p", "span", "strong", "small"}
_REPORT_SLOTS = {
    "media",
    "comparison",
    "reference",
    "prediction",
    "input",
    "scores",
    "criteria",
    "metrics",
}


def validate_report_fragment(value: str) -> str:
    """Validate the Agent's inert markup before persisting a Watch or rendering it."""
    if len(value) > 12288 or any(token in value for token in ("<!", "<?", "/>")):
        raise ValueError("Use closed HTML elements without declarations")
    try:
        root = ElementTree.fromstring(f"<section>{value}</section>")
    except ElementTree.ParseError as exc:
        raise ValueError("Use well-formed HTML with closing tags") from exc
    slots = set()
    pending = [(root, 0)]
    count = 0
    while pending:
        el, depth = pending.pop()
        count += 1
        if count > 128 or depth > 10 or el.tag not in _REPORT_TAGS:
            raise ValueError("Unsupported Eval report element or nesting")
        attrs = dict(el.attrib)
        layout = attrs.pop("class", None)
        if layout is not None and layout not in {"columns", "panel", "stack"}:
            raise ValueError("Use columns, panel or stack for report layout")
        slot = attrs.pop("data-eval", None)
        if slot is not None:
            if len(el) or (el.text or "").strip() or slot in slots:
                raise ValueError("Use each empty data-eval slot at most once")
            if slot not in _REPORT_SLOTS and not re.fullmatch(
                r"(?:score|aggregate)\.[\w.-]{1,80}", slot
            ):
                raise ValueError("Unknown data-eval slot")
            slots.add(slot)
        if slot == "comparison":
            scale = attrs.pop("data-scale", "1000")
            lines = attrs.pop("data-lines", "")
            if not re.fullmatch("[1-9][0-9]{0,6}", scale) or not re.fullmatch(
                r"[\w .,-]{0,256}", lines
            ):
                raise ValueError("Invalid annotation scale or line types")
        if "data-metrics" in attrs:
            raise ValueError(
                'Remove data-metrics. Use data-eval="metrics" for per-sample '
                'values or one empty data-eval="aggregate.FIELD" per total.'
            )
        if attrs:
            raise ValueError(
                "No scripts, links or other attributes in Eval reports. "
                "Use only class and data-eval, plus data-scale and data-lines "
                "on comparison."
            )
        pending.extend((child, depth + 1) for child in el)
    if {"media", "comparison"} <= slots:
        raise ValueError("Use either media or comparison to display images")
    if not slots.intersection({"prediction", "comparison"}):
        raise ValueError("Include a prediction or comparison slot")
    return value


def preview_references(
    records: list[dict],
    samples: list[dict],
    predictions: list[dict],
    reference_field: str,
) -> dict:
    """Never align an annotation to a preview by row position."""
    by_id = {
        row["id"]: row.get("prediction")
        for row in predictions
        if isinstance(row.get("id"), str)
    }
    if len(by_id) != len(predictions):
        return {}
    preview: set[str] = set()
    for record in records:
        atif = record["atif"]
        key = atif.get("trajectory_id")
        if not isinstance(key, str) or key not in by_id or key in preview:
            return {}
        answer = next(
            (
                item.get("content", item.get("message"))
                for item in reversed(atif["steps"])
                if isinstance(item, dict)
                and item.get("role", item.get("source")) in ("assistant", "agent")
            ),
            None,
        )
        if answer is None or answer != by_id[key]:
            return {}
        preview.add(key)
    references = {}
    for sample in samples:
        key = sample.get("id", sample.get("sample_id"))
        if not isinstance(key, str) or key not in preview:
            continue
        label = sample.get(reference_field)
        if isinstance(label, list) and len(label) == 1 and isinstance(label[0], dict):
            label = label[0].get("content", label)
        if key in references or label is None or len(json.dumps(label)) > 65536:
            return {}
        references[key] = label
    return references if references.keys() == preview else {}


def render_evaluation(
    layout: Layout,
    records: list[dict],
    *,
    hosted: bool,
    storage_assets: dict[str, str] | None = None,
    placeholder: bool = False,
    report_html: str | None = None,
    evidence: dict | None = None,
) -> str:
    if layout not in get_args(Layout):
        raise ValueError("Unknown evaluation layout")
    if placeholder and (not hosted or records):
        raise ValueError("A placeholder must be hosted and contain no records")

    def json_element(name: str, value: object) -> str:
        try:
            text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise InvalidEvaluationHtml(f"Invalid {name} data in report") from error
        text = text.replace("<", r"\u003c")
        return f'<script type="application/json" id="{name}">{text}</script>'

    fragment = ""
    if placeholder:
        # render.js ignores even platform-injected trajectories until publication.
        # Keep its asset bridge, but omit the unused scene and layout bundles.
        css = (
            "body{margin:0;background:#0b0f17;color:#e6edf7;font:14px system-ui}"
            ".eval-report{max-width:1460px;margin:auto;padding:clamp(12px,2.5vw,28px)}"
        )
        js = (VIEWER / "render.js").read_text()
    else:
        scene = "examples/" + layout
        css = "\n".join(
            (VIEWER / path).read_text()
            for path in (
                "base/style.css",
                "base/host.css",
                scene + "/style.css",
                "base/report.css",
            )
        )
        additional_scripts = ()
        if report_html:
            fragment = (
                '<template id="eval-layout">'
                + validate_report_fragment(report_html)
                + "</template>"
            )
            additional_scripts = ("annotations.js", "presentation.js")
        js = "\n".join(
            (VIEWER / path).read_text()
            for path in (
                *SCRIPTS,
                scene + "/scene.js",
                "pcb-prediction.js",
                *additional_scripts,
                "render.js",
            )
        )
    html = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Eval 报告</title><style>{css}</style></head><body>"
        '<main class="eval-report">'
        '<section class="eval-summary" aria-label="评测摘要" hidden>'
        '<div class="eval-summary-heading"><h1>评测摘要</h1>'
        '<label for="eval-sample">评测样本 <select id="eval-sample"></select></label>'
        "</div>"
        '<p class="eval-task" hidden>评测任务 <span></span></p>'
        '<dl class="eval-metrics" aria-live="polite" hidden></dl>'
        '<details class="eval-raw" hidden><summary>原始指标</summary>'
        "<pre></pre></details></section>"
        '<div id="view"></div></main>'
        + fragment
        + json_element(
            "config",
            {
                "layout": layout,
                "hosted": hosted,
                "placeholder": placeholder,
                "storageAssets": storage_assets or {},
                **({"evidence": evidence or {}} if fragment else {}),
            },
        )
        + json_element("records", records if not hosted else [])
        + f"<script>{js}</script></body></html>"
    )
    validate_evaluation_html(
        html, layout, hosted=hosted, records=records, placeholder=placeholder
    )
    return html
