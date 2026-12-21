"""Build a standalone report using the pinned trajectory_viewer layout assets."""

import json
import os
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal, get_args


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


def render_evaluation(
    layout: Layout,
    records: list[dict],
    *,
    hosted: bool,
    storage_assets: dict[str, str] | None = None,
    placeholder: bool = False,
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
    js = "\n".join(
        (VIEWER / path).read_text()
        for path in (*SCRIPTS, scene + "/scene.js", "pcb-prediction.js", "render.js")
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
        + json_element(
            "config",
            {
                "layout": layout,
                "hosted": hosted,
                "placeholder": placeholder,
                "storageAssets": storage_assets or {},
            },
        )
        + json_element("records", records if not hosted else [])
        + f"<script>{js}</script></body></html>"
    )
    validate_evaluation_html(
        html, layout, hosted=hosted, records=records, placeholder=placeholder
    )
    return html
