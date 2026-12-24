from __future__ import annotations

import hashlib
import re
from typing import Any


_OUTPUT_ID = re.compile(r"[0-9a-f]{64}")
_BUSINESS_TOOL_OUTPUT_PREFIX = "business-tool-"
_BUSINESS_TOOL_OUTPUT_SUFFIX = ".txt"


def summarize_evaluation_result(result: dict[str, Any]) -> dict[str, Any]:
    summary = dict(result)
    for key in ("sample_metrics", "atif_paths"):
        if isinstance(values := summary.get(key), list):
            summary.pop(key)
            summary[f"{key}_count"] = len(values)
    metrics = summary.get("aggregate_metrics")
    if isinstance(metrics, dict) and isinstance(metrics.get("rows_detail"), list):
        summary["aggregate_metrics"] = {
            key: value for key, value in metrics.items() if key != "rows_detail"
        }
        summary["aggregate_metrics"]["rows_detail_count"] = len(metrics["rows_detail"])
    return summary


def normalize_utf8_text(text: str) -> str:
    """Match TextEncoder for JSON containing escaped UTF-16 surrogates."""
    if not re.search(r"[\ud800-\udfff]", text):
        return text
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def business_tool_output_id(text: str) -> str:
    normalized = normalize_utf8_text(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def build_business_tool_output_filename(output_id: str) -> str:
    if not _OUTPUT_ID.fullmatch(output_id):
        raise ValueError(
            "output_id must be a 64-character lowercase SHA-256 hex digest"
        )
    return f"{_BUSINESS_TOOL_OUTPUT_PREFIX}{output_id}{_BUSINESS_TOOL_OUTPUT_SUFFIX}"


def parse_business_tool_output_filename(filename: str) -> str | None:
    if not filename.startswith(_BUSINESS_TOOL_OUTPUT_PREFIX) or not filename.endswith(
        _BUSINESS_TOOL_OUTPUT_SUFFIX
    ):
        return None
    output_id = filename[
        len(_BUSINESS_TOOL_OUTPUT_PREFIX) : -len(_BUSINESS_TOOL_OUTPUT_SUFFIX)
    ]
    return output_id if _OUTPUT_ID.fullmatch(output_id) else None


def build_business_tool_output_relative_path(output_id: str) -> str:
    filename = build_business_tool_output_filename(output_id)
    return f"pi/terminal-output/{filename}"
