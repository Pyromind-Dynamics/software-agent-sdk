"""Collect terminal checkpoint reports for the final Eval comparison."""

import json
from pathlib import PurePosixPath

from pyromind_common.platform.evaluation_jobs import (
    bind_checkpoint_metric_step,
    can_repair_evaluation,
    digest,
    rank_checkpoint_reports,
)
from pyromind_runtime.application.project_observations import (
    baseline_evaluation_metrics,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
)


def checkpoint_submission_blocker(receipt: dict) -> str | None:
    if receipt.get("phase") != "waiting_submission":
        return None
    reason = receipt.get("reason")
    if reason == "evaluation_input_binding_mismatch":
        return "评测尚未提交，请核对当前训练轮次、检查点模型和已批准的评测数据与配置。"
    if reason == "The bound evaluation dataset is unavailable":
        return "暂时无法读取绑定的评测数据。"
    if reason == "Platform HTML validation failed":
        error = str(receipt.get("error") or "")
        if error.endswith("Playwright is unavailable in the Eval sandbox"):
            return "Eval 沙箱缺少 Playwright，无法验收评测报告。"
        if error.endswith("Chromium is unavailable in the Eval sandbox"):
            return "Eval 沙箱缺少 Chromium，无法验收评测报告。"
        if error.endswith(
            "Chromium could not initialize its writable configuration directory"
        ):
            return "Eval 沙箱的 Chromium 无法初始化配置目录，暂时无法验收评测报告。"
        if error.endswith("Chromium could not load the Eval sandbox fonts"):
            return "Eval 沙箱的 Chromium 无法加载字体，暂时无法验收评测报告。"
        return "评测报告未通过浏览器验收。"
    return None


def comparison_evidence(
    watch: dict, attempts: list[dict], steps: set[int]
) -> list[dict] | None:
    latest: dict[int, dict] = {}
    for row in attempts:
        if (
            row["training_run"] != watch["training_run"]
            or not checkpoint_attempt_matches(watch, row)
            or row["kind"] != "checkpoint"
            or row["step"] not in steps
        ):
            continue
        # The ledger returns registration order; alias nodes have separate counters.
        latest[row["step"]] = row
    if (
        not steps
        or set(latest) != steps
        or any(
            row["status"] not in {"completed", "failed"} or can_repair_evaluation(row)
            for row in latest.values()
        )
    ):
        return None
    return [
        {
            "attempt_id": row["id"],
            "step": step,
            "checkpoint": row["checkpoint"],
            "model_path": row["config"].get("model_path"),
            "status": row["status"],
            "report_path": row["receipt"].get("report_path"),
            "platform_url": row["receipt"].get("platform_url"),
            "script_sha256": row["receipt"].get("script_sha256"),
            "verified_execution": row["receipt"].get("verified_execution"),
            "verified_sample_ids_sha256": row["receipt"].get(
                "verified_sample_ids_sha256"
            ),
            "predictions_path": row["receipt"].get("predictions_path"),
            "metrics": bind_checkpoint_metric_step(
                row["receipt"].get("aggregate_metrics") or {},
                (row["receipt"].get("verified_execution") or {}).get("step"),
            )
            or row["receipt"].get("sample_metrics", []),
            "error": row["receipt"].get("error"),
        }
        for step, row in sorted(latest.items())
    ]


def checkpoint_attempt_matches(watch: dict, row: dict) -> bool:
    """Keep legacy stage-scoped and task-scoped retries in one frozen dataset."""
    config = watch["config"]
    nodes = {config["node_id"], *config.get("node_aliases", [])}
    if row["node"] not in nodes:
        return False
    return all(
        row["config"].get(key) == config.get(key)
        for key in ("sample_data", "recipe", "rubric", "layout")
        if key in config
    )


def load_checkpoint_baseline(
    storage: EvaluationStorage, reference: dict, reports: list[dict]
) -> dict | None:
    completed = [row for row in reports if row["status"] == "completed"]
    expected = reference.get("sample_ids_sha256")
    if (
        not completed
        or not expected
        or any(row.get("verified_sample_ids_sha256") != expected for row in completed)
    ):
        return None
    try:
        data = json.loads(storage.read(reference["metrics_path"]))
    except (EvaluationStorageMissingError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("total") != reference["num_samples"]:
        return None
    metrics = baseline_evaluation_metrics(data)
    return {**reference, "metrics": [item.model_dump(mode="json") for item in metrics]}


def deliver_checkpoint_comparison(
    storage: EvaluationStorage,
    watch: dict,
    reports: list[dict],
    result: dict,
    *,
    approved_order: list[str] | None = None,
    selection_criteria: str | None = None,
    baseline: dict | None = None,
) -> dict:
    selected_step = result.get("selected_step")
    selected = next(
        (
            row
            for row in reports
            if row["step"] == selected_step and row["status"] == "completed"
        ),
        None,
    )
    if type(selected_step) is not int or selected is None:
        raise ValueError("Eval summary must select a completed checkpoint")
    ranking = rank_checkpoint_reports(reports, approved_order=approved_order)
    if approved_order is not None and ranking is None:
        raise ValueError("Approved ranking requires a numeric value for each metric")
    if ranking is not None and selected_step not in ranking["eligible_steps"]:
        raise ValueError("Eval summary must follow the frozen checkpoint ranking order")
    root = PurePosixPath("/evaluations/reports") / (
        "checkpoint-comparison-"
        + digest(watch["training_run"] + ":" + watch["config"]["node_id"])[:20]
    )
    comparison = {
        "training_run": watch["training_run"],
        "attempt_ids": [row["attempt_id"] for row in reports],
        "selected_step": selected_step,
        "selected_checkpoint": selected["checkpoint"],
        "selected_model": selected["model_path"],
        "summary": result["summary"],
        "findings": result["findings"],
        "reports": reports,
        "failed_steps": [row["step"] for row in reports if row["status"] == "failed"],
    }
    if selection_criteria:
        comparison["selection_criteria_sha256"] = digest(selection_criteria)
    if baseline is not None:
        comparison["baseline"] = baseline
    if ranking is not None:
        comparison["ranking_order"] = ranking["order"]
    content = json.dumps(comparison, ensure_ascii=False, sort_keys=True)
    path = str(root / f"comparison-{digest(content)[:16]}.json")
    storage.write(path, content.encode())
    return {**comparison, "path": path}
