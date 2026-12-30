"""Collect terminal checkpoint reports for the final Eval comparison."""

import hashlib
import json
import math
from pathlib import PurePosixPath

from pyromind_common.platform.evaluation_jobs import (
    bind_checkpoint_metric_step,
    digest,
    executable_evaluation_script,
    matches_frozen_preflight,
    rank_checkpoint_reports,
    run_output_path,
    sample_envelope,
    sample_ids_digest,
)
from pyromind_common.platform.frozen_checkpoint import (
    frozen_checkpoint_script,
    previous_diagnostic_worker,
    previous_length_worker,
)
from pyromind_common.platform.inspection import workflow_execution_state
from pyromind_runtime.application.project_observations import (
    baseline_evaluation_metrics,
    init_replay_comparison,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


def checkpoint_submission_blocker(receipt: dict) -> str | None:
    phase = receipt.get("phase")
    if phase in {"creating_job", "creating_run"}:
        target = "Eval Job" if phase == "creating_job" else "Eval Run"
        failure = receipt.get("submission_failure") or {}
        if "ambiguous" in str(receipt.get("reason", "")):
            return f"{target} 查询结果不唯一，已暂停提交以避免重复。"
        if failure.get("delivery") == "capacity_rejected":
            return f"{target} 提交受限，系统将等待名额并核对平台记录后自动重试。"
        if failure.get("delivery") == "not_sent":
            return f"{target} 建连失败，请求未发出。系统将核对平台记录后自动重试。"
        status = failure.get("http_status")
        hint = f"（HTTP {status}）" if status else ""
        return f"{target} 提交结果待确认{hint}，正在核对平台回执，暂不重复提交。"
    if phase != "waiting_submission":
        return None
    reason = receipt.get("reason")
    if reason == "evaluation_capacity":
        return "等待评测名额。"
    if reason == "awaiting_checkpoint_script_verification":
        return (
            f"等待第 {receipt['pilot_step']} 步的评分脚本通过验证。"
            if receipt.get("pilot_step") is not None
            else "等待首个检查点的评分脚本通过验证。"
        )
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


def comparison_watch(watch: dict, attempts: list[dict], steps: set[int]) -> dict:
    """Use a complete task-scoped rescore instead of mixing it with a legacy stage."""
    config = watch["config"]
    aliases = set(config.get("node_aliases", ())) - {config["node_id"]}
    if not config.get("managed") or len(aliases) != 1 or not steps:
        return watch
    original, latest = {}, {}
    for row in attempts:
        if (
            row["training_run"] != watch["training_run"]
            or row["kind"] != "checkpoint"
            or row["step"] not in steps
            or row["node"] not in aliases | {config["node_id"]}
        ):
            continue
        if row["node"] == config["node_id"] and checkpoint_attempt_matches(watch, row):
            original[row["step"]] = row
        latest[row["step"]] = row
    if set(original) != steps or not any(
        row["status"] == "failed" for row in original.values()
    ):
        return watch
    rubric = next(iter(latest.values()))["config"].get("rubric")
    if not rubric or rubric == config.get("rubric"):
        return watch
    candidate = {**watch, "config": {**config, "rubric": rubric}}
    for step, row in latest.items():
        receipt = row["receipt"]
        if (
            row["node"] not in aliases
            or not checkpoint_attempt_matches(candidate, row)
            or row["checkpoint"] != original[step]["checkpoint"]
            or row["config"].get("model_path")
            != original[step]["config"].get("model_path")
            or not receipt.get("script_sha256")
            or not receipt.get("verified_sample_ids_sha256")
            or receipt.get("expected_sample_ids_sha256")
            != receipt["verified_sample_ids_sha256"]
        ):
            return watch
    reports = comparison_evidence(candidate, attempts, steps)
    if not reports or checkpoint_comparison_error(candidate, reports):
        return watch
    return candidate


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
        or any(row["status"] not in {"completed", "failed"} for row in latest.values())
    ):
        return None
    return [
        _comparison_report(watch, row, verified_checkpoint_execution(row))
        for _step, row in sorted(latest.items())
    ]


def _comparison_report(watch: dict, row: dict, identity: dict | None) -> dict:
    receipt = row["receipt"]
    step = row["step"]
    return {
        "attempt_id": row["id"],
        "step": step,
        "checkpoint": row["checkpoint"],
        "model_path": row["config"].get("model_path"),
        "status": row["status"],
        "report_path": receipt.get("report_path"),
        "platform_url": receipt.get("platform_url"),
        "script_sha256": receipt.get("script_sha256"),
        "dataset_sha256": receipt.get("dataset_sha256"),
        **(
            {
                "reward_manifest_sha256": receipt.get("reward_manifest_sha256"),
            }
            if watch["config"].get("frozen_reward")
            else {}
        ),
        "verified_execution": identity,
        "verified_sample_ids_sha256": receipt.get("verified_sample_ids_sha256"),
        "predictions_path": receipt.get("predictions_path"),
        "metrics": bind_checkpoint_metric_step(
            receipt.get("aggregate_metrics") or {},
            step if identity else None,
        )
        or receipt.get("sample_metrics", []),
        "error": receipt.get("error"),
    }


def verified_checkpoint_execution(row: dict) -> dict | None:
    """Match a published platform report to the exact checkpoint request."""
    receipt = row["receipt"]
    if receipt.get("phase") != "report_ready":
        return None
    identity = _execution_identity(row)
    proof = receipt.get("scoring_proof")
    # A contradictory full score cannot be used even by a fresh analysis.
    # Older receipts can hash more than the published aggregate.
    if (
        isinstance(proof, dict)
        and proof.get("complete_aggregate") is True
        and not _matches_scoring_proof(
            receipt, identity, receipt.get("aggregate_metrics")
        )
    ):
        return None
    return identity


def _execution_identity(row: dict) -> dict | None:
    receipt, config = row["receipt"], row["config"]
    identity = receipt.get("verified_execution")
    if (
        not receipt.get("run_id")
        or not isinstance(identity, dict)
        or identity.get("run_id") != receipt["run_id"]
        or identity.get("stage") != row["node"]
        or config.get("node_id") != row["node"]
        or not isinstance(config.get("model_path"), str)
        or not config["model_path"]
        or identity.get("model_path") != config["model_path"]
        or any(
            config.get(key) != row[key] or identity.get(key) != row[key]
            for key in ("training_run", "step", "checkpoint")
        )
    ):
        return None
    return identity


def _matches_scoring_proof(
    receipt: dict, identity: dict | None, metrics: dict | None
) -> bool:
    proof = receipt.get("scoring_proof")
    return bool(
        identity
        and receipt.get("scoring_verified") is True
        and isinstance(proof, dict)
        and proof.get("execution") == identity
        and receipt.get("script_sha256")
        and proof.get("script_sha256") == receipt["script_sha256"]
        and receipt.get("dataset_sha256")
        and proof.get("dataset_sha256") == receipt["dataset_sha256"]
        and receipt.get("verified_sample_ids_sha256")
        and proof.get("sample_ids_sha256") == receipt["verified_sample_ids_sha256"]
        and receipt.get("expected_sample_ids_sha256") == proof["sample_ids_sha256"]
        and receipt.get("expected_sample_count")
        and receipt["expected_sample_count"] == proof.get("num_samples")
        and isinstance(metrics, dict)
        and metrics.get("num_samples") == proof["num_samples"]
        and digest(json.dumps(metrics, sort_keys=True)) == proof.get("metrics_sha256")
    )


def verified_comparison_inputs(
    watch: dict,
    rows: list[dict],
    steps: set[int],
    candidates: dict[str, dict] | None = None,
) -> list[dict] | None:
    """Check score proofs before drafting and again against actual publication.

    A projection with in-flight candidates is only a model input, never
    delivery evidence. Without candidates, every report must be published.
    """
    config = watch["config"]
    if not config.get("managed") or not steps:
        return None
    latest = latest_watch_attempts(watch, rows)
    if set(latest) != steps:
        return None
    pending = False
    reports = []
    for _, row in sorted(latest.items()):
        receipt = row["receipt"]
        identity = _execution_identity(row)
        if not identity:
            return None
        report = _comparison_report(watch, row, identity)
        if row["status"] == "waiting" and receipt.get("phase") == "waiting_report":
            metrics = candidates.get(row["id"]) if candidates else None
            if not metrics:
                return None
            pending = True
            # Project the deterministic Run destination only inside this
            # isolated model input. The real path must match after publication.
            report.update(
                status="completed",
                metrics=metrics,
                report_path=f"/evaluations/reports/run-{identity['run_id']}/report.html",
            )
        elif row["status"] != "completed" or receipt.get("phase") != "report_ready":
            return None
        if not _matches_scoring_proof(receipt, identity, report["metrics"]):
            return None
        if (reward := config.get("frozen_reward")) and (
            receipt["scoring_proof"].get("complete_aggregate") is not True
            or not matches_frozen_preflight(receipt)
            or report["metrics"].get("reward_manifest_sha256")
            != reward["manifest_sha256"]
        ):
            return None
        reports.append(report)
    if (
        pending != (candidates is not None)
        or len({r["dataset_sha256"] for r in reports}) != 1
    ):
        return None
    if checkpoint_comparison_error(watch, reports):
        return None
    return reports


def _same_scoring_script(config: dict, reports: list[dict]) -> bool:
    scripts = {row.get("script_sha256") for row in reports}
    if len(scripts) == 1:
        return True
    reward = config.get("frozen_reward")
    if not config.get("managed") or not reward:
        return False
    descriptor = sample_envelope(config.get("sample_data") or "")
    if not isinstance(descriptor, dict):
        return False
    # Rebuild only known diagnostics and truncation guard variants from the
    # same descriptor and frozen Reward. Neither changes the scoring function.
    try:
        expected = set()
        for legacy in (False, True):
            source = frozen_checkpoint_script(
                reward, descriptor=descriptor, legacy_diagnostics=legacy
            )
            script = executable_evaluation_script(source, require_sample_loader=True)
            for variant in (script, previous_length_worker(script)):
                if variant is None:
                    continue
                expected.add(digest(variant))
                if previous := previous_diagnostic_worker(variant):
                    expected.add(digest(previous))
    except (OSError, SyntaxError, ValueError):
        return False
    return scripts <= expected


def checkpoint_comparison_error(watch: dict, reports: list[dict]) -> str | None:
    """Validate the complete set of terminal attempts before ranking any of them."""
    if not reports:
        return "No checkpoint completed evaluation"
    failed = [str(r.get("step", "?")) for r in reports if r["status"] != "completed"]
    if failed:
        return f"平台 Eval 未成功，请重试步骤 {', '.join(failed)} 后再选模。"
    config = watch["config"]
    if reward := config.get("frozen_reward"):
        if any(
            row.get("reward_manifest_sha256") != reward["manifest_sha256"]
            or not row.get("dataset_sha256")
            or not row.get("verified_sample_ids_sha256")
            or not row.get("script_sha256")
            for row in reports
        ):
            return "缺少一致的冻结 Reward、验证集或评分脚本回执。"
        if len({row["dataset_sha256"] for row in reports}) != 1:
            return "各 checkpoint 的固定验证集内容不一致。"
        if rank_checkpoint_reports(reports) is None:
            return "缺少可比较的冻结 Reward 选模指标。"
    if config.get("managed"):
        runs = set()
        nodes = {config["node_id"], *config.get("node_aliases", [])}
        directory = watch.get("directory")
        for report in reports:
            step = report["step"]
            identity = report.get("verified_execution")
            run_id = identity.get("run_id") if isinstance(identity, dict) else None
            if (
                not isinstance(identity, dict)
                or not run_id
                or str(run_id) in runs
                or not report.get("report_path")
                or not report.get("model_path")
                or identity.get("training_run") != watch["training_run"]
                or identity.get("stage") not in nodes
                or any(
                    identity.get(key) != report[key]
                    for key in ("step", "checkpoint", "model_path")
                )
                or (
                    directory
                    and report["checkpoint"] != f"{directory}/checkpoint-{step}"
                )
            ):
                return f"步骤 {step} 的平台 Eval 回执未通过核验，请重试该步骤后再选模。"
            runs.add(str(run_id))
    if not _same_scoring_script(config, reports):
        return "各步骤的评分脚本不一致，请使用相同的评分脚本重试平台 Eval 后再选模。"
    if len({row.get("verified_sample_ids_sha256") for row in reports}) > 1:
        return "各步骤的评测样本不一致，请使用相同的评测样本重试平台 Eval 后再选模。"
    return None


def latest_watch_attempts(watch: dict, rows: list[dict]) -> dict[int, dict]:
    """Registration order spans both stage and task aliases."""
    config = watch["config"]
    nodes = {config["node_id"], *config.get("node_aliases", [])}
    latest = {
        row["step"]: row
        for row in rows
        if row["training_run"] == watch["training_run"]
        and row["kind"] == "checkpoint"
        and row["node"] in nodes
        and row["checkpoint"] == f"{watch['directory']}/checkpoint-{row['step']}"
    }
    # Filtering before grouping can resurrect a failure superseded by a rescore.
    return {
        step: row
        for step, row in latest.items()
        if checkpoint_attempt_matches(watch, row)
    }


def retryable_watch_attempts(watch: dict, latest: dict[int, dict]) -> list[dict]:
    """Retry only confirmed failed platform runs, never missing models or cancels."""
    if not watch["config"].get("managed") or not watch["config"].get("frozen_reward"):
        return []
    return [
        row
        for _, row in sorted(latest.items())
        if row["status"] == "failed"
        and row["receipt"].get("phase") == "failed"
        and row["receipt"].get("run_id")
        and not row["receipt"].get("live")
        and not row["receipt"].get("canceled")
        and (
            not row["receipt"].get("task_status")
            or workflow_execution_state(str(row["receipt"]["task_status"]))
            in {"failed", "succeeded"}
        )
        and row["receipt"].get("reason") != "superseded"
    ]


def checkpoint_attempt_matches(watch: dict, row: dict) -> bool:
    """Keep legacy stage-scoped and task-scoped retries in one frozen dataset."""
    config = watch["config"]
    nodes = {config["node_id"], *config.get("node_aliases", [])}
    if row["node"] not in nodes:
        return False
    if any(
        row["config"].get(key) != config.get(key)
        for key in ("frozen_reward", "report_html")
    ):
        return False
    return all(
        row["config"].get(key) == config.get(key)
        for key in ("sample_data", "recipe", "rubric", "layout")
        if key in config
    )


def _score_saved_init(
    storage: EvaluationStorage, reference: dict, completed: list[dict]
) -> dict | None:
    """Replay only an explicit, reproducible exact-match rule, never a preview."""
    metrics = completed[0].get("metrics")
    rule = metrics.get("exact_match_rule") if isinstance(metrics, dict) else None
    if (
        not isinstance(rule, dict)
        or set(rule) != {"reference_field", "metric", "case_sensitive"}
        or not reference.get("predictions_sha256")
        or not reference.get("dataset_sha256")
    ):
        return None
    field, metric = rule["reference_field"], rule["metric"]
    sensitive = rule["case_sensitive"]
    if type(sensitive) is not bool or not all(
        isinstance(key, str) and key.strip() for key in (field, metric)
    ):
        return None

    def predictions(raw: bytes) -> list[dict]:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if (
            not rows
            or len(rows) != reference["num_samples"]
            or any(
                not isinstance(row, dict)
                or row.get("error")
                or not isinstance(row.get("prediction"), str)
                for row in rows
            )
            or sample_ids_digest(rows) != reference["sample_ids_sha256"]
        ):
            raise ValueError("Incomplete prediction evidence")
        return rows

    def normalize(value: object) -> str:
        text = str(value).strip()
        return text if sensitive else text.casefold()

    answers: dict[str, str] = {}

    def score(rows: list[dict]) -> float:
        return sum(
            normalize(row["prediction"]) == answers[row["id"]] for row in rows
        ) / len(rows)

    directory = PurePosixPath(reference["metrics_path"]).parent
    path = str(directory / "predictions.jsonl")
    try:
        report = json.loads(storage.read(str(directory / "report.json")))
        if (
            not isinstance(report, dict)
            or report.get("status") != "succeeded"
            or report.get("scoring_status") != "unscored"
            or report.get("predictions_sha256") != reference["predictions_sha256"]
        ):
            return None
        raw = storage.read(path)
        if hashlib.sha256(raw).hexdigest() != reference["predictions_sha256"]:
            return None
        saved = predictions(raw)
        for row in saved:
            sample = row.get("sample")
            if (
                not isinstance(sample, dict)
                or str(sample[reference["id_field"]]) != row["id"]
            ):
                return None
            answer = sample.get(field)
            if type(answer) not in (str, int, float, bool) or not normalize(answer):
                return None
            answers[row["id"]] = normalize(answer)
        for row in completed:
            values = row["metrics"]
            if (
                not isinstance(values, dict)
                or values.get("exact_match_rule") != rule
                or type(values.get(metric)) not in (int, float)
                or not 0 <= values[metric] <= 1
                or not isinstance(row.get("verified_execution"), dict)
                or not isinstance(row.get("predictions_path"), str)
            ):
                return None
            source = run_output_path(
                row["verified_execution"]["run_id"], row["predictions_path"]
            )
            if not math.isclose(
                score(predictions(storage.read(source))), values[metric], abs_tol=5e-7
            ):
                return None
    except (
        EvaluationStorageMissingError,
        EvaluationStorageUnavailableError,
        KeyError,
        ValueError,
    ):
        return None
    result = {**reference, "predictions_path": path, "exact_match_rule": rule}
    result.pop("metrics_path")
    result["metrics"] = [
        {"label": "evaluated_samples", "value": len(saved), "unit": "number"},
        {"label": metric, "value": score(saved), "unit": "ratio"},
    ]
    return result


def load_checkpoint_baseline(
    storage: EvaluationStorage, reference: dict, reports: list[dict]
) -> dict | None:
    completed = [row for row in reports if row["status"] == "completed"]
    expected = reference.get("sample_ids_sha256")
    dataset = reference.get("dataset_sha256")
    reward = reference.get("reward_manifest_sha256")
    if (
        not completed
        or not expected
        or (reward and not dataset)
        or any(
            row.get("verified_sample_ids_sha256") != expected
            or (dataset and row.get("dataset_sha256") != dataset)
            or (reward and row.get("reward_manifest_sha256") != reward)
            for row in completed
        )
    ):
        return None
    try:
        raw_metrics = storage.read(reference["metrics_path"])
        data = json.loads(raw_metrics)
    except EvaluationStorageMissingError:
        return None if reward else _score_saved_init(storage, reference, completed)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    if reward:
        if reference.get("metrics_sha256"):
            if hashlib.sha256(raw_metrics).hexdigest() != reference["metrics_sha256"]:
                return None
        else:
            steps = data.get("steps")
            if (
                data.get("run_id") != reference["scoring_run_id"]
                or data.get("reward_manifest_sha256") != reward
                or not isinstance(steps, list)
                or len(steps) != 1
                or not isinstance(steps[0], dict)
                or steps[0].get("role") != "baseline"
            ):
                return None
            data = steps[0].get("metrics")
            if (
                not isinstance(data, dict)
                or data.get("request_count") != 0
                or data.get("source_sha256") != reference["predictions_sha256"]
                or data.get("mean_overall_score") is None
                or data.get("pass_rate") is None
            ):
                return None
    if data.get("total") != reference["num_samples"]:
        return None
    metrics = baseline_evaluation_metrics(data)
    values = [item.model_dump(mode="json") for item in metrics]
    if reward or (
        type(data.get("pass_rate")) in (int, float) and 0 <= data["pass_rate"] <= 1
    ):
        values.append(
            {"label": "pass_rate", "value": data["pass_rate"], "unit": "ratio"}
        )
    return {**reference, "metrics": values}


def checkpoint_selection_ranking(
    watch: dict, reports: list[dict], *, approved_order: list[str] | None = None
) -> dict | None:
    if not watch["config"].get("frozen_reward"):
        return rank_checkpoint_reports(reports, approved_order=approved_order)
    ranking = rank_checkpoint_reports(reports)
    if not ranking or (approved_order and approved_order != ranking["order"]):
        return None
    # Keep identical scores deterministic when replaying the same comparison.
    return {**ranking, "eligible_steps": ranking["eligible_steps"][:1]}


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
    error = checkpoint_comparison_error(watch, reports)
    if error:
        raise ValueError(error)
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
    ranking = checkpoint_selection_ranking(
        watch, reports, approved_order=approved_order
    )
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
        if replay := init_replay_comparison(baseline, selected, ranking["order"]):
            fmt = ".2%" if replay["unit"] == "ratio" else ".8g"
            finding = (
                f"用本轮评分脚本复算了 Init 保存的 {replay['num_samples']} 条预测。"
                f"基模的 {replay['metric']} 为 {replay['init_value']:{fmt}}，"
                f"第 {selected_step} 步为 {replay['selected_value']:{fmt}}。"
            )
            comparison["findings"] = [finding, *result["findings"][:7]]
    content = json.dumps(comparison, ensure_ascii=False, sort_keys=True)
    path = str(root / f"comparison-{digest(content)[:16]}.json")
    storage.write(path, content.encode())
    return {**comparison, "path": path}
