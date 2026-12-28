"""Verify the products of a completed generation before using them for planning."""

import hashlib
import json
import math
import re
import statistics
from collections.abc import Callable, Iterator
from pathlib import PurePosixPath
from typing import Any, cast
from uuid import UUID

from pyromind_common.platform.baseline_report import baseline_layout
from pyromind_common.platform.credentials import matches_bound_profile_command
from pyromind_common.platform.evaluation_core import GenerationOptions
from pyromind_common.platform.evaluation_dataset_loader import (
    echomind_load_samples,
    evaluation_sample_source,
)
from pyromind_common.platform.evaluation_html import validate_report_fragment
from pyromind_common.platform.evaluation_jobs import sample_ids_digest
from pyromind_common.platform.workflow_paths import init_inference, iteration_inference
from pyromind_common.platform.workflow_replay import workflow_sha256
from pyromind_runtime.application.model_evaluation_plan import (
    evaluation_role,
    sdk_evaluation_node,
)
from pyromind_runtime.application.sdk_execution_metadata import portable_sdk_workflow
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    BaselineJob,
    BaselineScore,
    CalibrationDifference,
    IterationScoreReceipt,
    PreparationBaseline,
    PreparationState,
    ProjectView,
)
from pyromind_runtime.domain.reward_bundle import RewardBundle
from pyromind_runtime.domain.snapshot import ConversationSnapshot, TimelineOperation
from pyromind_runtime.domain.storage_paths import (
    from_storage_api_path,
    to_storage_api_path,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
    StorageReader,
)


def baseline_evidence(state: PreparationState) -> JsonObject:
    """Return verified facts independently of the operator's narrative."""
    baseline = state.baseline
    if not baseline or baseline.status != "completed":
        return {"status": "missing_evidence", "revision": state.revision}
    root = from_storage_api_path(baseline.output_dir.rstrip("/"))
    request = baseline.request
    evidence: JsonObject = {
        "status": "verified",
        "revision": state.revision,
        "purpose": baseline.purpose,
        "baseline_run_id": baseline.run_id,
        "task_id": baseline.task_id,
        "model": baseline.request.model_path,
        "dataset": from_storage_api_path(baseline.request.dataset_path),
        "baseline_dataset_path": from_storage_api_path(baseline.request.dataset_path),
        "baseline_dataset_sha256": baseline.request.dataset_sha256,
        "output_dir": baseline.output_dir,
        "sample_count": baseline.sample_count,
        "dataset_sha256": baseline.request.dataset_sha256,
        "samples": baseline.total_samples,
        "failed_samples": baseline.failed_samples,
        "init_files": {
            "predictions": f"{root}/predictions.jsonl",
            "report": f"{root}/report.json",
            "manifest": f"{root}/run_manifest.json",
        },
        "input_columns": {
            key: value
            for key, value in request.dataset_mapping.items()
            if key
            in {
                "id_field",
                "media_field",
                "user_prompt_field",
                "system_prompt_field",
                "reference_field",
                "messages_field",
            }
            and isinstance(value, str)
            and 0 < len(value) <= 128
        },
        "task_prompt_sha256": hashlib.sha256(
            request.task_prompt.encode("utf-8")
        ).hexdigest(),
        "max_tokens": request.max_tokens,
        "predictions": root + "/predictions.jsonl",
        "predictions_sha256": baseline.predictions_sha256,
        "report": root + "/report.json",
        "mean_overall_score": baseline.mean_overall_score,
        "evidence_id": baseline.run_id,
    }
    score = baseline.scoring
    if (
        score
        and score.status == "completed"
        and state.approved_reward
        and score.reward_manifest_sha256 == state.approved_reward.manifest_digest
    ):
        evidence.update(
            evidence_id=score.run_id,
            reward_approval_id=state.approved_reward.approval_id,
            score_dir=from_storage_api_path(score.output_dir),
            scored_predictions=from_storage_api_path(score.output_dir)
            + "/steps/0/predictions.jsonl",
            mean_overall_score=score.mean_overall_score,
            calibration_differences=[
                row.model_dump() for row in score.differences[:10]
            ],
        )
    return evidence


def _model_reference(model: str) -> str:
    return to_storage_api_path(model) if model.startswith("/") else model


def verify_baseline(
    baseline: PreparationBaseline, storage: EvaluationStorage
) -> PreparationBaseline:
    root = baseline.output_dir
    report = json.loads(storage.read(f"{root}/report.json"))
    manifest = json.loads(storage.read(f"{root}/run_manifest.json"))
    if (
        report.get("status") != "succeeded"
        or report.get("run_id", baseline.run_id) != baseline.run_id
        or manifest.get("run_id") != baseline.run_id
        or manifest.get("model_reference")
        != _model_reference(baseline.request.model_path)
        or manifest.get("dataset_sha256") != baseline.request.dataset_sha256
        or manifest.get("evaluation_config", {}).get(
            "task_prompt", baseline.request.task_prompt
        )
        != baseline.request.task_prompt
    ):
        raise ValueError("Baseline report does not match the submitted run and inputs")
    raw = storage.read(f"{root}/predictions.jsonl")
    digest = hashlib.sha256(raw).hexdigest()
    if report.get("predictions_sha256", digest) != digest:
        raise ValueError("Baseline predictions fingerprint does not match the report")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = [row["id"] for row in rows]
    config = manifest.get("evaluation_config", {})
    generation = config.get("generation") or {}
    if "chat_template_kwargs" in generation or "require_reasoning" in generation:
        options = GenerationOptions.model_validate(generation)
        if manifest.get("generation") != generation:
            raise ValueError("Thinking Init generation differs from the actual request")
        if options.require_reasoning and any(
            not isinstance(row.get("reasoning"), str)
            or not row["reasoning"].strip()
            or not isinstance(row.get("prediction"), str)
            or not row["prediction"].strip()
            or row.get("error")
            for row in rows
        ):
            raise ValueError(
                "Thinking Init requires reasoning and a final answer for every sample"
            )
        baseline = baseline.model_copy(
            update={"evaluation_config_sha256": workflow_sha256(config)}
        )
    usable = sum(
        "prediction" in row and row["prediction"] is not None and not row.get("error")
        for row in rows
    )
    if not usable or len(ids) != len(set(ids)):
        raise ValueError(
            "Baseline report lacks consistent per-sample generation evidence"
        )
    mean = report.get("mean_overall_score")
    return baseline.model_copy(
        update={
            "status": "completed",
            "mean_overall_score": mean
            if type(mean) in (float, int) and math.isfinite(mean)
            else None,
            "predictions_sha256": digest,
            "report_html": baseline.report_html
            or baseline_layout(
                baseline.request.dataset_mapping,
                has_media=any(row.get("media") for row in rows),
            ),
            "sample_ids": tuple(ids),
            "failed_samples": len(rows) - usable,
        }
    )


def _sdk_full_predictions(storage: EvaluationStorage, run_id: str) -> list[dict] | None:
    output = PurePosixPath(f"/evaluations/output/runs/{run_id}")
    try:
        result = json.loads(storage.read(f"{output}/.runner/result.json"))
    except EvaluationStorageMissingError:
        return None
    if not isinstance(result, dict):
        return None
    reference = result.get("predictions_path") or result.get("result_predictions_path")
    if not isinstance(reference, str):
        return None
    path = (
        PurePosixPath(to_storage_api_path(reference))
        if reference.startswith("/")
        else output / reference
    )
    if not path.is_relative_to(output) or ".." in path.parts:
        raise ValueError("Baseline predictions are outside the platform run directory")
    rows = [
        json.loads(line)
        for line in storage.read(str(path)).splitlines()
        if line.strip()
    ]
    predictions = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            return None
        prediction = row.get("prediction")
        if not isinstance(prediction, str):
            prediction = next(
                (
                    raw
                    for field in ("raw_response", "raw_output", "raw_reply")
                    if isinstance(raw := row.get(field), str)
                ),
                prediction,
            )
        if not isinstance(prediction, (str, dict, list)) and not row.get("error"):
            return None
        predictions.append(
            {
                "id": row["id"],
                "prediction": prediction,
                "metrics": {
                    key: row[key]
                    for key in (
                        "weighted_score",
                        "items",
                        "json_valid",
                        "latency_seconds",
                        "scores",
                        "latency_s",
                    )
                    if key in row
                },
                **({"error": row["error"]} if row.get("error") else {}),
            }
        )
    return predictions or None


def import_sdk_baseline(
    row: dict, cluster: str, storage: EvaluationStorage
) -> PreparationBaseline | None:
    receipt = row["receipt"]
    run_id = str(receipt.get("run_id") or "")
    task_id = str(receipt.get("task_id") or "")
    if (
        row["kind"] != "baseline"
        or row["status"] != "completed"
        or receipt.get("phase") != "report_ready"
        or str(receipt.get("task_status")).lower() != "succeeded"
        or not run_id.isascii()
        or not run_id.isdecimal()
        or not task_id.isascii()
        or not task_id.isdecimal()
    ):
        return None
    root = f"/evaluations/reports/run-{run_id}"
    if receipt.get("report_path") != f"{root}/report.html":
        return None
    config = row["config"]
    sample_data = config.get("sample_data")
    model_path = config.get("model_path")
    if not isinstance(sample_data, str) or not isinstance(model_path, str):
        return None
    try:
        sample_configuration = json.loads(sample_data)
    except ValueError:
        sample_configuration = None
    sample_path = evaluation_sample_source(
        sample_configuration if isinstance(sample_configuration, dict) else sample_data
    )
    if sample_configuration is None and not sample_data.startswith(
        ("{", "[", "/workspace/")
    ):
        # Some older attempts submitted instructions as sample_data. Recover only
        # the path both the original request and the completed report identify.
        metrics = json.loads(storage.read(f"{root}/metrics.json"))
        reported_path = metrics.get("dataset") if isinstance(metrics, dict) else None
        if (
            isinstance(reported_path, str)
            and reported_path.startswith("/workspace/")
            and re.search(
                r"(?<![\w./-])" + re.escape(reported_path) + r"(?![\w./-])", sample_data
            )
        ):
            sample_path = reported_path
    if isinstance(sample_path, str) and sample_path.startswith("/workspace/"):
        dataset_path = to_storage_api_path(sample_path)
        raw_data = storage.read(dataset_path)
        if (
            isinstance(sample_configuration, dict)
            and isinstance(
                expected_hash := sample_configuration.get("dataset_sha256"), str
            )
            and expected_hash != hashlib.sha256(raw_data).hexdigest()
        ):
            raise ValueError("Frozen baseline dataset fingerprint changed")
    else:
        dataset_path = f"{root}/baseline-input.jsonl"
        raw_data = sample_data.encode()
    try:
        source = json.loads(raw_data)
    except ValueError:
        source = [json.loads(line) for line in raw_data.splitlines() if line.strip()]
    if isinstance(source, dict):
        source = source.get("samples", [source])
    if (
        not isinstance(source, list)
        or not source
        or any(not isinstance(row, dict) for row in source)
    ):
        return None
    source_ids = {str(item.get("id", item.get("sample_id", ""))) for item in source}
    if "" in source_ids or len(source_ids) != len(source):
        return None
    predictions = _sdk_full_predictions(storage, run_id)
    if predictions is None:
        records = json.loads(storage.read(f"{root}/atifs.json"))
        predictions = []
        for record in records:
            atif = record["atif"]
            fields = atif.get("extra", {}).get("eval", {})
            sample_id = str(
                atif.get("sample_id")
                or fields.get("sample_id")
                or atif.get("trajectory_id")
            )
            final = atif.get("final") or {}
            prediction = final.get("raw_reply")
            if not isinstance(prediction, str):
                prediction = next(
                    (
                        step["message"]
                        for step in reversed(atif["steps"])
                        if step.get("source") in {"agent", "assistant"}
                        and isinstance(step.get("message"), str)
                    ),
                    None,
                )
            if not isinstance(prediction, str) or not prediction.strip():
                return None
            predictions.append(
                {"id": sample_id, "prediction": prediction, "metrics": fields}
            )
    if (
        len(predictions) != len(source_ids)
        or {p["id"] for p in predictions} != source_ids
    ):
        return None

    def encoded(value):
        return json.dumps(value, ensure_ascii=False).encode()

    raw_predictions = b"\n".join(encoded(item) for item in predictions) + b"\n"
    scores = [p["metrics"].get("weighted_score") for p in predictions]
    report = {
        "status": "succeeded",
        "run_id": run_id,
        "total": len(predictions),
        "api_or_evaluation_errors": sum(bool(p.get("error")) for p in predictions),
        "predictions_sha256": hashlib.sha256(raw_predictions).hexdigest(),
    }
    if all(type(score) in (float, int) and math.isfinite(score) for score in scores):
        report["mean_overall_score"] = sum(scores) / len(scores)
    input_ = BaselineInputs(
        source_path=dataset_path,
        dataset_path=dataset_path,
        dataset_sha256=hashlib.sha256(raw_data).hexdigest(),
        model_path=model_path,
        task_prompt=config["rubric"],
        dataset_mapping={},
        gpu_product=config.get("gpu_product"),
    )
    if dataset_path == f"{root}/baseline-input.jsonl":
        storage.write(dataset_path, raw_data)
    storage.write(f"{root}/predictions.jsonl", raw_predictions)
    storage.write(f"{root}/report.json", encoded(report))
    storage.write(
        f"{root}/run_manifest.json",
        encoded(
            {
                "run_id": run_id,
                "model_reference": to_storage_api_path(input_.model_path),
                "dataset_sha256": input_.dataset_sha256,
                "evaluation_config": {"task_prompt": input_.task_prompt},
            }
        ),
    )
    return verify_baseline(
        PreparationBaseline(
            run_id=run_id,
            task_id=task_id,
            output_dir=root,
            cluster=cluster,
            report_html=_init_report_layout(config),
            request=input_,
            purpose="training_plan",
        ),
        storage,
    )


def require_frozen_baseline_score(
    baseline: PreparationBaseline, reward: RewardBundle
) -> BaselineScore:
    score = baseline.scoring
    if (
        score is None
        or score.status != "completed"
        or score.reward_manifest_sha256 != reward.manifest_digest
    ):
        raise ValueError(
            "Missing verified baseline scores for the frozen Reward. "
            "Score the existing Init predictions with the approved Reward "
            "before planning checkpoint evaluation."
        )
    return score


def baseline_score_metrics(
    baseline: PreparationBaseline, score: BaselineScore, batch: dict
) -> JsonObject:
    steps = batch.get("steps", [])
    if (
        batch.get("run_id") != score.run_id
        or batch.get("reward_manifest_sha256") != score.reward_manifest_sha256
        or not isinstance(steps, list)
        or len(steps) != 1
        or not isinstance(steps[0], dict)
        or steps[0].get("role") != "baseline"
    ):
        raise ValueError(
            "Saved scoring batch differs from the approved Reward or baseline"
        )
    metrics = steps[0].get("metrics", {})
    if (
        not isinstance(metrics, dict)
        or metrics.get("source_sha256") != baseline.predictions_sha256
        or metrics.get("request_count") != 0
        or metrics.get("completed_scores")
        != baseline.total_samples - baseline.failed_samples
    ):
        raise ValueError("Scoring batch did not reuse the verified predictions")
    return metrics


def verify_baseline_score(
    baseline: PreparationBaseline, score: BaselineScore, storage: StorageReader
) -> BaselineScore:
    batch = json.loads(storage.read(f"{score.output_dir}/batch_result.json"))
    baseline_score_metrics(baseline, score, batch)
    source = storage.read(f"{baseline.output_dir}/predictions.jsonl")
    if hashlib.sha256(source).hexdigest() != baseline.predictions_sha256:
        raise ValueError("Baseline predictions changed after verification")
    predictions = {
        row["id"]: row["prediction"]
        for row in map(json.loads, source.splitlines())
        if row.get("prediction") is not None and not row.get("error")
    }
    scored = [
        json.loads(line)
        for line in storage.read(
            f"{score.output_dir}/steps/0/predictions.jsonl"
        ).splitlines()
    ]
    if (
        len(scored) != len(predictions)
        or {row.get("id"): row.get("prediction") for row in scored} != predictions
    ):
        raise ValueError(
            "Rescored sample IDs or prediction contents differ from the baseline"
        )
    if any(
        row.get("error")
        or type(row.get("overall_score")) not in (int, float)
        or not math.isfinite(row["overall_score"])
        or not 0 <= row["overall_score"] <= 1
        for row in scored
    ):
        raise ValueError("Rescored rows lack valid reward values")
    manifest = storage.read(f"{score.reward_directory.rstrip('/')}/manifest.json")
    if hashlib.sha256(manifest).hexdigest() != score.reward_manifest_sha256:
        raise ValueError("Approved Reward manifest changed")
    scores = {row["id"]: row["overall_score"] for row in scored}
    differences = []
    for reviewed in json.loads(manifest)["calibration"]:
        case_id = reviewed["case_id"]
        if (
            reviewed.get("predictions_sha256") != baseline.predictions_sha256
            or case_id not in scores
        ):
            raise ValueError("Reviewed case belongs to a different baseline")
        if not math.isclose(scores[case_id], reviewed["score"], abs_tol=1e-8):
            differences.append(
                CalibrationDifference(
                    case_id=case_id,
                    reviewed=reviewed["score"],
                    observed=scores[case_id],
                )
            )
    return score.model_copy(
        update={
            "status": "completed",
            "differences": tuple(differences),
            "mean_overall_score": statistics.mean(scores.values()) if scores else None,
        }
    )


def _run_directory(receipt: dict, default: str, conversation_id: str) -> str:
    value = receipt.get("output_dir") or default
    if not isinstance(value, str):
        raise ValueError("Evaluation output directory must be a path")
    path = PurePosixPath(to_storage_api_path(value))
    if not any(
        path.is_relative_to(root)
        for root in (
            f"/agent-runs/{conversation_id}",
            f"/.pyromind-agent/{conversation_id}/public_data",
        )
    ):
        raise ValueError(
            "Evaluation output directory belongs outside this conversation"
        )
    return str(path)


def receipt_score(
    score_receipt: dict,
    baseline: PreparationBaseline,
    reward: RewardBundle,
    conversation_id: str,
) -> BaselineScore:
    score_id = str(UUID(score_receipt["run_id"]))
    score_task = str(score_receipt["task_id"])
    output = baseline.output_dir
    return BaselineScore(
        run_id=score_id,
        task_id=score_task,
        output_dir=_run_directory(
            score_receipt, f"{output}/scores/{score_id}", conversation_id
        ),
        reward_directory=reward.snapshot.storage_ref,
        reward_manifest_sha256=reward.manifest_digest,
    )


def validated_init_graphs(
    snapshot: ConversationSnapshot, *, origin_run_id: str | None = None
) -> dict[str, JsonObject]:
    """Index server-issued graph IDs from this conversation's completed validations."""
    graphs = {}
    for entry in snapshot.timeline:
        if not isinstance(entry, TimelineOperation) or (
            entry.name != "validate_workflow_dsl"
            or entry.status != "completed"
            or (origin_run_id is not None and entry.run_id != origin_run_id)
        ):
            continue
        details = entry.details
        if not isinstance(details, dict) or details.get("valid") is not True:
            continue
        raw = details.get("raw_response")
        data = raw.get("data") if isinstance(raw, dict) else None
        graph = data.get("workflow") if isinstance(data, dict) else None
        key = details.get("workflow_id")
        if isinstance(key, str) and isinstance(graph, dict) and graph.get("id") == key:
            graphs[key] = graph
    return graphs


def sft_init_graphs(
    project: ProjectView, snapshot: ConversationSnapshot
) -> dict[str, JsonObject]:
    """Only bind a new full inference to the approved Init model and validation set."""
    baseline = project.baseline
    if not baseline or not project.sft_init_task_id:
        return {}
    task = next(t for t in project.plan.tasks if t.id == project.sft_init_task_id)
    resources = {r.id: r.reference for r in project.plan.resources}
    models = {
        _model_reference(path)
        for item in task.inputs
        if (item.name == "base_model" or evaluation_role(item) == "model")
        and item.resource_id
        and (path := resources.get(item.resource_id))
    }
    models = models or {_model_reference(baseline.request.model_path)}
    dataset = baseline.request.dataset_path
    if any(
        item.resource_id
        and evaluation_role(item) == "dataset"
        and (path := resources.get(item.resource_id))
        and to_storage_api_path(path) != dataset
        for item in task.inputs
    ):
        return {}
    previous = {r.baseline.run_id for r in project.plan_history if r.baseline}
    graphs = {}
    for key, graph in validated_init_graphs(snapshot).items():
        nodes = graph.get("nodes")
        init = init_inference(nodes, project.conversation_id)
        if not init or init.run_id in previous or not isinstance(nodes, list):
            continue
        if len(nodes) != 2 and not (
            len(nodes) == 3
            and any(
                isinstance(n, dict)
                and isinstance(data := n.get("data"), dict)
                and data.get("nodeType")
                in ("CloneAndCacheModel", "DownloadAndCacheModel")
                for n in nodes
            )
        ):
            continue
        node = sdk_evaluation_node(graph)
        if (
            node
            and node.output_dir == init.output_dir
            and to_storage_api_path(init.input_path) == dataset
            and models == {_model_reference(node.model)}
            and isinstance(edges := graph.get("edges"), list)
            and len(edges) == len(nodes) - 1
        ):
            graphs[key] = graph
    return graphs


def verify_sft_init(
    project: ProjectView, task_id: str, graph: JsonObject, storage: EvaluationStorage
) -> PreparationBaseline:
    previous = project.baseline
    if not project.cluster or not previous:
        raise ValueError("SFT Init requires an existing Project baseline")
    updated = recover_review_init(
        project.conversation_id,
        PreparationState(),
        project.cluster,
        storage,
        task_id,
        graph,
    )
    baseline = updated.baseline
    if (
        not baseline
        or baseline.failed_samples
        or baseline.request.dataset_path != previous.request.dataset_path
        or baseline.request.dataset_sha256 != previous.request.dataset_sha256
    ):
        raise ValueError(
            "SFT Init needs complete predictions on the fixed validation set"
        )
    definition = _init_definition(storage, baseline.output_dir)
    config = definition["evaluation_config"]
    options = GenerationOptions.model_validate(config["generation"])
    raw = storage.read(baseline.request.dataset_path)
    field = baseline.request.dataset_mapping.get("id_field") or "id"
    text = raw.decode("utf-8-sig").strip()
    if not text.startswith(("[", "{")):
        raise ValueError("SFT Init requires JSON or JSONL validation samples")
    rows = echomind_load_samples(text)
    ids = [
        str(row[field])
        for row in rows
        if isinstance(row, dict) and row.get(field) is not None
    ]
    if (
        options.limit
        or field != (previous.request.dataset_mapping.get("id_field") or "id")
        or len(ids) != len(rows)
        or not all(item.strip() for item in ids)
        or definition.get("test_source")
        or hashlib.sha256(raw).hexdigest() != baseline.request.dataset_sha256
        or (
            baseline.evaluation_config_sha256
            and workflow_sha256(config) != baseline.evaluation_config_sha256
        )
        or len(ids) != len(baseline.sample_ids)
        or set(ids) != set(baseline.sample_ids)
        or json.loads(storage.read(baseline.output_dir + "/evaluation_config.json"))
        != config
    ):
        raise ValueError(
            "SFT Init must cover the unchanged validation set exactly once"
        )
    return baseline.model_copy(
        update={"evaluation_config_sha256": workflow_sha256(config)}
    )


def _archived_jobs(state: PreparationState) -> Iterator[BaselineJob]:
    for revision in state.plan_history:
        if revision.baseline:
            yield revision.baseline
            if revision.baseline.scoring:
                yield revision.baseline.scoring


def _is_archived_job(state: PreparationState, run_id: str, task_id: str) -> bool:
    return any(
        job.run_id == run_id or job.task_id == task_id for job in _archived_jobs(state)
    )


def review_init_submission(
    snapshot: ConversationSnapshot,
    verified_task_ids: set[str],
    cluster: str,
    *,
    state: PreparationState | None = None,
) -> tuple[str, dict[str, JsonObject]] | None:
    """A missing receipt cannot distinguish retries or parallel evaluations."""
    archived_tasks = {job.task_id for job in _archived_jobs(state)} if state else set()
    candidates = [
        task
        for task in snapshot.external_tasks
        if task.correlation
        and task.correlation.task_kind == "evaluation"
        and task.correlation.type == "main"
        and task.correlation.execution is None
        and task.correlation.cluster == cluster
        and task.task_id not in archived_tasks
    ]
    if len(candidates) != 1:
        return None
    task = candidates[0]
    if (
        task.task_id not in verified_task_ids
        or task.x_cluster != cluster
        or not task.run_id
        or not task.correlation
        or task.run_id != task.correlation.origin_run_id
    ):
        return None
    graphs = validated_init_graphs(snapshot, origin_run_id=task.run_id)
    return (task.task_id, graphs) if graphs else None


def _init_report_layout(definition: dict) -> str | None:
    layout = definition.get("report_html")
    if not isinstance(layout, str) or len(layout) > 12288:
        return None
    try:
        return validate_report_fragment(layout)
    except ValueError:
        return None


def _init_definition(storage: EvaluationStorage, output: str) -> dict:
    definition = json.loads(storage.read(f"{output}/evaluation-definition.json"))
    if not isinstance(definition, dict):
        raise ValueError("Invalid Init evaluation definition")
    return definition


def baseline_watch_samples(
    baseline: PreparationBaseline, storage: EvaluationStorage
) -> str:
    """Recover the actual Init settings, including runs predating token capture."""
    request = baseline.request
    root = baseline.output_dir
    definition = _init_definition(storage, root)
    manifest = json.loads(storage.read(f"{root}/run_manifest.json"))
    config = definition.get("evaluation_config")
    if (
        not isinstance(config, dict)
        or not isinstance(manifest, dict)
        or definition.get("run_id") != baseline.run_id
        or manifest.get("run_id") != baseline.run_id
        or manifest.get("dataset_sha256") != request.dataset_sha256
        or manifest.get("model_reference") != _model_reference(request.model_path)
        or manifest.get("evaluation_config") != config
        or manifest.get("dataset_config") != request.dataset_mapping
        or definition.get("dataset_config") != request.dataset_mapping
        or config.get("task_prompt") != request.task_prompt
        or (
            baseline.evaluation_config_sha256 is not None
            and workflow_sha256(config) != baseline.evaluation_config_sha256
        )
    ):
        raise ValueError("Init evidence does not match the approved baseline")
    options = GenerationOptions.model_validate(config.get("generation", {}))
    if options.limit:
        raise ValueError("Checkpoint selection needs a full baseline evaluation")
    return json.dumps(
        {
            "dataset_path": from_storage_api_path(request.dataset_path),
            "dataset_mapping": request.dataset_mapping,
            "task_prompt": request.task_prompt,
            "generation": options.model_dump(
                include={
                    "max_tokens",
                    "temperature",
                    "limit",
                    "chat_template_kwargs",
                    "require_reasoning",
                }
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def load_baseline_ids(
    baseline: PreparationBaseline, storage: EvaluationStorage
) -> tuple[str, ...]:
    raw = storage.read(f"{baseline.output_dir}/predictions.jsonl")
    if hashlib.sha256(raw).hexdigest() != baseline.predictions_sha256:
        raise ValueError("Baseline predictions changed after verification")
    return tuple(json.loads(line)["id"] for line in raw.splitlines() if line.strip())


def iteration_baseline_binding(
    project: ProjectView,
    state: PreparationState,
    snapshot: ConversationSnapshot,
    *,
    can_review: bool,
    can_plan: bool,
    issue_address: Callable[[], str],
) -> dict[str, Any] | None:
    """Issue a scoped callback only for approved scoring or validated inference."""
    baseline = project.baseline
    if (
        not baseline
        or project.sft_init_task_id
        or state.phase != "active"
        or state.plan_sequence != project.plan_sequence
        or state.baseline != baseline
    ):
        return None
    draft = state.iteration_draft
    bundle = draft.approved_bundle() if draft and can_review else None
    if bundle and bundle.cluster != project.cluster:
        return None
    previous = {
        baseline.run_id,
        *(h.baseline.run_id for h in state.plan_history if h.baseline),
    }
    predictions, scored = [], []
    for graph in validated_init_graphs(snapshot).values():
        for enabled, frozen, hashes in (
            (can_plan, False, predictions),
            (bundle is not None, True, scored),
        ):
            if not enabled:
                continue
            init = iteration_inference(graph, project.conversation_id, frozen=frozen)
            if init and init.run_id not in previous:
                hashes.append(workflow_sha256(graph))
                break
    if not bundle and not predictions:
        return None
    address = issue_address()
    binding: dict[str, Any] = {
        "new_init": {
            "out_id": address,
            "conversation_id": project.conversation_id,
            "previous_runs": sorted(previous),
            "validated_graphs": scored,
            "prediction_graphs": predictions,
        },
    }
    if bundle:
        binding.update(
            **bundle.approval_result(),
            predictions_path=baseline.output_dir.rstrip("/") + "/predictions.jsonl",
            predictions_sha256=baseline.predictions_sha256,
            baseline_run_id=baseline.run_id,
            validation={
                "path": baseline.request.dataset_path,
                "sha256": baseline.request.dataset_sha256,
            },
            out_id=address,
        )
    return binding


def verify_iteration_init(
    conversation_id: str,
    receipt: IterationScoreReceipt,
    graph: JsonObject,
    reward: RewardBundle | None,
    storage: EvaluationStorage,
    *,
    cluster: str,
) -> PreparationBaseline:
    """Bind full validation predictions and optional scores to an accepted graph."""
    init = iteration_inference(graph, conversation_id, frozen=reward is not None)
    node = sdk_evaluation_node(graph)
    output = to_storage_api_path(receipt.output_dir)
    if (
        not init
        or init.run_id != receipt.run_id
        or not node
        or node.output_dir != init.output_dir
        or output != to_storage_api_path(init.output_dir)
    ):
        raise ValueError("Iteration Init receipt differs from the Studio graph")
    definition = _init_definition(storage, output)
    manifest = json.loads(storage.read(output + "/run_manifest.json"))
    config = definition["evaluation_config"]
    dataset = to_storage_api_path(init.input_path)
    raw = storage.read(dataset)
    dataset_digest = hashlib.sha256(raw).hexdigest()
    generation = config["generation"]
    if (
        definition.get("run_id") != init.run_id
        or definition.get("test_source")
        or definition.get("business_scoring")
        or config.get("mode") != ("agent_rubric" if reward else "baseline_predictions")
        or generation.get("limit") != 0
        or to_storage_api_path(definition["input_path"]) != dataset
        or _model_reference(definition["inference"]["model_path"])
        != _model_reference(node.model)
        or manifest.get("evaluation_config") != config
        or manifest.get("generation") != generation
        or manifest.get("dataset_config") != definition["dataset_config"]
        or manifest.get("dataset_role", "validation" if not reward else None)
        != "validation"
        or manifest.get("reward_manifest_sha256")
        != (reward.manifest_digest if reward else None)
        or manifest.get("dataset_sha256") != dataset_digest
    ):
        raise ValueError(
            "Iteration Init differs from the frozen validation inputs or Reward"
        )
    if reward:
        frozen = reward.approval_result()["frozen_reward"]
        if (
            reward.cluster != cluster
            or definition.get("frozen_reward") != frozen
            or json.loads(storage.read(output + "/frozen_reward.json")) != frozen
        ):
            raise ValueError("Iteration Init differs from the approved Reward")
        prompt = storage.read(
            reward.snapshot.storage_ref.rstrip("/") + "/task_prompt.md"
        ).decode()
    else:
        prompt = init.receipt(definition, receipt.task_id)["task_prompt"]
        if config.get("baseline_dataset_sha256") != dataset_digest:
            raise ValueError("Init validation dataset changed since staging")
    baseline = verify_baseline(
        PreparationBaseline(
            run_id=init.run_id,
            report_html=_init_report_layout(definition),
            report_reference_field=definition.get("report_reference_field"),
            task_id=receipt.task_id,
            output_dir=output,
            cluster=cluster,
            purpose="training_plan",
            request=BaselineInputs(
                source_path=dataset,
                dataset_path=dataset,
                dataset_sha256=dataset_digest,
                model_path=definition["inference"]["model_path"],
                task_prompt=prompt,
                dataset_mapping=definition["dataset_config"],
                max_tokens=generation["max_tokens"],
                gpu_product=definition["inference"].get("gpu_product"),
            ),
        ),
        storage,
    )
    key = baseline.request.dataset_mapping.get("id_field", "id")
    # The inference runner numbers records without a mapped ID from one.
    ids = []
    for line in raw.splitlines():
        if line.strip():
            value = json.loads(line).get(key)
            if value is None and reward:
                raise ValueError("Frozen validation requires explicit sample IDs")
            ids.append(str(value) if value is not None else f"case-{len(ids) + 1:06d}")
    predictions = storage.read(output + "/predictions.jsonl")
    rows = [json.loads(line) for line in predictions.splitlines() if line.strip()]
    if (
        baseline.failed_samples
        or len(ids) != len(baseline.sample_ids)
        or set(ids) != set(baseline.sample_ids)
        or hashlib.sha256(predictions).hexdigest() != baseline.predictions_sha256
    ):
        raise ValueError("Expected full validation predictions for iteration Init")
    baseline = baseline.model_copy(
        update={
            "sample_ids": (),
            "sample_count": len(ids),
            "sample_ids_sha256": sample_ids_digest(rows),
        }
    )
    if not reward:
        return baseline
    metrics_bytes = storage.read(output + "/metrics.json")
    metrics = json.loads(metrics_bytes)
    scores = [row.get("overall_score") for row in rows]
    if (
        any(type(value) not in (int, float) or not 0 <= value <= 1 for value in scores)
        or any(type(row.get("passed")) is not bool for row in rows)
        or metrics.get("total") != len(ids)
        or metrics.get("evaluated_cases") != len(ids)
        or metrics.get("mean_overall_score") != round(statistics.mean(scores), 6)
        or metrics.get("pass_rate")
        != round(sum(row["passed"] for row in rows) / len(ids), 6)
    ):
        raise ValueError(
            "Expected full validation predictions and scores for iteration Init"
        )
    score = BaselineScore(
        run_id=init.run_id,
        task_id=receipt.task_id,
        output_dir=output,
        status="completed",
        reward_directory=reward.snapshot.storage_ref,
        reward_manifest_sha256=reward.manifest_digest,
        metrics_sha256=hashlib.sha256(metrics_bytes).hexdigest(),
    )
    return baseline.model_copy(update={"scoring": score})


def recover_review_init(
    conversation_id: str,
    state: PreparationState,
    cluster: str,
    storage: EvaluationStorage,
    task_id: str,
    accepted: JsonObject,
) -> PreparationState:
    graph = portable_sdk_workflow(accepted)
    init = init_inference(graph.get("nodes"), conversation_id)
    node = sdk_evaluation_node(graph)
    if not init or not node or node.output_dir != init.output_dir:
        return state
    if _is_archived_job(state, init.run_id, task_id):
        return state
    output = to_storage_api_path(init.output_dir)
    definition = _init_definition(storage, output)
    config = definition.get("evaluation_config")
    if not isinstance(config, dict) or config.get("mode") != "baseline_predictions":
        return state
    receipt = init.receipt(definition, task_id)
    updated = import_init_receipt(
        conversation_id, state, cluster, storage, receipt, definition=definition
    )
    assert updated.baseline
    request = updated.baseline.request
    if config.get("baseline_dataset_sha256") != request.dataset_sha256:
        raise ValueError("Init dataset differs from the frozen evaluation definition")
    if _model_reference(request.model_path) != _model_reference(node.model):
        raise ValueError("Init model differs from the submitted evaluation")
    return updated


def matches_validated_init(
    accepted: JsonObject, validated: dict[str, JsonObject]
) -> bool:
    key = accepted.get("id")
    original = validated.get(key) if isinstance(key, str) else None
    name = original.get("name") if original else None
    if (
        not original
        or not isinstance(name, str)
        or not name.strip()
        or accepted.get("name") != name
    ):
        return False
    before, after = portable_sdk_workflow(original), portable_sdk_workflow(accepted)
    for expected, actual in zip(
        cast(list[dict[str, Any]], before["nodes"]),
        cast(list[dict[str, Any]], after["nodes"]),
    ):
        config = expected["data"].get("config", {})
        other = actual["data"].get("config", {})
        declared, bound = config.get("command"), other.get("command")
        if (
            isinstance(declared, str)
            and isinstance(bound, str)
            and matches_bound_profile_command(declared, bound)
        ):
            other["command"] = declared
    return all(before.get(field) == after.get(field) for field in ("nodes", "edges"))


def _receipt_identity(receipt: dict[str, Any]) -> tuple[str, str]:
    run_id = str(receipt.get("run_id", ""))
    try:
        run_id = str(UUID(run_id))
    except ValueError:
        # Legacy SDK evaluations use numeric run IDs.
        pass
    return run_id, str(receipt.get("task_id", ""))


def archived_init_receipt(
    state: PreparationState, cluster: str | None
) -> JsonObject | None:
    """Identify the exact scored receipt a fresh Init may replace on restart."""
    if (
        not state.plan_history
        or state.baseline is not None
        or state.project_id is not None
    ):
        return None
    baseline = state.plan_history[-1].baseline
    if not baseline or baseline.cluster != cluster:
        return None
    score = baseline.scoring
    if not (
        baseline.run_id
        and baseline.task_id
        and score
        and score.run_id
        and score.task_id
    ):
        return None
    return {
        "run_id": baseline.run_id,
        "task_id": baseline.task_id,
        "score": {"run_id": score.run_id, "task_id": score.task_id},
    }


def current_init_receipt(
    state: PreparationState, receipt: dict[str, Any] | None
) -> dict[str, Any] | None:
    """A restarted plan may reuse predictions, but never an archived score."""
    if receipt is None or not state.plan_history:
        return receipt

    init = _receipt_identity(receipt)
    baseline = state.baseline
    if _is_archived_job(state, *init) and (
        not baseline or (baseline.run_id, baseline.task_id) != init
    ):
        return None
    score = receipt.get("score")
    if isinstance(score, dict) and _is_archived_job(state, *_receipt_identity(score)):
        return {key: value for key, value in receipt.items() if key != "score"}
    return receipt


def read_init_receipt(
    conversation_id: str,
    storage: EvaluationStorage,
    *,
    allow_workspace_receipt: bool = False,
    snapshot: ConversationSnapshot | None = None,
    state: PreparationState | None = None,
) -> dict | None:
    try:
        value = json.loads(
            storage.read(f"/agent-runs/{conversation_id}/prepare-init.json")
        )
    except EvaluationStorageMissingError:
        pass
    else:
        if not isinstance(value, dict):
            raise ValueError("Invalid preparation receipt")
        receipt = current_init_receipt(state, value) if state else value
        if receipt is not None:
            return receipt
    if not allow_workspace_receipt:
        return None
    receipt = _read_workspace_init_receipt(conversation_id, storage, snapshot)
    return current_init_receipt(state, receipt) if state else receipt


def _read_workspace_init_receipt(
    conversation_id: str,
    storage: EvaluationStorage,
    snapshot: ConversationSnapshot | None,
) -> dict | None:
    root = f"/.pyromind-agent/{conversation_id}/public_data/init"
    try:
        receipt = json.loads(storage.read(f"{root}/receipt.json"))
    except (EvaluationStorageMissingError, ValueError):
        receipt = _submitted_workspace_init(snapshot)
    if not isinstance(receipt, dict):
        return None
    try:
        run_id = str(UUID(str(receipt["run_id"])))
        output = f"{root}/runs/{run_id}"
        task_id = str(receipt["task_id"])
        if (
            not re.fullmatch(r"[0-9]+", task_id)
            or not isinstance(receipt.get("name"), str)
            or not receipt["name"].strip()
            or to_storage_api_path(receipt["output_dir"]) != output
        ):
            return None
        definition = _init_definition(storage, output)
        if definition["run_id"] != run_id:
            return None
        prompt = definition["evaluation_config"]["task_prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            return None
        return {
            "run_id": run_id,
            "task_id": task_id,
            "output_dir": from_storage_api_path(output),
            "source_path": from_storage_api_path(definition["input_path"]),
            "task_prompt": prompt,
            "purpose": "training_plan",
        }
    except (EvaluationStorageMissingError, TypeError, KeyError, ValueError):
        return None


def _submitted_workspace_init(snapshot: ConversationSnapshot | None) -> dict | None:
    if snapshot is None:
        return None
    runs = {
        run_id
        for run_id, turn in (snapshot.task_runs or {}).items()
        if turn.task_id.startswith("preparation-init:")
    }
    for entry in reversed(snapshot.timeline):
        if (
            not isinstance(entry, TimelineOperation)
            or entry.name != "terminal"
            or entry.status != "completed"
            or entry.run_id not in runs
        ):
            continue
        for block in entry.output:
            if not isinstance(block, TextContent):
                continue
            for line in reversed(block.text.splitlines()):
                try:
                    receipt = json.loads(line)
                except ValueError:
                    continue
                if (
                    isinstance(receipt, dict)
                    and receipt.get("task_id")
                    and isinstance(name := receipt.get("name"), str)
                    and name.strip()
                ):
                    return receipt
    return None


def import_init_receipt(
    conversation_id: str,
    state: PreparationState,
    cluster: str,
    storage: EvaluationStorage,
    receipt: dict,
    *,
    definition: dict | None = None,
) -> PreparationState:
    """Adopt artifacts from ordinary inference-evaluation runs with owned receipts."""
    root = f"/agent-runs/{conversation_id}"
    run_id = str(UUID(receipt["run_id"]))
    task_id = str(receipt["task_id"])
    output = _run_directory(receipt, f"{root}/baseline/{run_id}", conversation_id)
    baseline = state.baseline
    if not baseline or baseline.run_id != run_id or baseline.status != "completed":
        if definition is None:
            definition = _init_definition(storage, output)
        manifest = json.loads(storage.read(output + "/run_manifest.json"))
        config = definition["evaluation_config"]
        if (
            definition.get("run_id") != run_id
            or config != manifest["evaluation_config"]
            or definition["dataset_config"] != manifest["dataset_config"]
        ):
            raise ValueError(
                "Init manifest differs from the frozen evaluation definition"
            )
        generation = config.get("generation")
        tokens = generation.get("max_tokens") if isinstance(generation, dict) else None
        inputs = BaselineInputs(
            source_path=receipt["source_path"],
            dataset_path=definition["input_path"],
            dataset_sha256=manifest["dataset_sha256"],
            model_path=definition["inference"]["model_path"],
            task_prompt=config.get("task_prompt") or receipt["task_prompt"],
            dataset_mapping=definition["dataset_config"],
            max_tokens=tokens if type(tokens) is int and 1 <= tokens <= 16384 else 2048,
            gpu_product=definition["inference"].get("gpu_product"),
        )
        baseline = verify_baseline(
            PreparationBaseline(
                run_id=run_id,
                task_id=task_id,
                cluster=cluster,
                output_dir=output,
                purpose=receipt.get("purpose"),
                report_html=_init_report_layout(definition),
                report_reference_field=definition.get("report_reference_field"),
                request=inputs,
            ),
            storage,
        )
        state = state.model_copy(
            update={
                "baseline": baseline,
                "plan": None,
                "entry_task": None,
                "phase": "collecting",
                "review_pending": True,
                "training_method": None,
                "route_evidence": None,
                "approved_reward": None,
                "reward_review": None,
                "reward_approval_id": None,
            }
        )
    elif baseline.task_id != task_id or baseline.cluster != cluster:
        raise ValueError("Init receipt does not match its verified task and cluster")
    score_receipt = receipt.get("score")
    if score_receipt and state.approved_reward:
        reward = state.approved_reward
        score_task = str(score_receipt["task_id"])
        if score_task == task_id or reward.cluster != cluster:
            raise ValueError("Rescoring awaits its own successful Studio callback")
        score = receipt_score(score_receipt, baseline, reward, conversation_id)
        if baseline.scoring == score.model_copy(update={"status": "completed"}):
            return state
        score = verify_baseline_score(baseline, score, storage)
        state = state.model_copy(
            update={"baseline": baseline.model_copy(update={"scoring": score})}
        )
    return state
