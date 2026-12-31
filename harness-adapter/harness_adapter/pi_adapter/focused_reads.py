"""Read-only projections for EchoMind. No platform credentials or write clients."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pyromind_common.platform.evaluation_jobs import (
    PREFLIGHT_VERSION_MISMATCH,
    CheckpointEvalInspection,
)
from pyromind_runtime.application.checkpoint_summary import (
    verified_checkpoint_execution,
)


PARENTS = {
    "studio_task_status": ("sdk_query",),
    "eval_inspect": ("run_checkpoint_eval",),
    "plan_validate": ("set_preparation_plan", "set_iteration_plan"),
    "artifact_read": ("product_versions",),
}
BUDGET = 4096


def cohort(conversation: str) -> str:
    setting = os.getenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "shadow").strip()
    if setting == "shadow":
        return setting
    if not re.fullmatch(r"[0-9]{1,3}", setting) or int(setting) > 100:
        return "legacy"
    bucket = int(hashlib.sha256(conversation.encode()).hexdigest()[:8], 16) % 100
    return "focused" if bucket < int(setting) else "legacy"


class TaskReference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    plan_task_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        description=(
            "An execution task_id with a bound Studio task, e.g. a submitted "
            "training node. For managed Eval or selection nodes, use "
            "sdk_query(operation='checkpoint_status') with no ID."
        ),
    )
    studio_task_id: str | None = Field(
        default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,255}$"
    )

    @model_validator(mode="after")
    def one(self):
        if (self.plan_task_id is None) == (self.studio_task_id is None):
            raise ValueError("Provide exactly one task reference")
        return self


class ArtifactPage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    artifact_id: str = Field(min_length=1, max_length=256)
    cursor: int = Field(default=0, ge=0, description="Zero-based character offset.")
    limit: int = Field(default=512, ge=1, le=BUDGET)


def catalog(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Change only the session's fresh schemas. Keep original handlers for replay."""
    by_name = {spec["name"]: spec for spec in specs}
    preparing = (
        "set_preparation_plan" in by_name and "set_iteration_plan" not in by_name
    )
    # Put routing fields before the large nested plan. Expose method values
    # inline so clients need not resolve an optional ref to see the choices.
    for name in PARENTS["plan_validate"]:
        if name not in by_name:
            continue
        schema = by_name[name]["input_schema"]
        fields = schema["properties"]
        remaining = fields.copy()
        method = remaining.pop("training_method")
        schema["properties"] = {
            "training_method": {
                "description": "Required at top level for Train. "
                + method["description"],
                "enum": [*schema["$defs"]["TrainingMethod"]["enum"], None],
            },
            "entry_task_id": remaining.pop("entry_task_id"),
            "route_evidence": remaining.pop("route_evidence"),
            **remaining,
        }
    if preparing:
        # Keep the runtime capability for the eventual project, but do not
        # advertise watches, retries or checkpoint reads before activation.
        by_name.pop("run_checkpoint_eval", None)
        specs = list(by_name.values())
        plan = by_name["set_preparation_plan"]
        plan["description"] = (
            "Required: entry_task_id (enabled first task from plan.tasks), plan. "
            "For Train, wait for verified Init. Include top-level training_method "
            "and route_evidence alongside plan, also on repairs. "
            "Bind each Train file to a Train input resource covering its path "
            "or to a Dataset output with matching training_split. "
            "Omitting baseline_run_id never starts Init. "
            "For SFT then RL set training_method=sft and plan one SFT and one "
            "Eval after Init. Put later RL in plan.next_steps. "
            "Do not require a future Reward for current selection. "
            "The execution stage registers the Watch after activation. "
            + plan["description"]
        )
    additions = []

    def add(name: str, description: str, schema: dict) -> None:
        additions.append(dict(name=name, description=description, input_schema=schema))

    if query := by_name.get("sdk_query"):
        fields = query["input_schema"]["properties"]
        fields["operation"]["enum"].remove("get_task")
        fields["task_id"]["description"] = (
            "For inspect_workflow_task only. Bound execution Studio ID or "
            "current signed workflow callback ID."
        )
        fields["names"]["description"] = (
            "Workflow node names for get_node_info only. Never project names."
        )
        fields["out_id"]["description"] = (
            "Original signed receipt for list_tasks_by_out_id or list_jobs only. "
            "Only to recover an uncertain submission. Never use project_id, "
            "training_run, task ID or Eval ID."
        )
        query["description"] = (
            "context and checkpoint_status take only operation. Choose one: "
            "context for bindings, splits, blockers and recent recorded_checkpoints; "
            "checkpoint_status for all Eval steps, attempts, task/run IDs and known "
            "failure types, with verified scores when available. Independent "
            "test status is separate in test_attempts. "
            "Verified checkpoints include available timings in ms. "
            "For Eval task IDs use checkpoint_status alone. In managed GT "
            "Eval Init replay can start before the last report. Only compare "
            "against Init from the final comparison. Do not run a second scorer. "
            "For Train task IDs use studio_task_status and "
            "checkpoint_status for combined status, then answer without further "
            "reads when covered. inspect_workflow_task diagnoses bound workflows "
            "and returns available grpo_reader metrics in a reader callback. "
            "For active RL use iteration_baseline for the exact "
            "task_prompt before review or approved Reward metadata. Never resubmit on "
            "missing evidence."
        )
        if preparing:
            fields["operation"]["enum"] = [
                op
                for op in fields["operation"]["enum"]
                if op
                in {"context", "get_node_info", "list_tasks_by_out_id", "list_jobs"}
            ]
            fields.pop("task_id", None)
            query["description"] = (
                "Use context alone for the verified Init baseline and dataset "
                "or the next training_init action when not yet verified. "
                "Use get_node_info with query to find nodes or names for model "
                "choices. Only reconcile "
                "uncertain submissions by signed out_id. After Studio acceptance "
                "end the turn and wait for the callback."
            )
        add(
            "studio_task_status",
            "Only for a completed baseline_task_id returned by context. "
            "Do not poll a newly submitted Init."
            if preparing
            else "Check one bound execution plan_task_id or studio_task_id "
            "(including baseline_task_id) from the receipt. Managed Eval and "
            "checkpoint selection have no separate Studio plan binding. For these "
            "use sdk_query(operation='checkpoint_status') alone. Skip unbound "
            "nodes. Never poll, resubmit or pass Eval IDs.",
            TaskReference.model_json_schema(),
        )
    if evaluation := by_name.get("run_checkpoint_eval"):
        fields = evaluation["input_schema"]["properties"]
        fields["operation"]["enum"].remove("inspect")
        for key in ("run_id", "attempt_id"):
            fields[key]["description"] = fields[key]["description"].replace(
                "inspect or retry", "retry"
            )
        schema = CheckpointEvalInspection.model_json_schema()
        del schema["properties"]["operation"]
        schema.pop("required")
        add(
            "eval_inspect",
            "Read Eval evidence, verified metrics and the bound predictions_path "
            "for reward calibration by run_id or attempt_id from "
            "checkpoint_status. Skip if the summary already answers the question. "
            "No submit, retry or refresh. Retry requires separate "
            "authorization.",
            schema,
        )
    if "product_versions" in by_name:
        add(
            "artifact_read",
            "Read a frozen text artifact by artifact_id. Preview defaults to 512 "
            "characters. Continue from next_cursor only when needed.",
            ArtifactPage.model_json_schema(),
        )
    for name in PARENTS["plan_validate"]:
        if name in by_name:
            schema = by_name[name]["input_schema"]
            # Let malformed plans reach the same validation code as a save.
            add(
                "plan_validate",
                f"Static preflight only. Pass the same arguments as {name}, "
                "including plan, entry_task_id and, for Train, training_method. "
                "Does not save, verify live files "
                "or start work.",
                {**schema, "required": []},
            )
            break
    if preparing:
        # Validate the required entry in Runtime alongside graph diagnostics.
        # The separate preview tool never consumes drafts.
        schema = by_name["set_preparation_plan"]["input_schema"]
        properties = schema["properties"]
        schema["properties"] = {
            **properties,
            "entry_task_id": {
                **properties["entry_task_id"],
                "description": "Required. Enabled task with bound inputs.",
            },
            "repair_id": {
                "type": "string",
                "minLength": 1,
                "description": (
                    "Only after a rejected draft. Resend top-level fields and "
                    "replace only changed plan sections. Lists replace in full. "
                    "Use plan={} for a top-level fix."
                ),
            },
        }
        # An entry-only correction uses plan={}. Require complete sections
        # for fresh drafts, without weakening plan_validate or the nested types.
        definitions = schema["$defs"]
        context = definitions["ExperimentContext"].copy()
        required = context.pop("required")
        schema["$defs"] = {**definitions, "ExperimentContext": context}
        schema["if"] = {"required": ["repair_id"]}
        schema["else"] = {
            "properties": {"plan": {"type": "object", "required": required}}
        }
        schema["required"] = ["plan"]
    return specs + additions


# Never project arbitrary script keys, raw predictions or arbitrary paths.
_SCORE_FIELDS = (
    "num_samples",
    "sample_coverage",
    "mean_overall_score",
    "pass_rate",
    "accuracy",
    "exact_match",
    "f1",
    "macro_f1",
    "micro_f1",
    "box_f1_iou50",
    "box_f1",
    "format_error_count",
    "format_failure_count",
    "parse_failures",
    "fully_unparseable",
    "num_predictions_malformed",
    "num_inference_failures",
    "precision",
    "recall",
    "micro_precision",
    "micro_recall",
    "template_exact_pass_rate",
    "invalid_output_count",
    "invalid_output_rate",
    "iou_threshold",
    "tp",
    "fp",
    "fn",
)


def score_summary(row: dict) -> dict:
    """Expose scores only for a completed checkpoint with matching evidence."""
    if row.get("kind") != "checkpoint" or row.get("status") != "completed":
        return {}
    receipt = row.get("receipt") or {}
    aggregate = receipt.get("aggregate_metrics")
    if (
        receipt.get("scoring_verified") is not True
        or receipt.get("result_validation_failed")
        or not isinstance(aggregate, dict)
        or not isinstance(row.get("config"), dict)
        or not all(
            row.get(key) is not None
            for key in ("training_run", "node", "step", "checkpoint")
        )
        or not verified_checkpoint_execution(row)
    ):
        return {}
    values = aggregate.get("metrics", aggregate)
    if not isinstance(values, dict):
        return {}
    metrics = {}
    for key in _SCORE_FIELDS:
        source = aggregate if key == "num_samples" and key in aggregate else values
        value = source.get(key)
        if (type(value) is int and abs(value) < 2**53) or (
            type(value) is float and math.isfinite(value)
        ):
            metrics[key] = value
    result: dict = {"verified_metrics": metrics} if metrics else {}
    # Envelope and task clocks overlap. Keep their namespaces and units.
    for group, fields in (
        ("worker_timings_ms", ("inference", "scoring", "total")),
        (
            "envelope_timings_ms",
            ("submit_to_worker", "worker_end_to_completion_observed"),
        ),
        ("platform_timings_ms", ("task", "finish_to_observed")),
    ):
        source = receipt.get(group)
        if isinstance(source, dict):
            times = {
                k: source[k]
                for k in fields
                if type(source.get(k)) is int and 0 <= source[k] < 2**53
            }
            if times:
                result[group] = times
    # Derive the one standard file name from the verified Run. Never forward
    # free-form manifest paths, URLs, tokens or predictions to the agent.
    run_id = receipt.get("run_id")
    if type(run_id) is int and run_id > 0:
        path = f"/workspace/evaluations/output/runs/{run_id}/predictions.jsonl"
        if receipt.get("predictions_path") == path:
            result["predictions_path"] = path
    return result


def related_checkpoint_steps(saved: dict, rows: list[dict]) -> list[dict]:
    """Use the same ledger snapshot, without exporting other watches or raw logs."""
    latest = {
        row["step"]: row
        for row in rows
        if row["kind"] == "checkpoint"
        and row["training_run"] == saved["training_run"]
        and row["node"] == saved["node"]
        and type(row["step"]) is int
        and row["step"] != saved["step"]
    }
    if len(latest) > 8:
        return []
    result = []
    for step, row in sorted(latest.items()):
        data = {"step": step, "attempt": row["attempt"], "status": row["status"]}
        for field in ("run_id", "task_id"):
            value = row["receipt"].get(field)
            if type(value) is int and 0 < value < 2**53:
                data[field] = value
        result.append(data)
    return result


def failure_summary(row: dict) -> dict[str, str | int]:
    """Share a bounded classification, never platform logs or paths."""
    if row.get("status") != "failed":
        return {}
    receipt = row.get("receipt") or {}
    error = receipt.get("error")
    reason = receipt.get("reason")
    if receipt.get("failure_category") == "script_binding":
        return {
            "failure_category": "script_binding",
            "failure_kind": "preflight_version_mismatch"
            if error == PREFLIGHT_VERSION_MISMATCH
            else "script_binding_failed",
        }
    if receipt.get("failure_category") == "script_preflight" and reason in (
        "script_validation_failed",
        "preflight_input_invalid",
    ):
        summary: dict[str, str | int] = {
            "failure_category": "script_preflight",
            "failure_kind": reason,
        }
        for field in ("validation_failures", "repair_round", "generation_stops"):
            count = receipt.get(field)
            if type(count) is int and 0 <= count <= 4:
                summary[field] = count
        if isinstance(error, str):
            for marker, issue in (
                ("Define load_references", "load_references_signature"),
                ("Define score_predictions", "score_predictions_signature"),
                ("No complete adapter returned", "incomplete_adapter"),
                (
                    "Specify targets and predictions exactly once in CLI arguments",
                    "scorer_cli_arguments",
                ),
                ("Expected one targets and one predictions", "scorer_cli_arguments"),
                ("Expected a list or tuple of scorer CLI", "scorer_cli_arguments"),
                ("Use run_scorer", "scorer_cli_not_invoked"),
                ("Reference ID mismatch", "reference_id_mismatch"),
                ("Host parser", "prediction_parser_mismatch"),
                ("Missing or non-numeric ranking metric", "invalid_ranking_metric"),
                ("Parity reference changed", "parity_reference_changed"),
                ("dataset has changed", "dataset_changed"),
                ("sample IDs differ from Init", "sample_identity_mismatch"),
            ):
                if marker in error:
                    summary["validation_issue"] = issue
                    break
            if summary.get("validation_issue") == "scorer_cli_arguments":
                counts = re.search(
                    r"got targets=([0-9]{1,6}), predictions=([0-9]{1,6})\b", error
                )
                if counts:
                    summary["targets_count"] = int(counts[1])
                    summary["predictions_count"] = int(counts[2])
        return summary
    if not isinstance(error, str):
        return {}
    if "FileNotFoundError: Required file not found:" in error:
        return {"failure_kind": "required_file_missing"}
    if re.search(r"\binvalid_line\b", error):
        return {"failure_kind": "invalid_line"}
    if "Reference ID mismatch:" in error:
        return {"failure_kind": "reference_id_mismatch"}
    if "expected str, bytes or os.PathLike object, not dict" in error:
        return {"failure_kind": "path_received_dict"}
    return {}


def render(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def result(
    source: str,
    status: str,
    data: dict,
    action: str,
    *,
    code: str | None = None,
    field: str = "",
    retryable: bool = False,
) -> dict:
    payload: dict[str, Any] = dict(
        status=status,
        source=source,
        observed_at=datetime.now(UTC).isoformat(),
        data=data,
        next_action=action,
    )
    if code:
        payload.update(code=code, field=field, retryable=retryable)
    text = render(payload)
    if len(text) > BUDGET:
        return result(
            source,
            "unknown",
            {},
            "Narrow the request and check the original receipt.",
            code="result_too_large",
            field=field,
        )
    return {
        "content": [{"type": "text", "text": text}],
        "details": payload,
        "is_error": bool(code),
    }


def artifact(page: ArtifactPage, text: str) -> dict:
    start = page.cursor
    if start > len(text):
        return result(
            "frozen_artifact",
            "invalid",
            {},
            "Use next_cursor from the previous page.",
            code="invalid_cursor",
            field="cursor",
        )
    end = min(start + page.limit, len(text))
    while True:
        more = end < len(text)
        data = dict(
            artifact_id=page.artifact_id,
            cursor=start,
            truncated=more,
            next_cursor=end if more else None,
            text=text[start:end],
        )
        response = result(
            "frozen_artifact",
            "ready",
            data,
            "Continue from next_cursor if needed." if more else "End of artifact.",
        )
        if not response["is_error"] or end - start <= 1:
            return response
        end = start + (end - start) // 2


def pending_binding(scope: dict, plan_task_id: str) -> dict | None:
    """A plan attempt without a Studio binding says nothing about submission."""
    rows = [
        row
        for row in scope.get("executions") or ()
        if isinstance(row, dict) and row.get("task_id") == plan_task_id
    ]
    if len(rows) != 1:
        return None
    row = rows[0]
    attempt = row.get("attempt")
    if (
        row.get("platform_task_ids") != []
        or row.get("state") not in ("queued", "preparing", "needs_input")
        or type(attempt) is not int
        or attempt < 1
    ):
        return None
    return result(
        "plan",
        "no_binding",
        {"plan_task_id": plan_task_id, "attempt": attempt, "state": row["state"]},
        "No Studio ID is bound locally. Submission is unknown. Do not poll or "
        "resubmit. Use the signed receipt check for this attempt.",
    )


def candidates(scope: dict, plan_task_id: str) -> list[str]:
    return list(
        dict.fromkeys(
            ref
            for row in scope.get("executions") or []
            if isinstance(row, dict)
            and row.get("task_id") == plan_task_id
            and isinstance(row.get("platform_task_ids"), list)
            for ref in row["platform_task_ids"]
            if isinstance(ref, str)
            and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,255}", ref)
        )
    )


def task_status(response: dict, task_id: str, binding: str) -> dict:
    if response["is_error"]:
        stage = response["details"]["failure_stage"]
        return result(
            "studio",
            "unknown",
            {},
            "For a managed Eval task use sdk_query(operation='checkpoint_status') "
            "and match its task_id. For training use the bound task ID from context. "
            "Never resubmit on query failure."
            if stage == "unbound_task"
            else "Check the bound task in sdk_query context or wait for its receipt. "
            "Never resubmit on query failure.",
            code=stage,
            field=binding,
            retryable=stage in {"platform", "transport", "ledger_unavailable"},
        )
    task = json.loads(response["content"][0]["text"])
    if task.get("task_id") != task_id or not task.get("status"):
        return result(
            "studio",
            "unknown",
            {},
            "Verify the original receipt. Never resubmit.",
            code="unconfirmed_status",
            field=binding,
        )
    data = {
        key: task.get(key)
        for key in ("task_id", "status", "started_at", "finished_at", "completed_at")
    }
    data.update(
        binding=binding,
        updated_at=task.get("updated_at")
        or task.get("completed_at")
        or task.get("finished_at")
        or task.get("started_at"),
    )
    return result(
        "studio",
        task["status"],
        data,
        "Follow the scheduler callback. Do not resubmit.",
    )


def compare_task(scope: dict, response: dict, task_id: str) -> bool:
    """Project an old get_task receipt against the new resolution rules."""
    plans = {
        row["task_id"]
        for row in scope.get("executions") or []
        if task_id in (row.get("platform_task_ids") or [])
    }
    if plans:
        if len(plans) != 1 or candidates(scope, next(iter(plans))) != [task_id]:
            return False
    elif scope.get("baseline_task_id") != task_id:
        return False
    expected = json.loads(response["content"][0]["text"])
    actual = task_status(
        response, task_id, "plan_task_id" if plans else "studio_task_id"
    )
    return not actual["is_error"] and actual["details"]["status"] == expected["status"]
