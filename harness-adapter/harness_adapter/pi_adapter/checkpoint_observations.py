"""Allowlist checkpoint telemetry fields before they leave the adapter."""

import re

from harness_adapter.pi_adapter.checkpoint_preflight import GENERATION_ISSUES
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.ports.observability import CheckpointObservation


def _count(value: object) -> int | None:
    return value if type(value) is int and 0 <= value < 2**63 else None


def checkpoint_observation(
    role: str, evidence: JsonObject
) -> CheckpointObservation | None:
    if role not in ("checkpoint_report_validation", "checkpoint_evaluation"):
        return None
    inputs: JsonObject = {}
    if (evaluated := evidence.get("kind")) in ("baseline", "checkpoint", "test"):
        inputs["evaluation_kind"] = evaluated
    if (step := _count(evidence.get("step"))) is not None:
        inputs["step"] = step
    if role == "checkpoint_report_validation":
        if (kind := evidence.get("report_type")) in ("placeholder", "final"):
            inputs["report_type"] = kind
        inputs["views"] = (
            ["hosted", "local"] if evidence.get("has_local") is True else ["hosted"]
        )
        for key in (
            "run_id",
            "validation_queue_ms",
            "workspace_ready_ms",
            "preview_sample_count",
            "scored_sample_count",
            "storage_asset_count",
            "hosted_asset_count",
        ):
            if (count := _count(evidence.get(key))) is not None:
                inputs[key] = count
    else:
        if (attempt := _count(evidence.get("attempt"))) is not None:
            inputs["attempt"] = attempt
        if isinstance(exists := evidence.get("script_exists"), bool):
            inputs["script_exists"] = exists
        inputs["repair"] = "previous_failure" in evidence
        if evidence.get("preflight") is True:
            inputs["preflight"] = True
            if retry := _count(evidence.get("generation_retry")):
                inputs["generation_retry"] = retry
            if (repair := _count(evidence.get("repair_round"))) is not None:
                inputs["repair_round"] = repair
            if isinstance(identity := evidence.get("dataset_identity"), dict):
                if (count := _count(identity.get("expected_sample_count"))) is not None:
                    inputs["sample_count"] = count
    return CheckpointObservation(inputs)


def record_browser_result(
    observation: CheckpointObservation, receipt: JsonObject
) -> None:
    # The sandbox validator has already verified the document digests and record count.
    output = observation.outputs
    output["passed"] = True
    for key in ("upload_count", "staging_ms", "browser_run_ms"):
        if (duration := _count(receipt.get(key))) is not None:
            output[key] = duration
    if receipt.get("engine") == "chromium":
        output["engine"] = "chromium"
    version = receipt.get("browser_version")
    if isinstance(version, str) and re.fullmatch(r"[0-9.]{1,40}", version):
        output["browser_version"] = version
    if (count := _count(receipt.get("sample_count"))) is not None:
        output["preview_sample_count"] = count
    if isinstance(digests := receipt.get("sha256"), dict):
        output["verified_views"] = [
            view for view in ("hosted", "local") if view in digests
        ]
    for key in ("verified_message_images", "media_retries"):
        if isinstance(counts := receipt.get(key), dict):
            output[key] = {
                view: count
                for view in ("hosted", "local")
                if (count := _count(counts.get(view))) is not None
            }


def record_browser_issue(observation: CheckpointObservation, error: str) -> None:
    """Never log the actual HTML, media path, sample ID or exception text."""
    if issue := re.fullmatch(
        r"(A visible image could not be opened|Missing message image|"
        r"Unavailable message media)"
        r" for sample ([1-9][0-9]{0,6}) in (hosted|local)",
        error,
    ):
        observation.outputs.update(
            media_issue={
                "A visible image could not be opened": "decode",
                "Missing message image": "missing",
                "Unavailable message media": "unavailable",
            }[issue[1]],
            preview_position=int(issue[2]),
            failed_view=issue[3],
        )


def record_submission_result(
    observation: CheckpointObservation, receipt: JsonObject
) -> None:
    phase = receipt.get("phase")
    if phase in (
        "preflight_ready",
        "waiting_submission",
        "creating_job",
        "job_created",
        "creating_run",
        "submitted",
        "script_validation_failed",
        "failed",
        "waiting_report",
        "report_ready",
    ):
        observation.outputs["phase"] = phase
    if observation.inputs.get("preflight") and phase == "waiting_submission":
        if (issue := receipt.get("generation_issue")) in GENERATION_ISSUES:
            observation.outputs["error_category"] = issue
    if observation.inputs.get("repair_round") and (
        mode := receipt.get("repair_mode")
    ) in ("edit", "edit_rejected", "full"):
        observation.outputs["repair_mode"] = mode
    for key in ("sample_count", "probe_count", "cli_count", "validation_failures"):
        if (count := _count(receipt.get(key))) is not None:
            observation.outputs[key] = count
    if (run_id := _count(receipt.get("run_id"))) is not None:
        observation.outputs["run_id"] = run_id
    if (
        phase == "script_validation_failed"
        or receipt.get("reason") == "script_validation_failed"
    ):
        observation.outputs["error_category"] = "script_validation_failed"
