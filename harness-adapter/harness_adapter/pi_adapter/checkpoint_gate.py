"""Choose the first ready checkpoint from the scoped, registration-ordered ledger."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ScriptGate:
    waiting_for: str | None = None
    step: int | None = None
    script: str | None = None
    dataset: str | None = None
    reason: str | None = None


def _binding(row: dict) -> dict:
    # Only the candidate, its position and attempt vary within a comparison.
    ignore = {"checkpoint", "step", "attempt", "model_path"}
    if row["config"].get("inference_mode", "local") == "local":
        ignore.update({"model", "openai_endpoint"})
    return {key: value for key, value in row["config"].items() if key not in ignore}


def checkpoint_gate(
    rows: list[dict], current: dict, *, repair: bool = False
) -> ScriptGate:
    if current["kind"] != "checkpoint" or current.get("step") is None:
        return ScriptGate()
    own = current["receipt"]
    if (
        own.get("run_id")
        or own.get("job_id")
        or own.get("phase") in {"creating_job", "creating_run"}
    ):
        return ScriptGate()
    scope = _binding(current)
    group = [
        row
        for row in rows
        if row["kind"] == "checkpoint"
        and row["training_run"] == current["training_run"]
        and row["node"] == current["node"]
        and row.get("step") is not None
        and _binding(row) == scope
    ]
    # The explicit retry of the first checkpoint keeps its place even when
    # several other checkpoints have already been discovered.
    latest: dict[str, dict] = {}
    for row in group:
        latest[row["checkpoint"]] = row
    candidates = [
        row
        for row in latest.values()
        if row["receipt"].get("failure_category")
        not in {"checkpoint_save", "model_preparation"}
    ]
    if not candidates:
        return ScriptGate()
    leader = candidates[0]
    # Old projects may have submitted several steps before this gate existed.
    # A real validated result can seed reuse, never a pending job or local file.
    for row in candidates:
        proof = row["receipt"]
        checksum = proof.get("script_sha256")
        if not isinstance(checksum, str) or not re.fullmatch("[0-9a-f]{64}", checksum):
            continue
        if (
            not proof.get("run_id")
            or proof.get("result_validation_failed")
            or row["status"] == "failed"
        ):
            continue
        if not (
            row["status"] == "completed"
            and proof.get("phase") == "report_ready"
            or proof.get("phase") == "waiting_report"
            and proof.get("scoring_verified") is True
        ):
            continue
        if not proof.get("scoring_verified") and not (
            proof.get("verified_execution") and proof.get("aggregate_metrics")
        ):
            continue
        expected = proof.get("expected_sample_ids_sha256")
        if expected and expected != proof.get("verified_sample_ids_sha256"):
            continue
        # An explicitly authorized repair of a failed step must be allowed
        # to replace that step's script, but is not reusable until verified.
        if repair and current["attempt"] > 1:
            return ScriptGate()
        return ScriptGate(script=checksum, dataset=proof.get("dataset_sha256"))
    if leader["status"] == "failed":
        # Allow an explicit repair from a legacy group with multiple failures.
        leader = next(
            (
                row
                for row in candidates
                if row["attempt"] > 1 and row["status"] != "failed"
            ),
            leader,
        )
    if leader["id"] == current["id"]:
        return ScriptGate()
    return ScriptGate(
        waiting_for=leader["id"],
        step=leader["step"],
        reason="checkpoint_script_repair_required"
        if leader["status"] == "failed"
        else "awaiting_checkpoint_script_verification",
    )
