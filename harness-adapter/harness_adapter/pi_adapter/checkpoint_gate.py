"""Choose the first ready checkpoint from the scoped, registration-ordered ledger."""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class ScriptGate:
    waiting_for: str | None = None
    step: int | None = None
    script: str | None = None
    dataset: str | None = None
    preflight: dict | None = None
    reason: str | None = None


def _binding(row: dict) -> dict:
    # Only the candidate, its position and attempt vary within a comparison.
    ignore = {"checkpoint", "step", "attempt", "model_path"}
    if row["config"].get("inference_mode", "local") == "local":
        ignore.update({"model", "openai_endpoint"})
    return {key: value for key, value in row["config"].items() if key not in ignore}


def preparation_failed(row: dict) -> bool:
    """A failed model save or merge says nothing about the shared scorer."""
    return row["receipt"].get("failure_category") in {
        "checkpoint_save",
        "model_preparation",
    }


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
    candidates = [row for row in latest.values() if not preparation_failed(row)]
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
        if "scoring_proof" in proof:
            evidence = proof["scoring_proof"]
            execution = proof.get("verified_execution")
            if (
                not isinstance(evidence, dict)
                or not isinstance(execution, dict)
                or evidence.get("execution") != execution
                or execution.get("run_id") != proof["run_id"]
                or execution.get("step") != row["step"]
                or execution.get("training_run") != row["training_run"]
                or execution.get("stage") != row["node"]
                or execution.get("checkpoint") != row["checkpoint"]
                or execution.get("model_path") != row["config"].get("model_path")
                or evidence.get("script_sha256") != checksum
                or evidence.get("dataset_sha256") != proof.get("dataset_sha256")
                or evidence.get("num_samples") != proof.get("expected_sample_count")
                or evidence.get("sample_ids_sha256") != expected
                or not evidence.get("metrics_sha256")
            ):
                continue
        # An explicitly authorized repair of a failed step must be allowed
        # to replace that step's script, but is not reusable until verified.
        if repair and current["attempt"] > 1:
            return ScriptGate()
        return ScriptGate(
            script=checksum,
            dataset=proof.get("dataset_sha256"),
            preflight=proof.get("preflight"),
        )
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


def checkpoint_poll_interval(
    progress: list[dict], phase: str, now: float, *, pending: list[dict] | None = None
) -> float:
    """Shorten fallback polling only near a likely handoff, within this watch."""
    durations: dict[tuple, list[float]] = {}
    waiting = set()
    active = []
    for event in progress:
        scope = (event["training_run"], event["stage"])
        age = now - event["started_at"]
        if (
            event["phase"] == "pilot"
            and event["status"] == "waiting"
            and 0 <= age <= 120
        ):
            waiting.add((*scope, event["pilot_step"]))
        if event["phase"] != phase:
            continue
        if event["status"] == "completed" and event["ended_at"]:
            duration = event["ended_at"] - event["started_at"]
            if duration > 0:
                durations.setdefault(scope, []).append(duration)
        elif (
            event["status"] == "running"
            and age >= 0
            and (phase != "merge" or event.get("reason") == "model_merge")
        ):
            active.append((scope, event["step"], age, event.get("run_id")))

    interval = 15.0
    for scope, step, age, run_id in active:
        if phase == "execution" and (*scope, step) in waiting:
            interval = 7.5
        # First LoRA merge has no history. The initial 60–120s window only
        # controls polling, never declares a model or a Run ready.
        history = durations.get(scope)
        if history:
            estimate = median(history[-3:])
        elif phase == "merge":
            estimate = 90
        else:
            # A single checkpoint has no same-stage history. Recent short
            # managed Runs finished in 222–293s. Halve the fallback delay in
            # that window only for one live Run (at most six extra reads).
            if (
                phase == "execution"
                and 210 <= age < 300
                and len(active) == 1
                and run_id
                and pending
                and len(pending) == 1
                and pending[0].get("kind") == "checkpoint"
            ):
                receipt = pending[0]["receipt"]
                if (
                    receipt.get("run_id") == run_id
                    and receipt.get("phase") == "submitted"
                    and receipt.get("live") is True
                    and not receipt.get("reason")
                    and not receipt.get("error")
                ):
                    interval = 7.5
            continue
        # Durations include discovery lag. Poll more often near the observed
        # end only with a measured same-stage precedent. Keep the first
        # speculative merge and overdue executions on the fallback cadence.
        distance = abs(estimate - age)
        if history and distance <= 15:
            return 3.0
        if distance <= 30:
            interval = 7.5
    return interval
