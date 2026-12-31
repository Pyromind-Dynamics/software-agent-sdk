"""Prepare and probe one immutable GT adapter per managed training scope."""

from __future__ import annotations

import ast
import asyncio
import json
import math
import re
import shlex
import tempfile
import time
from collections.abc import Awaitable, Callable
from pathlib import Path, PurePosixPath
from uuid import uuid4

from filelock import FileLock, Timeout

from harness_adapter.pi_adapter.sandbox_workspace import RemoteSandboxWorkspace
from pyromind_common.platform.evaluation_jobs import (
    PREFLIGHT_VERSION_MISMATCH,
    InvalidEvaluationScript,
    digest,
    executable_evaluation_script,
    sample_envelope,
    source_sample_identity,
    write_receipt,
)
from pyromind_common.platform.frozen_checkpoint import (
    frozen_checkpoint_script,
    frozen_probe_script,
)
from pyromind_common.platform.paths import from_storage_api_path
from pyromind_common.platform.standard_checkpoint import (
    prepare_protocol,
    standard_checkpoint_script,
)
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.ports.checkpoint_evaluations import CheckpointEvaluationStore
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageAuthenticationError,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


Submit = Callable[[str, JsonObject], Awaitable[JsonObject]]
Generate = Callable[[JsonObject, Submit], Awaitable[JsonObject]]
MAX_PREFLIGHT_REPAIRS = 3
LEGACY_CLI_ERROR = (
    "ValueError: Specify targets and predictions exactly once in CLI arguments"
)
GENERATION_ISSUES = (
    "model_idle",
    "model_disconnected",
    "model_rejected",
    "model_aborted",
    "model_interrupted",
)


def preflight_key(watch: dict, attempt: int) -> str:
    return digest(json.dumps([watch, attempt], sort_keys=True))


def _sandbox_result(
    workspace: RemoteSandboxWorkspace, script: str, *, worker: str | None = None
) -> dict:
    """Use the isolated project CPU workspace without model credentials."""
    root = PurePosixPath(workspace.working_dir) / ".eval-preflight" / uuid4().hex
    path = shlex.quote(str(root))
    created = workspace.execute_command(f"mkdir -m 700 -p -- {path}", timeout=15)
    if created.exit_code:
        raise RuntimeError("Preflight workspace unavailable")
    try:
        with tempfile.TemporaryDirectory(prefix="gt-probe-") as tmp:
            if worker:
                source = Path(tmp) / "worker.py"
                source.write_text(worker, encoding="utf-8")
                workspace.checked_file_upload(source, str(root / source.name))
            file = Path(tmp) / "score.py"
            file.write_text(script, encoding="utf-8")
            workspace.checked_file_upload(file, str(root / file.name))
        result = workspace.execute_command(
            f"cd {path} && env -i PATH=/usr/local/bin:/usr/bin:/bin "
            'HOME="$PWD" TMPDIR="$PWD" '
            f"python3 -I -B score.py --preflight {shlex.quote(workspace.storage_path)}",
            timeout=90,
        )
        if result.timeout_occurred or result.exit_code:
            raise RuntimeError("Preflight sandbox execution did not finish")
        lines = [
            line
            for line in result.stdout.splitlines()
            if line.startswith("EVAL_PREFLIGHT=")
        ]
        if len(lines) != 1:
            raise RuntimeError("Missing preflight result")
        proof = json.loads(lines[0].split("=", 1)[1])
        if error := proof.get("error"):
            raise InvalidEvaluationScript(str(error)[:540])
        return proof
    finally:
        try:
            workspace.execute_command(f"rm -rf -- {path}", timeout=15)
        except Exception:
            pass


def probe_scorer(workspace: RemoteSandboxWorkspace, script: str, expected: int) -> dict:
    proof = _sandbox_result(workspace, script)
    if (
        proof.get("sample_count") != expected
        or proof.get("probe_count") != min(3, expected)
        or not re.fullmatch("[0-9a-f]{64}", str(proof.get("references_sha256")))
        or not isinstance(proof.get("ranking_order"), list)
        or not proof["ranking_order"]
    ):
        raise InvalidEvaluationScript("Invalid full-set reference or CLI proof")
    return proof


def validation_failure(source: str, error: str, scope: str, previous: dict) -> dict:
    try:
        normalized = ast.dump(ast.parse(source))
    except SyntaxError:
        normalized = source.strip()
    signature = digest(
        json.dumps([scope, digest(normalized), re.sub(r"gt-[\w-]+/", "gt-…/", error)])
    )
    return {
        "phase": "script_validation_failed",
        "failure_fingerprint": signature,
        "repeated_failure": signature in previous,
        "error": error,
    }


def _waiting(reason: str, state: dict) -> dict:
    count = int(state.get("retries", 0)) + 1
    return {
        "phase": "waiting_submission",
        "reason": reason,
        "retries": count,
        "retry_at": time.time() + (15, 30, 60, 120)[min(count - 1, 3)],
    }


def reopen_unsubmitted_preflight(
    root: Path, watch: dict, criteria: dict, attempt: int, rejected_sha: str
) -> bool:
    """Consume one CPU repair, once, only for the exact unsubmitted candidate."""
    key = preflight_key(watch, attempt)
    file = root / f"{key}.json"
    context = digest(json.dumps([key, criteria], sort_keys=True))
    try:
        with FileLock(str(file) + ".lock", timeout=0):
            state = json.loads(file.read_bytes())
            if (
                not isinstance(state, dict)
                or state.get("context") != context
                or state.get("phase") != "preflight_ready"
                or state.get("script_sha256") != rejected_sha
                or state.get("frozen")
                or state.get("version_repair")
                or state.get("repair_round", 0) >= MAX_PREFLIGHT_REPAIRS
            ):
                return False
            write_receipt(
                file,
                {
                    "context": context,
                    "phase": "repairing",
                    "version_repair": True,
                    "repair_round": state.get("repair_round", 0) + 1,
                    "last_validation_error": PREFLIGHT_VERSION_MISMATCH,
                    "failures": state.get("failures", {}),
                    "validation_failures": state.get("validation_failures", 0) + 1,
                },
            )
            return True
    except (Timeout, ValueError, OSError):
        return False


def read_preflight(
    root: Path, watch: dict, attempt: int, criteria: dict | None = None
) -> dict:
    key = preflight_key(watch, attempt)
    try:
        previous = json.loads((root / f"{key}.json").read_bytes())
    except (FileNotFoundError, ValueError):
        return {}
    if not isinstance(previous, dict) or (
        criteria is not None
        and previous.get("context")
        != digest(json.dumps([key, criteria], sort_keys=True))
    ):
        return {}
    # Earlier workers could pass the probe without invoking every bound CLI.
    required = previous.get("binding", {}).get("scorers", {})
    if previous.get("phase") == "preflight_ready" and previous.get(
        "cli_count", 0
    ) < len(required):
        return {}
    return previous


def _retry_adapter(previous: dict, error: str, can_recheck: bool) -> str | None:
    source = previous.get("rejected_adapter")
    if not isinstance(source, str) or not source or len(source.encode()) > 128_000:
        return None
    failures = previous.get("failures", {})
    if not isinstance(failures, dict):
        return None
    if LEGACY_CLI_ERROR not in failures.values():
        return source

    # A legacy STOP could mask a CLI rejection. Match the exact unsubmitted draft.
    if (
        not can_recheck
        or previous.get("phase") != "failed"
        or previous.get("failure_category") != "script_preflight"
        or previous.get("reason") != "script_validation_failed"
        or previous.get("error") != error
    ):
        return None
    failure = validation_failure(
        source, LEGACY_CLI_ERROR, previous["context"], failures
    )
    if failures.get(failure["failure_fingerprint"]) != LEGACY_CLI_ERROR:
        return None
    return source


def _previous_worker(
    root: Path, watch: dict, criteria: dict, attempt: int, binding: dict
) -> dict | None:
    """A previous probe is a candidate, never proof of a successful platform Run."""
    previous = read_preflight(root, watch, attempt, criteria)
    script = previous.get("script")
    old = previous.get("binding")
    if (
        previous.get("phase") != "preflight_ready"
        or not isinstance(script, str)
        or not script
        or len(script.encode()) > 1024 * 1024
        or digest(script) != previous.get("script_sha256")
        or not isinstance(old, dict)
        or {
            k: v
            for k, v in old.items()
            if k not in {"ranking_order", "references_sha256"}
        }
        != binding
    ):
        return None
    return previous


def selected_scorer(
    root: Path,
    watch: dict,
    binding: dict,
    ledger: CheckpointEvaluationStore,
) -> tuple[str, str] | None:
    """Offer only an identical, selected local scorer for a fresh CPU probe."""
    config = watch["config"]
    keys = ("recipe", "rubric", "sample_data")
    if not config.get("managed") or not all(config.get(k) for k in keys):
        return None
    candidates: dict[str, str] = {}
    for prior in ledger.watches(
        watch["owner"], watch["route"], conversation=watch["conversation"]
    ):
        old = prior["config"]
        if (
            any(
                prior[k] != watch[k]
                for k in ("owner", "route", "conversation", "project")
            )
            or prior["training_run"] == watch["training_run"]
            or not old.get("managed")
            or old.get("frozen_reward")
            or any(old.get(k) != config[k] for k in keys)
        ):
            continue
        result = ledger.summary(prior)
        if not result or result.get("error") or not result.get("selected_step"):
            continue
        for report in result.get("reports", []):
            execution = report.get("verified_execution") or {}
            if (
                report.get("status") == "completed"
                and report.get("step") == result["selected_step"]
                and execution.get("training_run") == prior["training_run"]
                and execution.get("stage") == old["node_id"]
                and execution.get("step") == result["selected_step"]
                and report.get("dataset_sha256") == binding["dataset_sha256"]
                and report.get("verified_sample_ids_sha256")
                == binding["expected_sample_ids_sha256"]
            ):
                # Eligibility follows the exact worker selected by a completed run.
                # Earlier rejected CPU drafts are neither evidence nor candidates.
                saved = read_preflight(root, prior, 1)
                checksum = report.get("script_sha256")
                source = saved.get("adapter")
                if (
                    saved.get("phase") != "preflight_ready"
                    or not isinstance(source, str)
                    or not checksum
                    or saved.get("script_sha256") != checksum
                ):
                    return None
                previous = saved.get("binding")
                if not isinstance(previous, dict):
                    return None
                if {
                    k: v
                    for k, v in previous.items()
                    if k not in {"references_sha256", "ranking_order"}
                } != binding:
                    return None
                try:
                    compiled = standard_checkpoint_script(previous, source)
                except InvalidEvaluationScript:
                    return None
                if compiled != saved.get("script") or digest(compiled) != checksum:
                    return None
                candidates[checksum] = source
    if len(candidates) != 1:
        return None
    return candidates.popitem()


async def prepare_checkpoint(
    root: Path,
    watch: dict,
    criteria: dict,
    attempt: int,
    storage: EvaluationStorage,
    get_workspace: Callable[[], Awaitable[RemoteSandboxWorkspace]],
    generate: Generate,
    previous_failure: str | None = None,
    *,
    on_repair: Callable[[int], Awaitable[None]] | None = None,
    allow_worker_reuse: bool = False,
    adapter_source: str | None = None,
    ledger: CheckpointEvaluationStore | None = None,
) -> dict:
    """Coalesce callback, polling and restart. A probe never creates a platform Job."""
    root.mkdir(parents=True, exist_ok=True)
    key = preflight_key(watch, attempt)
    file = root / f"{key}.json"
    lock = FileLock(str(file) + ".lock", timeout=0)
    try:
        lock.acquire()
    except Timeout:
        return _waiting("preflight_in_progress", {})
    try:
        state = read_preflight(root, watch, attempt)
        config = watch["config"]
        baseline = criteria["baseline"]
        context_hash = digest(json.dumps([key, criteria], sort_keys=True))
        if state.get("context") != context_hash:
            state = {"context": context_hash, "failures": {}}
        # Older hosts persisted a first rejection as terminal. Permit one
        # bounded repair cycle for those files, never for bad inputs or a job.
        if (
            state.get("phase") == "failed"
            and state.get("reason") == "script_validation_failed"
            and "repair_round" not in state
        ):
            state.update(phase="repairing", repair_round=1)
        if (
            state.get("phase") in ("preflight_ready", "failed", "unsupported")
            or state.get("retry_at", 0) > time.time()
        ):
            return state

        def persist(result: dict) -> dict:
            state.update(result)
            write_receipt(file, state)
            return state

        try:
            if frozen := config.get("frozen_reward"):
                descriptor = sample_envelope(config["sample_data"])
                if not isinstance(descriptor, dict) or not descriptor.get(
                    "dataset_mapping"
                ):
                    return persist({"phase": "unsupported"})
                identity = await asyncio.to_thread(
                    source_sample_identity,
                    storage,
                    config["sample_data"],
                    frozen_reward=frozen,
                )
                if (
                    identity["dataset_sha256"] != baseline.get("dataset_sha256")
                    or identity["expected_sample_count"] != baseline.get("num_samples")
                    or identity["expected_sample_ids_sha256"]
                    != baseline.get("sample_ids_sha256")
                    or frozen["manifest_sha256"]
                    != baseline.get("reward_manifest_sha256")
                ):
                    raise InvalidEvaluationScript(
                        "Frozen dataset or Reward differs from Init"
                    )
                worker = await asyncio.to_thread(
                    frozen_checkpoint_script, frozen, descriptor=descriptor
                )
                source = await asyncio.to_thread(
                    executable_evaluation_script, worker, require_sample_loader=True
                )
                probe = frozen_probe_script(source, descriptor, frozen, identity)
                evidence = await asyncio.to_thread(
                    probe_scorer,
                    await get_workspace(),
                    probe,
                    identity["expected_sample_count"],
                )
                return persist(
                    {
                        "phase": "preflight_ready",
                        "frozen": True,
                        "script_sha256": digest(source),
                        "ready_at": time.time(),
                        "sample_count": evidence["sample_count"],
                        "sample_ids_sha256": identity["expected_sample_ids_sha256"],
                        "dataset_sha256": identity["dataset_sha256"],
                        "probe_count": evidence["probe_count"],
                        "mock_scored": evidence["mock_scored"],
                        "validation_failures": 0,
                    }
                )
            # The transient repair path is not part of the ledger. Keep the
            # candidate even if reading the approved inputs needs a retry.
            if (
                adapter_source
                and not state.get("candidate")
                and not state.get("repair_round")
            ):
                persist({"candidate": adapter_source})
            prepared = await asyncio.to_thread(
                prepare_protocol,
                storage,
                config["sample_data"],
                config["rubric"],
                baseline,
            )
            if prepared is None:
                return persist({"phase": "unsupported"})
            binding, evidence = prepared
            can_recheck = (
                attempt > 1
                and allow_worker_reuse
                and not state.get("candidate")
                and not state.get("repair_round")
                and not state.get("reuse_rejected")
            )
            if (
                can_recheck
                and previous_failure == PREFLIGHT_VERSION_MISMATCH
                and (
                    old := _previous_worker(root, watch, criteria, attempt - 1, binding)
                )
            ):
                try:
                    proof = await asyncio.to_thread(
                        probe_scorer,
                        await get_workspace(),
                        old["script"],
                        binding["expected_sample_count"],
                    )
                except InvalidEvaluationScript:
                    proof = {}
                if proof and all(
                    proof[key] == old["binding"].get(key)
                    for key in ("references_sha256", "ranking_order")
                ):
                    state.clear()
                    return persist(
                        {
                            "context": context_hash,
                            "failures": {},
                            "phase": "preflight_ready",
                            "reused_attempt": attempt - 1,
                            "binding": old["binding"],
                            "script": old["script"],
                            "script_sha256": old["script_sha256"],
                            "ready_at": time.time(),
                            "validation_failures": 0,
                            **{
                                k: proof[k]
                                for k in (
                                    "sample_count",
                                    "probe_count",
                                    "cli_count",
                                    "preview_references_sha256",
                                )
                                if k in proof
                            },
                        }
                    )
                persist({"reuse_rejected": True})
            evidence.update(
                kind="checkpoint",
                preflight=True,
                rubric=config["rubric"],
                approved_comparison=criteria,
                attempt=attempt,
                script_exists=False,
            )
            if previous_failure:
                evidence["previous_failure"] = previous_failure[-1800:]
            failures = state["failures"]
            if failures:
                evidence["prior_validation_errors"] = list(failures.values())[-3:]

            def reject(error: str, source: str | None = None) -> None:
                # Record the next round in the same atomic receipt as the
                # rejection. A runner disconnect must not reset the budget.
                repair = int(state.get("repair_round", 0))
                count = int(state.get("validation_failures", 0)) + 1
                state.pop("candidate", None)
                state.pop("reused_attempt", None)
                state.pop("selected_script_sha256", None)
                state.pop("generation_pending", None)
                state.pop("retry_at", None)
                state.pop("reason", None)
                if source is not None:
                    state["rejected_adapter"] = source[:128000]
                elif failures:
                    # STOP submitted no replacement. Keep the scorer's actual error.
                    error = state.get("last_validation_error") or next(
                        iter(failures.values())
                    )
                state.update(last_validation_error=error, validation_failures=count)
                if repair >= MAX_PREFLIGHT_REPAIRS:
                    persist(
                        {
                            "phase": "failed",
                            "failure_category": "script_preflight",
                            "reason": "script_validation_failed",
                            "error": error,
                        }
                    )
                else:
                    persist({"phase": "repairing", "repair_round": repair + 1})

            async def validate(name: str, params: JsonObject) -> JsonObject:
                if name != "submit_checkpoint":
                    raise PermissionError("Unexpected preflight operation")
                source = params.get("script_content")
                if not isinstance(source, str):
                    raise ValueError("Missing scoring adapter")
                try:
                    candidate = await asyncio.to_thread(
                        standard_checkpoint_script, binding, source
                    )
                    persist({"candidate": source})
                    workspace = await get_workspace()
                    proof = await asyncio.to_thread(
                        probe_scorer,
                        workspace,
                        candidate,
                        binding["expected_sample_count"],
                    )
                    final = {
                        **binding,
                        "references_sha256": proof["references_sha256"],
                        "ranking_order": proof["ranking_order"],
                    }
                    compiled = await asyncio.to_thread(
                        standard_checkpoint_script, final, source
                    )
                    selected = state.get("selected_script_sha256")
                    if selected and digest(compiled) != selected:
                        return persist(
                            {
                                "phase": "failed",
                                "failure_category": "script_preflight",
                                "reason": "scoring_protocol_changed",
                                "error": "Scoring references or ranking changed",
                                "validation_failures": 1,
                            }
                        )
                except InvalidEvaluationScript as exc:
                    result = validation_failure(
                        source, str(exc), context_hash, failures
                    )
                    failures[result["failure_fingerprint"]] = result["error"]
                    reject(result["error"], source)
                    return result
                for field in (
                    "candidate",
                    "rejected_adapter",
                    "generation_pending",
                    "last_validation_error",
                    "retry_at",
                    "reason",
                    "failure_category",
                    "error",
                ):
                    state.pop(field, None)
                receipt = {
                    "phase": "preflight_ready",
                    "sample_count": proof["sample_count"],
                    "probe_count": proof["probe_count"],
                    "cli_count": proof["cli_count"],
                    "validation_failures": state.get("validation_failures", 0),
                }
                preview = proof.get("preview_references_sha256")
                if isinstance(preview, str) and re.fullmatch("[0-9a-f]{64}", preview):
                    receipt["preview_references_sha256"] = preview
                persist(
                    {
                        **receipt,
                        "binding": final,
                        "adapter": source,
                        "script": compiled,
                        "script_sha256": digest(compiled),
                        "ready_at": time.time(),
                    }
                )
                return receipt

            # Re-probe the supplied fix or the previous rejected adapter on retry.
            # A resumed probe always keeps its own persisted candidate.
            source = state.get("candidate")
            if (
                ledger is not None
                and attempt == 1
                and not previous_failure
                and not source
                and not state.get("repair_round")
                and not state.get("generation_pending")
            ):
                prior = await asyncio.to_thread(
                    selected_scorer, root, watch, binding, ledger
                )
                if prior:
                    checksum, source = prior
                    persist({"candidate": source, "selected_script_sha256": checksum})
            if (
                attempt > 1
                and previous_failure
                and not source
                and not state.get("repair_round")
            ):
                old = read_preflight(root, watch, attempt - 1, criteria)
                source = _retry_adapter(old, previous_failure, can_recheck)
                if source:
                    persist({"candidate": source, "reused_attempt": attempt - 1})
            if source:
                await validate("submit_checkpoint", {"script_content": source})
                if state.get("phase") in {"preflight_ready", "failed"}:
                    return state
            # Repair the adapter while training is running. A validation
            # rejection never consumes a checkpoint attempt or a platform slot.
            while True:
                repair = int(state.get("repair_round", 0))
                if repair:
                    evidence.update(
                        repair_round=repair,
                        previous_failure=state.get("last_validation_error")
                        or state.get("error"),
                        prior_validation_errors=list(failures.values())[-4:],
                    )
                    if rejected := state.get("rejected_adapter"):
                        evidence["previous_script"] = rejected
                    if on_repair:
                        await on_repair(repair)
                try:
                    request = evidence.copy()
                    if state.get("generation_pending"):
                        request["generation_retry"] = state["generation_retries"]
                    result = await generate(request, validate)
                except (TimeoutError, RuntimeError, OSError):
                    if state.get("phase") in {"preflight_ready", "failed"}:
                        return state
                    if state.get("repair_round", 0) > repair:
                        continue
                    raise
                if state.get("phase") in {"preflight_ready", "failed"}:
                    return state
                if state.get("repair_round", 0) > repair:
                    continue
                # STOP or an incomplete adapter may fail before the model
                # calls validate. Count that refusal against the same budget.
                if result.get("phase") == "script_validation_failed" or (
                    result.get("phase") == "failed"
                    and result.get("reason") == "script_validation_failed"
                ):
                    error = str(result.get("error") or "Evaluation preflight failed")
                    if (
                        result.get("generation_issue") == "model_stopped"
                        or error == "STOP"
                        or error.startswith("No complete adapter returned.")
                    ):
                        state["generation_stops"] = state.get("generation_stops", 0) + 1
                        error = state.get("last_validation_error") or (
                            "No complete adapter returned. Scorer generation "
                            "stopped (STOP)."
                        )
                    reject(error[:800])
                    if state["phase"] == "failed":
                        return state
                    continue
                if result.get("phase") == "failed":
                    return persist(result)
                issue = result.get("generation_issue")
                if (
                    result.get("phase") == "waiting_submission"
                    and issue in GENERATION_ISSUES
                ):
                    retry = int(state.get("generation_retries", 0)) + 1
                    state.update(
                        generation_retries=retry,
                        generation_pending=True,
                        last_generation_issue=issue,
                    )
                    # No adapter, validation or GPU submission occurred. Allow a
                    # single prompt reconnect for a lost stream under this lock,
                    # even if it broke during a repair. Persist before reconnecting
                    # so that a host restart cannot renew the fast retry.
                    if retry == 1 and issue in ("model_idle", "model_disconnected"):
                        state.pop("retry_at", None)
                        state.pop("reason", None)
                        persist({"phase": "generating"})
                        continue
                return persist(_waiting("preflight_model_unavailable", state))
        except (InvalidEvaluationScript, EvaluationStorageMissingError) as error:
            return persist(
                {
                    "phase": "failed",
                    "failure_category": "script_preflight",
                    "reason": "preflight_input_invalid",
                    "error": str(error)[:500],
                }
            )
        except EvaluationStorageAuthenticationError:
            return persist(_waiting("preflight_authentication", state))
        except EvaluationStorageUnavailableError:
            return persist(_waiting("preflight_storage_unavailable", state))
        except (TimeoutError, RuntimeError, OSError):
            return persist(_waiting("preflight_workspace_unavailable", state))
    finally:
        lock.release()


# This driver is only uploaded to the CPU sandbox. Keep the exact platform
# worker as a separate file. Importing its functions must not invoke inference.
_INIT_SCORE = r"""
import hashlib, json, runpy, sys
from pathlib import Path


def replay(binding, source, source_sha):
    worker = runpy.run_path("worker.py")
    root = Path(sys.argv[-1])
    stored = worker["mounted"](source, root)
    report = json.loads(stored.with_name("report.json").read_bytes())
    if report.get("status") != "succeeded":
        return {}
    if report.get("scoring_status") == "unscored":
        if report.get("predictions_sha256") != source_sha:
            return {}
    elif (
        not binding.get("evaluation_config_sha256")
        or report.get("metrics", {}).get("evaluation_mode") != "agent_rubric"
    ):
        return {}
    raw = stored.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source_sha:
        return {}
    dataset = worker["mounted"](binding["dataset_path"], root).read_bytes()
    if hashlib.sha256(dataset).hexdigest() != binding["dataset_sha256"]:
        return {}
    samples = worker["echomind_load_samples"](dataset.decode("utf-8-sig"))
    field = binding["dataset_mapping"].get("id_field", "id")
    ids = [str(row[field]) for row in samples]
    predictions = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row.get("id")
        text = row.get("prediction")
        if (
            not isinstance(key, str) or key in predictions or row.get("error")
            or not isinstance(text, str) or str(row["sample"][field]) != key
        ):
            return {}
        predictions[key] = text
    fingerprint = worker["fingerprint"]
    if (
        len(ids) != binding["expected_sample_count"]
        or len(predictions) != len(ids) or set(predictions) != set(ids)
        or fingerprint(sorted(ids)) != binding["expected_sample_ids_sha256"]
    ):
        return {}
    calls = set()
    load, score = worker["task_adapter"](root, binding, calls)
    references = load(samples)
    if fingerprint(references) != binding["references_sha256"]:
        return {}
    result = score(samples, references, {key: predictions[key] for key in ids})
    metrics, order, _ = worker["check_scores"](result, ids)
    if order != binding["ranking_order"] or set(binding["scorers"]) - calls:
        return {}
    values = {}
    for field in order:
        name = field.removeprefix("-")
        value = metrics.get(name)
        if value is None:
            value = metrics
            for key in name.split("."):
                value = value[key]
        values[name] = value
    return values


try:
    scores = replay(*json.loads(REPLAY_REQUEST))
except Exception:
    scores = {}
print("EVAL_PREFLIGHT=" + json.dumps(scores, allow_nan=False))
"""


async def score_init_predictions(
    root: Path,
    watch: dict,
    reference: dict,
    reports: list[dict],
    attempts: list[dict],
    get_workspace: Callable[[], Awaitable[object]],
) -> dict | None:
    """Score approved Init predictions with the verified checkpoint GT worker."""
    predictions = reference.get("predictions_sha256")
    scripts = {row.get("script_sha256") for row in reports}
    if (
        not predictions
        or not reference.get("metrics_path")
        or not reports
        or len(scripts) != 1
        or None in scripts
        or any(
            not row.get("verified_execution")
            or row.get("verified_sample_ids_sha256")
            != reference.get("sample_ids_sha256")
            or row.get("dataset_sha256") != reference.get("dataset_sha256")
            for row in reports
        )
    ):
        return None
    script_sha = scripts.pop()
    ids = {r["attempt_id"] for r in reports}
    versions = {a["attempt"] for a in attempts if a["id"] in ids}
    source = str(
        PurePosixPath(reference["metrics_path"]).with_name("predictions.jsonl")
    )
    for attempt in sorted(versions):
        key = preflight_key(watch, attempt)
        path = root / "preflight" / f"{key}.json"
        if not path.is_file():
            continue
        candidate = json.loads(path.read_bytes())
        binding = candidate.get("binding")
        if not binding or candidate.get("script_sha256") != script_sha:
            continue
        worker = candidate["script"]
        if (
            digest(worker) != script_sha
            or binding.get("evaluation_config_sha256")
            != reference.get("evaluation_config_sha256")
            or binding["dataset_sha256"] != reference.get("dataset_sha256")
            or binding["expected_sample_count"] != reference.get("num_samples")
            or binding["expected_sample_ids_sha256"]
            != reference.get("sample_ids_sha256")
        ):
            return None
        request = json.dumps(
            [binding, from_storage_api_path(source), predictions], sort_keys=True
        )
        version = digest(json.dumps([key, script_sha, request, _INIT_SCORE]))
        file = root / "init-scores" / f"{version}.json"
        if file.is_file():
            scores = json.loads(file.read_bytes())
        else:
            workspace = await get_workspace()
            if not isinstance(workspace, RemoteSandboxWorkspace):
                return None
            scores = await asyncio.to_thread(
                _sandbox_result,
                workspace,
                f"REPLAY_REQUEST = {request!r}\n" + _INIT_SCORE,
                worker=worker,
            )
        labels = [k.removeprefix("-") for k in binding["ranking_order"]]
        if (
            not labels
            or set(scores) != set(labels)
            or any(
                type(v) not in (int, float) or not math.isfinite(v)
                for v in scores.values()
            )
        ):
            return None
        if not file.is_file():
            file.parent.mkdir(exist_ok=True)
            write_receipt(file, scores)
        result = {
            **reference,
            "predictions_path": source,
            "script_sha256": script_sha,
            "scoring_status": "scored",
            "scoring_source": "checkpoint_replay",
        }
        result.pop("metrics_path")
        result["metrics"] = [
            {
                "label": "evaluated_samples",
                "value": reference["num_samples"],
                "unit": "number",
            },
            *(
                {"label": name, "value": scores[name], "unit": "number"}
                for name in labels
            ),
        ]
        return result
    return None
