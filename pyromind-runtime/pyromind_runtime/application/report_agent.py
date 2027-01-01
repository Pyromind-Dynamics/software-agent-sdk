"""Evidence and delivery tools bound to one approved report-producing attempt."""

import asyncio
import codecs
import json
import logging
import re
from collections.abc import Callable
from pathlib import PurePosixPath

from pyromind_runtime.application.plan_artifact_delivery import (
    InvalidPlanDelivery,
    delivery_key,
    is_superseded_output,
    validate_plan_report,
)
from pyromind_runtime.application.stage_analysis import ROLES
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import ExperimentTask
from pyromind_runtime.domain.snapshot import ConversationSnapshot, TimelineOperation
from pyromind_runtime.domain.storage_paths import (
    from_storage_api_path,
    resolve_conversation_storage_path,
    to_storage_api_path,
)
from pyromind_runtime.domain.task_correlation import TaskCorrelation
from pyromind_runtime.domain.versions import canonical, check_persistable, fingerprint
from pyromind_runtime.ports.checkpoint_evaluations import CheckpointEvaluationStore
from pyromind_runtime.ports.harness import (
    ProjectReportAgent,
    ProjectReportError,
    SessionHandle,
)
from pyromind_runtime.ports.observability import (
    StageTimestamp,
    active_stage_report,
    record_stage_step,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
    EvaluationUploadLoginRequired,
    EvidenceRangeReader,
)


logger = logging.getLogger(__name__)

_EVIDENCE_PAGE_BYTES = 16 * 1024
_PREFETCH_LIMIT_BYTES = 32 * 1024
_MAX_PREFETCH_FILES = 3
_MAX_PREFETCH_DIRECTORIES = 2
_MAX_CACHED_PAGES = 8
_TRAIN_FILES = {
    "trainer_state.json": {
        "epoch",
        "global_step",
        "max_steps",
        "save_steps",
        "train_batch_size",
    },
    "config.json": {"architectures", "model_type", "torch_dtype", "dtype"},
    "adapter_config.json": {"peft_type", "r", "lora_alpha"},
}
_DATASET_MANIFEST = re.compile(
    r"(?:^|[_.-])(?:audit|manifest|metadata|stats|statistics|metrics|summary|report"
    r"|verification|integrity)(?:[_.-]|$)",
    re.IGNORECASE,
)
_DATASET_EVIDENCE_FIELDS = frozenset(
    {
        "dataset",
        "dataset_name",
        "files",
        "splits",
        "counts",
        "split_counts",
        "sample_count",
        "total_count",
        "train_count",
        "validation_count",
        "train_rows",
        "val_rows",
        "n_train_records",
        "n_val_records",
        "n_test_records",
        "metrics",
        "label_distribution",
        "label_distributions",
        "label_counts",
        "cross_split_leakage",
        "group_overlap",
        "unchanged",
        "test_count",
        "statistics",
        "checks",
    }
)


def count_storage_request(metrics: JsonObject) -> None:
    previous = metrics.get("storage_request_count")
    metrics["storage_request_count"] = (
        previous if isinstance(previous, int) else 0
    ) + 1


class EvidenceRequestError(ValueError):
    def __init__(self, code: str, message: str, *, field: str = "path") -> None:
        self.code = code
        self.field = field
        super().__init__(message)


def _dataset_manifest_priority(path: str) -> int:
    file = PurePosixPath(path)
    if file.suffix.lower() != ".json":
        return 3
    name = file.stem.lower()
    if name in {"audit", "dataset_audit", "export_audit"}:
        return 0
    if not _DATASET_MANIFEST.search(name):
        return 3
    return 2 if name.startswith("report") or name == "near_duplicate_audit" else 1


def _missing_training_classes(fields: JsonObject, task: ExperimentTask) -> bool | None:
    checks = fields.get("checks")
    if isinstance(checks, dict) and isinstance(
        verdict := checks.get("train_class_coverage"), bool
    ):
        return not verdict
    # Only interpret split histograms as a gate when the approved task
    # explicitly requires training coverage for the validation labels.
    if not any(
        condition.kind == "train_class_coverage"
        for condition in task.completion_conditions
    ):
        return None
    counts = fields.get("label_counts")
    if not isinstance(counts, dict):
        return None
    train, validation = counts.get("train"), counts.get("val", counts.get("validation"))
    if not isinstance(train, dict) or not isinstance(validation, dict):
        return None
    if (
        not train
        or not validation
        or any(
            type(count) is not int or count < 0
            for count in [*train.values(), *validation.values()]
        )
    ):
        return None
    return any(
        type(count) is int and count > 0 and train.get(label, 0) == 0
        for label, count in validation.items()
    )


def training_report_counters(
    run: ExperimentExecutionView,
    snapshot: ConversationSnapshot,
    cluster: str | None,
    verify: Callable[[TaskCorrelation], bool],
    ledger: CheckpointEvaluationStore | None = None,
    owner: str | None = None,
) -> JsonObject | None:
    """Reuse numeric observations without granting access to sibling files."""
    task_id = run.platform_task_id
    model = run.execution_outputs.get("final_model")
    if (
        not task_id
        or not cluster
        or not model
        or run.role_id != "main"
        or run.state != "succeeded"
        or (run.stage_snapshot or {}).get("kind") != "train"
        or run.platform_task_ids not in ((), (task_id,))
    ):
        return None
    task = next((t for t in snapshot.external_tasks if t.task_id == task_id), None)
    if (
        not task
        or task.kind != "workflow_run"
        or task.status != "succeeded"
        or task.x_cluster != cluster
        or not (ref := task.correlation)
        or ref.conversation_id != snapshot.conversation_id
        or ref.cluster != cluster
        or ref.task_kind != task.kind
        or ref.type != "main"
        or not (execution := ref.execution)
        or execution.project_id != run.project_id
        or execution.task_id != run.task_id
        or execution.attempt != run.plan_attempt
        or execution.plan_sequence != run.plan_sequence
        or not ref.signature
        or not verify(ref)
    ):
        return None
    # Only the latest structured inventory for this callback can be used.
    inspection = next(
        (
            item
            for item in reversed(snapshot.timeline)
            if isinstance(item, TimelineOperation)
            and item.name == "training_analysis"
            and item.task_id == task_id
            and item.run_id
            and item.run_id.startswith(f"callback:{task_id}:succeeded:")
            and isinstance(item.arguments, dict)
            and item.arguments.get("operation") == "artifacts"
            and item.arguments.get("task_id") == task_id
        ),
        None,
    )
    # Report delivery often finishes before the callback's tool runs.
    # Only fall back if no inventory was supplied, never override a failed one.
    if not inspection and ledger is not None and owner:
        observed = ledger.trainer_observation(
            owner, snapshot.conversation_id, run.project_id, cluster, run.run_id
        )
        if not isinstance(observed, dict) or not model.endswith("/final_model"):
            return None
        root = model.removesuffix("/final_model")
        checkpoints = [{**observed, "complete": True}]
    elif (
        not inspection
        or inspection.status != "completed"
        or not isinstance(inspection.details, dict)
        or inspection.details.get("operation") != "artifacts"
        or not isinstance(result := inspection.details.get("result"), dict)
        or result.get("task_id") != task_id
        or not isinstance(nodes := result.get("training_nodes"), list)
        or len(nodes) != 1
        or not isinstance(node := nodes[0], dict)
        or node.get("issues")
        or not isinstance(root := node.get("output_path"), str)
        or f"{root}/final_model" != model
        or not isinstance(checkpoints := node.get("checkpoints"), list)
    ):
        return None
    matches = [
        (c, state)
        for c in checkpoints
        if isinstance(c, dict)
        and type(step := c.get("step")) is int
        and step > 0
        and c.get("path") == f"{root}/checkpoint-{step}"
        and c.get("complete") is True
        and not c.get("issues")
        and isinstance(state := c.get("trainer_state"), dict)
        and type(state.get("global_step")) is int
        and type(state.get("max_steps")) is int
        and state["global_step"] == state["max_steps"] == step
    ]
    if len(matches) != 1:
        return None
    last, state = matches[0]
    counters: JsonObject = {
        k: v
        for k in ("global_step", "max_steps", "epoch", "train_batch_size", "save_steps")
        if isinstance(v := state.get(k), (int, float))
        and not isinstance(v, bool)
        and 0 <= v < 1e100
    }
    logs: JsonObject = {}
    if isinstance(summary := last.get("training_log_summary"), dict):
        for key in (
            "loss",
            "grad_norm",
            "reward",
            "reward_std",
            "train_runtime",
            "step_time",
        ):
            entry = summary.get(key)
            if (
                isinstance(entry, dict)
                and type(count := entry.get("count")) is int
                and type(zero := entry.get("zero")) is int
                and 0 <= zero <= count < 2**63
                and count > 0
                and all(
                    isinstance(value := entry.get(k), (int, float))
                    and not isinstance(value, bool)
                    and abs(value) < 1e100
                    for k in ("mean", "max")
                )
            ):
                logs[key] = {k: entry[k] for k in ("count", "zero", "mean", "max")}
    return {
        "platform_task_id": task_id,
        "trainer_state": counters,
        "training_log_summary": logs,
    }


def training_review_notice(
    snapshot: ConversationSnapshot,
    bound: set[str],
    cluster: str,
    verify: Callable[[TaskCorrelation], bool],
    ledger: CheckpointEvaluationStore | None = None,
    owner: str | None = None,
) -> str:
    """Attach recent trainer observations to Main without another tool round."""
    observations = []
    for run in reversed(snapshot.experiment_executions or ()):
        if run.run_id not in bound:
            continue
        if counters := training_report_counters(
            run, snapshot, cluster, verify, ledger, owner
        ):
            observations.append(counters)
        if len(observations) == 2:
            break
    if not observations:
        return ""
    return (
        "Verified training callback observations by Studio task ID. Use these "
        "for step counts and recorded metrics even if the delivery report has "
        "empty metrics. Counts refer to logged values, not generated samples. "
        "Do not infer runtime from step_time or invent per-step values. For a "
        "timing or workflow review, report missing values as unavailable. "
        "Do not redelegate to fetch these measurements or guess version paths.\n"
        + json.dumps(observations[::-1], allow_nan=False, separators=(",", ":"))
        + "\n"
    )


async def prepare_report_outputs(
    agent: ProjectReportAgent,
    handle: SessionHandle,
    context: RequestContext,
    storage: EvaluationStorage,
    task: ExperimentTask,
    run: ExperimentExecutionView,
    row: dict,
    directories: tuple[str, ...],
    on_tool: Callable[[str | None], None],
    *,
    platform_task_statuses: dict[str, str] | None = None,
    workflow_elapsed_ms: dict[str, int] | None = None,
    training_counters: JsonObject | None = None,
    failed_output_dirs: tuple[str, ...] = (),
    approved_constraints: tuple[str, ...] = (),
    is_current: Callable[[], bool] | None = None,
    presentation: JsonObject | None = None,
    on_presentation: Callable[[JsonObject], None] | None = None,
) -> dict[str, str] | None:
    if is_current is not None and not await asyncio.to_thread(is_current):
        return None
    preparation_started = StageTimestamp.now()
    primary = task.report_output
    assert primary is not None
    ledger_outputs = row.get("verified_outputs") or {}
    evidence_paths = row.get("evidence_paths") or []
    if not isinstance(ledger_outputs, dict) or not isinstance(evidence_paths, list):
        raise InvalidPlanDelivery("invalid_output", "evidence_paths")
    outputs = {
        key: path
        for key, path in {
            **ledger_outputs,
            **run.delivery_outputs,
            **run.execution_outputs,
        }.items()
        if not isinstance(path, str)
        or not is_superseded_output(path, failed_output_dirs)
    }
    paths = {
        from_storage_api_path(v)
        for v in [*outputs.values(), *evidence_paths]
        if isinstance(v, str)
        and v.startswith("/")
        and not is_superseded_output(v, failed_output_dirs)
    }
    roots = {
        PurePosixPath(from_storage_api_path(p))
        for p in directories
        if not is_superseded_output(p, failed_output_dirs)
    }
    ids: list[str] = list(
        dict.fromkeys(
            [
                *run.platform_task_ids,
                *([run.platform_task_id] if run.platform_task_id else []),
            ]
        )
    )
    bound_outputs = {
        output.name: from_storage_api_path(path)
        for output in task.outputs
        if output != primary
        and isinstance(path := outputs.get(output.name), str)
        and path.startswith("/")
    }
    unresolved_outputs = [
        output.name
        for output in task.outputs
        if output != primary and output.name not in bound_outputs
    ]
    accepted: dict[str, str] = {}
    submission_pending = False
    write_started = False
    login_required = False
    inspected_paths: set[str] = set()
    last_error: InvalidPlanDelivery | None = None
    evidence_storage_failure: EvaluationStorageUnavailableError | None = None
    superseded = False
    dataset = (run.stage_snapshot or {}).get("kind") == "dataset"
    cache_enabled = dataset and bool(run.report_evidence_key) and is_current is not None
    pages: dict[tuple[str, int], bytes] = {}
    pages_to_verify: set[tuple[str, int]] = set()
    changed_pages: set[tuple[str, int]] = set()

    def read_page(path: str, offset: int, metrics: JsonObject) -> bytes:
        count_storage_request(metrics)
        if isinstance(storage, EvidenceRangeReader):
            data = storage.read_evidence_range(path, offset, _EVIDENCE_PAGE_BYTES)
            physical_bytes = len(data)
        else:
            full = storage.read(path)
            data = full[offset : offset + _EVIDENCE_PAGE_BYTES]
            physical_bytes = len(full)
        previous = metrics.get("bytes_read")
        metrics["bytes_read"] = (
            previous if isinstance(previous, int) else 0
        ) + physical_bytes
        return data

    def scope_path(value: object, *, field: str = "path") -> str:
        if not isinstance(value, str):
            raise EvidenceRequestError(
                "invalid_evidence_path", "Expected an evidence path", field=field
            )
        try:
            path = from_storage_api_path(value)
        except ValueError as exc:
            raise EvidenceRequestError(
                "invalid_evidence_path", str(exc), field=field
            ) from exc
        if is_superseded_output(path, failed_output_dirs):
            raise InvalidPlanDelivery("invalid_output", "superseded_platform_output")
        if path not in paths and not any(
            PurePosixPath(path).is_relative_to(root) for root in roots
        ):
            raise EvidenceRequestError(
                "evidence_path_out_of_scope",
                "Path outside the current task evidence. A file does not authorize "
                "its parent directory; read the exact evidence_paths or use an "
                "authorized output_directories path.",
                field=field,
            )
        return path

    def execute(method: str, args: JsonObject, metrics: JsonObject) -> JsonObject:
        nonlocal write_started
        if method in {"list_evidence", "read_evidence"}:
            workspace_path = scope_path(args.get("path"))
            path = to_storage_api_path(workspace_path)
            if method == "list_evidence":
                metrics.update(storage_request_count=1, cache_hit=False)
                names = sorted(
                    name
                    for name in storage.list(path)
                    if not is_superseded_output(
                        f"{workspace_path}/{name}", failed_output_dirs
                    )
                )
                for name in names:
                    if name and name not in {".", ".."} and "/" not in name:
                        paths.add(f"{workspace_path}/{name}")
                return {"names": [*names[:1000]], "total": len(names)}
            offset = args.get("offset", 0)
            if type(offset) is not int or offset < 0:
                raise EvidenceRequestError(
                    "invalid_evidence_offset", "Invalid offset", field="offset"
                )
            key = (workspace_path, offset)
            cached = pages.get(key)
            chunk = cached if cached is not None else read_page(path, offset, metrics)
            decoder = codecs.getincrementaldecoder("utf-8")()
            text = decoder.decode(chunk, final=len(chunk) < _EVIDENCE_PAGE_BYTES)
            if text.strip():
                inspected_paths.add(workspace_path)
                changed_pages.discard(key)
                if cached is not None:
                    metrics["cache_hit"] = True
                    pages_to_verify.add(key)
                elif cache_enabled and len(pages) < _MAX_CACHED_PAGES:
                    pages[key] = chunk
            return {
                "text": text,
                "next_offset": offset + len(chunk) - len(decoder.getstate()[0])
                if len(chunk) == _EVIDENCE_PAGE_BYTES
                else None,
            }
        if method != "submit_report":
            raise ValueError("Unknown report tool")
        if accepted:
            metrics.update(storage_request_count=0, cache_hit=True)
            return {"accepted": True}
        body, other = args.get("report"), args.get("outputs")
        if changed_pages:
            raise InvalidPlanDelivery("evidence_changed", "evidence_paths")
        if not inspected_paths:
            raise InvalidPlanDelivery("missing_output", "evidence_paths")
        if not isinstance(body, dict):
            raise InvalidPlanDelivery("invalid_report", primary.name)
        mapped = dict(bound_outputs)
        for name in unresolved_outputs:
            if not isinstance(other, dict) or name not in other:
                raise InvalidPlanDelivery("missing_output", f"verified_outputs.{name}")
            mapped[name] = scope_path(other[name], field=f"outputs.{name}")
        # Bind the source and destination in the host. Model output cannot select
        # another attempt or overwrite its files.
        body = dict(body)
        if ids:
            source: JsonObject = (
                {"platform_task_id": ids[0]}
                if len(ids) == 1
                else {"platform_task_ids": [*ids]}
            )
            body["source"] = source
        files = body.get("files")
        if (run.stage_snapshot or {}).get("kind") == "dataset" and isinstance(
            files, list
        ):
            for index, file in enumerate(files):
                if isinstance(file, dict) and isinstance(file.get("path"), str):
                    scope_path(file["path"], field=f"report.files[{index}].path")
        references = body.get("evidence_paths")
        if isinstance(references, list) and any(
            isinstance(path, str) and is_superseded_output(path, failed_output_dirs)
            for path in references
        ):
            raise InvalidPlanDelivery("invalid_output", "superseded_platform_output")
        check_persistable(body)
        payload = canonical(body).encode()
        if len(payload) > 48 * 1024:
            raise InvalidPlanDelivery("invalid_report", primary.name)
        attempt_dir = fingerprint([run.plan_sequence, run.run_id])
        report_path = resolve_conversation_storage_path(
            handle.session_id,
            f"reports/{attempt_dir}/{fingerprint(body)}.json",
        )
        mapped[primary.name] = report_path

        def list_for_validation(path: str) -> set[str]:
            count_storage_request(metrics)
            return storage.list(path)

        validate_plan_report(
            storage,
            task,
            run,
            {k: to_storage_api_path(v) for k, v in mapped.items()},
            require_schema_version=True,
            draft_report=body,
            failed_output_dirs=failed_output_dirs,
            list_directory=list_for_validation,
        )
        if (run.stage_snapshot or {}).get("kind") == "init" and task.kind == "analysis":
            if not body.get("findings"):
                raise InvalidPlanDelivery("invalid_report", "findings")
            references = body.get("evidence_paths")
            if (
                not isinstance(references, list)
                or not references
                or not all(
                    isinstance(p, str) and p in inspected_paths for p in references
                )
            ):
                raise InvalidPlanDelivery("invalid_report", "evidence_paths")
        for workspace_path, offset in sorted(pages_to_verify):
            key = (workspace_path, offset)
            try:
                current = read_page(
                    to_storage_api_path(workspace_path), offset, metrics
                )
            except (EvaluationStorageMissingError, FileNotFoundError):
                current = b""
            if pages[key] != current:
                changed_pages.add(key)
        if changed_pages:
            inspected_paths.difference_update(path for path, _ in changed_pages)
            for key in changed_pages:
                del pages[key]
                pages_to_verify.discard(key)
            raise InvalidPlanDelivery("evidence_changed", "evidence_paths")
        if is_current is not None and not is_current():
            return {"error": "delivery_superseded"}
        count_storage_request(metrics)
        write_started = True
        storage.write(to_storage_api_path(report_path), payload)
        accepted.update(mapped)
        return {"accepted": True}

    async def tool(method: str, args: JsonObject) -> JsonObject:
        nonlocal last_error, evidence_storage_failure, superseded, submission_pending
        nonlocal login_required
        if method not in {"list_evidence", "read_evidence", "submit_report"}:
            return {"error": "Unknown report tool"}
        metrics: JsonObject = {"storage_request_count": 0, "cache_hit": False}
        if method == "read_evidence":
            metrics["bytes_read"] = 0

        def measured(result: JsonObject) -> JsonObject:
            if active_stage_report() is not None:
                result["_stage_observation"] = metrics
            return result

        if is_current is not None and (
            superseded or not await asyncio.to_thread(is_current)
        ):
            superseded = True
            return measured({"error": "delivery_superseded"})
        if login_required:
            return measured({"error": "credentials_required"})
        if method == "submit_report":
            if submission_pending and not accepted:
                return measured({"error": "report_submission_unconfirmed"})
            submission_pending = True
        on_tool(method)
        try:
            result = await asyncio.to_thread(execute, method, args, metrics)
            candidate = args.get("presentation")
            if (
                method == "submit_report"
                and result.get("accepted") is True
                and on_presentation is not None
                and isinstance(candidate, dict)
            ):
                try:
                    check_persistable(candidate)
                    if len(canonical(candidate).encode()) <= 256 * 1024:
                        on_presentation(candidate)
                except Exception:
                    logger.warning("Optional report presentation was not retained")
            if result.get("error") == "delivery_superseded":
                superseded = True
            return measured(result)
        except InvalidPlanDelivery as exc:
            last_error = exc
            if method == "submit_report":
                logger.info(
                    "Report submission rejected: run=%s code=%s field=%s",
                    run.run_id,
                    exc.code,
                    exc.field,
                )
            feedback: JsonObject = {"error": exc.code, "field": exc.field}
            if (
                exc.code == "missing_output"
                and exc.field is not None
                and exc.field.startswith("verified_outputs.")
            ):
                feedback["unresolved_output_names"] = list(unresolved_outputs)
                feedback["expected"] = (
                    "Call submit_report again with outputs mapping these names "
                    "to verified evidence file paths. Keep the report in report."
                )
            if exc.code == "evidence_changed":
                feedback["evidence_to_refresh"] = [
                    {"path": path, "offset": offset}
                    for path, offset in sorted(changed_pages)
                ]
                feedback["expected"] = (
                    "Read these changed evidence pages again before submitting."
                )
            if exc.code == "invalid_report" and exc.field == "checks":
                feedback["expected"] = (
                    "Object mapping up to 32 check names (1-100 characters) to "
                    "booleans; put supporting observations in findings as strings."
                )
                feedback["example"] = {"checks": {"counts_match_plan": True}}
            elif exc.code == "invalid_report_metrics":
                feedback["expected"] = (
                    "Submit metrics as an array of objects with a label, a finite "
                    "JSON number for value, and an optional unit. Omit unavailable "
                    "measurements and describe the missing evidence in findings."
                )
                feedback["example"] = {
                    "metrics": [{"label": "train_loss", "value": 1.25}]
                }
            return measured(feedback)
        except EvidenceRequestError as exc:
            metrics["error_code"] = exc.code
            if method == "submit_report":
                last_error = InvalidPlanDelivery(exc.code, exc.field)
            feedback = {"error": str(exc)[:240], "code": exc.code, "field": exc.field}
            if exc.code == "evidence_path_out_of_scope":
                feedback["known_outputs"] = {
                    name: path for name, path in bound_outputs.items()
                }
                feedback["evidence_paths"] = [path for path in sorted(paths)[:32]]
                feedback["output_directories"] = [str(root) for root in sorted(roots)]
                feedback["expected"] = (
                    "Copy exact paths from known_outputs or evidence_paths. "
                    "For other files, list an authorized output_directory "
                    "first and use its returned names. Do not rewrite "
                    "conversation IDs or run directories."
                )
            return measured(feedback)
        except (ValueError, LookupError) as exc:
            return measured({"error": str(exc)[:240]})
        except EvaluationUploadLoginRequired:
            # A confirmed rejection before upload cannot be fixed by asking the
            # same agent to regenerate the report with the same credentials.
            login_required = True
            return measured({"error": "credentials_required"})
        except EvaluationStorageUnavailableError as exc:
            if method in {"list_evidence", "read_evidence"}:
                evidence_storage_failure = exc
            return measured({"error": "storage_unavailable"})
        except Exception:
            # Transport exceptions can carry a signed download URL.
            return measured({"error": "storage_unavailable"})
        finally:
            # A cancelled to_thread call can still reach storage after return.
            if method == "submit_report" and not write_started:
                caller = asyncio.current_task()
                if caller and not caller.cancelling():
                    submission_pending = False
            on_tool(None)

    role = ROLES[str((run.stage_snapshot or {}).get("kind"))]
    evidence = {
        "project_id": run.project_id,
        "plan_sequence": run.plan_sequence,
        "stage_id": run.stage_id,
        "run_id": run.run_id,
        "job_id": delivery_key(run, "report"),
        "report_evidence_key": run.report_evidence_key,
        "task": task.model_dump(mode="json"),
        "approved_constraints": list(approved_constraints),
        **(
            {"verified_training_completion": run.summary}
            if run.training_artifacts_verified
            else {}
        ),
        "platform_task_ids": ids,
        "platform_task_statuses": {
            task_id: status
            for task_id, status in (platform_task_statuses or {}).items()
            if task_id in ids
        },
        "workflow_elapsed_ms": {
            task_id: ms
            for task_id, ms in (workflow_elapsed_ms or {}).items()
            if task_id in ids
            and (platform_task_statuses or {}).get(task_id) == "succeeded"
        },
        "output_directories": sorted(map(str, roots)),
        "evidence_paths": sorted(paths),
        "known_outputs": outputs,
        "unresolved_output_names": unresolved_outputs,
        "language": context.accept_language or "zh-CN",
    }
    if presentation is not None:
        evidence["presentation"] = presentation
    prefetch_metrics: JsonObject = {"storage_request_count": 0, "bytes_read": 0}
    coverage: set[bool] = set()
    # Only the verified model directory itself is authorized, never a sibling
    # checkpoint inferred from its name. A trainer state may be explicitly bound.
    model = bound_outputs.get("final_model")
    train = (
        role == "train_analysis"
        and model is not None
        and model == run.execution_outputs.get("final_model")
        and any(o.name == "final_model" and o.kind == "model" for o in task.outputs)
        and run.state == "succeeded"
        and bool(run.report_evidence_key)
        and is_current is not None
    )
    if train and training_counters:
        evidence["checkpoint_training_observation"] = training_counters
    if dataset or train:
        miss_reason = "range_read_unsupported"
        prefetch_metrics["prefetch_candidate_count"] = 0
        if train and model:
            candidates = {
                path
                for path in paths
                if PurePosixPath(path).name == "trainer_state.json"
            }
            trusted_roots = {PurePosixPath(model)}
        else:
            candidates = {
                path for path in paths if _dataset_manifest_priority(path) < 3
            }
            trusted_roots = roots - {PurePosixPath("/")}

        def bound_to_successful_output(path: str) -> bool:
            return any(
                PurePosixPath(path).is_relative_to(root) for root in trusted_roots
            )

        if isinstance(storage, EvidenceRangeReader):
            directory_error = False
            if train or not any(
                _dataset_manifest_priority(path) == 0
                and bound_to_successful_output(path)
                for path in candidates
            ):
                for root in sorted(trusted_roots)[:_MAX_PREFETCH_DIRECTORIES]:
                    if is_current is not None and not await asyncio.to_thread(
                        is_current
                    ):
                        return None
                    try:
                        count_storage_request(prefetch_metrics)
                        entries = await asyncio.to_thread(
                            storage.list, to_storage_api_path(str(root))
                        )
                    except (
                        EvaluationStorageMissingError,
                        EvaluationStorageUnavailableError,
                        OSError,
                    ):
                        directory_error = True
                        continue
                    for entry in entries:
                        if PurePosixPath(entry).name != entry or entry in {
                            "",
                            ".",
                            "..",
                        }:
                            continue
                        path = str(root / entry)
                        eligible = (
                            entry in _TRAIN_FILES
                            if train
                            else _dataset_manifest_priority(path) < 3
                        )
                        if eligible and not is_superseded_output(
                            path, failed_output_dirs
                        ):
                            candidates.add(path)
            miss_reason = "directory_unavailable" if directory_error else "no_candidate"
        prefetch_metrics["prefetch_candidate_count"] = len(candidates)
        prefetched: list[JsonObject] = []
        ranked = sorted(
            candidates,
            key=lambda path: (
                not bound_to_successful_output(path),
                _dataset_manifest_priority(path),
                path not in bound_outputs.values(),
                path,
            ),
        )

        async def first_page(path: str) -> tuple[bytes | None, JsonObject]:
            metrics: JsonObject = {}
            try:
                data = await asyncio.to_thread(
                    read_page, to_storage_api_path(path), 0, metrics
                )
            except (
                EvaluationStorageMissingError,
                EvaluationStorageUnavailableError,
                OSError,
            ):
                data = None
            return data, metrics

        candidates_to_read = (
            ranked[:_MAX_PREFETCH_FILES]
            if isinstance(storage, EvidenceRangeReader)
            else []
        )
        if (
            candidates_to_read
            and is_current is not None
            and not await asyncio.to_thread(is_current)
        ):
            return None
        responses = await asyncio.gather(
            *(first_page(path) for path in candidates_to_read)
        )
        for path, (chunk, metrics) in zip(candidates_to_read, responses, strict=True):
            for metric in ("bytes_read", "storage_request_count"):
                value = metrics.get(metric)
                if isinstance(value, int):
                    prior = prefetch_metrics.get(metric)
                    prefetch_metrics[metric] = (
                        prior if isinstance(prior, int) else 0
                    ) + value
            if chunk is None:
                miss_reason = "read_unavailable"
                continue
            try:
                body = (
                    json.loads(chunk) if 0 < len(chunk) < _EVIDENCE_PAGE_BYTES else None
                )
            except (UnicodeError, ValueError, RecursionError):
                miss_reason = "invalid_json"
                continue
            if not isinstance(body, dict):
                miss_reason = "not_bounded_json_object"
                continue
            allowed = (
                _TRAIN_FILES[PurePosixPath(path).name]
                if train
                else _DATASET_EVIDENCE_FIELDS
            )
            fields = {key: body[key] for key in sorted(allowed & body.keys())}
            if not fields:
                miss_reason = "no_supported_fields"
                continue
            item: JsonObject = {"path": path, "fields": fields}
            try:
                packet_size = len(canonical([*prefetched, item]).encode())
            except (ValueError, RecursionError):
                miss_reason = "invalid_json"
                continue
            if packet_size > _PREFETCH_LIMIT_BYTES:
                miss_reason = "packet_limit"
                continue
            prefetched.append(item)
            paths.add(path)
            inspected_paths.add(path)
            pages[(path, 0)] = chunk
            pages_to_verify.add((path, 0))
            if dataset and bound_to_successful_output(path):
                verdict = _missing_training_classes(fields, task)
                if verdict is not None:
                    coverage.add(verdict)
        if prefetched:
            evidence["prefetched_evidence"] = prefetched
            evidence["evidence_paths"] = sorted(paths)
        else:
            prefetch_metrics["prefetch_miss_reason"] = miss_reason
        prefetch_metrics["training_coverage"] = (
            "missing"
            if coverage == {True}
            else "covered"
            if coverage == {False}
            else "conflicting"
            if coverage
            else "unknown"
        )
    record_stage_step(
        "delivery.prepare_evidence",
        preparation_started,
        StageTimestamp.now(),
        {
            "outcome": "blocked" if coverage == {True} else "completed",
            "evidence_path_count": len(paths),
            "unresolved_output_count": len(unresolved_outputs),
            "prefetched_path_count": len(pages),
            **prefetch_metrics,
        },
    )
    if coverage == {True}:
        if is_current is not None and not await asyncio.to_thread(is_current):
            return None
        raise InvalidPlanDelivery(
            "dataset_training_coverage_missing", "train_class_coverage"
        )
    runner_failure: ProjectReportError | None = None
    try:
        if is_current is not None and not await asyncio.to_thread(is_current):
            return None
        delivery = asyncio.create_task(
            agent.prepare_project_report(handle, role, evidence, context, tool)
        )
        try:
            while is_current is not None and not delivery.done():
                done, _ = await asyncio.wait({delivery}, timeout=3)
                if not done and not await asyncio.to_thread(is_current):
                    return None
            try:
                await delivery
            except TimeoutError as exc:
                # The runner may expire during cleanup after a successful write.
                # A thread handling a submission may also still be running.
                if not accepted:
                    if login_required:
                        raise InvalidPlanDelivery("credentials_required") from exc
                    if last_error and not submission_pending:
                        raise last_error from exc
                    code = (
                        "report_submission_unconfirmed"
                        if submission_pending
                        else "runner_deadline"
                    )
                    raise InvalidPlanDelivery(code) from exc
        finally:
            if not delivery.done():
                delivery.cancel()
                await asyncio.gather(delivery, return_exceptions=True)
    except ProjectReportError as exc:
        runner_failure = exc
    if superseded:
        return None
    if not accepted:
        if login_required:
            raise InvalidPlanDelivery("credentials_required")
        if submission_pending:
            raise InvalidPlanDelivery("report_submission_unconfirmed")
        if (
            evidence_storage_failure is not None
            and not inspected_paths
            and (last_error is None or last_error.field == "evidence_paths")
            and (
                runner_failure is None
                or runner_failure.code
                in {"delivery_incomplete", "missing_output", "storage_unavailable"}
            )
        ):
            raise evidence_storage_failure
        if runner_failure is not None and (
            last_error is None
            or runner_failure.code
            not in {last_error.code, "delivery_incomplete", "unknown"}
        ):
            raise InvalidPlanDelivery(runner_failure.code) from None
        raise last_error or InvalidPlanDelivery("delivery_incomplete")
    return accepted
