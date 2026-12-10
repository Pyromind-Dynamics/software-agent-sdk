"""Evidence and delivery tools bound to one approved report-producing attempt."""

import asyncio
import codecs
import logging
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
from pyromind_runtime.domain.storage_paths import (
    from_storage_api_path,
    resolve_conversation_storage_path,
    to_storage_api_path,
)
from pyromind_runtime.domain.versions import canonical, check_persistable, fingerprint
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
from pyromind_runtime.ports.storage import EvaluationStorage, EvidenceRangeReader


logger = logging.getLogger(__name__)


class EvidenceRequestError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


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
    failed_output_dirs: tuple[str, ...] = (),
    approved_constraints: tuple[str, ...] = (),
    is_current: Callable[[], bool] | None = None,
    presentation: JsonObject | None = None,
    on_presentation: Callable[[JsonObject], None] | None = None,
) -> dict[str, str] | None:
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
    inspected_paths: set[str] = set()
    last_error: InvalidPlanDelivery | None = None
    superseded = False

    def scope_path(value: object) -> str:
        if not isinstance(value, str):
            raise EvidenceRequestError(
                "invalid_evidence_path", "Expected an evidence path"
            )
        try:
            path = from_storage_api_path(value)
        except ValueError as exc:
            raise EvidenceRequestError("invalid_evidence_path", str(exc)) from exc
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
            )
        return path

    def execute(method: str, args: JsonObject, metrics: JsonObject) -> JsonObject:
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
                raise EvidenceRequestError("invalid_evidence_offset", "Invalid offset")
            size = 16 * 1024
            metrics.update(storage_request_count=1, cache_hit=False)
            if isinstance(storage, EvidenceRangeReader):
                chunk = storage.read_evidence_range(path, offset, size)
                metrics["bytes_read"] = len(chunk)
            else:
                data = storage.read(path)
                metrics["bytes_read"] = len(data)
                chunk = data[offset : offset + size]
            decoder = codecs.getincrementaldecoder("utf-8")()
            text = decoder.decode(chunk, final=len(chunk) < size)
            if text.strip():
                inspected_paths.add(workspace_path)
            return {
                "text": text,
                "next_offset": offset + len(chunk) - len(decoder.getstate()[0])
                if len(chunk) == size
                else None,
            }
        if method != "submit_report":
            raise ValueError("Unknown report tool")
        if accepted:
            metrics.update(storage_request_count=0, cache_hit=True)
            return {"accepted": True}
        body, other = args.get("report"), args.get("outputs")
        if not inspected_paths:
            raise InvalidPlanDelivery("missing_output", "evidence_paths")
        if not isinstance(body, dict):
            raise InvalidPlanDelivery("invalid_report", primary.name)
        mapped = dict(bound_outputs)
        for name in unresolved_outputs:
            if not isinstance(other, dict) or name not in other:
                raise InvalidPlanDelivery("missing_output", f"verified_outputs.{name}")
            mapped[name] = scope_path(other[name])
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
            for file in files:
                if isinstance(file, dict) and isinstance(file.get("path"), str):
                    scope_path(file["path"])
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
        storage_calls = 0

        def list_for_validation(path: str) -> set[str]:
            nonlocal storage_calls
            storage_calls += 1
            metrics["storage_request_count"] = storage_calls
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
        metrics["storage_request_count"] = storage_calls + 1
        storage.write(to_storage_api_path(report_path), payload)
        accepted.update(mapped)
        return {"accepted": True}

    async def tool(method: str, args: JsonObject) -> JsonObject:
        nonlocal last_error, superseded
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
            return measured({"error": str(exc)[:240]})
        except (ValueError, LookupError) as exc:
            return measured({"error": str(exc)[:240]})
        except Exception:
            # Transport exceptions can carry a signed download URL.
            return measured({"error": "storage_unavailable"})
        finally:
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
        "platform_task_ids": ids,
        "platform_task_statuses": {
            task_id: status
            for task_id, status in (platform_task_statuses or {}).items()
            if task_id in ids
        },
        "output_directories": sorted(map(str, roots)),
        "evidence_paths": sorted(paths),
        "known_outputs": outputs,
        "unresolved_output_names": unresolved_outputs,
        "language": context.accept_language or "zh-CN",
    }
    if presentation is not None:
        evidence["presentation"] = presentation
    record_stage_step(
        "delivery.prepare_evidence",
        preparation_started,
        StageTimestamp.now(),
        {
            "outcome": "completed",
            "evidence_path_count": len(paths),
            "unresolved_output_count": len(unresolved_outputs),
        },
    )
    try:
        await agent.prepare_project_report(handle, role, evidence, context, tool)
    except ProjectReportError as exc:
        if not superseded and not accepted:
            if last_error is not None and exc.code in {
                last_error.code,
                "delivery_incomplete",
            }:
                raise last_error from None
            raise InvalidPlanDelivery(exc.code) from None
    if superseded:
        return None
    if not accepted:
        raise last_error or InvalidPlanDelivery("delivery_incomplete")
    return accepted
