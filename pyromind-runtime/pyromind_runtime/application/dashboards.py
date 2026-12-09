"""Stage HTML validation and read-only execution context projection."""

import hashlib
import json
import re
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import cast

from pyromind_runtime.application.project_observations import project_observations
from pyromind_runtime.application.versions import Versions, snapshot_result
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboards import (
    DashboardContext,
    DashboardQuery,
    DashboardRegistration,
    DashboardTemplate,
)
from pyromind_runtime.domain.observations import ObservationOverview
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.versions import fingerprint


def automatic_dashboard_instruction(
    query: DashboardQuery, *, preparing_train: bool = False
) -> str:
    arguments = json.dumps(query.model_dump(exclude_none=True), ensure_ascii=False)
    evidence = (
        "Before Train submission prepare its waiting/running view from the "
        "approved metric definitions. "
        if preparing_train
        else "The validated report is ready; use its actual fields. "
    )
    return (
        "Automatically maintain this stage's RSI HTML dashboard in this Main Agent "
        "turn; do not ask the user to click a generation button or approve display "
        "creation. Read the stage-dashboard skill, then call product_versions "
        "inspect_dashboard with a unique command_id and arguments="
        + arguments
        + ". Inspect the actual SDK catalog and available evidence. Reuse a "
        "compatible template; otherwise generate or revise self-contained HTML "
        "and register_dashboard for the same selection. Use only the injected "
        "pyromind methods, never fixed task IDs, credentials or captured data. "
        + evidence
        + "Display registration is separate from business output registration. "
        "Keep display repair bounded; on repeated failure retain standard details "
        "and continue the approved workflow. Do not rerun tasks, query platform "
        "status, change the plan or delay a callback handoff for this display."
    )


def report_dashboard_query(
    snapshot: ConversationSnapshot, report_id: str
) -> DashboardQuery | None:
    project = snapshot.project
    if project is None or snapshot.capabilities.read_only:
        return None
    query = None
    for run in snapshot.experiment_executions or ():
        if (
            run.project_id == project.project_id
            and run.plan_sequence == project.plan_sequence
            and run.role_id == "main"
            and run.stage_id
            and report_id in run.registered_report_ids
        ):
            query = DashboardQuery(
                project_node_id=run.stage_id,
                run_id=run.run_id,
                report_version_id=report_id,
            )
            break
    if query is None:
        for job in snapshot.stage_analyses:
            if (
                job.project_id == project.project_id
                and job.plan_sequence == project.plan_sequence
                and job.status == "ready"
                and job.report_version_id == report_id
            ):
                query = DashboardQuery(
                    project_node_id=job.stage_id, analysis_job_id=job.job_id
                )
                break
    if query is None:
        return None
    try:
        scope, current = research_dashboard_context(
            snapshot, project_observations(snapshot, project.project_id), query
        )
    except ValueError:
        return None
    return (
        query if current and scope.stage_type in {"dataset", "train", "eval"} else None
    )


class _HtmlCheck(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.add(tag)
        if tag in {"iframe", "object", "embed", "form", "base", "link"}:
            raise ValueError(f"Dashboard HTML cannot contain {tag}")
        for name, value in attrs:
            if (
                name in {"src", "href"}
                and value
                and not value.startswith(("data:", "blob:", "#"))
            ):
                raise ValueError("Dashboard HTML must be self-contained")


def validated_template(
    scope: DashboardContext, request: DashboardRegistration
) -> DashboardTemplate:
    if len(request.html.encode()) > 256 * 1024:
        raise ValueError("Dashboard HTML exceeds 256 KiB")
    parser = _HtmlCheck()
    parser.feed(request.html)
    if not {"html", "head", "body", "script"}.issubset(parser.tags):
        raise ValueError("Provide a complete HTML document with an SDK script")
    if not re.search(r"\bpyromind\s*\.", request.html):
        raise ValueError("Dashboard HTML must use the injected pyromind SDK")
    if len({item.key for item in request.metrics}) != len(request.metrics):
        raise ValueError("Dashboard metric keys must be unique")
    identity = fingerprint(
        [
            scope.project_id,
            scope.project_node_id,
            request.sdk_version,
            request.html,
            [metric.model_dump() for metric in request.metrics],
        ]
    )
    return DashboardTemplate(
        id=identity,
        project_id=scope.project_id,
        project_node_id=scope.project_node_id,
        html=request.html,
        sha256=hashlib.sha256(request.html.encode()).hexdigest(),
        metrics=request.metrics,
        created_at=datetime.now(UTC).isoformat(),
    )


def research_dashboard_context(
    snapshot: ConversationSnapshot,
    overview: ObservationOverview,
    query: DashboardQuery,
) -> tuple[DashboardContext, bool]:
    node = next(
        (node for node in overview.nodes if node.id == query.project_node_id), None
    )
    if node is None or node.type not in {"dataset", "train", "eval", "init"}:
        raise ValueError("Dashboard node is not in the current Project plan")
    if query.graph_run_id or query.stage_run_id or query.candidate_id:
        raise ValueError("Flywheel dashboard requires verified execution binding")
    runs = [
        run
        for run in (snapshot.experiment_executions or ())
        if run.project_id == overview.project_id and run.stage_id == node.id
    ]
    report_id = query.report_version_id
    if report_id and report_id not in (
        *node.report_version_ids,
        *node.historical_report_version_ids,
        *node.analysis_report_version_ids,
    ):
        raise ValueError("Dashboard report does not belong to this node")
    analysis = next(
        (
            job
            for job in overview.stage_analyses
            if job.job_id == query.analysis_job_id and job.stage_id == node.id
        ),
        None,
    )
    if query.analysis_job_id and analysis is None:
        raise ValueError("Dashboard analysis does not belong to this node")
    candidates = runs
    explicit_evidence = bool(report_id or analysis)
    if report_id:
        candidates = [
            run for run in candidates if report_id in run.registered_report_ids
        ]
    if analysis:
        candidates = [run for run in candidates if run.run_id in analysis.run_ids]
    selected = next((run for run in runs if run.run_id == query.run_id), None)
    if query.run_id and (
        selected is None or (explicit_evidence and selected not in candidates)
    ):
        raise ValueError("Dashboard execution and report scope do not match")
    if query.run_id:
        run_id = query.run_id
    elif explicit_evidence:
        selected = candidates[0] if len(candidates) == 1 else None
        run_id = selected.run_id if selected else None
    else:
        training_runs = [
            binding.run_id
            for binding in overview.bindings
            if binding.project_node_id == node.id
            and binding.run_id in node.current_run_ids
        ]
        if node.type == "train" and training_runs:
            run_id = training_runs[0] if len(training_runs) == 1 else None
        else:
            run_id = node.current_run_ids[-1] if node.current_run_ids else None
        selected = next((run for run in runs if run.run_id == run_id), None)
    panel = next(
        (panel for panel in overview.config.panels if panel.project_node_id == node.id),
        None,
    )
    binding = next(
        (
            binding
            for binding in overview.available_runs
            if binding.run_id == run_id and binding.project_node_id == node.id
        ),
        None,
    )
    delivery_status = node.delivery_status
    if selected:
        if selected.report_state == "registration_failed":
            delivery_status = "failed"
        elif selected.report_state == "registering":
            delivery_status = "registering"
        elif selected.report_required and not selected.registered_report_ids:
            delivery_status = "pending"
        else:
            delivery_status = None
    capabilities = ["getContext", "getTask", "getReport", "notify"]
    if binding:
        capabilities.append("getMetrics")
    return DashboardContext(
        **query.model_dump(exclude={"run_id"}),
        project_id=overview.project_id,
        conversation_id=snapshot.conversation_id,
        stage_type=node.type,
        config_version=overview.config_version,
        run_id=run_id,
        metrics=panel.metrics if panel else (),
        execution_status=selected.state if selected else node.business_status,
        delivery_status=delivery_status,
        report_ready=bool(
            report_id
            or (analysis and analysis.status == "ready")
            or (selected and selected.registered_report_ids)
            or (not explicit_evidence and not selected and node.report_version_ids)
        ),
        task_id=binding.task_id
        if binding
        else selected.platform_task_id
        if selected
        else None,
        plan_sequence=selected.plan_sequence if selected else overview.plan_sequence,
        capabilities=tuple(capabilities),
    ), (run_id in node.current_run_ids if run_id else not explicit_evidence)


def dashboard_catalog(scope: DashboardContext) -> JsonObject:
    return {
        "sdk_version": "rsi-html-v1",
        "namespace": "pyromind",
        "methods": [
            {"name": name, "available": name in scope.capabilities}
            for name in (
                "getContext",
                "getTask",
                "getMetrics",
                "getReport",
                "getSamples",
                "getAsset",
                "notify",
            )
        ],
        "metrics": [metric.model_dump(mode="json") for metric in scope.metrics],
        "contracts": {
            "getContext": {
                "response": "Public execution identity, metrics and capability names"
            },
            "getTask": {
                "parameters": {},
                "response": {
                    "execution_status": "Platform execution state",
                    "delivery_status": "Report delivery state or null",
                    "report_ready": "boolean",
                },
            },
            "getMetrics": {
                "parameters": {
                    "keys": "optional metric keys",
                    "cursor": "opaque string, initially omitted",
                    "limit": "1..1000",
                },
                "response": {
                    "points": [
                        {
                            "key": "loss",
                            "value": 0.5,
                            "source_point_id": "opaque",
                            "log_step": 1,
                            "training_step": 1,
                        }
                    ],
                    "next_cursor": "opaque",
                    "truncated": False,
                    "gap": False,
                    "observation_status": "available",
                },
                "note": (
                    "No final-completeness flag. After terminal state allow bounded "
                    "tail reads, keep manual refresh and last-read time. Never treat "
                    "an empty page as proof of final archival."
                ),
            },
            "getReport": {
                "kind": "observation or evaluation",
                "data": (
                    "metrics/files/summaries/checks/issues; optional documents "
                    "contains bounded original JSON for verified report versions. "
                    "Use actual inspect report_sample fields."
                ),
            },
            "getSamples": {
                "parameters": {
                    "query": "optional text",
                    "cursor": "optional opaque string",
                    "limit": "1..100",
                },
                "response": {
                    "items": [
                        {
                            "id": "case ID",
                            "status": "passed or failed",
                            "input": {"field": "dataset-defined JSON value"},
                            "reference": "ground-truth JSON value",
                            "prediction": "model-output JSON value",
                            "overall_score": "number or null",
                            "media": [
                                {
                                    "media_id": "opaque ID; optional if unavailable",
                                    "mime_type": "image MIME type when ID exists",
                                    "caption": "source description",
                                }
                            ],
                            "rubric_items": [
                                {
                                    "name": "rubric key",
                                    "passed": "boolean",
                                    "score": "number",
                                    "weight": "number",
                                    "criterion": "criterion text",
                                    "evidence": ["evidence text"],
                                    "failure_reason": "text",
                                }
                            ],
                            "detail": {"metrics": {}, "details": {}},
                            "latency_seconds": "number or null",
                            "error": "text or null",
                            "validation_errors": ["text"],
                        }
                    ],
                    "next_cursor": "opaque string or null",
                    "total": "number",
                    "filtered_total": "number",
                    "revision": "number or null",
                },
                "note": (
                    "This describes fields, not observed samples. Values are "
                    "dataset-specific JSON. Render reference as ground truth; "
                    "there is no required gt field. Request getAsset only for "
                    "media entries with media_id. Check capability availability."
                ),
            },
            "getAsset": {
                "parameters": {"media_id": "Only an ID returned by getSamples"},
                "response": "Blob URL; releaseAsset(url) when unused",
            },
        },
        "instructions": (
            "Produce compact self-contained HTML for a 420px sidebar; "
            "use window.pyromind methods only. Do not hardcode task IDs, "
            "fetch HTTP, read cookies or implement the SDK. Use context-bound "
            "methods, textContent for server text, visibility pause and pagehide "
            "cleanup. Rendering errors must not change workflow state."
        ),
    }


def dashboard_report_documents(
    versions: Versions,
    conversation_id: str,
    report_ids: tuple[str, ...],
    context: RequestContext,
) -> tuple[list[JsonObject], list[JsonObject]]:
    project = versions.project(conversation_id, context, create=False)
    if project is None:
        return [], [
            {"report_version_id": identity, "code": "version_project_unavailable"}
            for identity in report_ids
        ]
    documents: list[JsonObject] = []
    unavailable: list[JsonObject] = []
    for identity in report_ids[:4]:
        try:
            artifact = versions.store.get_version(project.id, identity)
            text = versions.snapshots.read_text(
                snapshot_result(artifact), context, max_bytes=48 * 1024
            )
            body = json.loads(text)
            if not isinstance(body, dict) or len(text.encode()) > 48 * 1024:
                raise ValueError("Dashboard report must be a bounded JSON object")
        except (OSError, ValueError):
            unavailable.append(
                {
                    "report_version_id": identity,
                    "code": "unreadable_invalid_or_oversized_document",
                }
            )
        else:
            documents.append(
                {"report_version_id": identity, "data": cast(JsonObject, body)}
            )
    unavailable.extend(
        {"report_version_id": identity, "code": "document_count_limit"}
        for identity in report_ids[4:]
    )
    return documents, unavailable
