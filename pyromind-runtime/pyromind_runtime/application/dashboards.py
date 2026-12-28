"""Stage HTML validation and read-only execution context projection."""

import hashlib
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import cast

from pyromind_runtime.application.plan_execution import CHECKPOINT_SELECTION_PENDING
from pyromind_runtime.application.preparation_baseline import baseline_score_metrics
from pyromind_runtime.application.project_observations import project_observations
from pyromind_runtime.application.stage_analysis import artifact_belongs_to_execution
from pyromind_runtime.application.versions import Versions, snapshot_result
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboards import (
    DashboardContext,
    DashboardQuery,
    DashboardRegistration,
    DashboardReport,
    DashboardTemplate,
)
from pyromind_runtime.domain.observations import ObservationNode, ObservationOverview
from pyromind_runtime.domain.preparation import PreparationBaseline
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.storage_paths import to_storage_api_path
from pyromind_runtime.domain.versions import ArtifactVersion, fingerprint
from pyromind_runtime.ports.storage import (
    BoundedStorageReader,
    EvaluationStorage,
    EvaluationStorageUnavailableError,
)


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
        + ". Inspect the actual SDK catalog, presentation_issues and available "
        "evidence. Reuse a compatible template; otherwise revise self-contained HTML "
        "and register_dashboard for the same selection. Use only the injected "
        "pyromind methods, never fixed task IDs, credentials or captured data. "
        + evidence
        + 'Use two sections: charts and tables (data-rsi-section="data") and '
        'existing report details (data-rsi-section="report"). Read the catalog\'s '
        "stage reference. For Train include getMetrics reads when the capability "
        "becomes available; while unavailable show a waiting state without calling "
        "it. Raw JSON belongs only in collapsed debug details. Do not generate an "
        "additional AI summary. Display registration is separate from business "
        "output registration. Address advisory presentation_issues within the "
        "existing budget of at most 3 registration attempts in this turn. Static "
        "signals do not verify browser rendering. On repeated failure retain "
        "standard details "
        "and continue the approved workflow. Do not rerun tasks, query platform "
        "status, change the plan or delay a callback handoff for this display."
    )


def observation_dashboard_query(
    snapshot: ConversationSnapshot, node: ObservationNode
) -> DashboardQuery | None:
    """Use the same selection for overview discovery and report handoff."""
    default = DashboardQuery(project_node_id=node.id)
    project = snapshot.project
    if node.type != "eval" or project is None or len(node.current_run_ids) != 1:
        return default
    for run in snapshot.experiment_executions or ():
        if (
            run.run_id != node.current_run_ids[0]
            or run.stage_id != node.id
            or run.project_id != project.project_id
            or run.plan_sequence != project.plan_sequence
            or run.role_id != "main"
        ):
            continue
        # The provisional comparison will be replaced on this same run.
        # Keep live per-checkpoint details available while selection is pending.
        if (
            run.state == "waiting_analysis"
            and CHECKPOINT_SELECTION_PENDING in run.blockers
        ):
            return None
        if (
            run.registered_checkpoint_model
            and len(run.registered_report_ids) == 1
            and run.registered_report_ids == node.report_version_ids
            and not node.analysis_report_version_ids
        ):
            return DashboardQuery(
                project_node_id=node.id,
                run_id=run.run_id,
                report_version_id=run.registered_report_ids[0],
            )
    return default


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
        _, current = research_dashboard_context(
            snapshot, project_observations(snapshot, project.project_id), query
        )
    except ValueError:
        return None
    return query if current else None


class DashboardHtmlError(ValueError):
    """Keep authoring feedback independent of raw exceptions and page content."""

    def __init__(self, message: str, *, repair: str) -> None:
        super().__init__(message)
        self.repair = repair


_FORBIDDEN_TAGS = {
    "iframe": "Render the content inline using the injected SDK.",
    "object": "Render the content inline without a plugin.",
    "embed": "Render the content inline without a plugin.",
    "form": "Use read-only controls without a form.",
    "base": "Keep all references local to the document.",
    "link": "Put styles in an inline style element and omit external resources.",
}


class _HtmlCheck(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.add(tag)
        # Only allowlisted names and parser positions may enter repair hints.
        # In particular, tags on a rejected URL can be arbitrary custom names.
        if tag in _FORBIDDEN_TAGS:
            raise DashboardHtmlError(
                f"Dashboard HTML cannot contain {tag}",
                repair=f"Remove the forbidden {tag} element on line "
                f"{self.getpos()[0]}. {_FORBIDDEN_TAGS[tag]}",
            )
        for name, value in attrs:
            if (
                name in {"src", "href"}
                and value
                and not value.startswith(("data:", "blob:", "#"))
            ):
                raise DashboardHtmlError(
                    "Dashboard HTML must be self-contained",
                    repair=f"Remove the non-local {name} from the element starting "
                    f"on line {self.getpos()[0]}. Inline the resource or use a "
                    "same-document fragment for navigation.",
                )


class _PresentationCheck(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.sections: set[str] = set()
        self.scripts: list[str] = []
        self.unfolded_pre = False
        self._in_script = False
        self._details: list[bool] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        section = attributes.get("data-rsi-section")
        if section in {"data", "report"}:
            self.sections.add(section)
        if tag == "script":
            self._in_script = True
        if tag == "details":
            self._details.append("open" in attributes)
        if tag == "pre" and all(self._details):
            self.unfolded_pre = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_script = False
        if tag == "details" and self._details:
            self._details.pop()

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self.scripts.append(data)


def dashboard_presentation_issues(
    scope: DashboardContext, html: str
) -> tuple[str, ...]:
    parser = _PresentationCheck()
    parser.feed(html)
    issues: list[str] = []
    if "data" not in parser.sections:
        issues.append(
            'data_section_not_detected: Add data-rsi-section="data" for charts '
            "and tables from the actual available stage data, with explicit "
            "waiting, empty and error states."
        )
    if "report" not in parser.sections:
        issues.append(
            'report_section_not_detected: Add data-rsi-section="report" for '
            "existing report details read through getReport; explain unavailable "
            "reports without generating an additional AI summary."
        )
    if scope.stage_type == "train" and not re.search(
        r"\bpyromind\s*\.\s*getMetrics\s*\(", "\n".join(parser.scripts)
    ):
        issues.append(
            "train_metrics_reader_not_detected: No pyromind.getMetrics(...) call "
            "was detected. Include capability-aware metric reads and charts or "
            "tables when getMetrics becomes available. Until then show a waiting "
            "state without calling it; this signal does not mean data is missing."
        )
    if "data" not in parser.sections and parser.unfolded_pre:
        issues.append(
            "raw_json_primary_suspected: A visible pre block without a data "
            "section may leave raw JSON as the primary view. Render charts or "
            "tables and keep raw JSON only in collapsed debug details."
        )
    return tuple(issues)


def validated_template(
    scope: DashboardContext, request: DashboardRegistration
) -> DashboardTemplate:
    if len(request.html.encode()) > 256 * 1024:
        raise DashboardHtmlError(
            "Dashboard HTML exceeds 256 KiB",
            repair="Reduce the UTF-8 size of the document to at most 256 KiB.",
        )
    parser = _HtmlCheck()
    parser.feed(request.html)
    missing = [
        tag for tag in ("html", "head", "body", "script") if tag not in parser.tags
    ]
    if missing:
        raise DashboardHtmlError(
            "Provide a complete HTML document with an SDK script",
            repair=f"Add the missing document elements ({', '.join(missing)}). "
            "Use an inline script that calls the injected pyromind SDK.",
        )
    if not re.search(r"\bpyromind\s*\.", request.html):
        raise DashboardHtmlError(
            "Dashboard HTML must use the injected pyromind SDK",
            repair="No direct pyromind SDK reference was found. Call "
            "pyromind.getContext() directly in the inline script instead of "
            "using only an alias or optional chaining.",
        )
    if len({item.key for item in request.metrics}) != len(request.metrics):
        raise DashboardHtmlError(
            "Dashboard metric keys must be unique",
            repair="Duplicate Train metric keys were found. Keep one metrics "
            "descriptor per key and remove repeated entries.",
        )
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


def preparation_dashboard_scope(
    snapshot: ConversationSnapshot, overview: ObservationOverview
) -> DashboardContext | None:
    """Bind a verified Prepare result when the plan has no separate Init node."""
    project = snapshot.project
    if project is None or project.project_id != overview.project_id:
        return None
    baseline = project.baseline
    if (
        baseline is None
        or baseline.status != "completed"
        or not baseline.predictions_sha256
        or (project.cluster and project.cluster != baseline.cluster)
        or any(node.type == "init" for node in overview.nodes)
    ):
        return None
    node_id = f"baseline:{baseline.run_id}"
    if len(node_id) > 128 or any(node.id == node_id for node in overview.nodes):
        return None
    score = baseline.scoring
    return DashboardContext(
        project_id=project.project_id,
        conversation_id=snapshot.conversation_id,
        project_node_id=node_id,
        plan_sequence=project.plan_sequence,
        stage_type="init",
        config_version=fingerprint(
            [
                overview.config_version,
                baseline.predictions_sha256,
                (
                    score.run_id,
                    score.status,
                    score.reward_manifest_sha256,
                    score.metrics_sha256,
                )
                if score
                else None,
            ]
        ),
        run_id=baseline.run_id,
        task_id=baseline.task_id,
        execution_status="succeeded",
        report_ready=True,
        capabilities=("getContext", "getTask", "getReport", "notify"),
    )


def preparation_dashboard_report(
    baseline: PreparationBaseline,
    context: RequestContext,
    storage_factory: Callable[[RequestContext], EvaluationStorage] | None,
) -> DashboardReport:
    """Use the verified counts even if the project report is no longer readable."""
    score = baseline.scoring
    rescore = score if score and score.run_id != baseline.run_id else None
    summary: JsonObject = {
        "total": baseline.total_samples,
        "successful_predictions": baseline.total_samples - baseline.failed_samples,
        "failed_predictions": baseline.failed_samples,
        "rescoring_status": rescore.status if rescore else None,
    }
    data: JsonObject = {"baseline": summary}
    try:
        storage = storage_factory(context) if storage_factory else None
        if not isinstance(storage, BoundedStorageReader):
            raise ValueError("Cannot read bounded reports")
        source = "report.json"
        root = baseline.output_dir
        if score and score.status == "completed":
            if rescore:
                source, root = "batch_result.json", rescore.output_dir
            elif score.metrics_sha256:
                source = "metrics.json"
        path = f"{root}/{source}"
        payload = storage.read_bounded(to_storage_api_path(path), 48 * 1024)
        report = json.loads(payload)
        if not isinstance(report, dict):
            raise ValueError("Invalid baseline report")
        if source == "batch_result.json" and rescore:
            metrics = baseline_score_metrics(baseline, rescore, report)
        elif source == "metrics.json" and score:
            if hashlib.sha256(payload).hexdigest() != score.metrics_sha256:
                raise ValueError("Init metrics changed after verification")
            metrics = report
        else:
            if (
                report.get("status") != "succeeded"
                or report.get("run_id", baseline.run_id) != baseline.run_id
                or report.get("predictions_sha256", baseline.predictions_sha256)
                != baseline.predictions_sha256
            ):
                raise ValueError("Baseline report does not match the completed run")
            metrics = report.get("metrics", {})
            if not isinstance(metrics, dict):
                raise ValueError("Invalid baseline metrics")
            if "mean_overall_score" in report:
                metrics["mean_overall_score"] = report["mean_overall_score"]
            if report.get("scoring_status") == "unscored":
                summary["scoring_status"] = "unscored"
        json.dumps(metrics, allow_nan=False)
        data["projections"] = [
            {
                "role": "primary_report",
                "source_role": "baseline",
                "preservation": "derived",
                "derived_from": source,
                "source_sha256": "sha256:" + hashlib.sha256(payload).hexdigest(),
                "data": {"metrics": metrics},
            }
        ]
    except (
        OSError,
        LookupError,
        ValueError,
        RecursionError,
        EvaluationStorageUnavailableError,
    ):
        data["documents_unavailable"] = [{"code": "baseline_metrics_unavailable"}]
    return DashboardReport(kind="evaluation", data=data)


def research_dashboard_context(
    snapshot: ConversationSnapshot,
    overview: ObservationOverview,
    query: DashboardQuery,
) -> tuple[DashboardContext, bool]:
    node = next(
        (node for node in overview.nodes if node.id == query.project_node_id), None
    )
    if node is None:
        baseline_scope = preparation_dashboard_scope(snapshot, overview)
        if (
            baseline_scope
            and query.run_id in (None, baseline_scope.run_id)
            and query
            == DashboardQuery(
                project_node_id=baseline_scope.project_node_id, run_id=query.run_id
            )
        ):
            return baseline_scope, True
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


def dashboard_catalog(
    scope: DashboardContext, template: DashboardTemplate | None = None
) -> JsonObject:
    return {
        "sdk_version": "rsi-html-v1",
        "namespace": "pyromind",
        "presentation": {
            "version": 2,
            "sections": {
                "data": 'data-rsi-section="data": charts and tables',
                "report": 'data-rsi-section="report": existing report details',
            },
            "examples": {
                "train": ".agents/skills/stage-dashboard/references/train.html",
                "report": ".agents/skills/stage-dashboard/references/report.html",
            },
            "stage_reference": (
                ".agents/skills/stage-dashboard/references/train.html"
                if scope.stage_type == "train"
                else ".agents/skills/stage-dashboard/references/report.html"
            ),
            "instructions": (
                "Use actual SDK fields for charts/tables and existing report "
                "details. Include capability-aware getMetrics reads for Train; "
                "wait without calling unavailable methods. Raw JSON may appear "
                "only in collapsed debug details. Do not generate an additional "
                "AI summary. Keep report details collapsed by default in a "
                "details element; charts and key metrics remain visible. For "
                "multiple Eval checkpoints show all-candidate "
                "comparison and a display-only detail selector, keeping the "
                "report's selected model distinct from the viewed model. For "
                "Train read optional progress; use its current_step/total_steps "
                "for a step progress bar only when the total is known. Do not "
                "infer a total from log points or elapsed time. Address "
                "presentation_issues within the existing "
                "3-attempt display repair budget; retain standard details and "
                "continue the approved workflow if repair fails."
            ),
            "evidence": (
                "Advisory static signals only: markers and source references "
                "cannot prove a call executes or useful data is rendered. Browser "
                "rendering must be verified in the host; these issues never block "
                "business output registration or workflow progress."
            ),
            "current_template": {
                "presentation_issues": list(
                    dashboard_presentation_issues(scope, template.html)
                )
            }
            if template
            else None,
        },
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
                    "progress": {
                        "current_step": "nonnegative integer training step",
                        "total_steps": "positive integer or null if unknown",
                        "source": "trainer_state (last saved snapshot) or task_log",
                    },
                    "next_cursor": "opaque",
                    "truncated": False,
                    "gap": False,
                    "observation_status": "available",
                },
                "note": (
                    "progress is optional; its step ratio is not overall workflow "
                    "completion. observed_at is response-read time. No "
                    "final-completeness flag. After terminal state allow bounded "
                    "tail reads, keep manual refresh and last-read time. Never treat "
                    "an empty page as proof of final archival."
                ),
            },
            "getReport": {
                "kind": "observation or evaluation",
                "data": (
                    "Host metadata and legacy summaries are separate from documents. "
                    "documents contains original report JSON unchanged in each data "
                    "field. Select by role (primary_report, analysis_report or report) "
                    "and source_role/logical_key shown by inspect, never array index "
                    "or a fixed version ID. Business fields are Project-specific. "
                    "Published outputs can have different source roles. Optional "
                    "data.projections contains derived views of the same execution "
                    "with source_role, derived_from and preservation=derived. Use "
                    "a matching projection only if that role lacks an original. "
                    "Label its source and never count both as separate results. "
                    "documents_unavailable explains missing bindings or reads; do not "
                    "treat a registration receipt as the original report."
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


def _dashboard_report_source(
    versions: Versions,
    project_id: str,
    artifact: ArtifactVersion,
    snapshot: ConversationSnapshot | None,
    project_node_id: str | None,
) -> tuple[ArtifactVersion, str, str | None] | None:
    if snapshot is not None and snapshot.project is not None:
        project = snapshot.project
        runs = [
            run
            for run in snapshot.experiment_executions or ()
            if run.project_id == project.project_id
            and run.stage_id == project_node_id
            and run.role_id == "main"
            and artifact.id in run.registered_report_ids
        ]
        if len(runs) == 1 and runs[0].plan_sequence == project.plan_sequence:
            run = runs[0]
            task = next(
                (task for task in project.plan.tasks if task.id == run.task_id), None
            )
            if task is not None and task.report_output is not None:
                producers = {
                    producer.id: producer.source.task_id
                    for producer in versions.store.list_runs(project_id)
                }
                if not artifact_belongs_to_execution(artifact, run, producers):
                    return None
                role = task.report_output.name
                if (
                    artifact.manifest.output_role == role
                    and not artifact.logical_key.endswith("/delivery-report")
                ):
                    return artifact, "primary_report", role
                parents = [
                    parent
                    for parent in artifact.manifest.parents
                    if parent.relation == role
                ]
                if len(parents) != 1:
                    return None
                source = versions.store.get_version(project_id, parents[0].version_id)
                if (
                    source.project_id != project_id
                    or source.kind not in {"report", "evaluation"}
                    or source.state not in {"ready", "reference_only"}
                    or not artifact_belongs_to_execution(source, run, producers)
                    or source.manifest.output_role not in {None, role}
                ):
                    return None
                return source, "primary_report", role
        if any(
            job.project_id == project.project_id
            and job.stage_id == project_node_id
            and job.status == "ready"
            and job.report_version_id == artifact.id
            for job in snapshot.stage_analyses
        ):
            return artifact, "analysis_report", artifact.manifest.output_role
    if artifact.logical_key.endswith("/delivery-report"):
        return None
    return artifact, "report", artifact.manifest.output_role


def dashboard_report_documents(
    versions: Versions,
    conversation_id: str,
    report_ids: tuple[str, ...],
    context: RequestContext,
    *,
    snapshot: ConversationSnapshot | None = None,
    project_node_id: str | None = None,
    storage_factory: Callable[[RequestContext], EvaluationStorage] | None = None,
) -> tuple[list[JsonObject], list[JsonObject]]:
    project = versions.project(conversation_id, context, create=False)
    if project is None:
        return [], [
            {"report_version_id": identity, "code": "version_project_unavailable"}
            for identity in report_ids
        ]
    documents: list[JsonObject] = []
    unavailable: list[JsonObject] = []
    storage = None
    for identity in report_ids[:4]:
        try:
            artifact = versions.store.get_version(project.id, identity)
            if artifact.project_id != project.id or artifact.kind not in {
                "report",
                "evaluation",
            }:
                raise ValueError("Invalid report version")
            source_binding = _dashboard_report_source(
                versions, project.id, artifact, snapshot, project_node_id
            )
            if source_binding is None:
                unavailable.append(
                    {
                        "report_version_id": identity,
                        "code": "raw_report_binding_unavailable",
                    }
                )
                continue
            source, role, source_role = source_binding
            reference_only = source.state == "reference_only"
            if reference_only:
                if storage is None and storage_factory is not None:
                    storage = storage_factory(context)
                if not isinstance(storage, BoundedStorageReader):
                    unavailable.append(
                        {
                            "report_version_id": identity,
                            "code": "bounded_storage_unavailable",
                        }
                    )
                    continue
                payload = storage.read_bounded(
                    to_storage_api_path(snapshot_result(source).storage_ref), 48 * 1024
                )
                text = payload.decode("utf-8")
            else:
                text = versions.snapshots.read_text(
                    snapshot_result(source), context, max_bytes=48 * 1024
                )
            body = json.loads(text)
            if not isinstance(body, dict) or len(text.encode()) > 48 * 1024:
                raise ValueError("Dashboard report must be a bounded JSON object")
            json.dumps(body, allow_nan=False)
        except (OSError, ValueError, LookupError, EvaluationStorageUnavailableError):
            unavailable.append(
                {
                    "report_version_id": identity,
                    "code": "unreadable_invalid_or_oversized_document",
                }
            )
        else:
            documents.append(
                {
                    "report_version_id": identity,
                    "source_version_id": source.id,
                    "role": role,
                    "source_role": source_role,
                    "logical_key": source.logical_key,
                    "sha256": "sha256:" + hashlib.sha256(text.encode()).hexdigest(),
                    "reference_only": reference_only,
                    "data": cast(JsonObject, body),
                }
            )
    unavailable.extend(
        {"report_version_id": identity, "code": "document_count_limit"}
        for identity in report_ids[4:]
    )
    return documents, unavailable
