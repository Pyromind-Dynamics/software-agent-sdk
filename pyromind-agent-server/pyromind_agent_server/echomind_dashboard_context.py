"""Resolve dashboard identity from immutable published execution records."""

from pathlib import Path

from pyromind_agent_server.echomind_dashboard_documents import graph_report_documents
from pyromind_agent_server.echomind_dataset_observations import flywheel_dataset_details
from pyromind_agent_server.echomind_graph_runs import GraphRun, GraphRunStore
from pyromind_agent_server.echomind_model_reports import GraphModelReportStore
from pyromind_agent_server.echomind_run_lineage import _release
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore, StageRun
from pyromind_agent_server.echomind_storage import canonical_uuid
from pyromind_runtime.application.project_observations import TRAINING_METRICS
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboards import (
    DashboardContext,
    DashboardQuery,
    DashboardReport,
)
from pyromind_runtime.domain.echomind_model_reports import ModelEvaluationRecord


def _stage_candidate(
    root: Path,
    run: GraphRun,
    stages: list[StageRun],
    selected: StageRun | None,
    candidate_id: str | None,
) -> ModelEvaluationRecord | None:
    records = []
    if selected and selected.node_type == "evaluator":
        selected_stages = [
            stage
            for stage in stages
            if stage.node_type != "evaluator" or stage.run_id == selected.run_id
        ]
        records = GraphModelReportStore(root).candidates_for_run(run, selected_stages)
        artifact_ids = {
            ref.metadata.get("artifact_id")
            for ref in selected.output_refs
            if ref.artifact_type == "evaluation.report"
            and isinstance(ref.metadata.get("artifact_id"), str)
        }
        project_id = canonical_uuid(run.project_id, kind="project")
        records = [
            record
            for record in records
            if canonical_uuid(record.project_id, kind="project") == project_id
            and record.run_id == run.run_id
            and record.release_id == run.release_id
            and record.release_digest == run.release_digest
            and record.report_artifact_id in artifact_ids
        ]
    if candidate_id:
        record = next((r for r in records if r.candidate_id == candidate_id), None)
        if record is None:
            raise FileNotFoundError("Evaluation candidate is not bound to this attempt")
        return record
    return next(
        (r for r in reversed(records) if r.checkpoint_status in {None, "completed"}),
        records[-1] if records else None,
    )


def graph_dashboard_context(
    root: Path,
    conversation_id: str,
    project_id: str,
    cluster: str,
    query: DashboardQuery,
) -> DashboardContext:
    if not query.graph_run_id:
        raise ValueError("A GraphRun is required")
    if query.report_version_id or query.analysis_job_id:
        raise ValueError("Flywheel views use published attempts, not research reports")
    run = GraphRunStore(root).load(project_id=project_id, run_id=query.graph_run_id)
    if run.lineage_cluster and run.lineage_cluster != cluster:
        raise FileNotFoundError("Dashboard run belongs to another cluster")
    release = _release(root, run)
    node = next((n for n in release.nodes if n.id == query.project_node_id), None)
    if node is None:
        raise FileNotFoundError("Dashboard node is not in this release")
    all_stages = ProjectRunStore(root).list_for_graph_run(
        project_id=project_id, graph_run_id=run.run_id
    )
    stages = [s for s in all_stages if s.node_id == node.id]
    stage = next((s for s in stages if s.run_id == query.stage_run_id), None)
    if query.stage_run_id and stage is None:
        raise FileNotFoundError("Dashboard attempt is not bound to this node")
    if stage is None and stages:
        stage = max(stages, key=lambda item: item.attempt)
    tasks = [t for t in stage.task_runs if t.provider_run_id] if stage else []
    task = next((t for t in tasks if t.task_run_id == query.run_id), None)
    if query.run_id and task is None:
        raise FileNotFoundError("Dashboard task is not bound to this attempt")
    if task is None and len(tasks) == 1:
        task = tasks[0]
    candidate = _stage_candidate(root, run, all_stages, stage, query.candidate_id)
    report_ready = stage is not None and stage.status == "succeeded"
    if node.type == "evaluator":
        report_ready = (
            candidate is not None
            and candidate.checkpoint_status in {None, "completed"}
            and candidate.report_status not in {"invalid", "unavailable"}
            and bool(
                candidate.metrics_uri if candidate.provider else candidate.report_uri
            )
        )
    capabilities = ["getContext", "getTask", "getReport", "notify"]
    if node.type == "train" and task:
        capabilities.append("getMetrics")
    if (
        node.type == "evaluator"
        and candidate
        and candidate.report_status == "ready"
        and candidate.provider != "pyromind.platform.evaluation"
    ):
        capabilities.extend(("getSamples", "getAsset"))
    return DashboardContext(
        project_id=project_id,
        conversation_id=conversation_id,
        project_node_id=node.id,
        phase="flywheel",
        graph_run_id=run.run_id,
        stage_run_id=stage.run_id if stage else None,
        run_id=task.task_run_id if task else None,
        stage_type="eval" if node.type == "evaluator" else node.type,
        config_version=release.content_sha256,
        execution_status=stage.status if stage else "pending",
        report_ready=report_ready,
        task_id=task.provider_run_id if task else None,
        release_id=release.release_id,
        candidate_id=candidate.candidate_id if candidate else None,
        metrics=TRAINING_METRICS if node.type == "train" else (),
        capabilities=tuple(capabilities),
    )


def graph_dashboard_report(
    root: Path, scope: DashboardContext, context: RequestContext
) -> DashboardReport:
    stages = ProjectRunStore(root).list_for_graph_run(
        project_id=scope.project_id, graph_run_id=scope.graph_run_id or ""
    )
    selected = next((s for s in stages if s.run_id == scope.stage_run_id), None)
    if selected is None or selected.node_id != scope.project_node_id:
        raise FileNotFoundError("This attempt has no completed report")
    run = GraphRunStore(root).load(
        project_id=scope.project_id, run_id=scope.graph_run_id or ""
    )
    record = None
    if scope.candidate_id:
        record = _stage_candidate(root, run, stages, selected, scope.candidate_id)
        assert record is not None
    elif selected.status != "succeeded":
        raise FileNotFoundError("This attempt has no completed report")
    projections: list[JsonObject] = []
    documents, unavailable = graph_report_documents(
        root,
        run,
        selected,
        context,
        candidate=record,
        training_runs=frozenset(
            f"graph:{run.run_id}:{task.task_run_id}"
            for stage in stages
            if stage.node_type == "train"
            for task in stage.task_runs
        ),
        projections=projections,
    )
    if record is not None:
        data = record.model_dump(mode="json")
        data["documents"] = documents
        if projections:
            data["projections"] = projections
        if unavailable:
            data["documents_unavailable"] = unavailable
        return DashboardReport(kind="evaluation", data=data)
    siblings = [s for s in stages if s.node_id == scope.project_node_id]
    if scope.stage_type == "dataset" and selected == max(
        siblings, key=lambda s: s.attempt
    ):
        details = flywheel_dataset_details(
            root,
            scope.project_id,
            scope.conversation_id,
            scope.project_node_id,
            scope.graph_run_id or "",
            context,
        )
        data = details.model_dump(mode="json")
        data["documents"] = documents
        if unavailable:
            data["documents_unavailable"] = unavailable
        return DashboardReport(kind="observation", data=data)
    return DashboardReport(
        kind="observation",
        data={
            "project_id": scope.project_id,
            "project_node_id": scope.project_node_id,
            "graph_run_id": scope.graph_run_id,
            "stage_run_id": selected.run_id,
            "metrics": [],
            "summaries": [selected.message],
            "outputs": [ref.model_dump(mode="json") for ref in selected.output_refs],
            "files": [],
            "documents": [document for document in documents],
            **(
                {"documents_unavailable": [entry for entry in unavailable]}
                if unavailable
                else {}
            ),
        },
    )
