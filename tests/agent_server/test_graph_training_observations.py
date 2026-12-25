from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException, Request

from pyromind_agent_server import echomind_dashboard_documents
from pyromind_agent_server.api import echomind_observations as api
from pyromind_agent_server.echomind_dashboard_context import (
    graph_dashboard_context,
    graph_dashboard_report,
)
from pyromind_agent_server.echomind_graph_runs import (
    ArtifactRef,
    GraphRunStore,
    TaskRun,
)
from pyromind_agent_server.echomind_model_reports import GraphModelReportStore
from pyromind_agent_server.echomind_projects import (
    ProjectNode,
    ProjectNodeInput,
    ProjectNodeInputBinding,
)
from pyromind_agent_server.echomind_publication import (
    PromotionPolicy,
    PublicationStore,
    PublishedGraph,
    RuntimeRequirements,
)
from pyromind_agent_server.echomind_stage_executors import StageArtifactPayload
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore, StageRun
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.train_observer import ObservationCursor, TrainObserver
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboards import DashboardQuery
from pyromind_runtime.domain.observations import SourcePage
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.infrastructure.file_product_store import FileProductStore


@pytest.fixture
def train_round(tmp_path, monkeypatch):
    pid, stage_id, task_uuid = (str(uuid4()) for _ in range(3))
    root = tmp_path / "projects"
    release = PublishedGraph.build(
        project_id=pid,
        release_id=str(uuid4()),
        source_graph_id=str(uuid4()),
        source_graph_digest="sha256:" + "a" * 64,
        runtime_requirements=RuntimeRequirements(),
        promotion_policy=PromotionPolicy(metric="accuracy"),
        nodes=[
            ProjectNode(id="sft", title="Train", type="train", executor="train_runtime")
        ],
        edges=[],
        published_by="owner",
    )
    PublicationStore(root).save(release)
    run = GraphRunStore(root).create(
        project_id=pid,
        release_id=release.release_id,
        release_digest=release.content_sha256,
        trigger="manual",
        request_id="request",
        inputs={},
    )
    now = datetime.now(UTC)
    task = TaskRun(
        task_run_id=task_uuid,
        stage_run_id=stage_id,
        provider="pyromind.studio.training",
        provider_run_id="872",
        idempotency_key="key",
        request_digest="sha256:" + "b" * 64,
        status="running",
        submitted_at=now,
    )
    stage = StageRun(
        run_id=stage_id,
        graph_run_id=run.run_id,
        project_id=pid,
        node_id="sft",
        node_type="train",
        mode="published_run",
        executor="train_runtime",
        status="waiting_external",
        message="",
        task_runs=[task],
        created_at=now,
        started_at=now,
    )
    ProjectRunStore(root).save(stage)
    context = RequestContext(user_id="owner", profile_id="echomind", x_cluster="test")
    conv = tmp_path / "conversations" / "conversation"
    conv.mkdir(parents=True)
    FileProductStore(conv).create(
        ConversationSnapshot(
            conversation_id=conv.name, capabilities=HarnessCapabilities()
        ),
        user_id=context.user_id,
        profile_id=context.profile_id,
    )
    source = AsyncMock()
    source.read.return_value = SourcePage(
        source_run_id="test-run", next_step=1, has_more=True, points=()
    )
    runtime = ConversationRuntime(
        conv.parent,
        Mock(),
        train_observer=TrainObserver(source, ObservationCursor(b"test")),
    )
    info = SimpleNamespace(
        project=SimpleNamespace(
            project_id=pid, conversation_id=conv.name, cluster="test"
        )
    )
    load = Mock(return_value=(context, info, SimpleNamespace(root=root)))
    monkeypatch.setattr(api, "_load_project", load)
    monkeypatch.setattr(api, "get_product_runtime", lambda _: runtime)
    return root, run, stage, load, source


async def test_round_series_resolves_actual_task_and_scopes_pagination(train_round):
    root, run, stage, load, source = train_round
    task = stage.task_runs[0]
    request = Request({"type": "http"})
    args = (run.project_id, request, stage.node_id, task.task_run_id)
    page = await api.series(
        *args, keys=["loss", "nothing"], graph_run_id=UUID(run.run_id)
    )
    load.assert_called_once_with(request, run.project_id, require_cluster=True)
    assert page.graph_run_id == run.run_id and page.config_version == run.release_digest
    assert page.run_id == task.task_run_id and page.ignored_keys == ("nothing",)
    binding, metrics, *_ = source.read.await_args.args
    assert binding.task_id == task.provider_run_id and [m.key for m in metrics] == [
        "loss"
    ]
    next_task = task.model_copy(
        update={"task_run_id": str(uuid4()), "provider_run_id": "873"}
    )
    ProjectRunStore(root).save(
        stage.model_copy(update={"task_runs": [task, next_task]})
    )
    with pytest.raises(HTTPException) as exc:
        await api.series(
            run.project_id,
            Request({"type": "http"}),
            stage.node_id,
            next_task.task_run_id,
            keys=["loss"],
            cursor=page.next_cursor,
            graph_run_id=UUID(run.run_id),
        )
    assert exc.value.status_code == 422
    source.read.assert_awaited_once()


@pytest.mark.parametrize(
    "mismatch", ["graph", "node", "task", "provider", "release", "owner", "cluster"]
)
async def test_round_series_rejects_mismatched_evidence(train_round, mismatch):
    root, run, stage, load, source = train_round
    task = stage.task_runs[0]
    if mismatch == "release":
        GraphRunStore(root).save(
            run.model_copy(update={"release_digest": "sha256:" + "c" * 64})
        )
    elif mismatch == "cluster":
        GraphRunStore(root).save(run.model_copy(update={"lineage_cluster": "moved"}))
    elif mismatch == "provider":
        unrelated = task.model_copy(update={"provider": "pyromind.studio.dataset"})
        ProjectRunStore(root).save(stage.model_copy(update={"task_runs": [unrelated]}))
    elif mismatch == "owner":
        context, info, projects = load.return_value
        load.return_value = (
            replace(context, user_id="other"),
            info,
            projects,
        )
    with pytest.raises(HTTPException) as exc:
        await api.series(
            run.project_id,
            Request({"type": "http"}),
            "another" if mismatch == "node" else stage.node_id,
            str(uuid4()) if mismatch == "task" else task.task_run_id,
            graph_run_id=uuid4() if mismatch == "graph" else UUID(run.run_id),
        )
    assert exc.value.status_code == (
        422 if mismatch == "release" else 403 if mismatch == "owner" else 404
    )
    source.read.assert_not_awaited()


def test_dashboard_context_resolves_the_selected_published_attempt(train_round):
    root, run, stage, _, _ = train_round
    task = stage.task_runs[0]
    query = DashboardQuery(
        project_node_id=stage.node_id,
        graph_run_id=run.run_id,
        stage_run_id=stage.run_id,
        run_id=task.task_run_id,
    )
    scope = graph_dashboard_context(root, "conversation", run.project_id, "test", query)
    assert scope.phase == "flywheel" and scope.release_id == run.release_id
    assert scope.stage_run_id == stage.run_id and scope.task_id == "872"
    assert scope.run_id == task.task_run_id and "getMetrics" in scope.capabilities
    assert scope.candidate_id is None and "getAsset" not in scope.capabilities
    for invalid in (
        query.model_copy(update={"stage_run_id": str(uuid4())}),
        query.model_copy(update={"run_id": str(uuid4())}),
        query.model_copy(update={"project_node_id": "foreign"}),
    ):
        with pytest.raises(FileNotFoundError):
            graph_dashboard_context(
                root, "conversation", run.project_id, "test", invalid
            )


@pytest.fixture
def checkpoint_round(train_round):
    root, run, template, _, _ = train_round
    release = PublishedGraph.build(
        project_id=run.project_id,
        release_id=str(uuid4()),
        source_graph_id=str(uuid4()),
        source_graph_digest="sha256:" + "a" * 64,
        runtime_requirements=RuntimeRequirements(),
        promotion_policy=PromotionPolicy(metric="accuracy"),
        nodes=[
            ProjectNode(
                id="eval",
                title="Eval",
                type="evaluator",
                executor="evaluator_runtime",
                inputs={
                    "candidate_model": ProjectNodeInput(
                        artifact_type="model.checkpoint",
                        schema_ref="workspace-path",
                        binding=ProjectNodeInputBinding(
                            kind="literal", value="/workspace/model"
                        ),
                    )
                },
                config={
                    "evaluator_runtime": {"provider": "pyromind.platform.evaluation"}
                },
            )
        ],
        edges=[],
        published_by="owner",
    )
    PublicationStore(root).save(release)
    run = run.model_copy(
        update={
            "release_id": release.release_id,
            "release_digest": release.content_sha256,
        }
    )
    GraphRunStore(root).save(run)
    stages = ProjectRunStore(root)
    attempts = []
    training_run = f"graph:{run.run_id}:{template.task_runs[0].task_run_id}"
    for attempt, step, status in ((1, 5, "failed"), (2, 20, "succeeded")):
        stage = template.model_copy(
            update={
                "run_id": str(uuid4()),
                "node_id": "eval",
                "node_type": "evaluator",
                "executor": "evaluator_runtime",
                "attempt": attempt,
                "status": status,
                "finished_at": datetime.now(UTC),
                "error": "later checkpoint failed" if status == "failed" else None,
                "task_runs": [],
            }
        )
        execution = {
            "training_run": training_run,
            "stage": stage.node_id,
            "step": step,
            "run_id": 100 + step,
            "model_path": f"/workspace/merged-{step}",
            "checkpoint": f"/workspace/checkpoint-{step}",
        }
        failed = (
            [
                {
                    "step": 15,
                    "status": "failed",
                    "checkpoint_uri": "/workspace/checkpoint-15",
                }
            ]
            if status == "failed"
            else []
        )
        artifact, _ = stages.write_artifact(
            stage,
            StageArtifactPayload(
                kind="evaluation.report",
                content={
                    "provider": "pyromind.platform.evaluation",
                    "training_run": training_run,
                    "checkpoint_reports": [
                        {
                            "step": step,
                            "attempt": attempt,
                            "status": "completed",
                            "checkpoint_uri": execution["checkpoint"],
                            "model_uri": execution["model_path"],
                            "report_uri": f"/workspace/eval-{step}/report.html",
                            "metrics_uri": f"/workspace/eval-{step}/metrics.json",
                            "platform_receipt": {
                                "phase": "report_ready",
                                "scoring_verified": True,
                                "run_id": execution["run_id"],
                                "verified_execution": execution,
                                "metrics_path": f"/eval-{step}/metrics.json",
                                "aggregate_metrics": {
                                    "identity": execution,
                                    "rmse": 1 / step,
                                },
                            },
                        },
                        *failed,
                    ],
                },
            ),
        )
        stage = stage.model_copy(
            update={
                "output_refs": [
                    ArtifactRef(
                        artifact_type="evaluation.report",
                        uri=artifact.uri,
                        metadata={
                            "artifact_id": artifact.artifact_id,
                            "port": "eval_report",
                        },
                    )
                ]
            }
        )
        stages.save(stage)
        attempts.append(stage)
    return root, run, attempts


def test_checkpoint_projection_preserves_original_and_uses_bound_attempt(
    checkpoint_round, monkeypatch
):
    root, run, (old, _) = checkpoint_round
    scope = graph_dashboard_context(
        root,
        "conversation",
        run.project_id,
        "test",
        DashboardQuery(
            project_node_id="eval", graph_run_id=run.run_id, stage_run_id=old.run_id
        ),
    )
    storage = Mock()
    storage.read.return_value = b'{"rmse":0.2,"extra":[4,5]}'
    monkeypatch.setattr(
        echomind_dashboard_documents,
        "build_evaluation_storage",
        Mock(return_value=storage),
    )
    context = RequestContext(user_id="owner", cookie="session=test")
    data = graph_dashboard_report(root, scope, context).model_dump(mode="json")["data"]
    storage.read.assert_called_once_with("/workspace/eval-5/metrics.json")
    (original,) = data["documents"]
    assert original["source_role"] == "eval_report"
    assert original["data"] == {"rmse": 0.2, "extra": [4, 5]}
    (view,) = data["projections"]
    assert view["preservation"] == "derived" and view["derived_from"] == "eval_report"
    assert view["source_role"] == "selection_report"
    assert view["report_version_id"] == original["report_version_id"]
    assert "selected_step" not in view["data"]
    row, failed = view["data"]["reports"]
    assert failed == {"step": 15, "status": "failed"}
    assert row["step"] == 5 and row["status"] == "completed"
    assert row["metrics"]["rmse"] == 0.2 and row["metrics"]["identity"]["run_id"] == 105
    assert (
        "projections"
        not in graph_dashboard_report(root, scope, replace(context, cookie=None)).data
    )
    storage.read.return_value = b'{"identity":{"run_id":120}}'
    assert "projections" not in graph_dashboard_report(root, scope, context).data
    storage.read.side_effect = (
        echomind_dashboard_documents.EvaluationStorageMissingError("metrics.json")
    )
    missing = graph_dashboard_report(root, scope, context).model_dump(mode="json")[
        "data"
    ]
    assert not missing["documents"]
    assert missing["documents_unavailable"][0]["code"] == "report_source_missing"
    assert missing["projections"] == [view]
    storage.read.side_effect = PermissionError("denied")
    assert "projections" not in graph_dashboard_report(root, scope, context).data


def test_dashboard_checkpoint_report_is_bound_to_selected_attempt(checkpoint_round):
    root, run, (old, latest) = checkpoint_round
    query = DashboardQuery(
        project_node_id="eval", graph_run_id=run.run_id, stage_run_id=old.run_id
    )
    scope = graph_dashboard_context(root, "conversation", run.project_id, "test", query)
    assert (
        scope.candidate_id and scope.report_ready and scope.execution_status == "failed"
    )
    store = GraphModelReportStore(root)
    old_candidate, failed = store.candidates_for_run(run, [old])
    failed_scope = graph_dashboard_context(
        root,
        "conversation",
        run.project_id,
        "test",
        query.model_copy(update={"candidate_id": failed.candidate_id}),
    )
    assert (
        failed_scope.candidate_id == failed.candidate_id
        and not failed_scope.report_ready
    )
    store.save_report(old_candidate.model_copy(update={"report_status": "ready"}))
    scope = graph_dashboard_context(root, "conversation", run.project_id, "test", query)
    assert (
        "getSamples" not in scope.capabilities and "getAsset" not in scope.capabilities
    )
    report = graph_dashboard_report(root, scope, RequestContext(user_id="owner"))
    assert report.kind == "evaluation" and report.data["checkpoint_step"] == 5
    assert report.data["report_artifact_id"] == old_candidate.report_artifact_id
    assert report.data["report_uri"] != old.output_refs[0].uri
    newest = graph_dashboard_context(
        root,
        "conversation",
        run.project_id,
        "test",
        query.model_copy(update={"stage_run_id": latest.run_id}),
    )
    assert newest.candidate_id != scope.candidate_id
    for invalid in (
        query.model_copy(update={"candidate_id": newest.candidate_id}),
        query.model_copy(update={"candidate_id": str(uuid4())}),
    ):
        with pytest.raises(FileNotFoundError, match="not bound"):
            graph_dashboard_context(
                root, "conversation", run.project_id, "test", invalid
            )
