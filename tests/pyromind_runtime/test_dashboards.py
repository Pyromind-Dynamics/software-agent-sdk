import asyncio
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from pyromind_agent_server.api import echomind_observations as api
from pyromind_agent_server.dependencies import check_session_api_key
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.dashboards import (
    dashboard_report_documents,
    research_dashboard_context,
    validated_template,
)
from pyromind_runtime.application.plan_execution import plan_executions
from pyromind_runtime.application.project_observations import project_observations
from pyromind_runtime.application.train_observer import ObservationCursor, TrainObserver
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboards import (
    DashboardContext,
    DashboardQuery,
    DashboardRegistration,
)
from pyromind_runtime.domain.observations import (
    MetricConfig,
    MetricPoint,
    RunBinding,
    SourcePage,
    TrainingProgress,
)
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    BaselineScore,
    PreparationBaseline,
    ProjectView,
)
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.stage_analysis import StageAnalysisJob
from pyromind_runtime.domain.versions import (
    ArtifactVersion,
    SnapshotSource,
    VersionManifest,
)
from pyromind_runtime.infrastructure.file_dashboard_store import FileDashboardStore
from pyromind_runtime.infrastructure.file_product_store import FileProductStore


HTML = (
    "<!doctype html><html><head></head><body><script>"
    "pyromind.getTask()</script></body></html>"
)


@pytest.fixture
def dashboard_runtime(tmp_path, monkeypatch):
    project = ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "c",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {
                "stages": [{"kind": "train", "id": "train", "name": "Train"}],
                "tasks": [
                    {"id": "sft", "stage_id": "train", "name": "SFT", "kind": "train"}
                ],
            },
        }
    )
    (run,) = plan_executions(
        project, [{"id": "sft", "stage_id": "train", "business_status": "in_progress"}]
    )
    run = run.model_copy(update={"platform_task_id": "100", "state": "running"})
    snapshot = ConversationSnapshot.model_validate(
        {
            "conversation_id": "c",
            "capabilities": {},
            "project": project,
            "experiment_executions": [run],
            "external_tasks": [
                {
                    "task_id": "100",
                    "kind": "workflow_run",
                    "status": "running",
                    "submitted_at": "2026-12-04T00:00:00Z",
                    "updated_at": "2026-12-04T00:00:00Z",
                }
            ],
        }
    )
    (tmp_path / "c").mkdir()
    FileProductStore(tmp_path / "c").create(
        snapshot, user_id="owner", profile_id="echomind"
    )
    source = AsyncMock()
    source.read.return_value = SourcePage(
        source_run_id="source",
        next_step=1,
        points=(
            MetricPoint(
                key="accuracy",
                value=0.8,
                unit="ratio",
                source_point_id="source:1:accuracy",
                source_run_id="source",
                log_step=1,
            ),
        ),
    )
    runtime = ConversationRuntime(
        tmp_path,
        Mock(),
        train_observer=TrainObserver(source, ObservationCursor(b"test")),
    )
    context = RequestContext(user_id="owner", profile_id="echomind", x_cluster="test")

    async def load_snapshot(conversation_id, caller):
        FileProductStore(tmp_path / conversation_id).authorize(
            caller.user_id, caller.profile_id
        )
        return snapshot

    monkeypatch.setattr(runtime, "get_snapshot", load_snapshot)
    monkeypatch.setattr(runtime, "_observation_snapshot", load_snapshot)
    return runtime, context, source, snapshot


async def test_concurrent_metric_reads_share_only_same_authorized_page(
    dashboard_runtime,
):
    _, context, source, _ = dashboard_runtime
    entered, release = asyncio.Event(), asyncio.Event()

    async def read(*args, **kwargs):
        entered.set()
        await release.wait()
        return source.read.return_value

    source.read.side_effect = read
    observer = TrainObserver(source, ObservationCursor(b"test"))

    async def page(caller, limit=20):
        return await observer.series(
            project_id="p",
            binding=RunBinding(
                project_node_id="train",
                run_id="run",
                task_id="100",
                business_status="running",
            ),
            config_version="v1",
            metrics=(MetricConfig(key="accuracy", title="Accuracy", unit="ratio"),),
            context=caller,
            cursor=None,
            limit=limit,
        )

    first = asyncio.create_task(page(context))
    await asyncio.wait_for(entered.wait(), timeout=1)
    second = asyncio.create_task(page(context))
    await asyncio.sleep(0)
    other = RequestContext(
        user_id="owner", profile_id="echomind", x_cluster="test", cookie="other"
    )
    assert (await page(other)).observation_status == "unavailable"
    assert (await page(context, 10)).observation_status == "unavailable"
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert (await second).points == source.read.return_value.points
    source.read.assert_awaited_once()
    assert (await page(context)).observation_status == "available"
    assert source.read.await_count == 2


@pytest.mark.parametrize("status", ["succeeded", "canceled", "failed"])
async def test_terminal_metrics_reuse_only_matching_first_page(
    dashboard_runtime, monkeypatch, status
):
    _, context, source, _ = dashboard_runtime
    observer = TrainObserver(source, ObservationCursor(b"test"))
    binding = RunBinding(
        project_node_id="train", run_id="run", task_id="100", business_status=status
    )
    now = 0
    monkeypatch.setattr(
        "pyromind_runtime.application.train_observer.monotonic", lambda: now
    )

    async def page(caller=context, conversation_id="c", run=binding, cursor=None):
        return await observer.series(
            conversation_id=conversation_id,
            project_id="p",
            binding=run,
            config_version="v1",
            metrics=(MetricConfig(key="accuracy", title="Accuracy", unit="ratio"),),
            context=caller,
            cursor=cursor,
            limit=20,
        )

    original = source.read.return_value
    source.read.return_value = original.model_copy(update={"points": ()})
    assert not (await page()).points
    source.read.return_value = original
    first = await page()
    assert first.points and (await page()) == first
    assert source.read.await_count == 2
    await page(replace(context, cookie="new"))
    await page(replace(context, x_cluster="other"))
    await page(conversation_id="other")
    await page(run=binding.model_copy(update={"run_id": "other"}))
    assert source.read.await_count == 6

    late = original.points[0].model_copy(update={"value": 0.9})
    source.read.return_value = original.model_copy(update={"points": (late,)})
    assert (await page(cursor=first.next_cursor)).points == (late,)
    assert (await page()).points == (late,)
    assert source.read.await_count == 8
    now += 60
    await page()
    assert source.read.await_count == 9


async def test_observation_read_keeps_owner_check_without_chat_recovery(
    tmp_path, dashboard_runtime, monkeypatch
):
    _, context, _, snapshot = dashboard_runtime
    runtime = ConversationRuntime(tmp_path, Mock())
    read = AsyncMock(return_value=snapshot)
    monkeypatch.setattr(runtime, "_load_saved_snapshot", read)
    recovery = Mock()
    monkeypatch.setattr(runtime, "_schedule_read_recovery", recovery)
    with pytest.raises(PermissionError):
        await runtime._observation_snapshot("c", RequestContext(user_id="other"))
    read.assert_not_called()
    projected = await runtime._observation_snapshot("c", context)
    assert projected.project == snapshot.project
    read.assert_awaited_once()
    recovery.assert_not_called()


async def test_published_dashboard_reads_only_its_authorized_project(
    dashboard_runtime, monkeypatch
):
    runtime, context, _, snapshot = dashboard_runtime
    project = Mock(return_value=snapshot.project)
    monkeypatch.setattr(
        runtime,
        "_preparations",
        SimpleNamespace(store=SimpleNamespace(project=project)),
    )
    monkeypatch.setattr(FileProductStore, "preparation_policy", lambda _: object())
    chat = AsyncMock()
    monkeypatch.setattr(runtime, "_observation_snapshot", chat)
    scope = DashboardContext(
        project_id="p",
        conversation_id="c",
        project_node_id="train",
        stage_type="train",
        execution_status="running",
        phase="flywheel",
        graph_run_id="round",
        release_id="release",
        config_version="one",
    )
    query = DashboardQuery(project_node_id="train", graph_run_id="round")
    state = await runtime.get_project_dashboard_state(
        "c", "p", query, context, bound_scope=scope
    )
    assert state == scope
    with pytest.raises(PermissionError):
        await runtime.get_project_dashboard_state(
            "c", "p", query, RequestContext(user_id="other"), bound_scope=scope
        )
    project.assert_called_once()
    with pytest.raises(PermissionError):
        await runtime.get_project_dashboard_state(
            "c",
            "p",
            query.model_copy(update={"graph_run_id": "other"}),
            context,
            bound_scope=scope,
        )
    chat.assert_not_called()


@pytest.mark.parametrize(
    "progress",
    [
        None,
        TrainingProgress(current_step=1000, total_steps=2000, source="trainer_state"),
    ],
)
async def test_registration_is_separate_from_reports_and_custom_metrics_use_real_source(
    dashboard_runtime,
    progress,
):
    runtime, context, source, snapshot = dashboard_runtime
    source.read.return_value = source.read.return_value.model_copy(
        update={"progress": progress}
    )
    query = DashboardQuery(project_node_id="train")
    initial = await runtime.get_project_dashboard("c", "p", query, context)
    assert initial.template is None and "getMetrics" in initial.context.capabilities
    registration = DashboardRegistration(
        project_node_id="train",
        html=HTML,
        metrics=(MetricConfig(key="accuracy", title="Accuracy", unit="ratio"),),
    )
    first = await runtime.register_project_dashboard("c", "p", registration, context)
    again = await runtime.register_project_dashboard("c", "p", registration, context)
    assert first.template.id == again.template.id
    assert first.validation.metric_status == "observed"
    view = await runtime.get_project_dashboard("c", "p", query, context)
    assert view.template and view.context.metrics[0].key == "accuracy"
    page = await runtime.get_project_dashboard_series("c", "p", query, context)
    assert page.points[0].value == 0.8
    assert page.progress == progress
    assert ("progress" in page.model_dump()) == (progress is not None)
    source.read.return_value = source.read.return_value.model_copy(
        update={"progress": None}
    )
    following = await runtime.get_project_dashboard_series(
        "c", "p", query, context, cursor=page.next_cursor
    )
    assert following.next_cursor == page.next_cursor
    assert following.points == page.points and following.progress is None
    assert source.read.call_args.args[1][0].key == "accuracy"
    assert (
        await runtime.get_snapshot("c", context)
    ).experiment_executions == snapshot.experiment_executions


async def test_dashboard_queries_authorize_owner_and_scope(dashboard_runtime):
    runtime, context, _, _ = dashboard_runtime
    with pytest.raises(PermissionError):
        await runtime.get_project_dashboard(
            "c",
            "p",
            DashboardQuery(project_node_id="train"),
            RequestContext(user_id="other", profile_id="echomind"),
        )
    with pytest.raises(FileNotFoundError):
        await runtime.get_project_dashboard(
            "c", "other", DashboardQuery(project_node_id="train"), context
        )
    for query in (
        DashboardQuery(project_node_id="other"),
        DashboardQuery(project_node_id="train", run_id="other"),
        DashboardQuery(project_node_id="train", report_version_id="other"),
        DashboardQuery(project_node_id="train", candidate_id="foreign"),
    ):
        with pytest.raises(ValueError):
            await runtime.get_project_dashboard("c", "p", query, context)


@pytest.fixture
def prepared_dashboard(dashboard_runtime, monkeypatch):
    runtime, context, _, snapshot = dashboard_runtime
    baseline = PreparationBaseline(
        status="completed",
        task_id="204",
        run_id="first",
        output_dir="/runs/first",
        cluster="test",
        predictions_sha256="a" * 64,
        sample_count=4,
        failed_samples=1,
        request=BaselineInputs(
            source_path="/data",
            dataset_path="/data/val.jsonl",
            dataset_sha256="b" * 64,
            model_path="/models/base",
            task_prompt="detect",
            dataset_mapping={},
        ),
    )
    project = snapshot.project.model_copy(update={"baseline": baseline})
    load = AsyncMock(return_value=snapshot.model_copy(update={"project": project}))
    monkeypatch.setattr(runtime, "_observation_snapshot", load)
    monkeypatch.setattr(runtime, "get_snapshot", load)
    storage = SimpleNamespace(read_bounded=Mock())
    monkeypatch.setattr(runtime, "_observation_storage_factory", lambda _: storage)
    query = DashboardQuery(project_node_id="baseline:first")
    return runtime, context, query, storage, load


async def test_prepare_dashboard_uses_the_bound_baseline_without_an_init_stage(
    prepared_dashboard, monkeypatch
):
    runtime, context, query, storage, _ = prepared_dashboard
    schedule = Mock()
    monkeypatch.setattr(runtime, "_schedule_dashboard_authoring", schedule)
    storage.read_bounded.return_value = json.dumps(
        {
            "status": "succeeded",
            "run_id": "first",
            "predictions_sha256": "a" * 64,
            "scoring_status": "unscored",
            "metrics": {"total": 4},
        }
    ).encode()
    for _ in range(2):
        overview = await runtime.get_project_observations("c", "p", context)
        assert [n.id for n in overview.nodes] == ["train"]
    assert [c.args[1] for c in schedule.call_args_list].count(query) == 1
    view = await runtime.get_project_dashboard("c", "p", query, context)
    assert view.context.stage_type == "init"
    assert view.context.run_id == "first" and view.context.report_ready
    host_query = query.model_copy(update={"run_id": view.context.run_id})
    report = await runtime.get_project_dashboard_report("c", "p", host_query, context)
    assert report.data["baseline"]["successful_predictions"] == 3
    assert report.data["baseline"]["scoring_status"] == "unscored"
    storage.read_bounded.assert_called_once_with("/runs/first/report.json", 48 * 1024)
    for foreign in (
        {"project_node_id": "baseline:other"},
        {"run_id": "train"},
        {"graph_run_id": "anything"},
    ):
        with pytest.raises(ValueError):
            await runtime.get_project_dashboard(
                "c", "p", query.model_copy(update=foreign), context
            )


async def test_prepare_dashboard_uses_only_matching_rescore_metrics(prepared_dashboard):
    runtime, context, query, storage, load = prepared_dashboard
    snapshot = load.return_value
    project = snapshot.project
    baseline = project.baseline
    view = await runtime.get_project_dashboard("c", "p", query, context)
    registration = DashboardRegistration(
        project_node_id=query.project_node_id, html=HTML
    )
    saved = await runtime.register_project_dashboard("c", "p", registration, context)
    score = BaselineScore(
        run_id="rescored",
        output_dir="/runs/score",
        status="completed",
        reward_directory="/reward",
        reward_manifest_sha256="c" * 64,
    )
    project = project.model_copy(
        update={"baseline": baseline.model_copy(update={"scoring": score})}
    )
    load.return_value = snapshot.model_copy(update={"project": project})
    batch = {
        "run_id": score.run_id,
        "reward_manifest_sha256": score.reward_manifest_sha256,
        "steps": [
            {
                "role": "baseline",
                "metrics": {
                    "request_count": 0,
                    "source_sha256": baseline.predictions_sha256,
                    "completed_scores": 3,
                    "mean_overall_score": 0.75,
                },
            }
        ],
    }
    storage.read_bounded.return_value = json.dumps(batch).encode()
    updated = await runtime.get_project_dashboard("c", "p", query, context)
    assert updated.context.config_version != view.context.config_version
    assert updated.template == saved.template
    report = await runtime.get_project_dashboard_report("c", "p", query, context)
    assert (
        report.data["projections"][0]["data"]["metrics"]["mean_overall_score"] == 0.75
    )
    storage.read_bounded.assert_called_with("/runs/score/batch_result.json", 48 * 1024)
    storage.read_bounded.return_value = json.dumps(
        {**batch, "run_id": "other"}
    ).encode()
    report = await runtime.get_project_dashboard_report("c", "p", query, context)
    assert report.data["documents_unavailable"] and "projections" not in report.data


async def test_iteration_dashboard_checks_the_original_scored_init(prepared_dashboard):
    runtime, context, query, storage, load = prepared_dashboard
    snapshot = load.return_value
    baseline = snapshot.project.baseline
    raw = b'{"total":4,"mean_overall_score":0.0}'
    score = BaselineScore(
        run_id=baseline.run_id,
        output_dir=baseline.output_dir,
        status="completed",
        reward_directory="/reward",
        reward_manifest_sha256="c" * 64,
        metrics_sha256=hashlib.sha256(raw).hexdigest(),
    )
    project = snapshot.project.model_copy(
        update={"baseline": baseline.model_copy(update={"scoring": score})}
    )
    load.return_value = snapshot.model_copy(update={"project": project})
    storage.read_bounded.return_value = raw
    report = await runtime.get_project_dashboard_report("c", "p", query, context)
    assert report.data["projections"][0]["data"]["metrics"]["mean_overall_score"] == 0
    storage.read_bounded.assert_called_with("/runs/first/metrics.json", 48 * 1024)
    storage.read_bounded.return_value = b'{"mean_overall_score":1.0}'
    report = await runtime.get_project_dashboard_report("c", "p", query, context)
    assert "projections" not in report.data


async def test_published_dashboard_registration_cannot_override_release(
    dashboard_runtime,
):
    runtime, context, _, _ = dashboard_runtime
    scope = DashboardContext(
        project_id="p",
        conversation_id="c",
        project_node_id="train",
        phase="flywheel",
        stage_type="train",
        config_version="digest",
        execution_status="succeeded",
        graph_run_id="round",
        stage_run_id="attempt",
        release_id="release",
    )
    for bound in (None, scope):
        with pytest.raises(ValueError, match="Published.*read-only"):
            await runtime.register_project_dashboard(
                "c",
                "p",
                DashboardRegistration(
                    project_node_id="train", graph_run_id="round", html=HTML
                ),
                context,
                bound_scope=bound,
            )
    assert runtime._dashboard_store.select("c", scope) is None


def test_templates_are_pinned_per_attempt_and_releases_never_follow_latest(tmp_path):
    store = FileDashboardStore(tmp_path)
    scope = DashboardContext(
        project_id="p",
        conversation_id="c",
        project_node_id="train",
        stage_type="train",
        config_version="one",
        execution_status="running",
        run_id="one",
    )
    first = validated_template(
        scope, DashboardRegistration(project_node_id="train", html=HTML)
    )
    store.register("c", scope, first)
    assert store.freeze_release("c", "p", "release", ("train",)) == {"train": first.id}
    other = scope.model_copy(update={"run_id": "two"})
    second = validated_template(
        other,
        DashboardRegistration(
            project_node_id="train", html=HTML.replace("getTask", "getContext")
        ),
    )
    store.register("c", other, second)
    assert store.select("c", scope) == first
    assert store.freeze_release("c", "p", "release", ("train",)) == {"train": first.id}
    store.inherit_release("c", "p", "release", "model-switch")
    assert store.freeze_release("c", "p", "model-switch") == {"train": first.id}
    flywheel = scope.model_copy(
        update={"phase": "flywheel", "release_id": "release", "graph_run_id": "round"}
    )
    assert store.select("c", flywheel) == first
    assert (
        store.select("c", flywheel.model_copy(update={"release_id": "legacy"})) is None
    )
    assert store.freeze_release("c", "p", "empty", ()) == {}


@pytest.mark.parametrize(
    "html",
    [
        "<html><body>nothing</body></html>",
        HTML.replace(
            "</head>", '<script src="https://example.com/a.js"></script></head>'
        ),
        HTML.replace("</body>", '<iframe src="data:text/html,x"></iframe></body>'),
    ],
)
def test_dashboard_rejects_incomplete_and_external_documents(html):
    scope = DashboardContext(
        project_id="p",
        conversation_id="c",
        project_node_id="train",
        stage_type="train",
        config_version="one",
        execution_status="running",
    )
    with pytest.raises(ValueError):
        validated_template(
            scope, DashboardRegistration(project_node_id="train", html=html)
        )


async def test_dashboard_http_roundtrip_uses_existing_runtime_and_no_store(
    dashboard_runtime, monkeypatch
):
    runtime, context, _, _ = dashboard_runtime
    info = SimpleNamespace(
        project=SimpleNamespace(project_id="p", conversation_id="c", cluster="test")
    )
    monkeypatch.setattr(
        api,
        "_load_project",
        lambda *args, **kwargs: (
            context,
            info,
            SimpleNamespace(root=runtime.conversation_root),
        ),
    )
    monkeypatch.setattr(api, "get_product_runtime", lambda _: runtime)
    app = FastAPI()
    app.dependency_overrides[check_session_api_key] = lambda: None
    app.include_router(api.router)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        path = "/api/echomind/projects/p/observations"
        params = {"project_node_id": "train"}
        before = await client.get(path + "/dashboard", params=params)
        assert before.status_code == 200
        assert before.json()["template"] is None
        assert before.headers["cache-control"] == "no-store"
        registered = await client.post(
            path + "/dashboard-templates", json={**params, "html": HTML}
        )
        assert registered.status_code == 201
        after = await client.get(path + "/dashboard", params=params)
        assert after.json()["template"]["id"] == registered.json()["template"]["id"]
        state = await client.get(path + "/dashboard-state", params=params)
        assert state.status_code == 200
        assert state.json() == {"context": after.json()["context"]}
        assert "template" not in state.json() and "catalog" not in state.json()
        assert len(state.content) < len(after.content)
        denied_state = await client.get(
            path + "/dashboard-state", params={**params, "run_id": "foreign"}
        )
        assert denied_state.status_code == 422
        refused = await client.get(
            path + "/dashboard", params={**params, "run_id": "foreign"}
        )
        assert refused.status_code == 422


async def test_historical_analysis_never_uses_the_latest_task(dashboard_runtime):
    runtime, context, _, snapshot = dashboard_runtime
    current = snapshot.experiment_executions[0]
    old = current.model_copy(update={"run_id": "p:sft:0", "state": "succeeded"})
    planned = snapshot.model_copy(update={"experiment_executions": (old, current)})
    overview = project_observations(planned, "p")
    analysis = StageAnalysisJob(
        job_id="old-analysis",
        project_id="p",
        plan_sequence=1,
        stage_id="train",
        role="train_analysis",
        run_ids=(old.run_id,),
        artifact_ids=(),
        report_ids=(),
        status="ready",
    )
    overview = overview.model_copy(update={"stage_analyses": (analysis,)})
    scope, latest = research_dashboard_context(
        planned,
        overview,
        DashboardQuery(project_node_id="train", analysis_job_id=analysis.job_id),
    )
    assert scope.run_id == old.run_id and scope.execution_status == "succeeded"
    assert not latest
    with pytest.raises(ValueError, match="do not match"):
        research_dashboard_context(
            planned,
            overview,
            DashboardQuery(
                project_node_id="train",
                analysis_job_id=analysis.job_id,
                run_id=current.run_id,
            ),
        )


async def test_selected_unreported_attempt_never_reads_other_attempt_report(
    dashboard_runtime, monkeypatch
):
    runtime, context, _, snapshot = dashboard_runtime
    old = snapshot.experiment_executions[0].model_copy(
        update={
            "run_id": "p:sft:0",
            "report_required": True,
            "report_state": "registration_failed",
            "delivery_error": "missing",
        }
    )
    current = snapshot.experiment_executions[0].model_copy(
        update={
            "report_state": "ready",
            "artifacts": ({"artifact_id": "new-report"},),
        }
    )
    planned = snapshot.model_copy(update={"experiment_executions": (old, current)})

    async def load_snapshot(conversation_id, caller):
        assert conversation_id == "c" and caller == context
        return planned

    monkeypatch.setattr(runtime, "_observation_snapshot", load_snapshot)
    report_reader = AsyncMock()
    monkeypatch.setattr(runtime, "_observation_report", report_reader)
    query = DashboardQuery(project_node_id="train", run_id=old.run_id)
    view = await runtime.get_project_dashboard("c", "p", query, context)
    assert view.context.delivery_status == "failed"
    assert view.context.report_ready is False
    with pytest.raises(FileNotFoundError, match="no registered report"):
        await runtime.get_project_dashboard_report("c", "p", query, context)
    report_reader.assert_not_called()


def test_custom_report_documents_are_bounded_and_keep_project_fields():
    versions = Mock(spec=Versions)
    versions.project.return_value = SimpleNamespace(id="version-project")
    artifact = ArtifactVersion(
        id="one",
        project_id="version-project",
        kind="report",
        logical_key="custom/report",
        version_no=1,
        registration_key="report",
        state="ready",
        manifest=VersionManifest(
            source=SnapshotSource(text="{}"),
            target="/workspace/frozen/report.json",
            request_digest="digest",
            storage_ref="/workspace/frozen/report.json",
            digest="digest",
        ),
    )
    versions.store = Mock()
    versions.snapshots = Mock()
    versions.store.get_version.side_effect = [
        artifact,
        artifact.model_copy(update={"id": "two"}),
    ]
    versions.snapshots.read_text.side_effect = [
        '{"pcb_custom_distribution":{"bridges":3}}',
        "not json",
    ]
    caller = RequestContext(user_id="owner")
    documents, unavailable = dashboard_report_documents(
        versions, "c", ("one", "two"), caller
    )
    assert len(documents) == 1
    assert documents[0]["report_version_id"] == "one"
    assert documents[0]["data"] == {"pcb_custom_distribution": {"bridges": 3}}
    assert unavailable == [
        {"report_version_id": "two", "code": "unreadable_invalid_or_oversized_document"}
    ]
    versions.project.assert_called_once_with("c", caller, create=False)
    assert versions.store.get_version.call_args_list[0].args == (
        "version-project",
        "one",
    )
    assert versions.snapshots.read_text.call_args.kwargs == {"max_bytes": 48 * 1024}


async def test_unknown_report_cannot_trigger_source_reads(dashboard_runtime):
    runtime, context, _, _ = dashboard_runtime
    versions = Mock(spec=Versions)
    versions.store = Mock()
    versions.snapshots = Mock()
    runtime.versions = versions
    with pytest.raises(ValueError, match="does not belong"):
        await runtime.get_project_dashboard_report(
            "c",
            "p",
            DashboardQuery(project_node_id="train", report_version_id="foreign"),
            context,
        )
    versions.store.get_version.assert_not_called()
    versions.snapshots.read_text.assert_not_called()
