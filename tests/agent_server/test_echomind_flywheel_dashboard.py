import json
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from pyromind_agent_server.api.echomind_projects import router
from pyromind_agent_server.config import Config
from pyromind_agent_server.echomind_flywheel_dashboard import flywheel_dashboard
from pyromind_agent_server.echomind_graph_runs import GraphRunStore, TaskRun
from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_release_versions import ReleaseVersions
from pyromind_agent_server.echomind_stage_executors import StageArtifactPayload
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore
from pyromind_agent_server.echomind_storage import canonical_sha256
from pyromind_agent_server.service_context import ProductServiceContext
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)

from .test_echomind_runtime_scheduler import _published_project


def _receipt(eval_id, step, training_run, model):
    identity = {
        "run_id": eval_id,
        "step": step,
        "stage": "evaluator",
        "training_run": training_run,
        "model_path": model,
        "checkpoint": f"/private/checkpoint-{step}",
    }
    hashes = {"dataset_sha256": "a" * 64, "reward_manifest_sha256": "b" * 64}
    return {
        "run_id": eval_id,
        "task_id": 3733 if step != 20 else False,
        "workflow_id": "3712" if step != 20 else "https://private.invalid/id",
        "phase": "report_ready",
        "scoring_verified": True,
        "verified_execution": identity,
        "expected_sample_count": 408,
        "expected_sample_ids_sha256": "c" * 64,
        "verified_sample_ids_sha256": "c" * 64,
        "script_sha256": "d" * 64,
        **hashes,
        "aggregate_metrics": {
            "identity": identity,
            "num_samples": 408,
            "model_path": model,
            "checkpoint_path": identity["checkpoint"],
            "ranking_order": ["pass_rate", "earlier_step"],
            "pass_rate": 0.15,
            "api_key": 417,
            "debug_url": "https://private.invalid",
            **hashes,
        },
    }


@pytest.fixture
def dashboard_project(tmp_path):
    store = ProjectStore(tmp_path / "projects")
    info, graph = _published_project(
        store.root, with_runtime_slot=True, follow_serving_model=True
    )
    pid = info.project.project_id
    ReleaseVersions(store.root, pid).record(
        release_id=graph.release_id,
        published_at=graph.published_at,
        published_by="42",
        summary="test",
        dashboard_ids={},
    )
    product = FileProductStore(store.conversations_dir / info.project.conversation_id)
    product.conversation_dir.mkdir(parents=True)
    product.create(
        ConversationSnapshot(
            conversation_id=info.project.conversation_id,
            capabilities=HarnessCapabilities(),
        ),
        user_id="42",
        profile_id="echomind",
    )
    serving = _receipt(662, 240, "research", "/workspace/models/baseline")
    operation = {
        "kind": "operation",
        "name": "run_checkpoint_eval",
        "status": "completed",
        "details": serving,
    }
    product.snapshot_path.write_text(
        json.dumps(
            {
                "conversation_id": info.project.conversation_id,
                "experiment_executions": [{"project_id": pid, "run_id": "research"}],
                "timeline": [
                    operation,
                    operation,
                    {
                        **operation,
                        "details": _receipt(
                            663, 250, "other", "/workspace/models/baseline"
                        ),
                    },
                    {**operation, "details": {**serving, "scoring_verified": False}},
                ],
            }
        )
    )
    return store, info, graph, product


def _round(store, info, graph, batch, *, success=False):
    pid = info.project.project_id
    runs = GraphRunStore(store.root)
    stages = ProjectRunStore(store.root)
    run = runs.create(
        project_id=pid,
        release_id=graph.release_id,
        release_digest=graph.content_sha256,
        request_id=batch,
        trigger="tracer_batch",
        source_tracer_resource_id="tracer-1",
        source_batch_id=batch,
        inputs={},
        training_strategy="quick",
    )
    now = datetime.now(UTC)
    status = "succeeded" if success else "canceled"
    terminal = {"status": status, "finished_at": now}
    runs.save(
        run.model_copy(
            update={
                **terminal,
                "outcome": "baseline_retained" if success else "canceled",
            }
        )
    )
    train, evaluator = [
        stages.start(
            project=info, node=n, graph_run_id=run.run_id, mode="published_run"
        )
        for n in graph.nodes[1:]
    ]
    task = TaskRun(
        task_run_id=str(uuid4()),
        stage_run_id=train.run_id,
        provider="studio",
        provider_run_id="12",
        idempotency_key="test",
        request_digest=graph.content_sha256,
        submitted_at=now,
        **terminal,
    )
    stages.save(train.model_copy(update={**terminal, "task_runs": [task]}))
    training = f"graph:{run.run_id}:{task.task_run_id}"
    rows = []
    for step in (10, 20, 20, 30, 40):
        receipt = _receipt(700 + step, step, training, f"/private/model-{step}")
        if step == 30:
            receipt["verified_sample_ids_sha256"] = "f" * 64
        if step == 40:
            receipt["verified_execution"]["training_run"] = "another training task"
        rows.append(
            {
                "step": step,
                "model_uri": f"/private/model-{step}",
                "checkpoint_uri": f"/private/checkpoint-{step}",
                "status": "completed",
                "platform_receipt": receipt,
            }
        )
    artifact, _ = stages.write_artifact(
        evaluator,
        StageArtifactPayload(
            kind="evaluation.report",
            content={
                "provider": "pyromind.platform.evaluation",
                "training_run": training,
                "phase": "report_ready" if success else "canceled",
                "checkpoint_reports": rows,
                "selected_step": 10,
                "selected_model": rows[0]["model_uri"],
                "selected_checkpoint": rows[0]["checkpoint_uri"],
            },
        ),
    )
    stages.save(evaluator.model_copy(update={**terminal, "artifacts": [artifact]}))
    folder = store.root / pid / "collection_simulations"
    folder.mkdir(exist_ok=True)
    path = folder / f"{uuid4()}.json"
    path.write_text(
        json.dumps(
            {
                "project_id": pid,
                "tracer_resource_id": "tracer-1",
                "completed_samples": 20,
                "failed_samples": 0,
                "status": "succeeded",
                "batch_ids": [batch],
                "completed_sample_ids": [f"sample-private-{i}" for i in range(20)],
            }
        )
    )
    return path


async def test_project_dashboard_scope_and_verified_checkpoints(
    dashboard_project, tmp_path, monkeypatch
):
    store, info, graph, _ = dashboard_project
    _round(store, info, graph, "batch-1")
    second_batch = _round(store, info, graph, "batch-2", success=True)
    GraphRunStore(store.root).create(
        project_id=info.project.project_id,
        release_id=graph.release_id,
        release_digest=graph.content_sha256,
        request_id="debug",
        trigger="manual",
        execution_mode="debug",
        inputs={},
    )
    unlinked = {**json.loads(second_batch.read_bytes()), "batch_ids": ["other"]}
    second_batch.with_name(f"{uuid4()}.json").write_text(json.dumps(unlinked))
    monkeypatch.setenv("APP_ENV", "dev")
    app = FastAPI()
    app.state.config = Config(
        conversations_path=store.conversations_dir,
        workspace_path=tmp_path / "workspace",
        enable_session_api_key_auth=False,
        enable_pyromind_jwt_auth=False,
    )
    app.state.conversation_service = ProductServiceContext(
        conversations_dir=store.conversations_dir
    )
    app.include_router(router)
    path = f"/api/echomind/projects/{info.project.project_id}/flywheel-dashboard"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"x-pyromind-debug-user-id": "42", "x-cluster": info.project.cluster},
    ) as client:
        missing = path.replace(info.project.project_id, str(uuid4()))
        assert (await client.get(missing)).status_code == 404
        assert (
            await client.get(path, headers={"x-pyromind-debug-user-id": "43"})
        ).status_code == 404
        assert (
            await client.get(path, headers={"x-cluster": "wrong"})
        ).status_code == 409
        response = await client.get(path)
    assert response.status_code == 200
    assert all(
        s not in response.text
        for s in (
            "sample-private",
            "api_key",
            "/private",
            "/workspace",
            "https://",
            "secret://",
        )
    )
    body = response.json()
    assert body["partial"] is False
    assert body["collection"] == {
        "batch_count": 2,
        "total_samples": 40,
        "failed_samples": 0,
        "unique_samples": 20,
    }
    first, second = body["rounds"]
    assert first["release_version"] == 1 and first["collection_count"] == 20
    assert first["training_strategy"] == "quick" and first["status"] == "canceled"
    assert first["evaluation_progress"] == []
    assert [(e["task_id"], e["workflow_id"]) for e in first["evaluations"]] == [
        ("3733", "3712"),
        (None, None),
    ]
    assert [e["step"] for e in first["evaluations"]] == [10, 20]
    assert not any(e["selected"] for e in first["evaluations"])
    assert [e["selected"] for e in second["evaluations"]] == [True, False]
    assert body["development"] == [body["serving"]]
    assert body["serving"]["eval_run_id"] == 662
    assert (
        first["evaluations"][0]["comparison_key"] == body["serving"]["comparison_key"]
    )
    assert body["serving"]["metrics"] == {"pass_rate": 0.15}


def test_dashboard_invalidates_snapshot_and_does_not_guess_counts(dashboard_project):
    store, info, graph, product = dashboard_project
    path = _round(store, info, graph, "batch-1")
    first = flywheel_dashboard(store, info.project)
    assert first.serving
    data = json.loads(product.snapshot_path.read_bytes())
    for op in data["timeline"]:
        op["details"]["script_sha256"] = "f" * 64
    product.snapshot_path.write_text(json.dumps(data))
    path.write_text(
        json.dumps({**json.loads(path.read_bytes()), "completed_sample_ids": []})
    )
    changed = flywheel_dashboard(store, info.project)
    assert (
        changed.serving
        and changed.serving.comparison_key != first.serving.comparison_key
    )
    assert changed.collection.unique_samples is None and changed.partial
    assert changed.rounds[0].collection_count == 20
    path.unlink()
    unknown = flywheel_dashboard(store, info.project)
    assert unknown.rounds[0].collection_count is None
    assert unknown.collection.unique_samples is None


def test_cached_reports_do_not_survive_changed_owner_or_digest(dashboard_project):
    store, info, graph, product = dashboard_project
    _round(store, info, graph, "batch")
    first = flywheel_dashboard(store, info.project)
    assert first.serving and first.rounds[0].evaluations
    metadata = json.loads(product.metadata_path.read_bytes())
    product.metadata_path.write_text(json.dumps({**metadata, "user_id": "43"}))
    folder = store.root / info.project.project_id / "artifacts"
    report = next(folder.glob("*.json"))
    document = json.loads(report.read_bytes())
    document["content"]["selected_step"] = 20
    report.write_text(json.dumps(document))
    changed = flywheel_dashboard(store, info.project)
    assert changed.partial
    assert not changed.serving and not changed.development
    assert not changed.rounds[0].evaluations


def test_active_progress_only_exposes_bound_attempt_ids_without_writes(
    dashboard_project,
):
    store, info, graph, _ = dashboard_project
    p = info.project
    run = GraphRunStore(store.root).create(
        project_id=p.project_id,
        release_id=graph.release_id,
        release_digest=graph.content_sha256,
        request_id="live",
        trigger="manual",
        inputs={},
    )
    stages = ProjectRunStore(store.root)
    folder = store.root / p.project_id
    operation = "a" * 64
    train_task_id = str(uuid4())
    training = f"graph:{run.run_id}:{train_task_id}"
    for node in graph.nodes[1:]:
        stage = stages.start(
            project=info, node=node, graph_run_id=run.run_id, mode="published_run"
        )
        train = node.type == "train"
        task = TaskRun(
            task_run_id=train_task_id if train else str(uuid4()),
            stage_run_id=stage.run_id,
            provider="pyromind.studio.training"
            if train
            else "pyromind.platform.evaluation",
            provider_run_id="125" if train else "native-evaluation:" + operation,
            idempotency_key=node.id,
            request_digest=graph.content_sha256,
            status="running",
            submitted_at=datetime.now(UTC),
        )
        stages.save(stage.model_copy(update={"task_runs": [task]}))
    key = canonical_sha256([training, "evaluator"]).removeprefix("sha256:")
    directory = folder / "checkpoint-evaluations" / key
    directory.mkdir(parents=True)
    ledger = CheckpointEvaluations(directory)
    attempts = {}
    for step in (10, 20, 30):
        attempt, _ = ledger.register(
            owner="other" if step == 20 else p.owner_user_id,
            conversation=p.conversation_id,
            project=p.project_id,
            route=p.cluster,
            training_run=training,
            node="evaluator",
            checkpoint=f"checkpoint-{step}",
            step=step,
            kind="checkpoint",
            attempt=1,
            config={},
        )
        attempts[str(step)] = attempt if step != 30 else "another-attempt"
        ledger.record(
            attempt,
            {
                "phase": "submitted",
                "task_status": "Running",
                "task_id": "456",
                "workflow_id": 0,
                "run_id": 732,
                "aggregate_metrics": {"fake": 1},
            },
        )
    state = folder / "native-evaluations" / operation / "operation.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"training_run": training, "attempts": attempts}))
    before = ledger.path.stat().st_mtime_ns
    [result] = flywheel_dashboard(store, p).rounds
    assert result.evaluations == ()
    assert result.model_dump(mode="json")["evaluation_progress"] == [
        {
            "step": 10,
            "task_id": "456",
            "workflow_id": None,
            "eval_run_id": 732,
            "status": "running",
        }
    ]
    assert ledger.path.stat().st_mtime_ns == before
    assert list(directory.iterdir()) == [ledger.path]
