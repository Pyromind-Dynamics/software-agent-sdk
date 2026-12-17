import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application.model_evaluation_plan import (
    MISSING_INFERENCE_RECEIPT,
    checkpoint_eval_tasks,
)
from pyromind_runtime.application.native_evaluation_delivery import (
    completed_model_evaluations,
)
from pyromind_runtime.application.plan_execution import (
    CHECKPOINT_SELECTION_PENDING,
    PLAN_PATH,
    independent_plan_steps,
)
from pyromind_runtime.application.project_observations import (
    observation_report_details,
    project_observations,
)
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.snapshot import ExternalTaskState
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)

from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_sdk_task_callbacks import sdk_project_runtime as sdk_project_runtime
from .test_version_integration import version_runtime as version_runtime


@pytest.mark.parametrize(
    ("node", "ambiguous", "expected"),
    [
        ("evaluate", False, True),
        ("eval-stage", False, True),
        ("eval-stage", True, False),
        ("unrelated", False, False),
    ],
)
async def test_independent_native_eval_resolves_only_an_unambiguous_stage(
    sdk_project_runtime, node, ambiguous, expected
):
    runtime, _, original = sdk_project_runtime
    evaluator = {
        "id": "evaluate",
        "stage_id": "eval-stage",
        "kind": "model_eval",
        "name": "Evaluate",
        "inputs": [
            {"name": "model", "task_id": "train", "output_name": "model"},
            {"name": "eval_dataset", "resource_id": "validation"},
        ],
        "outputs": [{"name": "report", "kind": "report"}],
    }
    project = ProjectView.model_validate(
        {
            **original.model_dump(),
            "plan": {
                "resources": [
                    {
                        "id": "validation",
                        "name": "Validation",
                        "storage_path": "/workspace/data/validation.jsonl",
                    }
                ],
                "stages": [
                    {"id": "train", "kind": "train", "name": "Train"},
                    {"id": "eval-stage", "kind": "eval", "name": "Eval"},
                ],
                "tasks": [
                    {
                        "id": "train",
                        "stage_id": "train",
                        "name": "Train",
                        "outputs": [{"name": "model", "kind": "model"}],
                    },
                    evaluator,
                    *([{**evaluator, "id": "another"}] if ambiguous else []),
                ],
            },
        }
    )
    store = runtime._store(project.conversation_id)
    train = runtime._ensure_plan_attempt(store, project, "train")
    assert train is not None
    runtime._record_execution(
        store,
        train.model_copy(
            update={
                "state": "succeeded",
                "execution_outputs": {"model": "/workspace/models/trained"},
            }
        ),
    )
    identity = {
        "run_id": 30,
        "training_run": train.run_id,
        "stage": node,
        "step": 10,
        "checkpoint": "/workspace/models/trained",
        "model_path": "/workspace/models/trained",
    }
    row = {
        "id": "native-attempt",
        "kind": "test",
        "node": node,
        "checkpoint": identity["checkpoint"],
        "status": "completed",
        "config": {
            **{key: identity[key] for key in ("training_run", "step", "model_path")},
            "node_id": node,
            "sample_data": "/workspace/data/validation.jsonl",
        },
        "receipt": {
            "phase": "report_ready",
            "run_id": 30,
            "verified_sample_ids_sha256": "a" * 64,
            "verified_execution": identity,
            "report_path": "/reports/report.html",
            "metrics_path": "/reports/metrics.json",
            "predictions_path": "/reports/predictions.jsonl",
        },
    }
    result = completed_model_evaluations(
        project,
        ECHOMIND_PRODUCT_PROFILE.preparation_policy,
        store.load_snapshot(),
        [row],
    )
    assert result == ({"evaluate": row} if expected else {})


@pytest.mark.parametrize(
    "evidence",
    [
        "verified",
        "failed_sibling",
        "partial_checkpoint",
        "stale_platform",
        "incomplete",
        "missing_identity",
        "missing_model",
        "wrong_owner",
        "wrong_route",
        "wrong_project",
        "old_train",
    ],
)
async def test_native_report_survives_capture_and_snapshot_recovery(
    sdk_project_runtime, version_runtime, tmp_path, monkeypatch, evidence
):
    runtime, context, original = sdk_project_runtime
    project = ProjectView.model_validate(
        {
            **original.model_dump(),
            "plan": {
                "stages": [
                    {"id": "train", "kind": "train", "name": "Train"},
                    {"id": "eval", "kind": "eval", "name": "Eval"},
                ],
                "tasks": [
                    {
                        "id": "train",
                        "stage_id": "train",
                        "name": "Train",
                        "outputs": [{"name": "model", "kind": "model"}],
                    },
                    {
                        "id": "evaluate",
                        "stage_id": "eval",
                        "kind": "model_eval",
                        "name": "Evaluate",
                        "inputs": [
                            {
                                "name": "model",
                                "task_id": "train",
                                "output_name": "model",
                            }
                        ],
                        "outputs": [{"name": "report", "kind": "report"}],
                    },
                ],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    assert runtime._preparations is not None
    monkeypatch.setattr(runtime._preparations.store, "project", lambda _: project)
    store = runtime._store(project.conversation_id)
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval",),
        )
    )
    assert checkpoint_eval_tasks(project, store.preparation_policy()) == {
        "evaluate": "train"
    }
    runtime.versions = version_runtime[0].versions
    assert runtime.versions is not None and project.cluster is not None
    train = runtime._ensure_plan_attempt(store, project, "train")
    assert train is not None
    runtime._record_execution(
        store,
        train.model_copy(
            update={
                "state": "succeeded",
                "platform_task_id": "2171",
                "execution_outputs": {"model": "/workspace/models/train"},
            }
        ),
    )
    ledger = CheckpointEvaluations(tmp_path)
    runtime.checkpoint_evaluations = ledger
    scope = {
        "owner": "other" if evidence == "wrong_owner" else context.user_id,
        "conversation": project.conversation_id,
        "project": "other" if evidence == "wrong_project" else project.project_id,
        "route": "other" if evidence == "wrong_route" else project.cluster,
        "training_run": train.run_id + ":old"
        if evidence == "old_train"
        else train.run_id,
    }
    ledger.watch(
        **scope,
        training_node="train",
        directory="/workspace/models/train",
        config={"node_id": "eval", "managed": True},
    )
    [watch] = ledger.watches(scope["owner"], scope["route"])
    config = {
        "training_run": scope["training_run"],
        "node_id": "eval",
        "step": 15,
        "checkpoint": "/workspace/models/train/checkpoint-15",
        "model_path": None
        if evidence == "missing_model"
        else "/workspace/models/merged-15",
    }
    key, _ = ledger.register(
        **scope,
        node="eval",
        checkpoint=config["checkpoint"],
        step=15,
        kind="checkpoint",
        attempt=1,
        config=config,
    )
    receipt = {
        "phase": "waiting_report" if evidence == "incomplete" else "report_ready",
        "run_id": 218,
        "verified_execution": {
            "run_id": 218,
            "training_run": config["training_run"],
            "stage": "eval",
            "step": 15,
            "checkpoint": config["checkpoint"],
            "model_path": config["model_path"],
        },
    }
    if evidence == "missing_identity":
        receipt.pop("verified_execution")
    ledger.record(key, receipt)
    path = "/evaluations/comparison.json"
    summary = {
        "attempt_ids": [key],
        "selected_step": 15,
        "selected_model": config["model_path"],
        "path": path,
        "failed_steps": [9] if evidence == "failed_sibling" else [],
    }
    ledger.record_summary(watch, summary)
    source = runtime.versions.snapshots.path(path, context)
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps(summary))
    plan_file = store.conversation_dir / PLAN_PATH
    plan_file.parent.mkdir(parents=True, exist_ok=True)
    plan_file.write_text(
        json.dumps(
            {
                "tasks": [
                    {"id": "train", "business_status": "completed"},
                    {"id": "evaluate", "business_status": "completed"},
                ]
            }
        )
    )
    active = runtime._active[project.conversation_id]
    if evidence in {"partial_checkpoint", "stale_platform"}:
        partial = runtime._ensure_plan_attempt(store, project, "evaluate")
        assert partial is not None
        runtime._record_execution(
            store,
            partial.model_copy(
                update={
                    "state": "waiting_analysis",
                    "report_state": "ready",
                    "platform_task_id": "2438",
                    "report_evidence_key": "accepted-single-checkpoint",
                    "blockers": (CHECKPOINT_SELECTION_PENDING,),
                }
            ),
        )
        if evidence == "stale_platform":
            external = ExternalTaskState(
                task_id="2438",
                kind="workflow_run",
                status="running",
                submitted_at="2026-12-11T04:00:00Z",
                updated_at="2026-12-11T04:00:00Z",
            )
            store.append(
                ProductEvent(
                    conversation_id=project.conversation_id,
                    type="external_task.submitted",
                    payload=external.model_dump(mode="json"),
                )
            )
    await runtime._register_checkpoint_comparisons(store, context)
    if evidence == "verified":
        saved = runtime._plan_attempt(store.load_snapshot(), project, "evaluate")
        assert saved is not None and saved.registered_report_ids
        runtime._record_execution(
            store,
            saved.model_copy(
                update={
                    "state": "waiting_receipt",
                    "report_state": "not_started",
                    "report_uri": None,
                    "artifacts": (),
                }
            ),
            invalidate_report=True,
        )
        before = runtime._plan_attempt(store.load_snapshot(), project, "evaluate")
        assert before is not None
        ledger.record_summary(
            watch, {**summary, "path": "/evaluations/regenerated.json"}
        )
        await runtime._register_checkpoint_comparisons(store, context)
        restored = runtime._plan_attempt(store.load_snapshot(), project, "evaluate")
        assert (
            restored and restored.registered_report_ids == saved.registered_report_ids
        )
        runtime._record_execution(
            store,
            before.model_copy(update={"state": "waiting_platform"}),
            projected_from=before,
        )
        current = runtime._plan_attempt(store.load_snapshot(), project, "evaluate")
        assert current == restored
    valid = evidence in {
        "verified",
        "partial_checkpoint",
        "stale_platform",
    }
    snapshot = store.load_snapshot()
    for _ in range(2):
        await runtime._capture_plan_progress(active, store)
        snapshot = await runtime.get_snapshot(project.conversation_id, context)
        if recovery := runtime._read_recoveries.get(project.conversation_id):
            await asyncio.shield(recovery)
        for current in (snapshot, store.load_snapshot()):
            run = runtime._plan_attempt(current, project, "evaluate")
            assert run is not None
            if valid:
                assert run.state == "succeeded" and run.report_state == "ready"
                assert run.registered_report_ids and run.report_uri
                assert CHECKPOINT_SELECTION_PENDING not in run.blockers
            else:
                assert run.state == "needs_input"
                assert run.waiting_reason == MISSING_INFERENCE_RECEIPT
                assert not run.registered_report_ids and run.report_uri is None
    if valid:
        run = runtime._plan_attempt(snapshot, project, "evaluate")
        assert run is not None
        node = next(
            node
            for node in project_observations(snapshot, project.project_id).nodes
            if node.id == "eval"
        )
        assert node.execution_complete and node.business_status == "succeeded"
        details = observation_report_details(
            snapshot, project.project_id, "eval", None, runtime.versions, context
        )
        assert details.report_version_ids == run.registered_report_ids


@pytest.mark.parametrize(
    "result", ["submitted", "verified", "wrong_dataset", "wrong_ids"]
)
async def test_independent_test_receipt_updates_workplan_and_releases_next_eval(
    sdk_project_runtime, tmp_path, monkeypatch, result
):
    runtime, context, original = sdk_project_runtime
    subset_path = "/workspace/eval/subset.jsonl"
    model_path = "/workspace/train/selected-model"
    project = ProjectView.model_validate(
        {
            **original.model_dump(),
            "plan": {
                "stages": [
                    {"id": "train", "kind": "train", "name": "Train"},
                    {"id": "eval", "kind": "eval", "name": "Eval"},
                ],
                "resources": [
                    {"id": "subset", "name": "Subset", "storage_path": subset_path},
                    {
                        "id": "validation",
                        "name": "Validation",
                        "storage_path": "/workspace/eval/validation.jsonl",
                    },
                    {
                        "id": "full",
                        "name": "Full",
                        "storage_path": "/workspace/eval/full.jsonl",
                    },
                ],
                "tasks": [
                    {
                        "id": "train",
                        "stage_id": "train",
                        "name": "Train",
                        "inputs": [
                            {"name": "training_validation", "resource_id": "validation"}
                        ],
                        "outputs": [{"name": "checkpoints", "kind": "model"}],
                    },
                    {
                        "id": "select",
                        "stage_id": "eval",
                        "kind": "analysis",
                        "name": "Select checkpoint",
                        "inputs": [
                            {
                                "name": "model",
                                "task_id": "train",
                                "output_name": "checkpoints",
                            },
                            {"name": "dataset", "resource_id": "validation"},
                        ],
                        "outputs": [
                            {"name": "selected_model", "kind": "model"},
                            {"name": "selection_report", "kind": "report"},
                        ],
                    },
                    *[
                        {
                            "id": task,
                            "stage_id": "eval",
                            "kind": "model_eval",
                            "name": task,
                            "inputs": [
                                {
                                    "name": "model",
                                    "task_id": "select",
                                    "output_name": "selected_model",
                                },
                                {"name": "dataset", "resource_id": task},
                            ],
                            "outputs": [
                                {
                                    "name": "scores",
                                    "kind": "trajectory"
                                    if task == "full"
                                    else "evaluation",
                                }
                            ],
                        }
                        for task in ("subset", "full")
                    ],
                    {
                        "id": "final",
                        "stage_id": "eval",
                        "kind": "analysis",
                        "name": "Deliver the model",
                        "inputs": [
                            {"name": task, "task_id": task, "output_name": "scores"}
                            for task in ("subset", "full")
                        ],
                        "outputs": [{"name": "report", "kind": "report"}],
                    },
                ],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    assert runtime._preparations is not None
    monkeypatch.setattr(runtime._preparations.store, "project", lambda _: project)
    scope = project.conversation_id
    store = runtime._store(scope)
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval",),
        )
    )
    train = runtime._ensure_plan_attempt(store, project, "train")
    selection = runtime._ensure_plan_attempt(store, project, "select")
    subset = runtime._ensure_plan_attempt(store, project, "subset")
    cluster = project.cluster
    assert train and selection and subset and cluster
    runtime._record_execution(
        store,
        train.model_copy(
            update={
                "state": "succeeded",
                "execution_outputs": {"checkpoints": "/workspace/train"},
            }
        ),
    )
    runtime._record_execution(
        store,
        selection.model_copy(
            update={
                "state": "succeeded",
                "report_state": "ready",
                "execution_outputs": {"selected_model": model_path},
                "artifacts": ({"artifact_id": "selection-report"},),
            }
        ),
    )
    ledger = CheckpointEvaluations(tmp_path)
    runtime.checkpoint_evaluations = ledger
    checkpoint = "/workspace/train/checkpoint-98"

    def record_evaluation(
        node: str, run_id: int, studio_id: int, dataset: str, case: str
    ):
        selecting = node == "eval"
        attempt_id, _ = ledger.register(
            owner=context.user_id,
            conversation=scope,
            project=project.project_id,
            route=cluster,
            training_run=train.run_id,
            node=node,
            checkpoint=checkpoint,
            step=98,
            kind="checkpoint" if selecting else "test",
            attempt=1,
            config={
                "model_path": model_path,
                "sample_data": dataset,
                "training_run": train.run_id,
                "step": 98,
                "checkpoint": checkpoint,
                "node_id": node,
            },
        )
        report_root = f"/evaluations/reports/run-{run_id}"
        digest = "a" * 64
        metrics = f"{report_root}/metrics.json"
        ledger.record(
            attempt_id,
            {
                "phase": "submitted" if case == "submitted" else "report_ready",
                "run_id": run_id,
                "task_id": studio_id,
                "expected_sample_ids_sha256": digest,
                "verified_sample_ids_sha256": "b" * 64
                if case == "wrong_ids"
                else digest,
                "predictions_path": (
                    f"/workspace/evaluations/output/runs/{run_id}/predictions.jsonl"
                ),
                "report_path": f"{report_root}/report.html",
                "metrics_path": metrics,
                "report_browser_validation": {"engine": "chromium"},
                "verified_execution": {
                    "run_id": run_id,
                    "training_run": train.run_id,
                    "stage": node,
                    "step": 98,
                    "checkpoint": checkpoint,
                    "model_path": model_path,
                },
            },
        )
        if selecting:
            [watch] = ledger.watches(context.user_id, cluster)
            ledger.remember_watch_steps(watch, {98})
            ledger.record_summary(
                watch,
                {
                    "path": "/evaluations/comparison.json",
                    "attempt_ids": [attempt_id],
                    "selected_step": 98,
                    "selected_model": model_path,
                },
            )
        return f"/workspace{metrics}"

    validation_path = "/workspace/eval/validation.jsonl"
    ledger.watch(
        context.user_id,
        scope,
        project.project_id,
        cluster,
        train.run_id,
        "train",
        "/workspace/train",
        {"node_id": "eval", "managed": True, "sample_data": validation_path},
    )
    record_evaluation("eval", 257, 2429, validation_path, "verified")
    full_path = "/workspace/eval/full.jsonl"
    subset_metrics = record_evaluation(
        "subset",
        258,
        2430,
        full_path if result == "wrong_dataset" else subset_path,
        result,
    )
    snapshot = await runtime.get_snapshot(scope, context)
    before = store.load_snapshot()
    active = runtime._active[scope]
    rows = await runtime._capture_plan_progress(active, store)
    assert rows is not None
    saved = store.load_snapshot()
    for current in (snapshot, saved):
        run = runtime._plan_attempt(current, project, "subset")
        assert run is not None
        assert (
            run.state
            == {
                "submitted": "waiting_platform",
                "verified": "succeeded",
                "wrong_dataset": "queued",
                "wrong_ids": "waiting_analysis",
            }[result]
        )
        if result == "verified":
            assert run.platform_task_id == "2430"
            assert run.report_state == "ready"
            assert run.execution_outputs == {"scores": subset_metrics}
    if result == "verified":
        assert [
            task.id
            for task, _, _ in independent_plan_steps(
                project,
                saved,
                rows,
                completed_native_evaluations={selection.run_id, subset.run_id},
            )
        ] == ["full"]
        await runtime._capture_plan_progress(active, store)
        assert (
            store.load_snapshot().through_seq == saved.through_seq > before.through_seq
        )
        full = runtime._ensure_plan_attempt(store, project, "full")
        assert full is not None
        record_evaluation("full", 260, 2433, full_path, "verified")
        rows = await runtime._capture_plan_progress(active, store)
        assert rows is not None
        [(task, inputs, analysis)] = independent_plan_steps(
            project,
            store.load_snapshot(),
            rows,
            completed_native_evaluations={selection.run_id, subset.run_id, full.run_id},
        )
        assert task.id == "final" and analysis is not None
        assert inputs == {
            "subset": subset_metrics,
            "full": "/workspace/evaluations/output/runs/260/predictions.jsonl",
        }

        # On a later capture the reports have already been registered. The
        # validated receipts must still release a resource-only stage audit.
        for task_id in ("subset", "full"):
            run = runtime._plan_attempt(store.load_snapshot(), project, task_id)
            assert run is not None
            runtime._record_execution(
                store,
                run.model_copy(update={"artifacts": ({"artifact_id": task_id},)}),
            )
        definition = project.plan.model_dump(mode="json")
        definition["tasks"].insert(
            2,
            {
                "id": "audit",
                "stage_id": "eval",
                "kind": "analysis",
                "name": "Verify reference",
                "inputs": [{"name": "reference", "resource_id": "validation"}],
                "outputs": [{"name": "audit_report", "kind": "report"}],
            },
        )
        project = ProjectView.model_validate(
            {**project.model_dump(), "plan": definition}
        )
        monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
        monkeypatch.setattr(runtime, "_uses_report_agents", lambda _: True)
        monkeypatch.setattr(
            runtime, "_schedule_stage_analysis_recheck", lambda *_: None
        )
        assert not await runtime._checkpoint_test_executions(
            store, store.load_snapshot(), project
        )
        await runtime._capture_plan_progress(active, store)
        audit = runtime._plan_attempt(store.load_snapshot(), project, "audit")
        assert audit is not None and audit.state == "waiting_analysis"
        assert audit.report_input_paths == ("/workspace/eval/validation.jsonl",)
