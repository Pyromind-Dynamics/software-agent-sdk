import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application.model_evaluation_plan import (
    MISSING_INFERENCE_RECEIPT,
    checkpoint_eval_tasks,
)
from pyromind_runtime.application.plan_execution import PLAN_PATH
from pyromind_runtime.application.project_observations import (
    observation_report_details,
    project_observations,
)
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.session_policy import SessionPolicy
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
    "evidence",
    [
        "verified",
        "failed_sibling",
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
    await runtime._register_checkpoint_comparisons(store, context)
    valid = evidence in {"verified", "failed_sibling"}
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
