import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from harness_adapter.pi_adapter import PiAdapter
from harness_adapter.pi_adapter.adapter import _PiSession
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from pyromind_common.platform.evaluation_jobs import sample_ids_digest
from pyromind_runtime.application.project_assets import project_assets
from pyromind_runtime.domain.preparation import PreparationBaseline
from pyromind_runtime.domain.reward_bundle import RewardBundle
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.versions import SnapshotResult
from pyromind_runtime.ports.checkpoint_evaluations import CheckpointEvaluationStore

from .test_plan_task_update import project as project, snapshot as snapshot
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_sdk_task_callbacks import sdk_project_runtime as sdk_project_runtime


async def test_main_reads_approved_bindings_only_in_active_cluster(
    sdk_project_runtime, tmp_path
):
    runtime, context, project = sdk_project_runtime
    cid = project.conversation_id
    store = runtime._store(cid)
    active = replace(context, x_cluster=project.cluster)
    with pytest.raises(PermissionError):
        await runtime.get_project_assets(cid, active)
    store.apply_configuration(SessionPolicy(tool_allowlist=("get_project_assets",)))
    with pytest.raises(PermissionError):
        await runtime.get_project_assets(cid, context)
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    adapter.set_plan_validation_handler(
        runtime.validate_plan_content, assets=runtime.get_project_assets
    )
    session = _PiSession(
        session_id=cid,
        workspace_root=tmp_path,
        files=PiSessionFiles(tmp_path),
        config={"tool_allowlist": ["get_project_assets"]},
        context=active,
    )
    assert [t["name"] for t in adapter._tool_specs(session)] == ["get_project_assets"]
    params = {"tool_name": "get_project_assets", "arguments": {}}
    result = await adapter._runner_request(session, "tool.execute", params)
    assets = json.loads(result["content"][0]["text"])
    assert assets["tasks"]["first"]["inputs"] == {"dataset": "data"}
    assert assets["resources"] == {"data": "/workspace/eval.jsonl"}
    assert assets["goal"] == project.plan.goal
    assert "reward" not in assets and "baseline" not in assets
    with pytest.raises(ValueError, match="no arguments"):
        await adapter._runner_request(
            session, "tool.execute", {**params, "arguments": {"project": "other"}}
        )
    with pytest.raises(PermissionError):
        await adapter._runner_request(
            session, "tool.execute", {**params, "origin": {"type": "subagent"}}
        )


def test_assets_bind_scores_to_verified_validation_and_reward(
    project, snapshot, monkeypatch
):
    baseline = PreparationBaseline.model_validate(
        {
            "cluster": "cluster",
            "run_id": "init",
            "task_id": "11",
            "status": "completed",
            "output_dir": "/private",
            "predictions_sha256": "a" * 64,
            "sample_ids": ["private-id"],
            "request": {
                "source_path": "/source",
                "dataset_path": "/validation.jsonl",
                "dataset_sha256": "b" * 64,
                "model_path": "org/model",
                "task_prompt": "private-prompt",
                "dataset_mapping": {},
            },
        }
    )
    reward = RewardBundle(
        approval_id="approved",
        manifest_digest="c" * 64,
        cluster="cluster",
        snapshot=SnapshotResult(storage_ref="/.pyromind-agent/c/reward"),
    )
    project = project.model_copy(
        update={"cluster": "cluster", "baseline": baseline, "reward_bundle": reward}
    )
    run = snapshot.experiment_executions[0].model_copy(
        update={
            "plan_sequence": 1,
            "state": "succeeded",
            "stage_snapshot": {"kind": "train"},
            "summary": "private-evidence",
        }
    )
    snapshot = snapshot.model_copy(
        update={
            "experiment_executions": (
                run,
                run.model_copy(update={"project_id": "foreign"}),
                run.model_copy(update={"stage_snapshot": {"kind": "eval"}}),
                run.model_copy(update={"platform_task_id": "unknown"}),
            )
        }
    )
    ledger = Mock(spec=CheckpointEvaluationStore)
    ledger.watches.return_value = [
        {"project": "p", "training_run": run.run_id, "config": {"managed": True}}
    ]
    ledger.remember_watch_steps.return_value = {60}
    digest = sample_ids_digest([{"id": "private-id"}])
    receipt = {
        "run_id": 42,
        "verified_sample_ids_sha256": digest,
        "dataset_sha256": baseline.request.dataset_sha256,
        "reward_manifest_sha256": reward.manifest_digest,
        "aggregate_metrics": {"pass_rate": 0.7, "private-sample": 0.8},
    }
    ledger.summary.return_value = {
        "baseline": {
            "studio_task_id": baseline.task_id,
            "sample_ids_sha256": digest,
            "model_path": baseline.request.model_path,
            "predictions_sha256": baseline.predictions_sha256,
            "metrics": [{"label": "pass_rate", "value": 0.6}],
        }
    }
    monkeypatch.setattr(
        "pyromind_runtime.application.project_assets.verified_checkpoint_selection",
        Mock(return_value={"step": 60, "receipt": receipt}),
    )
    index = project_assets(project, snapshot, "owner", ledger)
    ledger.attempts.assert_called_once_with("owner", "c", "p", "cluster")
    assert isinstance(index["reward"], dict)
    assert index["reward"]["approval_id"] == "approved"
    assert isinstance(index["baseline"], dict)
    assert index["baseline"]["validation"] == "/workspace/validation.jsonl"
    assert "private" not in json.dumps(index)
    assert "max_tokens" not in json.dumps(index)
    assert isinstance(index["successful_workflows"], list)
    [prior] = index["successful_workflows"]
    assert isinstance(prior, dict)
    assert prior["selection"] == {
        "step": 60,
        "eval_run_id": 42,
        "metrics": {"pass_rate": 0.7},
        "baseline_metrics": {"pass_rate": 0.6},
    }
    receipt["reward_manifest_sha256"] = "old"
    updated = project_assets(project, snapshot, "owner", ledger)
    assert isinstance(updated["successful_workflows"], list)
    [prior] = updated["successful_workflows"]
    assert isinstance(prior, dict)
    assert "selection" not in prior
    other = SnapshotResult(storage_ref="/.pyromind-agent/other/reward")
    foreign = reward.model_copy(update={"snapshot": other})
    with pytest.raises(PermissionError):
        project_assets(
            project.model_copy(update={"reward_bundle": foreign}),
            snapshot,
            "owner",
            ledger,
        )
