import json
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_common.platform.evaluation_jobs import (
    CheckpointEvalRequest,
    CheckpointEvalWatch,
)
from pyromind_runtime.application.checkpoint_summary import (
    checkpoint_comparison_error,
    checkpoint_selection_ranking,
    comparison_evidence,
    load_checkpoint_baseline,
)
from pyromind_runtime.application.native_evaluation_delivery import (
    verified_checkpoint_selection,
)
from pyromind_runtime.domain.preparation import BaselineInputs, PreparationBaseline
from pyromind_runtime.domain.reward_bundle import RewardBundle
from pyromind_runtime.domain.versions import SnapshotResult
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
)

from .test_eval_result_registration import evaluation_project as evaluation_project
from .test_platform_sdk_environment import (
    eval_session as eval_session,
    sdk_session as sdk_session,
    watch_request as watch_request,
)
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_sdk_task_callbacks import sdk_project_runtime as sdk_project_runtime


@pytest.fixture
async def managed_reward(evaluation_project, eval_session, watch_request, monkeypatch):
    runtime, context, project, store = evaluation_project
    adapter, session, ledger, _ = eval_session
    data, train, select, control = project.plan.tasks
    source, val = select.inputs
    source = source.model_copy(
        update={"name": "checkpoint_source", "evaluation_role": "model"}
    )
    select = select.model_copy(update={"kind": "analysis", "inputs": (source, val)})
    bundle = RewardBundle(
        approval_id="reviewed",
        manifest_digest="a" * 64,
        snapshot=SnapshotResult(storage_ref="/reward"),
        cluster=project.cluster,
    )
    project = project.model_copy(
        update={
            "plan": project.plan.model_copy(
                update={"tasks": (data, train, select, control)}
            ),
            "reward_bundle": bundle,
        }
    )
    runtime.checkpoint_evaluations = ledger
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    monkeypatch.setattr(
        runtime, "_verified_reward_version", AsyncMock(return_value="v1")
    )
    session.context = context
    monkeypatch.setattr(adapter, "_checkpoint_eval_enabled", lambda _: True)
    session.session_id = project.conversation_id
    session.config["resource_scope"] = project.project_id
    adapter._configure_checkpoint_watch = runtime.configure_checkpoint_watch
    adapter.set_evaluation_reward_reader(runtime.evaluation_reward)
    train_run = runtime._plan_attempt(store.load_snapshot(), project, train.id)
    request = {
        **watch_request,
        "training_node": train.id,
        "training_run": train_run.run_id,
    }
    assert (await adapter._checkpoint_eval(session, request))["managed"] is True
    (watch,) = ledger.watches(context.user_id, project.cluster)
    assert watch["config"]["frozen_reward"] == bundle.approval_result()["frozen_reward"]
    assert "version_id" not in watch["config"]["frozen_reward"]
    environment = await runtime.platform_sdk_context(project.conversation_id, context)
    entries = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    entry = next(item for item in entries if item["task_id"] == train.id)
    assert entry["requires_checkpoint_watch"]
    assert entry["checkpoint_directory"] == watch["directory"]
    return watch


def _receipt(row):
    step = row["step"]
    return {
        "phase": "report_ready",
        "run_id": step,
        "report_path": f"/reports/{step}.html",
        "script_sha256": "a" * 64,
        "reward_manifest_sha256": "a" * 64,
        "verified_sample_ids_sha256": "c" * 64,
        "dataset_sha256": "b" * 64,
        "verified_execution": {
            "run_id": step,
            "training_run": row["training_run"],
            "stage": row["node"],
            "step": step,
            "checkpoint": row["checkpoint"],
            "model_path": row["checkpoint"],
        },
        "aggregate_metrics": {
            "ranking_order": ["mean_overall_score", "pass_rate"],
            "mean_overall_score": 0.9 if step == 10 else 0.8,
            "pass_rate": 0.5,
        },
    }


async def test_watch_scans_saved_steps_and_delivers_one_verified_winner(
    managed_reward, eval_session, evaluation_project, monkeypatch
):
    watch = managed_reward
    adapter, session, ledger, _ = eval_session
    runtime, context, project, _ = evaluation_project
    scope = {key: watch[key] for key in ("owner", "conversation", "route", "project")}
    storage = Mock(spec=EvaluationStorage)

    def files(path):
        return (
            {"checkpoint-10", "checkpoint-20", "final_model"}
            if path == "/checkpoints"
            else {"config.json", "model.safetensors"}
        )

    def read(path):
        if path.endswith("trainer_state.json"):
            return json.dumps(
                {"global_step": int(path.split("-")[-1].split("/")[0])}
            ).encode()
        raise EvaluationStorageMissingError(path)

    storage.list.side_effect = files
    storage.read.side_effect = read
    adapter._checkpoint_training_task = AsyncMock(return_value=("train", "running"))
    adapter._checkpoint_training_graph = AsyncMock(
        return_value=CheckpointProducer(watch["directory"], "full")
    )
    runner = AsyncMock(
        return_value={
            "selected_step": 10,
            "ranking_order": [],
            "summary": "Step 10",
            "findings": [],
        }
    )
    monkeypatch.setattr(adapter, "_stage_runner", runner)

    async def scan():
        await adapter._refresh_checkpoint_watch(session, ledger, watch, storage, {})
        return ledger.attempts(**scope)

    first, second = await scan()
    assert [first["step"], second["step"]] == [10, 20]
    assert first["config"]["frozen_reward"] == watch["config"]["frozen_reward"]
    req = CheckpointEvalRequest.model_validate(first["config"])
    await runtime.validate_evaluation_submission(project.conversation_id, context, req)
    await runtime.validate_native_evaluation_submission(
        project.conversation_id, context, req
    )
    with pytest.raises(ValueError, match="Project Reward"):
        await runtime.validate_native_evaluation_submission(
            project.conversation_id,
            context,
            req.model_copy(update={"frozen_reward": None}),
        )
    ledger.record(first["id"], _receipt(first))
    adapter._checkpoint_training_task.return_value = ("train", "succeeded")
    assert len(await scan()) == 2
    runner.assert_not_awaited()
    ledger.record(second["id"], _receipt(second))
    rows = await scan()
    summary = ledger.summary(watch)
    assert summary["selected_step"] == 10
    assert summary["ranking_order"] == ["mean_overall_score", "pass_rate"]
    assert verified_checkpoint_selection(watch, rows, {10, 20}, summary) == rows[0]
    await scan()
    runner.assert_awaited_once()
    tied = comparison_evidence(watch, rows, {10, 20})
    assert tied is not None
    tied[1]["metrics"] = tied[0]["metrics"]
    ranking = checkpoint_selection_ranking(watch, tied)
    assert ranking is not None and ranking["eligible_steps"] == [10]
    for key in ("reward_manifest_sha256", "dataset_sha256"):
        reports = comparison_evidence(watch, rows, {10, 20})
        assert reports is not None
        reports[1][key] = "d" * 64
        assert checkpoint_comparison_error(watch, reports)


async def test_watch_refuses_replaced_validation_file_before_train(
    evaluation_project, watch_request, monkeypatch
):
    runtime, context, project, store = evaluation_project
    train = runtime._plan_attempt(store.load_snapshot(), project, "train")
    baseline = PreparationBaseline(
        run_id="init",
        output_dir="/init",
        cluster=project.cluster,
        status="completed",
        request=BaselineInputs(
            source_path="/workspace/original",
            dataset_path=watch_request["sample_data"],
            dataset_sha256="b" * 64,
            model_path="/workspace/base",
            task_prompt="Classify",
            dataset_mapping={},
        ),
    )
    project = project.model_copy(update={"baseline": baseline})
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    storage = Mock(spec=EvaluationStorage)
    storage.read.return_value = b'{"id":"different"}'
    monkeypatch.setattr(runtime, "_evaluation_storage_factory", lambda _: storage)
    request = CheckpointEvalWatch.model_validate(
        {**watch_request, "training_node": "train", "training_run": train.run_id}
    )
    with pytest.raises(ValueError, match="fixed baseline evaluation dataset changed"):
        await runtime.configure_checkpoint_watch(
            project.conversation_id, context, request
        )
    storage.read.assert_called_once_with("/val.jsonl")


async def test_frozen_submission_never_prompts_an_agent_for_a_script(
    managed_reward, eval_session, monkeypatch
):
    adapter, session, _, _ = eval_session
    config = {k: v for k, v in managed_reward["config"].items() if k != "managed"}
    adapter._cluster_sdk_client = AsyncMock(return_value=MagicMock())
    work = Mock()
    work.read.return_value = {}
    work.submit.return_value = {"phase": "submitted", "run_id": 100}
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    monkeypatch.setattr(adapter, "_stage_runner", AsyncMock())
    path = "/workspace/checkpoints/checkpoint-10"
    result = await adapter._checkpoint_eval(
        session,
        {**config, "step": 10, "checkpoint": path, "model_path": path + "-merged"},
    )
    assert result["run_id"] == 100
    work.submit.assert_called_once()
    assert work.submit.call_args.args[1] is None
    adapter._stage_runner.assert_not_awaited()


def test_comparison_binds_init_rescore_to_the_frozen_dataset_and_reward():
    storage = Mock()
    reference = {
        "scoring_run_id": "score",
        "reward_manifest_sha256": "a" * 64,
        "predictions_sha256": "original",
        "dataset_sha256": "b" * 64,
        "metrics_path": "/score/batch_result.json",
        "sample_ids_sha256": "ids",
        "num_samples": 2,
    }
    report = {
        "status": "completed",
        "verified_sample_ids_sha256": "ids",
        "reward_manifest_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
    }
    storage.read.return_value = json.dumps(
        {
            "run_id": "score",
            "reward_manifest_sha256": "a" * 64,
            "steps": [
                {
                    "role": "baseline",
                    "metrics": {
                        "total": 2,
                        "source_sha256": "original",
                        "request_count": 0,
                        "mean_overall_score": 0.75,
                        "pass_rate": 0.5,
                    },
                }
            ],
        }
    )
    baseline = load_checkpoint_baseline(storage, reference, [report])
    assert baseline is not None
    assert {m["label"]: m["value"] for m in baseline["metrics"]}["pass_rate"] == 0.5
    assert (
        load_checkpoint_baseline(
            storage, reference, [{**report, "dataset_sha256": "x"}]
        )
        is None
    )
