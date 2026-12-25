import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from pyromind_sdk.client.base import PyroMindAPIError

from pyromind_agent_server import (
    echomind_platform_evaluator_runtime as native_runtime,
    echomind_train_backend as train_backend,
)
from pyromind_agent_server.echomind_projects import (
    ProjectEdge,
    ProjectNode,
    ProjectNodeInput,
    ProjectNodeInputBinding,
    ProjectNodeOutput,
    ProjectStore,
)
from pyromind_agent_server.echomind_publication import (
    PromotionPolicy,
    PublicationStore,
    PublishedGraph,
    RuntimeRequirements,
)
from pyromind_agent_server.echomind_runtime_contracts import RuntimeUpstreamTask
from pyromind_agent_server.echomind_runtime_credentials import RuntimeCredentialStore
from pyromind_agent_server.echomind_runtime_scheduler import RuntimeGraphScheduler
from pyromind_agent_server.echomind_storage import canonical_sha256
from pyromind_agent_server.echomind_train_runtime import (
    TrainRuntimeExecutor,
    TrainTaskState,
    checkpoint_training_spec,
    prepare_workflow_for_submission,
)
from pyromind_common.platform.evaluation_jobs import executable_evaluation_script
from pyromind_common.platform.frozen_checkpoint import frozen_checkpoint_script
from pyromind_common.platform.paths import to_storage_api_path
from pyromind_common.tools.utils import pyromind_api_client

from ..pyromind_runtime.conftest import (
    checkpoint_merge_node_schema as checkpoint_merge_node_schema,
)
from ..pyromind_runtime.test_training_strategy import (
    acceptance_workflow as acceptance_workflow,
)
from .test_checkpoint_graph_scheduling import _ExternalExecutor
from .test_echomind_platform_evaluator_runtime import (
    native_evaluator as native_evaluator,
)
from .test_echomind_runtime_scheduler import _stage_for_node


_BACKGROUND_CLIENT = native_runtime.PlatformEvaluatorRuntimeExecutor._client


@pytest.fixture
def checkpoint_evaluator(native_evaluator):
    case = native_evaluator
    train = ProjectNode(
        id="train",
        type="train",
        title="Train",
        executor="train_runtime",
        outputs={
            "trained_model": ProjectNodeOutput(
                artifact_type="model.checkpoint",
                schema_ref="echomind://schemas/model/v1",
            )
        },
        config={
            "train_runtime": {
                "checkpoint_evaluation": True,
                "output_uri": "/workspace/rounds/{graph_run_id}/model",
                "artifact_uri": "{output_uri}/final_model",
                "output_node_id": "trainer",
                "workflow": {
                    "nodes": [
                        {
                            "id": "trainer",
                            "data": {
                                "nodeType": "ModelTrainSFTNode",
                                "config": {"output_path": "/workspace/old"},
                            },
                        },
                        {
                            "id": "settings",
                            "data": {
                                "nodeType": "TrainingConfigBuilderNode",
                                "config": {"save_steps": 10},
                            },
                        },
                    ],
                    "edges": [
                        {
                            "source": "settings",
                            "target": "trainer",
                            "targetHandle": "training_config",
                        }
                    ],
                },
            }
        },
    )
    training_task = case.task.model_copy(
        update={
            "task_run_id": str(uuid4()),
            "stage_run_id": str(uuid4()),
            "provider": "pyromind.studio",
            "provider_run_id": "train-2088",
            "status": "running",
            "submitted_at": datetime.now(UTC),
        }
    )
    node = case.context.node.model_copy(
        update={
            "config": {
                "evaluator_runtime": {
                    **case.context.node.config["evaluator_runtime"],
                    "checkpoint_mode": "all_saved",
                }
            },
            "inputs": {
                "candidate_model": ProjectNodeInput(
                    artifact_type="model.checkpoint",
                    schema_ref="echomind://schemas/model/v1",
                    binding=ProjectNodeInputBinding(
                        kind="node_output", node_id="train", port="trained_model"
                    ),
                )
            },
        }
    )
    upstream = RuntimeUpstreamTask(
        node=train,
        inputs={},
        stage_run_id=training_task.stage_run_id,
        task_run=training_task,
    )
    case.context = case.context.model_copy(
        update={
            "node": node,
            "inputs": {},
            "upstream_tasks": {"candidate_model": upstream},
        }
    )
    case.train = train
    case.upstream = upstream
    jobs = {}

    def create_job(body):
        job_id = 100 + len(jobs)
        jobs[job_id] = body
        return {"id": job_id}

    def create_run(job_id):
        run_id = job_id + 100
        prefix = f"/evaluations/output/runs/{run_id}"
        case.files[f"{prefix}/.runner/result.json"] = (
            b'{"num_samples":1,"predictions_path":"predictions.jsonl"}'
        )
        case.files[f"{prefix}/predictions.jsonl"] = b'{"id":"one"}\n'
        case.files[f"{prefix}/.runner/config.json"] = json.dumps(
            {"run_id": run_id, "extra_params": jobs[job_id].extra_params}
        ).encode()
        return {"id": run_id, "task_id": str(3000 + run_id)}

    case.client.evaluations.create_job.side_effect = create_job
    case.client.evaluations.create_run.side_effect = create_run
    return case


def save_checkpoint(case, step, *, context=None, upstream=None):
    _, producer, _ = checkpoint_training_spec(
        projects_root=str(case.root),
        context=context or case.context,
        upstream=upstream or case.upstream,
    )
    directory = f"{to_storage_api_path(producer.directory)}/checkpoint-{step}"
    case.files[f"{directory}/trainer_state.json"] = json.dumps(
        {"global_step": step}
    ).encode()
    case.files[f"{directory}/config.json"] = b"{}"
    case.files[f"{directory}/model.safetensors"] = b"weights"


def submitted(case):
    result = case.executor.submit(case.context, case.task)
    return case.task.model_copy(update={"provider_run_id": result.provider_run_id})


def training_complete(case):
    case.context = case.context.model_copy(
        update={
            "upstream_tasks": {
                "candidate_model": case.upstream.model_copy(
                    update={
                        "task_run": case.upstream.task_run.model_copy(
                            update={
                                "status": "succeeded",
                                "finished_at": datetime.now(UTC),
                            }
                        )
                    }
                )
            }
        }
    )


@pytest.mark.parametrize("ranked", [True, False])
def test_checkpoint_replay_uses_registered_order_or_legacy_last_step(
    checkpoint_evaluator, ranked
):
    case = checkpoint_evaluator
    frozen = case.context.node.config["evaluator_runtime"]["native_evaluation"]
    if ranked:
        frozen["ranking_order"] = ["-loss", "accuracy"]
    save_checkpoint(case, 10)
    save_checkpoint(case, 20)
    task = submitted(case)
    for run_id, loss, accuracy in [(200, 0.1, 0.8), (201, 0.5, 0.9)]:
        case.files[f"/evaluations/output/runs/{run_id}/metrics.json"] = json.dumps(
            {"loss": loss, "accuracy": accuracy, "ranking_order": ["accuracy"]}
        ).encode()
    training_complete(case)
    result = case.executor.poll(case.context, task)
    assert result.status == "completed"
    assert "等待" not in result.message
    report = result.artifacts[0].payload.content
    if ranked:
        assert "已选中 checkpoint-10" in result.message
        assert report["ranking_order"] == ["-loss", "accuracy"]
        assert report["selected_step"] == 10
        assert report["model_uri"].endswith("checkpoint-10")
    else:
        assert "已选中" not in result.message
        assert report["model_uri"].endswith("checkpoint-20")
        assert "selected_step" not in report


@pytest.mark.parametrize("second_score", [0.5, 0.9, None])
def test_frozen_reward_compares_all_saved_checkpoints(
    checkpoint_evaluator, second_score
):
    case = checkpoint_evaluator
    case.files["/reward/manifest.json"] = b'{"judge_kind":"code"}'
    binding = {
        "directory": "/reward",
        "manifest_sha256": hashlib.sha256(
            case.files["/reward/manifest.json"]
        ).hexdigest(),
    }
    script = executable_evaluation_script(
        frozen_checkpoint_script(binding), require_sample_loader=True
    )
    case.files["/frozen/score.py"] = script.encode()
    dataset = "/data/validation.jsonl"
    case.context = case.context.model_copy(
        update={"inputs": {"validation_dataset": "/workspace" + dataset}}
    )
    frozen = case.context.node.config["evaluator_runtime"]["native_evaluation"]
    frozen["config"]["frozen_reward"] = binding
    frozen["script_sha256"] = hashlib.sha256(script.encode()).hexdigest()
    frozen["dataset_sha256"] = hashlib.sha256(case.files[dataset]).hexdigest()
    frozen["ranking_order"] = ["mean_overall_score", "pass_rate"]
    save_checkpoint(case, 10)
    save_checkpoint(case, 20)
    assert case.executor.prepare(case.context).status == "waiting_external"
    task = submitted(case)
    for run_id, score in enumerate((0.9, second_score), 200):
        prefix = f"/evaluations/output/runs/{run_id}"
        config = json.loads(case.files[f"{prefix}/.runner/config.json"])["extra_params"]
        case.files[f"{prefix}/predictions.jsonl"] = json.dumps(
            {"id": "one", "prediction": "ok", "overall_score": score, "passed": True}
        ).encode()
        case.files[f"{prefix}/metrics.json"] = json.dumps(
            {
                "num_samples": 1,
                "prediction_source": "inference",
                "model_path": config["model_path"],
                "checkpoint_path": config["checkpoint_path"],
                "dataset_sha256": frozen["dataset_sha256"],
                "reward_manifest_sha256": binding["manifest_sha256"],
                "ranking_order": frozen["ranking_order"],
                "mean_overall_score": score,
                "pass_rate": 1,
            }
        ).encode()
    training_complete(case)
    result = case.executor.poll(case.context, task)
    report = result.artifacts[0].payload.content
    assert len(report["checkpoint_reports"]) == 2
    if second_score is None:
        assert result.status == "failed"
        assert result.failure_category == "validation"
        assert report["model_uri"] is None and "selected_step" not in report
        return
    assert result.status == "completed"
    assert "评测完成 2，失败 0。已选中 checkpoint-10" in result.message
    assert report["ranking_order"] == frozen["ranking_order"]
    assert report["eligible_steps"] == ([10, 20] if second_score == 0.9 else [10])
    assert report["selected_step"] == 10
    assert report["selected_model"] == report["model_uri"]
    assert report["selected_checkpoint"].endswith("checkpoint-10")
    case.files[dataset] += b"\n"
    assert case.executor.prepare(case.context).status == "failed"


def test_native_checkpoint_partial_failure_retries_without_recomputing_siblings(
    checkpoint_evaluator,
):
    case = checkpoint_evaluator
    fragment = '<h2>回答质量</h2><div data-eval="prediction"></div>'
    frozen = case.context.node.config["evaluator_runtime"]["native_evaluation"]
    frozen["config"]["report_html"] = fragment
    save_checkpoint(case, 10)
    save_checkpoint(case, 20)
    task = submitted(case)
    case.client.evaluations.get_run.side_effect = lambda run: {
        "task_status": "Failed" if run == 201 else "Succeeded",
        "live": False,
        "error_message": "Scoring failed" if run == 201 else None,
    }
    assert case.executor.poll(case.context, task).status == "running"
    training_complete(case)
    failed = case.executor.poll(case.context, task)
    assert failed.status == "failed"
    report = failed.artifacts[0].payload.content
    assert report["failed_steps"] == [20]
    assert report["model_uri"].endswith("checkpoint-10")
    case.task = case.task.model_copy(
        update={
            "task_run_id": str(uuid4()),
            "idempotency_key": "eval-retry-2",
            "attempt": 2,
        }
    )
    retry = submitted(case)
    completed = case.executor.poll(case.context, retry)
    assert completed.status == "completed"
    rows = completed.artifacts[0].payload.content["checkpoint_reports"]
    assert [(row["step"], row["attempt"]) for row in rows] == [(10, 1), (20, 2)]
    case.executor.poll(case.context, retry)
    assert case.client.evaluations.create_run.call_count == 3
    published = case.client.evaluations.update_job.call_args_list
    assert len(published) == 2
    assert all(fragment in call.args[1]["html_template"] for call in published)
    for call in case.client.evaluations.create_job.call_args_list:
        assert "report_html" not in call.args[0].extra_params


def test_native_checkpoint_missing_execution_identity_fails_only_that_checkpoint(
    checkpoint_evaluator,
):
    case = checkpoint_evaluator
    save_checkpoint(case, 10)
    save_checkpoint(case, 20)
    task = submitted(case)
    del case.files["/evaluations/output/runs/200/.runner/config.json"]
    training_complete(case)
    failed = case.executor.poll(case.context, task)
    assert failed.status == "failed" and failed.failure_category == "validation"
    report = failed.artifacts[0].payload.content
    assert report["failed_steps"] == [10]
    assert report["model_uri"].endswith("checkpoint-20")
    rows = report["checkpoint_reports"]
    assert [(row["step"], row["status"]) for row in rows] == [
        (10, "failed"),
        (20, "completed"),
    ]
    assert "execution identity" in rows[0]["error"]
    assert rows[0]["platform_receipt"]["result_validation_failed"]
    assert rows[1]["platform_receipt"]["verified_execution"]["step"] == 20
    assert case.client.evaluations.create_run.call_count == 2


def test_native_checkpoint_gpu_wait_is_visible_without_submitting_evaluations(
    checkpoint_evaluator,
):
    case = checkpoint_evaluator
    for step in (10, 20, 30, 40):
        save_checkpoint(case, step)
    case.client.get_gpu_info.return_value = []
    task = submitted(case)
    waiting = case.executor.poll(case.context, task)
    assert waiting.status == "running" and not waiting.artifacts
    assert "已发现 4 个 checkpoint" in waiting.message
    assert "已提交评测 0" in waiting.message
    assert "等待 GPU Test GPU 可用，尚未提交评测" in waiting.message
    assert waiting.message.count("尚未提交评测") == 4
    case.client.evaluations.create_job.assert_not_called()
    case.client.evaluations.create_run.assert_not_called()


@pytest.mark.parametrize("uncertain", [False, True])
def test_native_checkpoint_cancel_preserves_successful_reports(
    checkpoint_evaluator, uncertain
):
    case = checkpoint_evaluator
    save_checkpoint(case, 10)
    task = submitted(case)
    assert case.executor.poll(case.context, task).status == "running"
    save_checkpoint(case, 20)
    if uncertain:
        case.client.evaluations.create_run.side_effect = PyroMindAPIError(
            "Response lost", status_code=502
        )
        case.client.evaluations.list_runs.return_value = {"items": []}
    else:
        case.client.evaluations.get_run.return_value = {
            "task_status": "Running",
            "live": True,
        }
    case.executor.submit(case.context, task)
    result = case.executor.cancel(case.context, task)
    assert result.status == ("failed" if uncertain else "canceled")
    rows = result.artifacts[0].payload.content["checkpoint_reports"]
    assert rows[0]["status"] == "completed" and rows[0]["report_uri"]
    assert rows[1]["status"] == ("waiting" if uncertain else "canceled")
    if not uncertain:
        case.client.evaluations.stop_run.assert_called_once_with(201)
    calls = case.client.evaluations.create_run.call_count
    case.executor.poll(case.context, task)
    assert case.client.evaluations.create_run.call_count == calls


@pytest.mark.parametrize("status", ["Succeeded", "Failed"])
def test_native_cancel_reconciles_terminal_run_without_stopping_it(
    checkpoint_evaluator, status
):
    case = checkpoint_evaluator
    save_checkpoint(case, 10)
    task = submitted(case)
    case.client.evaluations.get_run.return_value = {
        "task_status": status,
        "live": False,
        "error_message": "Scoring failed",
    }
    result = case.executor.cancel(case.context, task)
    assert result.status == "canceled"
    row = result.artifacts[0].payload.content["checkpoint_reports"][0]
    assert row["status"] == ("completed" if status == "Succeeded" else "failed")
    if status == "Succeeded":
        assert row["report_uri"]
    case.client.evaluations.stop_run.assert_not_called()


def test_native_checkpoint_empty_completion_and_early_cancellation(
    checkpoint_evaluator,
):
    case = checkpoint_evaluator
    task = submitted(case)
    assert "等待 Train" in case.executor.poll(case.context, task).message
    canceled = case.executor.cancel(case.context, task)
    assert canceled.status == "canceled" and not canceled.artifacts
    case.task = case.task.model_copy(update={"idempotency_key": "empty-terminal"})
    training_complete(case)
    failed = case.executor.poll(case.context, submitted(case))
    assert failed.status == "failed" and "without saved checkpoints" in failed.message
    case.client.evaluations.create_run.assert_not_called()


def test_native_failed_lora_merge_retries_before_any_eval_submission(
    checkpoint_evaluator, checkpoint_merge_node_schema
):
    case = checkpoint_evaluator
    graph = case.train.config["train_runtime"]["workflow"]
    graph["nodes"].extend(
        [
            {
                "id": "base",
                "data": {
                    "nodeType": "ModelConfigBuilderNode",
                    "config": {"model_path": "/workspace/base"},
                },
            },
            {"id": "lora", "data": {"nodeType": "LoraConfigBuilderNode"}},
        ]
    )
    graph["edges"].extend(
        [
            {"source": "base", "target": "trainer", "targetHandle": "model_config"},
            {"source": "lora", "target": "trainer", "targetHandle": "lora_config"},
        ]
    )
    save_checkpoint(case, 10)
    _, producer, _ = checkpoint_training_spec(
        projects_root=str(case.root), context=case.context, upstream=case.upstream
    )
    checkpoint = f"{to_storage_api_path(producer.directory)}/checkpoint-10"
    del case.files[f"{checkpoint}/config.json"]
    del case.files[f"{checkpoint}/model.safetensors"]
    case.files[f"{checkpoint}/adapter_config.json"] = b"{}"
    case.files[f"{checkpoint}/adapter_model.safetensors"] = b"adapter"
    case.client.studio.get_node_info.return_value = checkpoint_merge_node_schema
    case.client.studio.create.side_effect = [
        SimpleNamespace(task_id="merge-1"),
        SimpleNamespace(task_id="merge-2"),
    ]
    task = submitted(case)
    case.client.studio.get_task.return_value = SimpleNamespace(status="Failed")
    training_complete(case)
    failed = case.executor.poll(case.context, task)
    assert failed.status == "failed"
    case.client.evaluations.create_run.assert_not_called()
    case.task = case.task.model_copy(update={"idempotency_key": "merge-retry-2"})
    retry = submitted(case)
    assert case.client.studio.create.call_count == 2
    merged = case.client.studio.create.call_args.args[0].workflow["nodes"][0]["data"][
        "config"
    ]["output_path"]
    case.client.studio.get_task.return_value = SimpleNamespace(status="Succeeded")
    case.client.studio.get_node_output.return_value = {
        "exit_code": "0",
        "parameters": [{"name": "merged_model_path", "value": merged}],
    }
    case.files[f"{to_storage_api_path(merged)}/config.json"] = b"{}"
    assert case.executor.poll(case.context, retry).status == "running"
    case.client.evaluations.create_run.assert_not_called()
    case.files[f"{to_storage_api_path(merged)}/model.safetensors"] = b"merged weights"
    completed = case.executor.poll(case.context, retry)
    assert completed.status == "completed"
    rows = completed.artifacts[0].payload.content["checkpoint_reports"]
    assert rows[0]["attempt"] == 2 and rows[0]["model_uri"] == merged
    case.client.studio.get_task.assert_called_with("merge-2")
    assert case.client.studio.create.call_count == 2
    case.client.evaluations.create_run.assert_called_once()
    job = case.client.evaluations.create_job.call_args.args[0]
    assert job.extra_params["model_path"] == merged


def _publish_checkpoint_graph(case, *, debug=False):
    store = ProjectStore(case.root)
    project = store.load(case.context.project_id, owner_user_id="42")
    nodes = [case.train, case.context.node]
    edges = [ProjectEdge(source="train", target="evaluator")]
    release = PublishedGraph.build(
        release_id=str(uuid4()),
        project_id=project.project.project_id,
        source_graph_id=project.graph.graph_id,
        source_graph_digest=canonical_sha256(
            [node.model_dump(mode="json") for node in nodes]
        ),
        runtime_requirements=RuntimeRequirements(),
        promotion_policy=PromotionPolicy(metric="accuracy"),
        publication_mode="debug" if debug else "production",
        nodes=nodes,
        edges=edges,
        published_by="42",
    )
    if debug:
        return project, PublicationStore(case.root).save(release)
    project = store.save(
        project.model_copy(
            update={
                "project": project.project.model_copy(
                    update={
                        "lifecycle": "frozen",
                        "active_release_id": release.release_id,
                        "frozen_at": datetime.now(UTC),
                    }
                ),
                "graph": project.graph.model_copy(
                    update={"lifecycle": "frozen", "nodes": nodes, "edges": edges}
                ),
            }
        )
    )
    PublicationStore(case.root).activate(release)
    return project, release


@pytest.mark.parametrize("debug", [False, True])
def test_quick_training_persists_actual_steps_for_recovered_eval(
    checkpoint_evaluator,
    acceptance_workflow,
    monkeypatch,
    debug,
):
    case = checkpoint_evaluator
    config = case.train.config["train_runtime"]
    config.update(
        workflow=acceptance_workflow,
        workflow_bindings={"nodes[1].data.config.train_data_path": "train_dataset"},
    )
    case.train.inputs["train_dataset"] = ProjectNodeInput(
        artifact_type="dataset.messages.train",
        schema_ref="echomind://schemas/messages-dataset/v1",
        binding=ProjectNodeInputBinding(kind="run_input", name="source_batch"),
    )
    project, release = _publish_checkpoint_graph(case, debug=debug)
    storage = Mock()
    storage.read.return_value = b'{"confirmed":true}\n\n' * 5
    monkeypatch.setattr(
        train_backend, "build_runtime_storage", Mock(return_value=storage)
    )
    backend = train_backend.PlatformTrainWorkflowBackend()
    monkeypatch.setattr(backend, "find_task_by_name", Mock(return_value=None))
    submit = Mock(return_value="train-quick")
    monkeypatch.setattr(backend, "submit_workflow", submit)
    poll = Mock(return_value=TrainTaskState(status="running", message="running"))
    monkeypatch.setattr(backend, "query_task", poll)

    def scheduler():
        train = TrainRuntimeExecutor(projects_root=str(case.root), backend=backend)
        return RuntimeGraphScheduler(
            projects_root=case.root,
            executors={"train_runtime": train, "evaluator_runtime": case.executor},
        )

    engine = scheduler()
    run = engine.start(
        project=project,
        published=release,
        request_id="quick",
        training_strategy="quick",
        execution_mode="debug" if debug else "published",
        inputs={"source_batch": "/workspace/data/filtered.jsonl"},
    )
    assert run.status == "waiting_external", run.failure
    plan = run.training_plans["train"]
    assert (plan.sample_count, plan.steps, plan.save_steps) == (5, 3, 3)
    spec = submit.call_args.kwargs["spec"]
    rendered = prepare_workflow_for_submission(spec.workflow, spec=spec)
    assert rendered["nodes"][3]["data"]["config"]["max_steps"] == 3
    assert rendered["nodes"][2]["data"]["config"]["save_steps"] == 3
    assert release.compute_content_sha256() == release.content_sha256
    engine = scheduler()
    stage = _stage_for_node(engine, project, run.run_id, "train")
    save_checkpoint(
        case,
        3,
        context=case.context.model_copy(
            update={"graph_run_id": run.run_id, "training_strategy": "quick"}
        ),
        upstream=RuntimeUpstreamTask(
            node=case.train,
            inputs=spec.inputs,
            stage_run_id=stage.run_id,
            task_run=stage.task_runs[-1],
            training_plan=plan,
        ),
    )
    poll.return_value = TrainTaskState(status="succeeded", message="done")
    run = engine.advance(project=project, published=release, run_id=run.run_id)
    assert run.status == "succeeded", run.failure
    assert run.training_plans == {"train": plan}
    assert run.promotion_result["reason"] == "quick_acceptance"
    assert run.outcome == "baseline_retained"
    if debug:
        with pytest.raises(FileNotFoundError):
            PublicationStore(case.root).load_active(project.project.project_id)
    case.client.evaluations.create_run.assert_called_once()
    submit.assert_called_once()
    storage.read.assert_called_once_with("/data/filtered.jsonl")


def test_native_checkpoint_scheduler_overlaps_and_recovers_real_eval_engine(
    checkpoint_evaluator,
):
    case = checkpoint_evaluator
    project, release = _publish_checkpoint_graph(case)
    train = _ExternalExecutor()

    def scheduler():
        return RuntimeGraphScheduler(
            projects_root=case.root,
            executors={"train_runtime": train, "evaluator_runtime": case.executor},
        )

    engine = scheduler()
    run = engine.start(
        project=project, published=release, request_id="fanout", inputs={}
    )
    assert run.status == "waiting_external" and len(run.current_stage_ids) == 2
    case.client.evaluations.create_run.assert_not_called()
    stage = _stage_for_node(engine, project, run.run_id, "train")
    upstream = RuntimeUpstreamTask(
        node=case.train,
        inputs={},
        stage_run_id=stage.run_id,
        task_run=stage.task_runs[-1],
    )
    context = train.contexts[0]
    save_checkpoint(case, 10, context=context, upstream=upstream)
    run = engine.advance(project=project, published=release, run_id=run.run_id)
    assert run.status == "waiting_external" and train.status == "running"
    case.client.evaluations.create_run.assert_called_once()
    save_checkpoint(case, 20, context=context, upstream=upstream)
    engine = scheduler()
    run = engine.advance(project=project, published=release, run_id=run.run_id)
    assert run.status == "waiting_external"
    assert case.client.evaluations.create_run.call_count == 2
    train.status = "completed"
    run = engine.advance(project=project, published=release, run_id=run.run_id)
    assert run.status == "succeeded" and train.submit_count == 1
    stage = _stage_for_node(engine, project, run.run_id, "evaluator")
    report = engine.stage_run_store.load_artifact(
        project_id=project.project.project_id,
        artifact_id=stage.artifacts[0].artifact_id,
    ).content
    assert [row["step"] for row in report["checkpoint_reports"]] == [10, 20]
    assert all(row["status"] == "completed" for row in report["checkpoint_reports"])
    assert case.client.evaluations.create_run.call_count == 2


def test_native_pre2_background_credentials_resume_merge_then_submit_eval(
    checkpoint_evaluator, monkeypatch
):
    case = checkpoint_evaluator
    case.frozen = case.frozen.model_copy(update={"cluster": "cn-east-1#pre2"})
    config = case.context.node.config["evaluator_runtime"]
    config["native_evaluation"] = case.frozen.model_dump(mode="json")
    store = ProjectStore(case.root)
    project = store.load(case.context.project_id, owner_user_id="42")
    store.save(
        project.model_copy(
            update={
                "project": project.project.model_copy(
                    update={"cluster": "cn-east-1#pre2"}
                )
            }
        )
    )
    graph = case.train.config["train_runtime"]["workflow"]
    graph["nodes"][0]["data"]["config"]["lora_config"] = {"r": 8}
    graph["nodes"].append(
        {
            "id": "base",
            "data": {
                "nodeType": "ModelConfigBuilderNode",
                "config": {"model_path": "/workspace/base"},
            },
        }
    )
    graph["edges"].append(
        {"source": "base", "target": "trainer", "targetHandle": "model_config"}
    )
    save_checkpoint(case, 10)
    _, producer, training_run = checkpoint_training_spec(
        projects_root=str(case.root), context=case.context, upstream=case.upstream
    )
    checkpoint = producer.directory + "/checkpoint-10"
    path = to_storage_api_path(checkpoint)
    del case.files[path + "/config.json"]
    del case.files[path + "/model.safetensors"]
    case.files[path + "/adapter_config.json"] = b"{}"
    case.files[path + "/adapter_model.safetensors"] = b"adapter"
    key = hashlib.sha256(
        f"cn-east-1#pre2:{training_run}:{checkpoint}".encode()
    ).hexdigest()
    receipt_path = (
        case.executor._directory(case.context, case.task)
        / "model-preparation"
        / f"{key}.json"
    )
    receipt_path.parent.mkdir(parents=True)
    native_runtime.write_receipt(receipt_path, {"task_id": "existing-merge"})
    merged = checkpoint + f"/merged-model-{key[:12]}"
    case.files[to_storage_api_path(merged) + "/config.json"] = b"{}"
    case.client.studio.get_task.return_value = SimpleNamespace(status="Succeeded")
    case.client.studio.get_node_output.return_value = {
        "exit_code": "0",
        "parameters": [{"name": "merged_model_path", "value": merged}],
    }
    credentials = Mock(spec=RuntimeCredentialStore)
    credentials.load.return_value = "synthetic-pre2-owner-key"
    case.executor.credential_store = credentials
    assert case.executor.request_context is None
    monkeypatch.setattr(
        native_runtime.PlatformEvaluatorRuntimeExecutor, "_client", _BACKGROUND_CLIENT
    )
    client_type = Mock(return_value=case.client)
    monkeypatch.setattr(
        pyromind_api_client, "_load_pyromind_api_client_type", lambda: client_type
    )
    task = submitted(case)
    case.client.evaluations.create_run.assert_not_called()
    case.files[to_storage_api_path(merged) + "/model.safetensors"] = b"weights"
    training_complete(case)
    result = case.executor.poll(case.context, task)
    assert result.status == "completed"
    assert result.artifacts[0].payload.content["model_uri"] == merged
    assert json.loads(receipt_path.read_text())["ready"]
    case.client.studio.create.assert_not_called()
    case.client.evaluations.create_run.assert_called_once()
    credentials.load.assert_called_with("42", "cn-east-1#pre2")
    assert client_type.call_count == 2
    for call in client_type.call_args_list:
        assert call.kwargs["cluster"] == "cn-east-1#pre2"
        assert call.kwargs["base_url"] == "https://pre2-api-portal.pyromind.ai/api/v1"
        assert call.kwargs["api_key"] == "synthetic-pre2-owner-key"
        assert call.kwargs["max_retries"] == 0
