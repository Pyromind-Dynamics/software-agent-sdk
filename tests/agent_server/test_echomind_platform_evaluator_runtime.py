import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import pytest
from pyromind_sdk.client.base import PyroMindAPIError

from pyromind_agent_server import echomind_platform_evaluator_runtime as native_runtime
from pyromind_agent_server.echomind_graph_runs import TaskRun
from pyromind_agent_server.echomind_projects import (
    ProjectGraph,
    ProjectInfo,
    ProjectNode,
    ProjectNodeInput,
    ProjectNodeInputBinding,
    ProjectNodeOutput,
    ProjectRecord,
    ProjectStore,
)
from pyromind_agent_server.echomind_publication import (
    PromotionPolicy,
    PublicationStore,
    PublishedGraph,
    RuntimeRequirements,
)
from pyromind_agent_server.echomind_runtime_contracts import (
    RuntimeStageContext,
    RuntimeSubmissionNotAttemptedError,
)
from pyromind_agent_server.echomind_runtime_factory import (
    build_echomind_runtime_scheduler,
)
from pyromind_agent_server.echomind_runtime_scheduler import RuntimeGraphPoller
from pyromind_agent_server.echomind_storage import canonical_sha256
from pyromind_common.platform.evaluation_jobs import (
    digest,
    executable_evaluation_script,
)
from pyromind_runtime.domain.native_evaluation import FrozenNativeEvaluation
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
)


@pytest.fixture
def native_evaluator(tmp_path, monkeypatch):
    project_id = str(uuid4())
    conversation = uuid4().hex
    script = executable_evaluation_script(
        "config = echomind_read_runner_config('config.json')\n"
        "rows = echomind_load_samples(config['sample_data'])\n"
        "endpoint = echomind_openai_endpoint(config)\n",
        require_sample_loader=True,
    )
    frozen = FrozenNativeEvaluation.model_validate(
        {
            "owner_user_id": "42",
            "conversation_id": conversation,
            "project_id": project_id,
            "cluster": "cn-east-1",
            "plan_sequence": 1,
            "task_id": "evaluate",
            "training_task_id": "train",
            "training_attempt": 1,
            "config": {
                "training_run": f"{project_id}:train:1",
                "node_id": "eval",
                "recipe": "quality",
                "rubric": "Compare answers with the frozen ground truth.",
                "step": 10,
                "checkpoint": "/workspace/research/checkpoint-10",
                "model_path": "/workspace/research/merged-10",
                "gpu_product": "Test GPU",
                "sample_data": "/workspace/data/validation.jsonl",
            },
            "script_uri": "/workspace/frozen/score.py",
            "script_sha256": digest(script),
            "job_id": 4,
            "run_id": 5,
            "report_uri": "/workspace/evaluations/reports/run-5/report.html",
            "metrics_uri": "/workspace/evaluations/reports/run-5/metrics.json",
            "model_uri": "/workspace/research/merged-10",
        }
    )
    node = ProjectNode(
        id="evaluator",
        type="evaluator",
        title="Evaluate candidate",
        executor="evaluator_runtime",
        outputs={
            "eval_report": ProjectNodeOutput(
                artifact_type="evaluation.report",
                schema_ref="echomind://schemas/evaluation-report/v1",
            )
        },
        config={
            "evaluator_runtime": {
                "provider": native_runtime.PROVIDER,
                "native_evaluation": frozen.model_dump(mode="json"),
            }
        },
    )
    project = ProjectInfo(
        project=ProjectRecord(
            project_id=project_id,
            conversation_id=conversation,
            owner_user_id="42",
            cluster="cn-east-1",
            name="Native Eval",
            description="Frozen Evaluation job",
            skill="experiment-planning",
        ),
        graph=ProjectGraph(
            graph_id=str(uuid4()), project_id=project_id, nodes=[node], edges=[]
        ),
    )
    root = tmp_path / "projects"
    ProjectStore(root).save(project)
    context = RuntimeStageContext(
        project_id=project_id,
        release_id="release-1",
        graph_run_id=str(uuid4()),
        stage_run_id=str(uuid4()),
        node=node,
        inputs={
            "candidate_model": {"metadata": {"source_uri": "/workspace/candidate"}},
            "base_model": "/workspace/base",
        },
    )
    task = TaskRun(
        task_run_id=str(uuid4()),
        stage_run_id=context.stage_run_id,
        provider=native_runtime.PROVIDER,
        idempotency_key="candidate-eval-once",
        request_digest=canonical_sha256(node.model_dump(mode="json")),
    )
    files = {
        "/frozen/score.py": script.encode(),
        "/candidate/config.json": b"{}",
        "/candidate/model.safetensors": b"weights",
        "/data/validation.jsonl": b'{"id":"one","answer":"ok"}\n',
        "/evaluations/output/runs/18/.runner/result.json": (
            b'{"num_samples":1,"predictions_path":"predictions.jsonl"}'
        ),
        "/evaluations/output/runs/18/predictions.jsonl": b'{"id":"one"}\n',
        "/evaluations/output/runs/18/.runner/config.json": json.dumps(
            {"run_id": 18, "extra_params": {"model_path": "/workspace/candidate"}}
        ).encode(),
    }

    def read(path):
        if path not in files:
            raise EvaluationStorageMissingError(path)
        return files[path]

    storage = Mock(spec=EvaluationStorage)
    storage.read.side_effect = read
    storage.write.side_effect = files.__setitem__
    storage.list.side_effect = lambda prefix: {
        key.removeprefix(prefix + "/").split("/", 1)[0]
        for key in files
        if key.startswith(prefix + "/")
    }
    client = MagicMock()
    client.__enter__.return_value = client
    client.get_gpu_info.return_value = [SimpleNamespace(display_name="Test GPU")]
    client.evaluations.create_job.return_value = {"id": 17}
    client.evaluations.create_run.return_value = {"id": 18, "task_id": "2088"}
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.return_value = {
        "atifs": [{"atif": {"steps": [], "extra": {"eval": {"score": 1}}}}]
    }
    monkeypatch.setattr(
        native_runtime, "build_bound_evaluation_storage", lambda **_: storage
    )
    monkeypatch.setattr(
        native_runtime.PlatformEvaluatorRuntimeExecutor, "_client", lambda *_: client
    )
    executor = native_runtime.PlatformEvaluatorRuntimeExecutor(projects_root=root)
    return SimpleNamespace(
        executor=executor,
        context=context,
        task=task,
        client=client,
        files=files,
        frozen=frozen,
        root=root,
    )


@pytest.mark.parametrize("compact_project", [False, True])
def test_native_evaluation_uses_frozen_script_and_real_platform_report(
    native_evaluator, compact_project
):
    case = native_evaluator
    if compact_project:
        frozen = case.frozen.model_dump(mode="json")
        frozen["project_id"] = frozen["project_id"].replace("-", "")
        frozen["config"]["training_run"] = f"{frozen['project_id']}:train:1"
        case.context = case.context.model_copy(
            update={
                "node": case.context.node.model_copy(
                    update={
                        "config": {
                            "evaluator_runtime": {
                                "provider": native_runtime.PROVIDER,
                                "native_evaluation": frozen,
                            }
                        }
                    }
                )
            }
        )
    assert case.executor.prepare(case.context).status == "waiting_external"
    submitted = case.executor.submit(case.context, case.task)
    assert submitted.provider_run_id.startswith("native-evaluation:")
    resumed = case.task.model_copy(
        update={"provider_run_id": submitted.provider_run_id}
    )
    restarted = native_runtime.PlatformEvaluatorRuntimeExecutor(projects_root=case.root)
    repeated = restarted.submit(case.context, resumed)
    assert repeated.provider_run_id == submitted.provider_run_id
    case.client.evaluations.create_job.assert_called_once()
    case.client.evaluations.create_run.assert_called_once()
    job = case.client.evaluations.create_job.call_args.args[0]
    assert digest(job["script_content"]) == case.frozen.script_sha256
    assert job["sample_data"] == case.frozen.config.sample_data
    assert job["extra_params"]["model_path"] == "/workspace/candidate"
    completed = restarted.poll(case.context, resumed)
    assert completed.status == "completed"
    report = completed.artifacts[0].payload.content
    assert report["uri"] == "/workspace/evaluations/reports/run-18/report.html"
    assert report["metrics_uri"] == "/workspace/evaluations/reports/run-18/metrics.json"
    assert report["platform_receipt"]["run_id"] == 18
    assert report["platform_receipt"]["task_id"] == "2088"
    assert report["model_uri"] == "/workspace/candidate"
    assert "/evaluations/reports/run-18/report.html" in case.files


def test_native_evaluation_failure_has_no_report_artifact(native_evaluator):
    case = native_evaluator
    submitted = case.executor.submit(case.context, case.task)
    case.client.evaluations.get_run.return_value = {
        "task_status": "Failed",
        "live": False,
        "error_message": "Scoring failed",
    }
    failed = case.executor.poll(
        case.context,
        case.task.model_copy(update={"provider_run_id": submitted.provider_run_id}),
    )
    assert failed.status == "failed" and not failed.artifacts
    assert failed.message == "Scoring failed"


def test_native_script_hash_rejects_changes_before_platform_submission(
    native_evaluator,
):
    case = native_evaluator
    case.files["/frozen/score.py"] = b"print('modified')"
    assert case.executor.prepare(case.context).status == "failed"
    with pytest.raises(RuntimeSubmissionNotAttemptedError, match="script hash changed"):
        case.executor.submit(case.context, case.task)
    case.client.evaluations.create_job.assert_not_called()


def test_native_candidate_requires_weights_before_evaluation(native_evaluator):
    case = native_evaluator
    del case.files["/candidate/model.safetensors"]
    with pytest.raises(
        RuntimeSubmissionNotAttemptedError, match="complete model weights"
    ):
        case.executor.submit(case.context, case.task)
    case.client.evaluations.create_job.assert_not_called()


def test_native_uncertain_run_reconciles_without_another_post(native_evaluator):
    case = native_evaluator
    case.client.evaluations.create_run.side_effect = PyroMindAPIError(
        "Run response unavailable", status_code=502
    )
    case.client.evaluations.list_runs.return_value = {"items": []}
    submitted = case.executor.submit(case.context, case.task)
    resumed = case.task.model_copy(
        update={"provider_run_id": submitted.provider_run_id}
    )
    assert case.executor.poll(case.context, resumed).status == "running"
    assert case.executor.submit(case.context, resumed) == submitted
    case.client.evaluations.create_run.assert_called_once()


def test_native_lora_prepares_model_before_evaluation(native_evaluator, monkeypatch):
    case = native_evaluator
    del case.files["/candidate/config.json"]
    case.files["/candidate/adapter_config.json"] = b"{}"
    merged = "/workspace/candidate/merged"
    merge = Mock(side_effect=[None, merged])
    monkeypatch.setattr(native_runtime, "prepare_checkpoint_adapter", merge)
    submitted = case.executor.submit(case.context, case.task)
    case.client.evaluations.create_job.assert_not_called()
    resumed = case.task.model_copy(
        update={"provider_run_id": submitted.provider_run_id}
    )
    case.client.evaluations.get_run.return_value = {
        "task_status": "Running",
        "live": True,
    }
    assert case.executor.poll(case.context, resumed).status == "running"
    job = case.client.evaluations.create_job.call_args.args[0]
    assert job["extra_params"]["model_path"] == merged
    producer = merge.call_args.args[4]
    assert producer.base_model == "/workspace/base"
    assert merge.call_args.kwargs["checkpoint"] == "/workspace/candidate"
    case.executor.poll(case.context, resumed)
    assert merge.call_count == 2
    case.client.evaluations.create_run.assert_called_once()


def test_native_evaluation_stops_the_real_run(native_evaluator):
    case = native_evaluator
    submitted = case.executor.submit(case.context, case.task)
    result = case.executor.cancel(
        case.context,
        case.task.model_copy(update={"provider_run_id": submitted.provider_run_id}),
    )
    assert result.status == "canceled"
    case.client.evaluations.stop_run.assert_called_once_with(18)


def test_native_lora_merge_failure_finishes_the_operation(
    native_evaluator, monkeypatch
):
    case = native_evaluator
    del case.files["/candidate/config.json"]
    case.files["/candidate/adapter_config.json"] = b"{}"
    monkeypatch.setattr(
        native_runtime,
        "prepare_checkpoint_adapter",
        Mock(side_effect=[None, native_runtime.CheckpointMergeFailed("Merge failed")]),
    )
    submitted = case.executor.submit(case.context, case.task)
    result = case.executor.poll(
        case.context,
        case.task.model_copy(update={"provider_run_id": submitted.provider_run_id}),
    )
    assert result.status == "failed" and result.failure_category == "external"
    case.client.evaluations.create_run.assert_not_called()


async def test_native_graph_recovers_through_background_poller(
    native_evaluator, monkeypatch
):
    case = native_evaluator
    store = ProjectStore(case.root)
    project = store.load(case.context.project_id, owner_user_id="42")
    node = case.context.node.model_copy(
        update={
            "inputs": {
                name: ProjectNodeInput(
                    artifact_type="model.checkpoint",
                    schema_ref="echomind://schemas/model/v1",
                    binding=ProjectNodeInputBinding(kind="literal", value=path),
                )
                for name, path in {
                    "candidate_model": "/workspace/candidate",
                    "base_model": "/workspace/base",
                }.items()
            }
        }
    )
    release = PublishedGraph.build(
        release_id=str(uuid4()),
        project_id=project.project.project_id,
        source_graph_id=project.graph.graph_id,
        source_graph_digest=canonical_sha256(project.graph.model_dump(mode="json")),
        runtime_requirements=RuntimeRequirements(),
        promotion_policy=PromotionPolicy(metric="accuracy"),
        publication_mode="production",
        nodes=[node],
        edges=[],
        published_by="42",
    )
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
                    update={"lifecycle": "frozen", "nodes": [node]}
                ),
            }
        )
    )
    PublicationStore(case.root).activate(release)
    scheduler = build_echomind_runtime_scheduler(projects_root=case.root)
    running = scheduler.start(
        project=project, published=release, request_id="round-1", inputs={}
    )
    assert running.status == "waiting_external"
    recovered = asyncio.Event()
    loop = asyncio.get_running_loop()
    recover_all = scheduler.recover_all

    def recover():
        result = recover_all()
        loop.call_soon_threadsafe(recovered.set)
        return result

    monkeypatch.setattr(scheduler, "recover_all", recover)
    poller = RuntimeGraphPoller(scheduler)
    await poller.start()
    try:
        await asyncio.wait_for(recovered.wait(), timeout=5)
    finally:
        await poller.stop()
    completed = scheduler.graph_run_store.load(
        project_id=project.project.project_id, run_id=running.run_id
    )
    assert completed.status == "succeeded"
    case.client.evaluations.create_run.assert_called_once()
