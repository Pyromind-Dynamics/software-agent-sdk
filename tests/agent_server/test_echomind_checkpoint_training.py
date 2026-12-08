from uuid import uuid4

import pytest

from pyromind_agent_server.echomind_runtime_contracts import RuntimeUpstreamTask
from pyromind_agent_server.echomind_train_runtime import (
    TrainRuntimeExecutor,
    checkpoint_training_spec,
    prepare_workflow_for_submission,
)

from .test_echomind_train_runtime import _FakeBackend, _train_fixture


def checkpoint_context(tmp_path):
    project, context, task = _train_fixture(tmp_path)
    graph = {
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
                    "config": {"save_total_limit": 2, "save_steps": 10},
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
    }
    node = context.node.model_copy(
        update={
            "config": {
                "train_runtime": {
                    "workflow": graph,
                    "output_uri": "/workspace/runs/{graph_run_id}/model",
                    "artifact_uri": "{output_uri}/final_model",
                    "output_node_id": "trainer",
                    "checkpoint_evaluation": True,
                }
            }
        }
    )
    return context.model_copy(update={"node": node}), task


def test_checkpoint_watch_and_submission_share_scope_and_checkpoint_retention(tmp_path):
    context, task = checkpoint_context(tmp_path)
    executor = TrainRuntimeExecutor(projects_root=str(tmp_path), backend=_FakeBackend())
    submitted = executor._workflow_spec(context=context, task_run=task)
    assert submitted.workflow is not None
    rendered = prepare_workflow_for_submission(submitted.workflow, spec=submitted)
    upstream = RuntimeUpstreamTask(
        node=context.node,
        inputs=context.inputs,
        stage_run_id=context.stage_run_id,
        task_run=task,
    )
    watched, producer, identity = checkpoint_training_spec(
        projects_root=str(tmp_path), context=context, upstream=upstream
    )
    assert producer.directory == submitted.output_uri == watched.output_uri
    assert rendered["nodes"][0]["data"]["config"]["output_path"] == (producer.directory)
    assert rendered["nodes"][1]["data"]["config"] == {
        "save_total_limit": 0,
        "save_steps": 10,
    }
    assert submitted.artifact_uri == f"{producer.directory}/final_model"
    assert context.graph_run_id in producer.directory
    assert context.stage_run_id in producer.directory
    assert identity == f"graph:{context.graph_run_id}:{task.task_run_id}"
    assert (
        context.node.config["train_runtime"]["workflow"]["nodes"][1]["data"]["config"][
            "save_total_limit"
        ]
        == 2
    )


def test_train_retry_has_its_own_checkpoint_directory(tmp_path):
    context, task = checkpoint_context(tmp_path)
    directories = []
    identities = []
    for stage in (context.stage_run_id, str(uuid4())):
        retry = task.model_copy(
            update={"stage_run_id": stage, "task_run_id": str(uuid4())}
        )
        _, producer, identity = checkpoint_training_spec(
            projects_root=str(tmp_path),
            context=context,
            upstream=RuntimeUpstreamTask(
                node=context.node,
                inputs=context.inputs,
                stage_run_id=stage,
                task_run=retry,
            ),
        )
        directories.append(producer.directory)
        identities.append(identity)
    assert directories[0] != directories[1]
    assert identities[0] != identities[1]


def test_checkpoint_train_requires_retention_builder(tmp_path):
    context, task = checkpoint_context(tmp_path)
    config = context.node.config["train_runtime"]
    config["workflow"]["edges"] = []
    executor = TrainRuntimeExecutor(projects_root=str(tmp_path), backend=_FakeBackend())
    with pytest.raises(ValueError, match="TrainingConfigBuilderNode"):
        executor._workflow_spec(context=context, task_run=task)


def test_checkpoint_train_rejects_unfrozen_source_before_platform_submission(tmp_path):
    context, _ = checkpoint_context(tmp_path)
    config = context.node.config["train_runtime"]
    config.pop("workflow")
    config["workflow_path"] = "/workspace/mutable-training.py"
    backend = _FakeBackend()
    prepared = TrainRuntimeExecutor(
        projects_root=str(tmp_path), backend=backend
    ).prepare(context)
    assert prepared.status == "failed"
    assert prepared.error is not None
    assert "frozen inline Train graph" in prepared.error
    assert backend.submitted_spec is None
