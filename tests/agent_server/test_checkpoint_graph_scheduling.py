from typing import Literal
from uuid import uuid4

import pytest

from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_publication import PublicationStore, PublishedGraph
from pyromind_agent_server.echomind_runtime_contracts import (
    ContractProbeRuntimeExecutor,
    ExternalTaskIntent,
    StageCancellationResult,
    StagePollResult,
    StagePreparationResult,
    StageSubmissionResult,
)
from pyromind_agent_server.echomind_runtime_scheduler import RuntimeGraphScheduler

from .test_echomind_runtime_scheduler import (
    _published_project,
    _run_inputs,
    _stage_for_node,
)


class _ExternalExecutor(ContractProbeRuntimeExecutor):
    def __init__(self):
        self.status: Literal["running", "completed", "failed"] = "running"
        self.submit_count = 0
        self.cancel_count = 0
        self.poll_count = 0
        self.contexts = []
        self.unconfirmed = False
        self.cancel_confirmed = True
        self.cancel_artifacts = False

    def prepare(self, context):
        self.contexts.append(context)
        return StagePreparationResult(
            status="waiting_external",
            message="Prepared",
            external_task=ExternalTaskIntent(provider=f"test.{context.node.type}"),
        )

    def submit(self, context, task_run):
        self.submit_count += 1
        if self.unconfirmed:
            raise RuntimeError("Submission is unconfirmed")
        return StageSubmissionResult(
            status="submitted",
            message="Submitted",
            provider_run_id=f"{context.node.id}-{task_run.task_run_id}",
        )

    def poll(self, context, task_run):
        self.contexts.append(context)
        self.poll_count += 1
        artifacts = (
            super().prepare(context).artifacts
            if self.status == "completed"
            or (self.status == "failed" and context.node.type == "evaluator")
            else []
        )
        return StagePollResult(
            status=self.status, message=self.status, artifacts=artifacts
        )

    def cancel(self, context, task_run):
        self.contexts.append(context)
        self.cancel_count += 1
        return StageCancellationResult(
            status="canceled" if self.cancel_confirmed else "failed",
            message="Canceled" if self.cancel_confirmed else "Cancellation unconfirmed",
            artifacts=super().prepare(context).artifacts
            if self.cancel_artifacts
            else [],
        )


@pytest.fixture
def streaming_graph(tmp_path):
    def create(*, mode="all_saved", enabled=True, unconfirmed=False):
        root = tmp_path / "projects"
        project, original = _published_project(root)
        nodes = [
            node.model_copy(
                update={
                    "executor": f"{node.type}_runtime",
                    "config": {"train_runtime": {"checkpoint_evaluation": enabled}}
                    if node.type == "train"
                    else {
                        "evaluator_runtime": {
                            "provider": "pyromind.platform.evaluation",
                            "checkpoint_mode": mode,
                        }
                    },
                }
            )
            if node.type in {"train", "evaluator"}
            else node
            for node in original.nodes
        ]
        published = PublishedGraph.build(
            release_id=str(uuid4()),
            project_id=original.project_id,
            source_graph_id=original.source_graph_id,
            source_graph_digest=original.source_graph_digest,
            runtime_requirements=original.runtime_requirements,
            promotion_policy=original.promotion_policy,
            nodes=nodes,
            edges=original.edges,
            published_by="42",
        )
        project = project.model_copy(
            update={
                "project": project.project.model_copy(
                    update={"active_release_id": published.release_id}
                ),
                "graph": project.graph.model_copy(update={"nodes": nodes}),
            }
        )
        ProjectStore(root).save(project)
        PublicationStore(root).activate(published)
        train, evaluation = _ExternalExecutor(), _ExternalExecutor()
        train.unconfirmed = unconfirmed
        scheduler = RuntimeGraphScheduler(
            projects_root=root,
            executors={"train_runtime": train, "evaluator_runtime": evaluation},
        )
        return scheduler, project, published, train, evaluation

    return create


@pytest.mark.parametrize("first_completed", ["train", "evaluator"])
def test_checkpoint_eval_starts_during_train_and_recovers_once(
    streaming_graph, first_completed
):
    scheduler, project, published, train, evaluation = streaming_graph()
    run = scheduler.start(
        project=project,
        published=published,
        request_id="checkpoint-round",
        inputs=_run_inputs("batch"),
    )
    assert run.status == "waiting_external" and len(run.current_stage_ids) == 2
    assert train.submit_count == evaluation.submit_count == 1
    context = evaluation.contexts[0]
    upstream = context.upstream_tasks["candidate_model"]
    assert upstream.node.id == "train" and upstream.inputs["base_model"]
    assert upstream.task_run.provider_run_id
    assert upstream.stage_run_id == upstream.task_run.stage_run_id
    assert "candidate_model" not in context.inputs
    assert context.inputs["validation_dataset"]
    scheduler = RuntimeGraphScheduler(
        projects_root=scheduler.projects_root,
        executors={"train_runtime": train, "evaluator_runtime": evaluation},
    )
    run = scheduler.advance(project=project, published=published, run_id=run.run_id)
    resumed = scheduler.callback_by_provider_task(
        provider_run_id=upstream.task_run.provider_run_id,
        status="Running",
        conversation_id=project.project.conversation_id,
        task_kind="echomind_train",
    )
    assert resumed is not None
    run = resumed
    assert train.poll_count == evaluation.poll_count == 2
    assert train.submit_count == evaluation.submit_count == 1
    first, last = (
        (train, evaluation) if first_completed == "train" else (evaluation, train)
    )
    first.status = "completed"
    run = scheduler.advance(project=project, published=published, run_id=run.run_id)
    assert run.status == "waiting_external" and len(run.current_stage_ids) == 1
    if first_completed == "train":
        assert (
            evaluation.contexts[-1].upstream_tasks["candidate_model"].task_run.status
            == "succeeded"
        )
        assert "candidate_model" in evaluation.contexts[-1].inputs
    last.status = "completed"
    run = scheduler.advance(project=project, published=published, run_id=run.run_id)
    assert run.status == "succeeded" and not run.current_stage_ids
    assert run.promotion_result["decision"] == "awaiting_user_selection"
    assert "candidate_id" not in run.promotion_result
    assert train.submit_count == evaluation.submit_count == 1


@pytest.mark.parametrize(
    "options", [{"mode": "selected"}, {"enabled": False}, {"unconfirmed": True}]
)
def test_early_eval_requires_explicit_mode_and_confirmed_train(
    streaming_graph, options
):
    scheduler, project, published, train, evaluation = streaming_graph(**options)
    run = scheduler.start(
        project=project,
        published=published,
        request_id="ordinary-round",
        inputs=_run_inputs("batch"),
    )
    assert run.status == "waiting_external" and len(run.current_stage_ids) == 1
    assert train.submit_count == 1 and evaluation.submit_count == 0


def test_pause_resume_and_cancel_keep_both_external_tasks(streaming_graph):
    scheduler, project, published, train, evaluation = streaming_graph()
    evaluation.cancel_artifacts = True
    run = scheduler.start(
        project=project,
        published=published,
        request_id="pause",
        inputs=_run_inputs("b"),
    )
    paused = scheduler.pause(project=project, run_id=run.run_id)
    assert paused.status == "paused"
    resumed = scheduler.resume(project=project, published=published, run_id=run.run_id)
    assert len(resumed.current_stage_ids) == 2
    assert train.submit_count == evaluation.submit_count == 1
    canceled = scheduler.cancel(project=project, run_id=run.run_id)
    assert canceled.status == "canceled"
    assert train.cancel_count == evaluation.cancel_count == 1
    assert _stage_for_node(scheduler, project, run.run_id, "evaluator").output_refs
    assert all(
        task.status == "canceled"
        for stage in scheduler.stage_run_store.list_for_graph_run(
            project_id=run.project_id, graph_run_id=run.run_id
        )
        for task in stage.task_runs
    )


@pytest.mark.parametrize("confirmed", [True, False])
def test_failed_train_stops_eval_without_faking_uncertain_cancel(
    streaming_graph, confirmed
):
    scheduler, project, published, train, evaluation = streaming_graph()
    run = scheduler.start(
        project=project,
        published=published,
        request_id="failure",
        inputs=_run_inputs("b"),
    )
    train.status = "failed"
    evaluation.cancel_confirmed = confirmed
    evaluation.cancel_artifacts = True
    failed = scheduler.advance(project=project, published=published, run_id=run.run_id)
    assert failed.status == "paused" and evaluation.cancel_count == 1
    stage = _stage_for_node(scheduler, project, run.run_id, "evaluator")
    assert stage.status == ("canceled" if confirmed else "waiting_external")
    assert stage.task_runs[-1].status == ("canceled" if confirmed else "submitted")
    assert stage.artifacts and stage.output_refs
    if not confirmed:
        assert failed.failure and "cancellation unconfirmed" in failed.failure.message
        assert stage.run_id in failed.current_stage_ids
        resumed = scheduler.resume(
            project=project, published=published, run_id=run.run_id
        )
        assert resumed.status == "paused" and evaluation.cancel_count == 2
        assert evaluation.poll_count == 0 and evaluation.submit_count == 1
        retried = scheduler.retry(
            project=project, published=published, run_id=run.run_id
        )
        assert retried.status == "paused" and evaluation.cancel_count == 3
        assert train.submit_count == evaluation.submit_count == 1
        evaluation.cancel_confirmed = True
        resumed = scheduler.resume(
            project=project, published=published, run_id=run.run_id
        )
        assert resumed.status == "paused" and evaluation.cancel_count == 4
        assert evaluation.poll_count == 0 and evaluation.submit_count == 1
        assert (
            _stage_for_node(scheduler, project, run.run_id, "evaluator").status
            == "canceled"
        )


def test_failed_eval_keeps_partial_report_and_retry_does_not_retrain(streaming_graph):
    scheduler, project, published, train, evaluation = streaming_graph()
    run = scheduler.start(
        project=project,
        published=published,
        request_id="retry",
        inputs=_run_inputs("b"),
    )
    train.status, evaluation.status = "completed", "failed"
    failed = scheduler.advance(project=project, published=published, run_id=run.run_id)
    assert failed.status == "paused"
    stage = _stage_for_node(scheduler, project, run.run_id, "evaluator")
    assert stage.status == "failed" and stage.artifacts and stage.output_refs
    assert stage.output_refs[0].metadata["port"] == "eval_report"
    evaluation.status = "completed"
    retried = scheduler.retry(project=project, published=published, run_id=run.run_id)
    assert retried.status == "waiting_external"
    completed = scheduler.advance(
        project=project, published=published, run_id=run.run_id
    )
    assert completed.status == "succeeded"
    assert train.submit_count == 1 and evaluation.submit_count == 2


@pytest.mark.parametrize("eval_completed", [True, False])
def test_train_retry_rebuilds_only_its_checkpoint_eval(streaming_graph, eval_completed):
    scheduler, project, published, train, evaluation = streaming_graph()
    run = scheduler.start(
        project=project,
        published=published,
        request_id="train-retry",
        inputs=_run_inputs("b"),
    )
    original_eval = _stage_for_node(scheduler, project, run.run_id, "evaluator")
    original_train = _stage_for_node(scheduler, project, run.run_id, "train")
    if eval_completed:
        evaluation.status = "completed"
        scheduler.advance(project=project, published=published, run_id=run.run_id)
    train.status = "failed"
    failed = scheduler.advance(project=project, published=published, run_id=run.run_id)
    assert failed.status == "paused"
    train.status = evaluation.status = "running"
    retried = scheduler.retry(project=project, published=published, run_id=run.run_id)
    assert retried.status == "waiting_external" and len(retried.current_stage_ids) == 2
    assert train.submit_count == evaluation.submit_count == 2
    latest = evaluation.contexts[-1].upstream_tasks["candidate_model"]
    assert latest.stage_run_id != original_train.run_id
    assert latest.task_run.task_run_id != original_train.task_runs[0].task_run_id
    stages = scheduler.stage_run_store.list_for_graph_run(
        project_id=run.project_id, graph_run_id=run.run_id
    )
    assert len([stage for stage in stages if stage.node_id == "dataset"]) == 1
    old = next(stage for stage in stages if stage.run_id == original_eval.run_id)
    assert old.status == ("succeeded" if eval_completed else "canceled")
    assert old.task_runs[0].task_run_id == original_eval.task_runs[0].task_run_id
    assert max(stage.attempt for stage in stages if stage.node_id == "evaluator") == 2
