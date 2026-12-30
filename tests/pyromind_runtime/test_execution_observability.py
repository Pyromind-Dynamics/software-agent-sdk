from __future__ import annotations

import asyncio
import json
from datetime import UTC
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pyromind_agent_server.observability import LangfuseExecutionObserver
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.echomind_observability import (
    report_stage_kind,
    user_turn_label,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import UserMessageCommand
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.ports.harness import SessionSpec

from .fake_adapter import FakeAdapter


@pytest.mark.parametrize(
    ("profile_id", "expected_name", "stage"),
    [
        (None, "Business user turn", None),
        ("echomind", "Preparation · Initial Request", "preparation"),
        ("echomind-chat", "Chat · User Message", "chat"),
    ],
)
async def test_product_traces_follow_commands_and_completion(
    tmp_path: Path, monkeypatch, profile_id, expected_name, stage
) -> None:
    monkeypatch.setenv("PYROMIND_OBSERVABILITY_RUN_KIND", "scripted_test")
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    observer = LangfuseExecutionObserver(provider)
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter, observer=observer)
    context = RequestContext(user_id="owner", profile_id=profile_id)
    try:
        for conversation_id in ("first", "second"):
            await runtime.create_conversation(
                SessionSpec(
                    conversation_id=conversation_id,
                    workspace_root=str(tmp_path / conversation_id),
                    user_id="owner",
                    profile_id=profile_id,
                ),
                context,
            )
            for index in range(2):
                run_id = f"run-{index}"
                await runtime.submit_command(
                    conversation_id,
                    UserMessageCommand(
                        command_id=run_id, content=(TextContent(text="hello"),)
                    ),
                    context,
                )
                if profile_id == "echomind-chat":
                    async with asyncio.timeout(4):
                        while not any(
                            cid == conversation_id and sent.command_id == run_id
                            for cid, sent, _ in adapter.sent
                        ):
                            await asyncio.sleep(0.01)
                    adapter.emit(
                        conversation_id,
                        "message.completed",
                        {"role": "user", "message_id": run_id, "command_id": run_id},
                        event_id=f"user-{run_id}",
                        run_id=run_id,
                    )
                trace = adapter.sent[-1][2].execution_trace
                assert trace is not None
                assert trace.stage_kind == stage
                adapter.emit(
                    conversation_id,
                    "run.finished",
                    (
                        {"outcome": {"status": "completed"}}
                        if index == 0
                        else {"status": "idle"}
                    ),
                    run_id=run_id,
                )
        for _ in range(20):
            if len(exporter.get_finished_spans()) == 4:
                break
            await asyncio.sleep(0.01)
        spans = exporter.get_finished_spans()
        assert len(spans) == 4
        assert len({span.context.trace_id for span in spans if span.context}) == 4
        assert sorted(
            json.loads(str(span.attributes["langfuse.observation.output"]))["status"]
            for span in spans
            if span.attributes
        ) == ["completed", "completed", "idle", "idle"]
        assert context.execution_trace is None
        assert spans[0].name == expected_name
        for span in spans:
            assert span.attributes
            assert span.attributes["langfuse.trace.name"] == span.name
            assert (
                span.attributes["session.id"] == span.attributes["langfuse.session.id"]
            )
            assert span.attributes.get("langfuse.trace.metadata.stage_kind") == stage
            assert (
                span.attributes.get("langfuse.observation.metadata.stage_kind") == stage
            )
            assert "hello" not in span.name
            if profile_id:
                info = json.loads(str(span.attributes["langfuse.observation.input"]))
                assert info["content_blocks"] == 1
                assert info["message_characters"] == 5
                assert "hello" not in str(info)
            assert (
                span.attributes["langfuse.observation.metadata.run_kind"]
                == "scripted_test"
            )
            assert span.attributes["langfuse.trace.tags"] == ("scripted-test",)
            output = json.loads(str(span.attributes["langfuse.observation.output"]))
            assert output["execution_status"] == "completed"
            assert output["business_result"] == "not_evaluated_by_observer"
    finally:
        await runtime.close()


def test_user_and_report_labels_follow_verified_stage_not_titles_or_old_attempts():
    run = ExperimentExecutionView(
        run_id="current",
        project_id="p",
        plan_sequence=2,
        plan_attempt=2,
        stage_snapshot={"kind": "eval"},
        task_id="task",
        task_name="private train title",
        role_id="main",
        state="waiting_platform",
        report_state="not_started",
    )
    earlier = run.model_copy(
        update={
            "stage_snapshot": {"kind": "train"},
            "plan_attempt": 1,
            "report_state": "ready",
            "artifacts": ({"artifact_id": "old-report"},),
        }
    )
    old = earlier.model_copy(update={"task_id": "old", "plan_sequence": 1})
    snapshot = ConversationSnapshot(
        capabilities=HarnessCapabilities(),
        conversation_id="c",
        experiment_executions=(run, earlier, old),
    )
    command = UserMessageCommand(
        command_id="secret", content=(TextContent(text="train"),), immediate=True
    )
    context = RequestContext(user_id="owner", profile_id="echomind")
    assert user_turn_label(snapshot, command, context) == (
        "Eval · Live Guidance",
        "eval",
    )
    assert report_stage_kind(snapshot, "old-report") == "train"
    assert report_stage_kind(snapshot, "unregistered") is None
    overlap = snapshot.model_copy(
        update={
            "experiment_executions": (
                run,
                earlier.model_copy(update={"task_id": "train"}),
            )
        }
    )
    assert user_turn_label(overlap, command, context)[1] == "project"
    recheck = command.model_copy(update={"train_recheck_run_id": "private"})
    assert user_turn_label(overlap, recheck, context) == (
        "Train · Submission Review",
        "train",
    )


def test_named_activities_use_bound_stage_and_never_export_raw_platform_data():
    from pyromind_runtime.application.echomind_observability import observe_workflow
    from pyromind_runtime.domain.events import ProductEvent

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    observer = LangfuseExecutionObserver(provider)
    run = ExperimentExecutionView(
        run_id="current",
        project_id="p",
        plan_sequence=2,
        plan_attempt=2,
        stage_id="training",
        stage_snapshot={"kind": "train"},
        task_id="t",
        task_name="secret title",
        role_id="main",
        state="succeeded",
        report_state="ready",
        platform_task_id="31",
    )
    snapshot = ConversationSnapshot(
        conversation_id="c",
        capabilities=HarnessCapabilities(),
        experiment_executions=(run,),
    )
    task: JsonObject = dict(
        task_id="31",
        kind="workflow_run",
        status="succeeded",
        submitted_at="2026-01-01T01:00:00Z",
        updated_at="2026-01-01T01:03:02Z",
        error_summary="secret key",
        correlation={"signature": "secret"},
    )
    for event in [
        ProductEvent(
            conversation_id="c",
            type="external_task.submitted",
            payload={**task, "status": "pending"},
        ),
        ProductEvent(conversation_id="c", type="external_task.completed", payload=task),
        ProductEvent(
            conversation_id="c",
            type="experiment_execution.changed",
            payload={"execution": run.model_dump(mode="json")},
        ),
        ProductEvent(
            conversation_id="c",
            type="external_task.completed",
            payload={**task, "task_id": "98", "status": "failed"},
        ),
    ]:
        observe_workflow(observer, "c", event=event, snapshot=snapshot)
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == [
        "Train · Register Platform Task",
        "Train · Platform Execution",
        "Train · Register Task Results",
        "Train · Training Workflow",
        "Init · Platform Execution",
        "Init · Baseline Evaluation",
    ]
    train = spans[3]
    assert train.parent is None
    assert all(s.parent == train.context for s in spans[:3])
    assert spans[-2].parent == spans[-1].context
    assert spans[-1].context != train.context
    for s in spans:
        fields = s.attributes or {}
        assert fields["session.id"] == "c"
        assert "secret" not in str(fields)
        for key in ("input", "output"):
            assert json.loads(str(fields[f"langfuse.observation.{key}"]))
            if s.parent:
                assert f"langfuse.trace.{key}" not in fields
            else:
                assert (
                    fields[f"langfuse.observation.{key}"]
                    == fields[f"langfuse.trace.{key}"]
                )
    assert (
        json.loads(str((spans[1].attributes or {})["langfuse.observation.output"]))[
            "elapsed_ms"
        ]
        == 182000
    )
    assert (spans[-1].attributes or {})["langfuse.observation.level"] == "ERROR"
    model = "/workspace/secret"
    evaluation = run.model_copy(
        update={
            "stage_snapshot": {"kind": "eval"},
            "stage_id": "selection",
            "report_evidence_key": "secret",
            "artifacts": ({"artifact_id": "v10"},),
            "delivery_outputs": {"winner": model},
            "metrics": {
                "checkpoint_comparison": {"selected_step": 396, "selected_model": model}
            },
        }
    )
    observe_workflow(
        observer,
        "c",
        event=ProductEvent(
            conversation_id="c",
            type="experiment_execution.changed",
            payload={"execution": evaluation.model_dump(mode="json")},
        ),
        snapshot=snapshot,
    )
    child, span = exporter.get_finished_spans()[-2:]
    assert child.name == "Eval · Register Task Results"
    assert child.parent == span.context
    assert span.name == "Eval · Evaluation Workflow"
    assert "secret" not in str(span.attributes)
    result = json.loads(str((span.attributes or {})["langfuse.trace.output"]))
    assert result["selected_step"] == 396
    assert result["has_selected_model"] is True
    observer.close()


def test_tool_milestones_pair_committed_attempts_without_copying_arguments():
    from datetime import datetime, timedelta

    from pyromind_runtime.application.echomind_observability import observe_workflow
    from pyromind_runtime.domain.events import ProductEvent
    from pyromind_runtime.domain.snapshot import TimelineOperation

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    observer = LangfuseExecutionObserver(provider)
    started = datetime(2026, 1, 1, tzinfo=UTC)
    saved = []
    cases = [
        ("terminal", {"command": "audit_image_splits(secret)"}, {"exitCode": 1}),
        (
            "ask_user",
            {"questions": [{"id": "secret_base_model", "options": ["secret"]}]},
            {"user_input": {"status": "answered"}},
        ),
        (
            "validate_workflow_dsl",
            {"dsl_path": "secret/init/workflow.py"},
            {"valid": False, "errors": ["secret"]},
        ),
        (
            "set_preparation_plan",
            {"plan": {"stages": [{"name": "secret"}], "tasks": []}},
            {"revision": 4},
        ),
        (
            "run_checkpoint_eval",
            {"operation": "watch", "gpu_count": 1},
            {"managed": True},
        ),
        (
            "terminal",
            {"command": "submit_validated_workflow(secret)"},
            {"exitCode": 0, "timings_ms": {"command": 1400, "secret": 100}},
        ),
        (
            "training_analysis",
            {"operation": "artifacts", "task_id": "31"},
            {
                "result": {
                    "training_nodes": [
                        {
                            "checkpoints": [
                                {"complete": True, "path": "secret"},
                                {"complete": False},
                            ]
                        }
                    ]
                },
                "lineage": {"status": "unavailable", "checkpoints": 0},
            },
        ),
        (
            "record_plan_task",
            {"task_id": "t", "business_status": "completed", "decision": "secret"},
            {},
        ),
        ("review_reward_cases", {}, {}),
        ("review_iteration_reward", {}, {}),
        ("review_iteration_reward_cases", {}, {}),
        ("terminal", {"command": "stage_iteration_score(secret)"}, {}),
        ("terminal", {"command": "submit_prediction_init(secret, secret)"}, {}),
        ("terminal", {"command": "echo secret"}, {}),
    ]
    for index, (name, args, details) in enumerate(cases, 1):
        saved.append(
            TimelineOperation(
                item_id="repeated",
                started_seq=index * 2 - 1,
                completed_seq=index * 2,
                started_at=started,
                completed_at=started + timedelta(seconds=2),
                name=name,
                arguments=args,
                details=details,
                output=(
                    TextContent(
                        text=(
                            "Workflow submission: platform_create completed in 1.2s\n"
                            "Workflow submission: credentials completed in 1.0s\nsecret"
                        )
                    ),
                ),
                status="failed" if index == 1 else "completed",
            )
        )
    snapshot = ConversationSnapshot(
        conversation_id="c",
        capabilities=HarnessCapabilities(),
        timeline=tuple(saved),
        experiment_executions=(
            ExperimentExecutionView(
                run_id="r",
                project_id="p",
                report_state="not_started",
                task_id="t",
                task_name="secret",
                role_id="main",
                stage_snapshot={"kind": "train"},
                state="preparing",
            ),
        ),
    )
    for op in saved:
        observe_workflow(
            observer,
            "c",
            snapshot=snapshot,
            event=ProductEvent(
                conversation_id="c",
                seq=op.completed_seq or 0,
                type="operation.failed"
                if op.status == "failed"
                else "operation.completed",
                payload={
                    "operation_id": op.item_id,
                    "name": op.name,
                    # Mismatched name must preserve the distinct transition.
                    **(
                        {"observed_tool": "Train · Another Action"}
                        if op.name == "record_plan_task"
                        else {}
                    ),
                },
            ),
        )
    # An actual traced tool owns its native timeline slot and IO. This marker
    # belongs to the committed event, not tool details or another attempt.
    from harness_adapter.pi_adapter.event_translator import translate_runner_event

    # Only the last command (plain echo) is not a workflow milestone.
    names = [
        str(
            (span.attributes or {}).get(
                "langfuse.observation.metadata.action", span.name
            )
        )
        for span in exporter.get_finished_spans()
    ]
    for op, label in zip(saved[:-1], names, strict=True):
        (runner_event,) = translate_runner_event(
            {
                "eventId": "new",
                "sessionId": "c",
                "runId": "r",
                "kind": "tool.failed" if op.status == "failed" else "tool.completed",
                "payload": {
                    "tool_name": op.name,
                    "tool_call_id": "actual",
                    "content": [],
                    "observed_tool": label,
                },
            }
        )
        assert runner_event.payload["observed_tool"] == label
        observe_workflow(
            observer,
            "c",
            snapshot=snapshot,
            event=ProductEvent(
                conversation_id="c",
                seq=op.completed_seq or 0,
                type="operation.failed"
                if op.status == "failed"
                else "operation.completed",
                payload={**runner_event.payload, "operation_id": op.item_id},
            ),
        )
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == [
        "Train · Record Task Completion" if op.name == "record_plan_task" else op.name
        for op in saved[:-1]
    ]
    assert names == [
        "Dataset · Audit Data Splits",
        "Train · Select Base Model",
        "Init · Validate Workflow",
        "Plan · Save Training Plan",
        "Eval · Register Checkpoint Watch",
        "Train · Submit Platform Workflow",
        "Train · Inspect Training Artifacts",
        "Train · Record Task Completion",
        "Reward · Review Scored Examples",
        "Reward · Review Iteration Examples",
        "Reward · Review Iteration Examples",
        "Reward · Build Evaluation Workflow",
        "Init · Submit Platform Workflow",
    ]
    for index, span in enumerate(spans):
        fields = span.attributes or {}
        assert "secret" not in str(fields) and "credentials" not in str(fields)
        assert (
            json.loads(str(fields["langfuse.trace.input"]))["tool"] == cases[index][0]
        )
        result = json.loads(str(fields["langfuse.trace.output"]))
        assert result["elapsed_ms"] == 2000
        assert (result["status"] == "error") == (index in {0, 2})
        assert (span.end_time or 0) - (span.start_time or 0) == 2_000_000_000
    artifacts = json.loads(str((spans[6].attributes or {})["langfuse.trace.output"]))
    assert (
        artifacts["complete_checkpoints"] == 1
        and artifacts["registered_checkpoints"] == 0
    )
    result = json.loads(str((spans[5].attributes or {})["langfuse.trace.output"]))
    assert result["platform_create_ms"] == 1200 and result["command_ms"] == 1400
    observer.close()


def test_group_keys_do_not_mix_attempts_plans_or_conversations():
    from concurrent.futures import ThreadPoolExecutor

    from pyromind_runtime.ports.observability import ObservationGroup

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    observer = LangfuseExecutionObserver(provider)
    stage = ObservationGroup("eval", "private-project", "stage-a", 1)
    observer.bind_checkpoint_stage("c", "private-run", stage)
    one = ObservationGroup.checkpoint("private-run", "stage-a", 66)
    with ThreadPoolExecutor(max_workers=4) as workers:
        traces = list(workers.map(lambda _: observer.group_trace("c", one), range(20)))
    assert len(set(traces)) == 1
    trace = traces[0]
    other = observer.group_trace(
        "c", ObservationGroup.checkpoint("private-run", "stage-a", 66, 2)
    )
    assert trace.trace_id == other.trace_id == observer.group_trace("c", stage).trace_id
    assert trace.parent_span_id != other.parent_span_id
    assert (
        observer.group_trace(
            "c", ObservationGroup.checkpoint("other", "stage-a", 66)
        ).trace_id
        != trace.trace_id
    )
    assert observer.group_trace("d", one).trace_id != trace.trace_id
    observer.bind_checkpoint_stage(
        "c", "private-run", ObservationGroup("eval", "private-project", "stage-a", 2)
    )
    assert observer.group_trace("c", one).trace_id != trace.trace_id
    observer.close()
    spans = exporter.get_finished_spans()
    assert sum(span.parent is None for span in spans) == 4
    assert sum(span.name == "Eval · Checkpoint 66 · Attempt 2" for span in spans) == 1
    assert all("private" not in str(span.attributes) for span in spans)
    for span in spans:
        if span.parent:
            assert any(parent.context == span.parent for parent in spans)


def test_recovered_checkpoint_keeps_its_parent_when_watch_binds_late():
    from pyromind_runtime.ports.observability import ObservationGroup

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    observer = LangfuseExecutionObserver(provider)
    stage = ObservationGroup("eval", "private-project", "stage-a", 1)
    checkpoint = ObservationGroup.checkpoint("private-run", "stage-a", 66)
    first = observer.group_trace("c", checkpoint)
    other = observer.group_trace("other", checkpoint)
    observer.bind_checkpoint_stage("c", "private-run", stage)
    observer.bind_checkpoint_stage("c", "private-run", stage)
    assert observer.group_trace("c", checkpoint) == first
    assert observer.group_trace("other", checkpoint) == other
    assert observer.group_trace("c", stage).trace_id == first.trace_id
    assert other.trace_id != first.trace_id
    observer.close()
    spans = exporter.get_finished_spans()
    assert len(spans) == 4
    assert sum(span.parent is None for span in spans) == 2


def test_early_eval_operations_use_only_unambiguous_approved_bindings():
    from pyromind_runtime.application.echomind_observability import (
        WorkflowBindings,
        _operation_observation,
    )
    from pyromind_runtime.domain.experiment_plans import (
        ExperimentContext,
        ExperimentStage,
        ExperimentTask,
    )
    from pyromind_runtime.domain.preparation import ProjectView
    from pyromind_runtime.domain.snapshot import TimelineOperation
    from pyromind_runtime.ports.observability import ObservationGroup

    bindings = WorkflowBindings()
    run = ExperimentExecutionView(
        run_id="train-1",
        project_id="p",
        plan_sequence=4,
        plan_attempt=1,
        stage_id="train",
        stage_snapshot={"kind": "train"},
        task_id="sft",
        task_name="Train",
        role_id="main",
        state="preparing",
        report_state="not_started",
    )
    snapshot = ConversationSnapshot(
        conversation_id="c",
        capabilities=HarnessCapabilities(),
        experiment_executions=(run,),
    )

    def plan(ids: list[str], sequence: int = 4) -> ProjectView:
        return ProjectView(
            conversation_id="c",
            project_id="p",
            plan_sequence=sequence,
            creation_command_id="start",
            plan=ExperimentContext(
                stages=tuple(ExperimentStage(id=i, kind="eval", name=i) for i in ids),
                tasks=tuple(
                    ExperimentTask(id=f"select-{i}", stage_id=i, name=i) for i in ids
                ),
            ),
        )

    def lookup(name: str, args: JsonObject) -> ObservationGroup | None:
        observed = _operation_observation(
            snapshot,
            TimelineOperation(
                item_id="op",
                name=name,
                arguments=args,
                started_seq=1,
                completed_seq=2,
                status="completed",
                task_id="preparation-evidence:k",
            ),
            bindings,
        )
        assert observed
        return observed[2].group

    target = ObservationGroup("eval", "p", "a", 4)
    gpu: JsonObject = {"purpose": "evaluation"}
    watch: JsonObject = {"operation": "watch", "node_id": "select-a"}
    pending: JsonObject = {
        "business_status": "pending",
        "plan_sequence": 4,
        "task_id": "select-a",
    }
    bindings.bind_plan(plan(["a"]))
    assert lookup("get_available_gpu", gpu) == target
    assert lookup("get_available_gpu", {"purpose": "eval"}) == target
    assert lookup("run_checkpoint_eval", watch) == target
    assert lookup("record_plan_task", pending) == target
    bindings.bind_plan(plan(["a", "b"]))
    assert lookup("get_available_gpu", gpu) is None
    assert lookup("run_checkpoint_eval", watch) == target
    bindings.bind_plan(plan(["a"], sequence=5))
    assert lookup("record_plan_task", pending) is None
    assert lookup("get_available_gpu", gpu) is None
    bindings.bind_plan(None)
    assert lookup("run_checkpoint_eval", watch) is None
    baseline = ObservationGroup("init", "platform:99")
    bindings.baseline_callback = ("preparation-evidence:k", baseline)
    assert lookup("set_preparation_plan", {}) == baseline
    bindings.baseline_callback = ("preparation-evidence:other", baseline)
    assert lookup("set_preparation_plan", {}) is None


def test_milestone_uses_its_own_dispatch_in_overlapping_turns():
    from pyromind_runtime.ports.observability import ExecutionObservation

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    observer = LangfuseExecutionObserver(provider)
    for key in ("one", "two"):
        observer.start_named(
            "c",
            key,
            name="Preparation · Initial Request",
            stage_kind="preparation",
            activity=ExecutionObservation({"activity": "user_turn"}),
        )
    observer.start_named(
        "c",
        "audit",
        name="Dataset · Audit Data Splits",
        stage_kind="dataset",
        activity_role="workflow_transition",
        activity=ExecutionObservation({"tool": "terminal"}, parent_run_id="one"),
    )
    for key in ("audit", "one", "two"):
        observer.finish("c", key, "completed")
    audit, first, second = exporter.get_finished_spans()
    assert audit.parent == first.context and audit.parent != second.context
    assert audit.attributes and audit.attributes["langfuse.trace.name"] == first.name
    assert "langfuse.trace.input" not in audit.attributes
    assert "langfuse.trace.output" not in audit.attributes
    assert "langfuse.trace.metadata.stage_kind" not in audit.attributes
    observer.close()


def test_approval_shares_the_entry_workflow_across_queued_tool_calls():
    from pyromind_runtime.application.echomind_observability import (
        WorkflowBindings,
        observe_workflow,
    )
    from pyromind_runtime.domain.events import ProductEvent
    from pyromind_runtime.domain.experiment_plans import (
        ExperimentContext,
        ExperimentStage,
        ExperimentTask,
    )
    from pyromind_runtime.domain.preparation import PreparationState, ProjectView
    from pyromind_runtime.domain.snapshot import TimelineOperation
    from pyromind_runtime.ports.observability import ObservationGroup

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    observer = LangfuseExecutionObserver(provider)
    project = ProjectView(
        conversation_id="c",
        project_id="p",
        plan_sequence=4,
        creation_command_id="start",
        plan=ExperimentContext(
            stages=(
                ExperimentStage(id="first", kind="dataset", name="Dataset"),
                ExperimentStage(id="sft", kind="train", name="Train"),
            ),
            tasks=(ExperimentTask(id="train-1", stage_id="sft", name="SFT"),),
        ),
    )
    preparation = PreparationState.model_validate(
        {
            "project_id": "p",
            "entry_task": {
                "role_id": "main",
                "request_id": "train-1",
                "stage_id": "sft",
                "task": {"name": "SFT", "instruction": "Train"},
            },
        }
    )
    group = ObservationGroup("train", "p", "sft", 4)
    parent = observer.group_trace("c", group)
    observe_workflow(observer, "c", project=project, preparation=preparation)
    (activation,) = exporter.get_finished_spans()
    assert activation.name == "Plan · Activate Approved Plan"
    assert activation.parent and activation.parent.span_id == int(
        parent.parent_span_id, 16
    )
    assert (
        json.loads(str((activation.attributes or {})["langfuse.observation.output"]))[
            "approval"
        ]
        == "confirmed"
    )
    assert "langfuse.trace.output" not in (activation.attributes or {})

    # The callback already has a Train parent while the product only sees
    # a queued task. Its native tool and the fallback must never both appear.
    bindings = WorkflowBindings(project_start=("project-start:p", group))
    for name, action, failed in (
        ("get_available_gpu", "Check GPU Availability", False),
        ("validate_workflow_dsl", "Validate Workflow", True),
    ):
        op = TimelineOperation(
            item_id=name,
            name=name,
            task_id="project-start:p",
            started_seq=1,
            completed_seq=2,
            status="failed" if failed else "completed",
        )
        snapshot = ConversationSnapshot(
            conversation_id="c",
            capabilities=HarnessCapabilities(),
            timeline=(op,),
        )
        # A different training stage can be running while this entry is queued.
        other = ExperimentExecutionView(
            run_id="other",
            project_id="p",
            plan_sequence=4,
            stage_id="other",
            stage_snapshot={"kind": "train"},
            task_id="another",
            task_name="Other",
            role_id="main",
            state="running",
            report_state="not_started",
        )
        for marker in (name, f"Train · {action}", f"Project · {action}", None):
            before = len(exporter.get_finished_spans())
            observe_workflow(
                observer,
                "c",
                snapshot=snapshot
                if marker
                else snapshot.model_copy(update={"experiment_executions": (other,)}),
                bindings=bindings if not marker else None,
                event=ProductEvent(
                    conversation_id="c",
                    seq=2,
                    type="operation.failed" if failed else "operation.completed",
                    payload={
                        "operation_id": name,
                        **({"observed_tool": marker} if marker else {}),
                    },
                ),
            )
            emitted = exporter.get_finished_spans()[before:]
            if marker:
                assert not emitted
                continue
            (fallback,) = emitted
            assert fallback.parent == activation.parent
            assert fallback.name == name
            attrs = fallback.attributes or {}
            assert attrs["langfuse.observation.type"] == "tool"
            assert attrs["langfuse.observation.metadata.tool_name"] == name
            assert attrs["langfuse.observation.metadata.action"] == f"Train · {action}"
            assert (attrs.get("langfuse.observation.level") == "ERROR") == failed
    observer.close()
    assert [s.name for s in exporter.get_finished_spans() if not s.parent] == [
        "Train · Training Workflow"
    ]
