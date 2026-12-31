import pytest

from pyromind_runtime.application import SnapshotProjector
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.snapshot import (
    CONTEXT_HISTORY_LIMIT,
    ConversationSnapshot,
    ExternalTaskState,
    TimelineOperation,
)


def test_legacy_dataset_task_kinds_normalize_to_data_preparation() -> None:
    for legacy_kind in ("dataset_analysis", "data_synthesis"):
        state = ExternalTaskState.model_validate(
            {
                "task_id": "task-1",
                "kind": legacy_kind,
                "status": "succeeded",
                "submitted_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
            }
        )
        assert state.kind == "data_preparation"


def _snapshot() -> ConversationSnapshot:
    return ConversationSnapshot(
        conversation_id="conversation-1",
        capabilities=HarnessCapabilities(cancel=True),
    )


def _event(seq: int, event_type: str, payload: dict) -> ProductEvent:
    return ProductEvent.model_validate(
        {
            "event_id": f"event-{seq}",
            "conversation_id": "conversation-1",
            "seq": seq,
            "type": event_type,
            "payload": payload,
        }
    )


def test_projector_accepts_non_object_operation_details() -> None:
    projector = SnapshotProjector()
    snapshot = projector.reduce(
        _snapshot(),
        _event(
            1,
            "operation.started",
            {"operation_id": "op-1", "name": "validate_workflow_dsl"},
        ),
    )
    snapshot = projector.reduce(
        snapshot,
        _event(
            2,
            "operation.completed",
            {
                "operation_id": "op-1",
                "details": ["warning", {"valid": True}],
            },
        ),
    )

    operation = snapshot.timeline[0]
    assert isinstance(operation, TimelineOperation)
    assert operation.details == ["warning", {"valid": True}]
    assert operation.status == "completed"


def test_projector_preserves_timeline_and_current_workflow() -> None:
    projector = SnapshotProjector()
    snapshot = projector.reduce(
        _snapshot(),
        _event(
            1,
            "workflow.updated",
            {
                "resource_id": "workflow",
                "version": "version-1",
                "dsl": "node = InputNode()",
                "canvas": None,
            },
        ),
    )

    assert snapshot.current_workflow is not None
    assert snapshot.current_workflow.version == "version-1"
    assert snapshot.timeline[0].kind == "workflow"


def test_projector_tolerates_completion_without_start() -> None:
    snapshot = SnapshotProjector().reduce(
        _snapshot(),
        _event(
            1,
            "operation.completed",
            {
                "operation_id": "late-operation",
                "name": "preview_dataset",
                "content": [{"type": "text", "text": "done"}],
            },
        ),
    )

    operation = snapshot.timeline[0]
    assert isinstance(operation, TimelineOperation)
    assert operation.category == "observation"
    assert operation.status == "completed"


def test_projector_reads_legacy_stringified_plan_steps() -> None:
    snapshot = SnapshotProjector().reduce(
        _snapshot(),
        _event(
            1,
            "plan.updated",
            {
                "steps": [
                    "step='Inspect input' status='completed'",
                    "step='Build output' status='in_progress'",
                ],
                "explanation": "Continue",
            },
        ),
    )

    assert snapshot.plan is not None
    assert [step.model_dump() for step in snapshot.plan.steps] == [
        {"step": "Inspect input", "status": "completed"},
        {"step": "Build output", "status": "in_progress"},
    ]


def test_projector_tracks_external_task_lifecycle() -> None:
    projector = SnapshotProjector()
    submitted = {
        "task_id": "task-1",
        "kind": "data_cleaning",
        "run_id": "run-1",
        "status": "running",
        "output_dir": "/agent/conv/data_cleaning/run-1",
        "submitted_at": "2026-08-24T00:00:00+00:00",
        "updated_at": "2026-08-24T00:00:00+00:00",
        "resume_pending": False,
    }
    snapshot = projector.reduce(
        _snapshot(), _event(1, "external_task.submitted", submitted)
    )
    assert snapshot.status == "waiting_for_external_task"
    snapshot = projector.reduce(
        snapshot,
        _event(
            2,
            "external_task.completed",
            {**submitted, "status": "succeeded", "resume_pending": True},
        ),
    )
    assert snapshot.status == "idle"
    assert snapshot.external_tasks[0].status == "succeeded"
    assert snapshot.external_tasks[0].resume_pending is True

    snapshot = projector.reduce(
        snapshot,
        _event(
            3,
            "external_task.bound",
            {
                "task_id": "task-1",
                "graph_run_id": "graph-1",
                "output_dir": "/agent/conv/data_cleaning/graph-1",
            },
        ),
    )
    assert snapshot.external_tasks[0].kind == "graph_await"
    assert snapshot.external_tasks[0].graph_run_id == "graph-1"
    assert snapshot.external_tasks[0].status == "succeeded"
    assert snapshot.external_tasks[0].resume_pending is True

    snapshot = projector.reduce(
        snapshot,
        _event(4, "external_task.submitted", submitted),
    )
    snapshot = projector.reduce(
        snapshot,
        _event(5, "external_task.updated", {**submitted, "status": "running"}),
    )

    assert snapshot.status == "idle"
    assert snapshot.external_tasks[0].status == "succeeded"
    assert snapshot.external_tasks[0].resume_pending is True
    assert snapshot.external_tasks[0].graph_run_id == "graph-1"


def test_projector_accepts_environment_processing_kinds() -> None:
    projector = SnapshotProjector()
    for kind in (
        "environment_processing",
        "environment_processing_render",
        "environment_processing_aggregate",
    ):
        submitted = {
            "task_id": f"task-{kind}",
            "kind": kind,
            "status": "running",
            "output_dir": f"/agent/conv/edp/{kind}",
            "submitted_at": "2026-09-02T06:28:56+00:00",
            "updated_at": "2026-09-02T06:28:56+00:00",
        }
        snapshot = projector.reduce(
            _snapshot(), _event(1, "external_task.submitted", submitted)
        )
        assert snapshot.status == "waiting_for_external_task"
        assert snapshot.external_tasks[0].kind == kind
        completed = projector.reduce(
            snapshot,
            _event(
                2,
                "external_task.completed",
                {**submitted, "status": "succeeded", "resume_pending": True},
            ),
        )
        assert completed.status == "idle"


def test_late_completion_preserves_new_run_and_message_command_id():
    projector = SnapshotProjector()
    snapshot = projector.reduce(
        _snapshot(),
        _event(1, "status.changed", {"status": "running"}).model_copy(
            update={"run_id": "new"}
        ),
    )
    snapshot = projector.reduce(
        snapshot,
        _event(2, "status.changed", {"status": "idle"}).model_copy(
            update={"run_id": "old"}
        ),
    )
    assert snapshot.status == "running"
    snapshot = projector.reduce(
        snapshot,
        _event(
            3,
            "message.completed",
            {
                "message_id": "user-1",
                "role": "user",
                "command_id": "command-1",
                "content": [],
            },
        ).model_copy(update={"run_id": "new"}),
    )
    assert snapshot.timeline[0].model_dump()["command_id"] == "command-1"
    snapshot = projector.reduce(
        snapshot,
        _event(4, "status.changed", {"status": "idle"}).model_copy(
            update={"run_id": "new"}
        ),
    )
    assert snapshot.status == "idle"
    assert snapshot.active_run_id is None


@pytest.fixture
def external_wait_snapshot():
    task = ExternalTaskState.model_validate(
        {
            "task_id": "task-1",
            "kind": "data_preparation",
            "run_id": "run-1",
            "status": "running",
            "correlation": {
                "conversation_id": "conversation-1",
                "task_kind": "data_preparation",
            },
            "submitted_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        }
    )
    return _snapshot().model_copy(
        update={
            "status": "running",
            "active_run_id": "run-1",
            "external_tasks": (task,),
        }
    )


def test_external_task_events_preserve_active_turn(external_wait_snapshot):
    projector = SnapshotProjector()
    task = external_wait_snapshot.external_tasks[0]
    initial = external_wait_snapshot.model_copy(update={"external_tasks": ()})
    submitted = projector.reduce(
        initial, _event(1, "external_task.submitted", task.model_dump(mode="json"))
    )
    completed = projector.reduce(
        submitted,
        _event(
            2, "external_task.completed", {"task_id": task.task_id, "status": "failed"}
        ),
    )
    assert completed.external_tasks[0].status == "failed"
    assert completed.status == "running"
    assert completed.active_run_id == initial.active_run_id
    assert submitted.status == "running"


@pytest.mark.parametrize("status", ["idle", "finished"])
@pytest.mark.parametrize("task_status", ["pending", "running"])
def test_main_completion_yields_until_external_task_callback(
    external_wait_snapshot, status, task_status
):
    projector = SnapshotProjector()
    task = external_wait_snapshot.external_tasks[0].model_copy(
        update={"status": task_status}
    )
    snapshot = external_wait_snapshot.model_copy(update={"external_tasks": (task,)})
    waiting = projector.reduce(
        snapshot,
        _event(1, "status.changed", {"status": status}).model_copy(
            update={"run_id": "run-1"}
        ),
    )
    assert waiting.status == "waiting_for_external_task"
    assert waiting.active_run_id is None
    completed = projector.reduce(
        waiting,
        _event(
            2,
            "external_task.completed",
            {"task_id": task.task_id, "status": "succeeded"},
        ),
    )
    assert completed.status == "idle"


@pytest.mark.parametrize(
    "changes",
    [
        {"run_id": "old-run"},
        {"status": "succeeded"},
        {"kind": "historical_experience"},
        {"kind": "graph_await"},
        {"graph_run_id": "graph-run"},
        {
            "correlation": {
                "type": "subagent",
                "subagent_id": "child",
                "conversation_id": "conversation-1",
                "task_kind": "data_preparation",
            }
        },
    ],
)
def test_main_completion_does_not_wait_for_background_tasks(
    external_wait_snapshot, changes
):
    task = external_wait_snapshot.external_tasks[0]
    task = ExternalTaskState.model_validate({**task.model_dump(), **changes})
    snapshot = external_wait_snapshot.model_copy(update={"external_tasks": (task,)})
    completed = SnapshotProjector().reduce(
        snapshot,
        _event(1, "status.changed", {"status": "idle"}).model_copy(
            update={"run_id": "run-1"}
        ),
    )
    assert completed.status == "idle"
    assert completed.active_run_id is None


@pytest.mark.parametrize("protection", ["paused", "error", "input", "permission"])
def test_external_wait_preserves_human_and_settled_states(
    external_wait_snapshot, protection
):
    projector = SnapshotProjector()
    if protection in {"paused", "error"}:
        snapshot = external_wait_snapshot.model_copy(update={"status": protection})
    else:
        payload = (
            {
                "request_id": "input-1",
                "questions": [{"id": "decision", "prompt": "Continue?"}],
            }
            if protection == "input"
            else {"permission_id": "permission-1"}
        )
        snapshot = projector.reduce(
            external_wait_snapshot,
            _event(1, f"{protection}.requested", payload).model_copy(
                update={"run_id": "run-1"}
            ),
        )
    completed = projector.reduce(
        snapshot,
        _event(
            snapshot.through_seq + 1, "status.changed", {"status": "idle"}
        ).model_copy(update={"run_id": "run-1"}),
    )
    assert completed.status == snapshot.status


@pytest.mark.parametrize("outcome", ["cancelled", "interrupted"])
@pytest.mark.parametrize("failure_first", [False, True])
def test_input_resolution_preserves_history_outcome(outcome, failure_first):
    projector = SnapshotProjector()
    snapshot = projector.reduce(
        _snapshot(),
        _event(1, "operation.started", {"operation_id": "ask-1", "name": "ask_user"}),
    )
    snapshot = projector.reduce(
        snapshot,
        _event(
            2,
            "input.requested",
            {
                "request_id": "input-1",
                "operation_id": "ask-1",
                "questions": [{"id": "format", "prompt": "Format?"}],
            },
        ),
    )
    resolution = (
        "input.resolved",
        {"request_id": "input-1", "outcome": outcome},
    )
    failure = (
        "operation.failed",
        {
            "operation_id": "ask-1",
            "output": [{"type": "text", "text": "This operation was aborted"}],
            "details": {"trace": "native-result"},
            "error_code": "tool_execution_failed",
        },
    )
    ordered = [failure, resolution] if failure_first else [resolution, failure]
    for seq, (event_type, payload) in enumerate(ordered, start=3):
        snapshot = projector.reduce(snapshot, _event(seq, event_type, payload))
    restored = ConversationSnapshot.model_validate_json(snapshot.model_dump_json())
    operation = restored.timeline[0]
    assert isinstance(operation, TimelineOperation)
    assert operation.details == {
        "trace": "native-result",
        "user_input": {
            "request_id": "input-1",
            "status": outcome,
            "questions": [{"id": "format", "prompt": "Format?", "options": []}],
            "answers": [],
        },
    }
    assert operation.error_code == "tool_execution_failed"
    assert restored.status == "paused"
    assert not restored.pending_inputs


def test_run_clock_includes_model_wait_and_does_not_reset_on_resume():
    projector = SnapshotProjector()
    snapshot = _snapshot()
    times = []
    for i, status in enumerate(
        ("running", "waiting_for_input", "running", "idle", "idle"), 1
    ):
        event = _event(i, "status.changed", {"status": status}).model_copy(
            update={"run_id": "run"}
        )
        times.append(event.occurred_at)
        snapshot = projector.reduce(snapshot, event)
        if i < 4:
            assert snapshot.run_timings["run"].completed_at is None
    assert snapshot.run_timings["run"].started_at == times[0]
    assert snapshot.run_timings["run"].completed_at == times[3]


def test_context_occupancy_is_not_cumulative_usage():
    projector = SnapshotProjector()
    snapshot = projector.reduce(
        _snapshot(),
        _event(
            1,
            "message.completed",
            {
                "message_id": "a",
                "role": "assistant",
                "content": [],
                "context_usage": {"context_window": 128000, "tokens": 52000},
            },
        ),
    )
    snapshot = projector.reduce(
        snapshot, _event(2, "usage.updated", {"input_tokens": 800000})
    )
    assert snapshot.context_usage and snapshot.context_usage.tokens == 52000
    snapshot = projector.reduce(
        snapshot,
        _event(
            3,
            "context_compaction.updated",
            {
                "status": "completed",
                "context_usage": {"context_window": 128000, "tokens": None},
            },
        ),
    )
    assert (
        snapshot.context_usage
        and snapshot.context_usage.tokens is None
        and snapshot.context_usage.context_window == 128000
    )
    assert snapshot.usage.input_tokens == 800000
    assert [(s.seq, s.tokens, s.compacted) for s in snapshot.context_history] == [
        (1, 52000, False),
        (3, None, True),
    ]
    for seq, status in enumerate(["started", "skipped", "failed"], 4):
        snapshot = projector.reduce(
            snapshot,
            _event(
                seq,
                "context_compaction.updated",
                {
                    "status": status,
                    "context_usage": {"tokens": 3, "context_window": 123},
                },
            ),
        )
    assert len(snapshot.context_history) == 2
    assert snapshot.context_usage and snapshot.context_usage.tokens is None
    # A busy session keeps only the latest window, including its compaction.
    last_seq = 6 + CONTEXT_HISTORY_LIMIT - 1
    for seq in range(7, last_seq + 1):
        snapshot = projector.reduce(
            snapshot,
            _event(
                seq,
                "message.completed",
                {
                    "role": "assistant",
                    "message_id": "reply",
                    "context_usage": {"tokens": seq, "context_window": 128000},
                },
            ),
        )
    assert len(snapshot.context_history) == CONTEXT_HISTORY_LIMIT
    assert snapshot.context_history[0].seq == 3
    assert snapshot.context_history[-1].tokens == last_seq


def test_measurements_ignore_users_invalid_payloads_and_preserve_parent_operations():
    projector = SnapshotProjector()
    snapshot = projector.reduce(
        _snapshot(),
        _event(
            1,
            "operation.started",
            {"operation_id": "child", "parent_operation_id": "parent", "name": "read"},
        ),
    )
    operation = snapshot.timeline[0]
    assert isinstance(operation, TimelineOperation)
    assert operation.parent_operation_id == "parent"
    for seq, (role, tokens) in enumerate(
        [("user", 10), ("assistant", -1), ("assistant", True)], 2
    ):
        snapshot = projector.reduce(
            snapshot,
            _event(
                seq,
                "message.completed",
                {
                    "role": role,
                    "message_id": str(seq),
                    "content": [],
                    "context_usage": {"tokens": tokens, "context_window": 128000},
                },
            ),
        )
    assert snapshot.context_history == ()
    assert snapshot.context_usage is None


@pytest.mark.parametrize(
    ("role", "source", "expected"),
    [
        ("assistant", "platform", "platform"),
        ("assistant", "main", "main"),
        ("assistant", "unknown", None),
        ("user", "platform", None),
    ],
)
def test_assistant_owner_survives_streaming_and_replay(role, source, expected):
    projector = SnapshotProjector()
    snapshot = _snapshot()
    for seq, (kind, fields) in enumerate(
        [
            ("started", {"role": role, "agent_role": source}),
            ("delta", {"text": "message"}),
            ("completed", {"content": [{"type": "text", "text": "message"}]}),
        ],
        start=1,
    ):
        snapshot = projector.reduce(
            snapshot,
            _event(seq, f"message.{kind}", {"message_id": "m", **fields}),
        )
        item = snapshot.timeline[0].model_dump()
        assert item.get("agent_role") == expected
        assert ("agent_role" in item) == (expected is not None)
