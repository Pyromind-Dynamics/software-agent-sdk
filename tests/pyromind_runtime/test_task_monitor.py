import json
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_runtime.application.task_monitor import TaskMonitor
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.snapshot import ExternalTaskState
from pyromind_runtime.domain.task_correlation import TaskCorrelation
from pyromind_runtime.domain.workflow_execution import WorkflowExecutionRequest
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.infrastructure.sqlite_task_monitor_store import (
    SQLiteTaskMonitorStore,
)
from pyromind_runtime.ports.task_monitor import TaskQueryUnavailable, TaskStatus

from .test_workflow_execution import _runtime


@pytest.fixture
def standalone_eval():
    return ExternalTaskState(
        task_id="score",
        run_id="turn",
        kind="data_preparation",
        status="running",
        submitted_at="1970-01-01T00:00:00Z",
        updated_at="1970-01-01T00:00:01Z",
        x_cluster="east",
        correlation=TaskCorrelation(
            conversation_id="chat",
            task_kind="evaluation",
            origin_run_id="turn",
            cluster="east",
            signature="a" * 64,
        ),
    )


@pytest.mark.parametrize("checks", [(20,), (20, 60, 240)])
async def test_standalone_eval_checks_once_early_and_keeps_schedule(
    tmp_path, standalone_eval, checks
):
    now = 3
    host = Mock()
    host.task_monitor_context.return_value = RequestContext("owner")
    host.task_monitor_state.return_value = standalone_eval
    host.deliver_external_task_status = AsyncMock()
    host.resume_monitored_task = AsyncMock()
    query = AsyncMock(
        side_effect=[
            TaskStatus("succeeded" if t == checks[-1] else "running") for t in checks
        ]
    )
    store = SQLiteTaskMonitorStore(tmp_path / "checks.db")
    monitor = TaskMonitor(store, Mock(query=query), host, clock=lambda: now)
    monitor.register("chat", standalone_eval)
    for due in checks:
        now = due - 1
        assert await monitor.check_due() == 0
        now = due
        assert await monitor.check_due() == 1
    assert query.await_count == len(checks)
    host.deliver_external_task_status.assert_awaited_once()
    host.resume_monitored_task.assert_awaited_once()
    assert store.claim(1000, 10) is None


async def test_early_eval_retry_keeps_backoff_and_first_regular_check(
    tmp_path, standalone_eval
):
    now = 0
    host = Mock()
    host.task_monitor_context.return_value = RequestContext("owner")
    host.task_monitor_state.return_value = standalone_eval
    host.deliver_external_task_status = AsyncMock()
    host.resume_monitored_task = AsyncMock()
    query = AsyncMock(
        side_effect=[
            TaskQueryUnavailable(retry_after=15),
            TaskStatus("running"),
            TaskStatus("succeeded"),
        ]
    )
    store = SQLiteTaskMonitorStore(tmp_path / "checks.db")
    monitor = TaskMonitor(store, Mock(query=query), host, clock=lambda: now)
    monitor.register("chat", standalone_eval)
    now = 20
    assert await monitor.check_due() == 0
    now = 34
    assert await monitor.check_due() == 0
    assert query.await_count == 1
    now = 35
    assert await monitor.check_due() == 1
    now = 59
    assert await monitor.check_due() == 0
    now = 60
    assert await monitor.check_due() == 1
    assert query.await_count == 3
    host.resume_monitored_task.assert_awaited_once()


def test_standalone_eval_respects_normal_first_check(standalone_eval):
    store = Mock()
    monitor = TaskMonitor(store, Mock(), Mock(), clock=lambda: 3)
    ref = standalone_eval.correlation
    for changes in (
        {"resume_auto_run": False},
        {"graph_run_id": "graph"},
        {"attempt": 2},
        {"submitted_at": "invalid"},
        {"submitted_at": "1970-01-01T00:00:00"},
        {"submitted_at": "1970-01-01T00:00:04Z"},
        {"submitted_at": "1969-12-31T23:59:00Z"},
        {"correlation": ref.model_copy(update={"signature": None})},
        {"correlation": ref.model_copy(update={"task_kind": "data_preparation"})},
        {"correlation": ref.model_copy(update={"execution": Mock()})},
    ):
        monitor.register("chat", standalone_eval.model_copy(update=changes))
        store.register.assert_called_once_with("chat", "score", 63)
        store.reset_mock()
    monitor.register("chat", standalone_eval, recovered=True)
    store.register.assert_called_once_with("chat", "score", 63)
    custom = TaskMonitor(store, Mock(), Mock(), first_delay=90, clock=lambda: 3)
    custom.register("chat", standalone_eval)
    store.register.assert_called_with("chat", "score", 93)


@pytest.mark.parametrize("initial_status", ["Pending", "Succeeded"])
@pytest.mark.parametrize("kind", ["data_preparation", "workflow_run"])
async def test_monitor_accepts_owned_sdk_tasks_and_releases_the_check(
    tmp_path, initial_status, kind
):
    runtime, adapter, _, context = await _runtime(tmp_path)
    scope = "workflow-conversation"
    environment = await runtime.platform_sdk_context(scope, context)
    correlation = runtime._store(scope).resolve_task_correlation(
        json.loads(environment["PYROMIND_TASK_CONTEXTS"])[kind]
    )
    checks = SQLiteTaskMonitorStore(tmp_path / "task-checks.sqlite3")
    query = Mock()
    query.query = AsyncMock(return_value=TaskStatus("succeeded"))
    monitor = TaskMonitor(checks, query, runtime, clock=lambda: 2)
    try:
        await runtime.deliver_external_task_status(
            scope,
            task_id="sdk-monitored",
            status=initial_status,
            correlation=correlation,
            trusted_platform=True,
        )
        store = FileProductStore(tmp_path / scope)
        if kind == "workflow_run":
            store.save_workflow_execution_request(
                WorkflowExecutionRequest(
                    request_id="sdk:sdk-monitored",
                    conversation_id=scope,
                    workflow_path="version://sdk-monitored",
                    fingerprint="metadata-fingerprint",
                    workflow={},
                    summary={},
                    correlation=correlation,
                    task_id="sdk-monitored",
                    status="submitted",
                ),
                expected_revision=None,
            )
        monitored = runtime.task_monitor_state(scope, "sdk-monitored")
        assert monitored is not None and monitored.resume_auto_run
        checks.register(scope, "sdk-monitored", due_at=1)
        await monitor.check_due()
        task = FileProductStore(tmp_path / scope).load_snapshot().external_tasks[0]
        assert task.status == "succeeded"
        assert len(adapter.external_task_notifications) == 1
        assert adapter.external_task_notifications[0][1].trigger_turn
        assert checks.claim(1000, 60) is None
        if initial_status == "Pending":
            query.query.assert_awaited_once()
            actual_task, actual_context = query.query.call_args.args
            assert actual_task == "sdk-monitored"
            assert actual_context.user_id == context.user_id
            assert actual_context.cookie == context.cookie
        else:
            query.query.assert_not_awaited()
    finally:
        await runtime.close()
