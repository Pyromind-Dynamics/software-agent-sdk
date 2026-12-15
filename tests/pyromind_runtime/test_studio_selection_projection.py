import json
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application import conversation_runtime
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.ports.harness import ProjectReportAgent
from pyromind_runtime.ports.storage import EvaluationStorage

from .test_candidate_delivery_source import RECEIPTS, selection as selection
from .test_version_integration import version_runtime as version_runtime


@pytest.mark.parametrize(
    "count,winner", [(1, None), (1, "first"), (2, "first"), (2, "second")]
)
async def test_selection_only_dispatches_with_all_candidates(
    version_runtime, selection, monkeypatch, count, winner
):
    runtime, _, _ = version_runtime
    active, store = runtime._active["c"], runtime._store("c")
    project = selection.project.model_copy(update={"conversation_id": "c"})
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    monkeypatch.setattr(
        store, "preparation_policy", lambda: ECHOMIND_PRODUCT_PROFILE.preparation_policy
    )
    storage = Mock(spec=EvaluationStorage)
    monkeypatch.setattr(runtime, "_observation_storage_factory", lambda _: storage)
    monkeypatch.setattr(active.adapter, "prepare_project_report", AsyncMock(), False)
    assert isinstance(active.adapter, ProjectReportAgent)

    (run,) = selection.experiment_executions
    identities = tuple(RECEIPTS)[:count]
    for external in selection.external_tasks[:count]:
        store.append(
            ProductEvent(
                conversation_id="c",
                type="external_task.submitted",
                payload={**external.model_dump(mode="json"), "status": "running"},
            )
        )
        store.append(
            ProductEvent(
                conversation_id="c",
                type="external_task.completed",
                payload=external.model_dump(mode="json"),
            )
        )
    runtime._record_execution(
        store,
        run.model_copy(
            update={
                "platform_task_id": identities[-1],
                "platform_task_ids": identities,
                "plan_attempt": 1,
                "stage_id": "eval",
            }
        ),
    )
    ledger = {
        "id": run.task_id,
        "stage_id": "eval",
        "business_status": "completed" if winner else "in_progress",
        "plan_attempt": 1,
        "platform_task_id": winner or identities[-1],
    }
    expected = {}
    if winner:
        expected = {"selected_model": RECEIPTS[winner][0]}
        ledger["verified_outputs"] = {
            "selected_model": RECEIPTS[winner][0].removeprefix("/workspace")
        }
    monkeypatch.setattr(
        active.adapter,
        "read_workspace_text",
        AsyncMock(return_value=json.dumps({"tasks": [ledger]})),
    )
    receipts = {key: RECEIPTS[key] for key in identities}
    monkeypatch.setattr(
        conversation_runtime, "sdk_inference_receipts", Mock(return_value=receipts)
    )

    def verify(store, project, snapshot, train, task, source, receipts, row, storage):
        assert source.platform_task_ids == identities
        assert source.platform_task_id == winner
        if "second" not in receipts:
            raise ValueError("Missing checkpoint-20")
        row["verified_outputs"] = expected

    verifier = Mock(side_effect=verify)
    monkeypatch.setattr(conversation_runtime, "verify_studio_selection", verifier)
    schedule = Mock(side_effect=lambda active, store, task, run, *args, **kwargs: run)
    monkeypatch.setattr(runtime, "_schedule_plan_delivery", schedule)
    assert await runtime._capture_plan_progress(active, store)
    if not winner:
        verifier.assert_not_called()
        schedule.assert_not_called()
        (waiting,) = store.load_snapshot().experiment_executions
        assert waiting.state == "waiting_analysis"
        return
    verifier.assert_called_once()
    if count == 1:
        schedule.assert_not_called()
        (blocked,) = store.load_snapshot().experiment_executions
        assert blocked.state == "needs_input"
        assert blocked.waiting_reason == "Missing checkpoint-20"
        return
    schedule.assert_called_once()
    assert schedule.call_args.kwargs["platform_task_ids"] == identities
    assert schedule.call_args.args[3].execution_outputs == expected
    assert schedule.call_args.args[4]["verified_outputs"] == expected
