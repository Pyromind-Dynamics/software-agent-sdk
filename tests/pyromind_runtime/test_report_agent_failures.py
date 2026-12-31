from unittest.mock import Mock

import pytest

from pyromind_runtime.application.plan_artifact_delivery import InvalidPlanDelivery
from pyromind_runtime.application.report_agent import prepare_report_outputs
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import ExperimentTask, PlanOutput
from pyromind_runtime.ports.harness import (
    ProjectReportAgent,
    ProjectReportError,
    SessionHandle,
)
from pyromind_runtime.ports.storage import EvaluationStorage


@pytest.mark.parametrize(
    ("terminal_code", "submission", "expected_code", "expected_field"),
    [
        (None, "none", "delivery_incomplete", None),
        ("timeout", "none", "runner_deadline", None),
        ("timeout", "invalid", "invalid_report", "schema_version"),
        ("delivery_incomplete", "none", "delivery_incomplete", None),
        ("model_error", "none", "model_error", None),
        ("model_aborted", "none", "model_aborted", None),
        ("invalid_report", "invalid", "invalid_report", "schema_version"),
        ("delivery_incomplete", "invalid", "invalid_report", "schema_version"),
        ("delivery_incomplete", "unread", "missing_output", "evidence_paths"),
        ("model_error", "invalid", "model_error", None),
    ],
)
async def test_report_failure_preserves_the_actual_terminal_or_validation_error(
    terminal_code, submission, expected_code, expected_field
):
    path = "/workspace/run/evidence.json"
    storage = Mock(spec=EvaluationStorage)
    storage.read.return_value = b'{"sample_count":5}'
    task = ExperimentTask(
        id="task",
        stage_id="dataset",
        name="Dataset",
        outputs=(PlanOutput(name="report", kind="report"),),
    )
    run = ExperimentExecutionView(
        project_id="project",
        stage_id="dataset",
        stage_snapshot={"kind": "dataset"},
        run_id="run",
        task_id=task.id,
        task_name=task.name,
        role_id="main",
        state="succeeded",
        report_state="registering",
    )

    async def prepare(handle, role, evidence, context, tool):
        if submission != "unread":
            assert "text" in await tool("read_evidence", {"path": path})
        if submission != "none":
            result = await tool("submit_report", {"report": {}})
            assert "error" in result
        if terminal_code == "timeout":
            raise TimeoutError
        if terminal_code:
            raise ProjectReportError(terminal_code)

    with pytest.raises(InvalidPlanDelivery) as failure:
        await prepare_report_outputs(
            Mock(spec=ProjectReportAgent, prepare_project_report=prepare),
            SessionHandle(
                session_id="session",
                adapter_session_ref="session",
                capabilities=HarnessCapabilities(),
            ),
            RequestContext(user_id="owner"),
            storage,
            task,
            run,
            {"evidence_paths": [path]},
            (),
            lambda _: None,
        )

    assert failure.value.code == expected_code
    assert failure.value.field == expected_field
    storage.write.assert_not_called()
