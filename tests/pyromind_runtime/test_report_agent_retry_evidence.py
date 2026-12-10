import json
from unittest.mock import Mock

import pytest

from pyromind_runtime.application.report_agent import prepare_report_outputs
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import ExperimentTask
from pyromind_runtime.ports.harness import ProjectReportAgent, SessionHandle
from pyromind_runtime.ports.storage import EvaluationStorage


@pytest.mark.parametrize("superseded", [False, True])
async def test_report_tools_only_read_and_deliver_current_retry_evidence(superseded):
    old = "/workspace/runs/first"
    winner = "/workspace/runs/first-retry"
    train = f"{winner}/train.jsonl"
    failed = f"{old}/train.jsonl"
    storage = Mock(spec=EvaluationStorage)
    storage.list.side_effect = lambda p: (
        {"first", "first-retry"} if p == "/runs" else {"train.jsonl"}
    )
    storage.read.return_value = b'{"label":"pass"}'
    task = ExperimentTask.model_validate(
        {
            "id": "prepare",
            "stage_id": "s",
            "name": "Prepare dataset",
            "outputs": [
                {"kind": "dataset", "name": "data"},
                {"kind": "report", "name": "report"},
            ],
        }
    )
    run = ExperimentExecutionView(
        project_id="p",
        plan_sequence=1,
        stage_id="s",
        stage_snapshot={"kind": "dataset"},
        run_id="run",
        task_id=task.id,
        task_name=task.name,
        role_id="main",
        state="succeeded",
        report_state="registering",
        platform_task_id="2",
        platform_task_ids=("2",),
    )
    current = True

    async def prepare(handle, role, evidence, context, tool):
        nonlocal current
        assert evidence["evidence_paths"] == ["/workspace/runs", train]
        assert evidence["known_outputs"] == {}
        assert evidence["unresolved_output_names"] == ["data"]
        assert evidence["output_directories"] == [winner]
        assert evidence["platform_task_ids"] == ["2"]
        assert evidence["platform_task_statuses"] == {"2": "succeeded"}
        assert (await tool("list_evidence", {"path": "/runs"}))["names"] == [
            "first-retry"
        ]
        rejected = {"error": "invalid_output", "field": "superseded_platform_output"}
        assert await tool("list_evidence", {"path": old}) == rejected
        assert await tool("read_evidence", {"path": failed}) == rejected
        storage.read.assert_not_called()
        assert "text" in await tool("read_evidence", {"path": train})
        body = {
            "schema_version": 1,
            "metrics": [{"label": "samples", "value": 1}],
            "files": [
                {
                    "name": "data",
                    "path": train,
                    "sample_count": 1,
                    "distributions": {"label": {"pass": 1}},
                }
            ],
        }
        assert await tool("submit_report", {"report": body}) == {
            "error": "missing_output",
            "field": "verified_outputs.data",
            "unresolved_output_names": ["data"],
            "expected": (
                "Call submit_report again with outputs mapping these names "
                "to verified evidence file paths. Keep the report in report."
            ),
        }
        args = {"outputs": {"data": failed}, "report": body}
        assert await tool("submit_report", args) == rejected
        args["outputs"] = {"data": train}
        body["files"][0]["path"] = failed
        assert await tool("submit_report", args) == rejected
        body["files"][0]["path"] = train
        body["evidence_paths"] = [failed]
        assert await tool("submit_report", args) == rejected
        storage.write.assert_not_called()
        body["evidence_paths"] = [train]
        if superseded:
            current = False
            assert await tool("submit_report", args) == {"error": "delivery_superseded"}
            storage.write.assert_not_called()
            return
        assert await tool("submit_report", args) == {"accepted": True}

    outputs = await prepare_report_outputs(
        Mock(spec=ProjectReportAgent, prepare_project_report=prepare),
        SessionHandle(
            session_id="s", adapter_session_ref="s", capabilities=HarnessCapabilities()
        ),
        RequestContext(user_id="owner"),
        storage,
        task,
        run,
        {
            "verified_outputs": {"data": failed},
            "evidence_paths": ["/runs", failed, train],
        },
        (old, winner),
        lambda _: None,
        platform_task_statuses={"1": "failed", "2": "succeeded"},
        failed_output_dirs=("/runs/first",),
        is_current=lambda: current,
    )
    if superseded:
        assert outputs is None
        return
    assert outputs is not None
    assert outputs["data"] == train
    assert json.loads(storage.write.call_args.args[1])["source"] == {
        "platform_task_id": "2"
    }


@pytest.mark.parametrize(
    "presentation_case", ["none", "valid", "invalid", "sink_error"]
)
async def test_report_submission_reuses_the_verified_dataset_output(presentation_case):
    path = "/workspace/current/train.jsonl"
    task = ExperimentTask.model_validate(
        {
            "id": "prelabel_sft",
            "stage_id": "dataset",
            "name": "Prepare dataset",
            "outputs": [
                {"kind": "dataset", "name": "sft_train_messages"},
                {"kind": "report", "name": "prelabel_report"},
            ],
        }
    )
    run = ExperimentExecutionView(
        project_id="p",
        plan_sequence=1,
        stage_id="dataset",
        stage_snapshot={"kind": "dataset"},
        run_id="run",
        task_id=task.id,
        task_name=task.name,
        role_id="main",
        state="succeeded",
        report_state="registering",
        platform_task_id="1558",
        execution_outputs={"sft_train_messages": path},
    )
    storage = Mock(spec=EvaluationStorage)
    storage.read.return_value = b'{"label":"pass"}'
    storage.list.return_value = {"train.jsonl"}
    candidate = {"html": 17 if presentation_case == "invalid" else "<html></html>"}
    received = []

    def receive_presentation(value):
        if presentation_case == "sink_error":
            raise ValueError("Optional display failure")
        received.append(value)

    async def prepare(handle, role, evidence, context, tool):
        assert evidence["presentation"] == {"context": {"project_node_id": "dataset"}}
        assert evidence["known_outputs"] == {"sft_train_messages": path}
        assert evidence["unresolved_output_names"] == []
        assert evidence["output_directories"] == []
        rejection = await tool("list_evidence", {"path": "/workspace/current"})
        assert "A file does not authorize its parent directory" in rejection["error"]
        storage.list.assert_not_called()
        assert "text" in await tool("read_evidence", {"path": path})
        rejection = await tool(
            "submit_report",
            {
                "report": {
                    "schema_version": 1,
                    "checks": [{"name": "valid", "passed": True}],
                }
            },
        )
        assert rejection["error"] == "invalid_report"
        assert rejection["field"] == "checks"
        assert "booleans" in rejection["expected"]
        assert rejection["example"] == {"checks": {"counts_match_plan": True}}
        rejection = await tool(
            "submit_report",
            {
                "report": {
                    "schema_version": 1,
                    "metrics": [{"label": "samples", "value": "1"}],
                }
            },
        )
        assert rejection["error"] == "invalid_report_metrics"
        assert rejection["field"] == "metrics[0].value"
        assert "finite JSON number" in rejection["expected"]
        assert rejection["example"]["metrics"][0]["value"] == 1.25
        storage.write.assert_not_called()
        assert await tool(
            "submit_report",
            {
                **({"presentation": candidate} if presentation_case != "none" else {}),
                "report": {
                    "schema_version": 1,
                    "checks": {"counts_match_plan": True},
                    "files": [
                        {
                            "name": "train",
                            "path": path,
                            "sample_count": 1,
                            "distributions": {"label": {"pass": 1}},
                        }
                    ],
                },
            },
        ) == {"accepted": True}

    outputs = await prepare_report_outputs(
        Mock(spec=ProjectReportAgent, prepare_project_report=prepare),
        SessionHandle(
            session_id="s", adapter_session_ref="s", capabilities=HarnessCapabilities()
        ),
        RequestContext(user_id="owner"),
        storage,
        task,
        run,
        {},
        (),
        lambda _: None,
        presentation={"context": {"project_node_id": "dataset"}},
        on_presentation=receive_presentation,
    )
    assert received == (
        [candidate] if presentation_case in {"valid", "invalid"} else []
    )
    assert outputs is not None
    assert outputs["sft_train_messages"] == path
    assert outputs["prelabel_report"].startswith(
        "/workspace/.pyromind-agent/s/reports/"
    )
    storage.list.assert_called_once_with("/current")
    storage.write.assert_called_once()
