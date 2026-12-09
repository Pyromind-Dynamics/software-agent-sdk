import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pyromind_runtime.application.dashboards import dashboard_report_documents
from pyromind_runtime.application.plan_execution import plan_executions
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.versions import SaveVersion, SnapshotSource, VersionParent
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore
from pyromind_runtime.ports.storage import EvaluationStorage


@pytest.fixture
def report_documents(tmp_path, request):
    reference_only = request.param
    context = RequestContext(user_id="owner")
    snapshots = FileArtifactSnapshots(tmp_path / "storage")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    project = versions.project("conversation", context)
    assert project is not None
    planned = ProjectView.model_validate(
        {
            "project_id": "product-project",
            "conversation_id": "conversation",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {
                "stages": [{"id": "inspect", "kind": "eval", "name": "Inspect"}],
                "tasks": [
                    {
                        "id": "evaluate",
                        "stage_id": "inspect",
                        "name": "Eval",
                        "outputs": [{"name": "inspection_report", "kind": "report"}],
                    }
                ],
            },
        }
    )
    (run,) = plan_executions(
        planned,
        [{"id": "evaluate", "stage_id": "inspect", "business_status": "completed"}],
    )
    binding: JsonObject = {"plan_execution": [1, run.run_id]}
    body = {"metrics": {"pcb_score": 0.75}, "defects": {"edge_damage": ["case-2"]}}
    payload = json.dumps(body).encode()
    path = snapshots.path("/reports/raw.json", context)
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    raw = versions.save(
        project,
        "raw",
        SaveVersion(
            kind="report",
            logical_key="evaluate/inspection_report",
            summary=binding,
            output_role="inspection_report",
            source=SnapshotSource(
                storage_ref="/reports/raw.json", reference_only=reference_only
            ),
        ),
        context,
    )
    receipt = versions.save(
        project,
        "delivery",
        SaveVersion(
            kind="report",
            logical_key="evaluate/delivery-report",
            summary=binding,
            parents=[VersionParent(version_id=raw.id, relation="inspection_report")],
            source=SnapshotSource(text='{"metrics":[],"summary":"Host receipt"}'),
        ),
        context,
    )
    run = run.model_copy(
        update={"report_state": "ready", "artifacts": ({"artifact_id": receipt.id},)}
    )
    snapshot = ConversationSnapshot(
        conversation_id="conversation",
        capabilities=HarnessCapabilities(),
        project=planned,
        experiment_executions=(run,),
    )
    storage = Mock(spec=EvaluationStorage)
    storage.read_bounded = Mock(return_value=payload)
    factory = Mock(return_value=storage)
    return SimpleNamespace(
        versions=versions,
        context=context,
        snapshot=snapshot,
        raw=raw,
        receipt=receipt,
        body=body,
        factory=factory,
        storage=storage,
    )


@pytest.mark.parametrize("report_documents", [False, True], indirect=True)
def test_dashboard_reads_primary_output_without_changing_business_fields(
    report_documents,
):
    case = report_documents
    documents, unavailable = dashboard_report_documents(
        case.versions,
        "conversation",
        (case.receipt.id,),
        case.context,
        snapshot=case.snapshot,
        project_node_id="inspect",
        storage_factory=case.factory,
    )
    assert not unavailable
    assert len(documents) == 1
    document = documents[0]
    assert document["data"] == case.body
    assert document["role"] == "primary_report"
    assert document["source_role"] == "inspection_report"
    assert document["logical_key"] == "evaluate/inspection_report"
    assert document["report_version_id"] == case.receipt.id
    assert document["source_version_id"] == case.raw.id
    if case.raw.state == "reference_only":
        case.factory.assert_called_once_with(case.context)
        case.storage.read_bounded.assert_called_once_with(
            "/reports/raw.json", 48 * 1024
        )
    else:
        case.factory.assert_not_called()


@pytest.mark.parametrize("report_documents", [False], indirect=True)
def test_receipt_without_execution_binding_is_never_report_body(report_documents):
    case = report_documents
    documents, unavailable = dashboard_report_documents(
        case.versions,
        "conversation",
        (case.receipt.id,),
        case.context,
    )
    assert documents == []
    assert unavailable == [
        {"report_version_id": case.receipt.id, "code": "raw_report_binding_unavailable"}
    ]


@pytest.mark.parametrize("report_documents", [False], indirect=True)
def test_registered_primary_output_is_read_without_a_delivery_wrapper(report_documents):
    case = report_documents
    run = case.snapshot.experiment_executions[0].model_copy(
        update={"artifacts": ({"artifact_id": case.raw.id},)}
    )
    snapshot = case.snapshot.model_copy(update={"experiment_executions": (run,)})
    documents, unavailable = dashboard_report_documents(
        case.versions,
        "conversation",
        (case.raw.id,),
        case.context,
        snapshot=snapshot,
        project_node_id="inspect",
        storage_factory=case.factory,
    )
    assert unavailable == []
    assert documents[0]["data"] == case.body
    assert documents[0]["role"] == "primary_report"


@pytest.mark.parametrize("report_documents", [True], indirect=True)
@pytest.mark.parametrize("failure", ["credentials", "oversized", "invalid"])
def test_raw_report_failure_does_not_fall_back_to_receipt(report_documents, failure):
    case = report_documents
    if failure == "credentials":
        case.factory.side_effect = PermissionError("Login required")
    else:
        case.storage.read_bounded.return_value = (
            b'{"content":"' + b"x" * (48 * 1024) + b'"}'
            if failure == "oversized"
            else b"not json"
        )
    documents, unavailable = dashboard_report_documents(
        case.versions,
        "conversation",
        (case.receipt.id,),
        case.context,
        snapshot=case.snapshot,
        project_node_id="inspect",
        storage_factory=case.factory,
    )
    assert documents == []
    assert unavailable[0]["code"] == "unreadable_invalid_or_oversized_document"
