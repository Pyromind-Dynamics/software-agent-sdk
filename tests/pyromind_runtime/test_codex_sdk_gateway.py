from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from harness_adapter.codex_adapter.sdk_gateway import PlatformSDKGateway
from harness_adapter.codex_adapter.sdk_tunnel import SDKReply, SDKRequest
from harness_adapter.submission_ledger import (
    SubmissionLedger,
    SubmissionOwner,
    SubmissionUncertain,
)
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    TaskCorrelation,
)


@pytest.fixture
def sdk_gateway(tmp_path):
    correlation = TaskCorrelation(
        conversation_id="gateway-test", task_kind="workflow_run", cluster="cn-east-1"
    )
    owner = SubmissionOwner(
        conversation_id="gateway-test",
        user_id="42",
        profile_id="test",
        cluster="cn-east-1",
    )
    calls = []
    state = {"authorized": True, "uncertain": False, "context_available": True}

    async def context():
        if not state["context_available"]:
            raise PermissionError("conversation is no longer authorized")
        return {
            "PYROMIND_TASK_CONTEXTS": json.dumps(
                {"workflow_run": correlation.to_out_id()}
            ),
            "PYROMIND_TASK_ASSOCIATIONS": "[]",
            "PYROMIND_PROJECT_EXECUTIONS": "[]",
        }

    async def guard(payload, address):
        assert address == correlation
        if not state["authorized"]:
            raise PermissionError("plan is no longer authorized")

    async def forward(request):
        calls.append(request)
        if state["uncertain"]:
            raise OSError("lost acknowledgement")
        return SDKReply(
            200,
            {
                "success": True,
                "data": {
                    "task_id": "task-verified",
                    "name": "probe",
                    "status": "pending",
                    "workflow": {"command": "server-only-command"},
                },
            },
        )

    async def record(payload, receipt, address):
        assert receipt.task_id == "task-verified"

    gateway = PlatformSDKGateway(
        owner=owner,
        ledger=SubmissionLedger(tmp_path / "submissions", owner),
        context_provider=context,
        forward=forward,
        guard_submission=guard,
        record_receipt=record,
    )
    request = SDKRequest(
        method="POST",
        path="/studio/tasks",
        cluster="cn-east-1",
        body={
            "name": "probe",
            "workflow": {"nodes": [], "edges": []},
            "out_id": correlation.to_out_id(),
        },
    )
    return gateway, request, calls, state


async def test_sdk_submit_replays_only_its_receipt_and_rechecks_policy(sdk_gateway):
    gateway, request, calls, state = sdk_gateway
    first = await gateway.handle(request)
    assert await gateway.handle(request) == first
    assert len(calls) == 1
    assert "server-only-command" not in json.dumps(first.body)
    state["authorized"] = False
    with pytest.raises(PermissionError):
        await gateway.handle(request)
    assert len(calls) == 1


async def test_accepted_receipt_can_replay_after_its_task_leaves_the_queue(
    sdk_gateway, monkeypatch
):
    gateway, request, calls, _ = sdk_gateway
    receipt = await gateway.handle(request)
    monkeypatch.setattr(
        gateway,
        "_context",
        AsyncMock(
            return_value={
                "PYROMIND_TASK_CONTEXTS": "{}",
                "PYROMIND_PROJECT_EXECUTIONS": "[]",
                "PYROMIND_TASK_ASSOCIATIONS": '[{"task_id":"task-verified"}]',
            }
        ),
    )
    assert await gateway.handle(request) == receipt
    assert len(calls) == 1
    gateway._context.return_value["PYROMIND_TASK_ASSOCIATIONS"] = "[]"
    with pytest.raises(PermissionError):
        await gateway.handle(request)
    assert len(calls) == 1


async def test_unregistered_receipt_blocks_a_new_address_until_reconciliation(
    sdk_gateway, monkeypatch
):
    gateway, request, calls, _ = sdk_gateway
    monkeypatch.setattr(
        gateway,
        "_record",
        AsyncMock(side_effect=RuntimeError("projection interrupted")),
    )
    with pytest.raises(RuntimeError, match="projection interrupted"):
        await gateway.handle(request)
    address = TaskCorrelation.model_validate_json(request.body["out_id"])
    renewed = address.model_copy(update={"origin_run_id": "new-turn"}).to_out_id()
    original_context = gateway._context
    monkeypatch.setattr(
        gateway,
        "_context",
        AsyncMock(
            return_value={
                "PYROMIND_TASK_CONTEXTS": json.dumps({"workflow_run": renewed})
            }
        ),
    )
    with pytest.raises(SubmissionUncertain, match="earlier accepted"):
        await gateway.handle(
            request.model_copy(update={"body": {**request.body, "out_id": renewed}})
        )
    assert len(calls) == 1
    monkeypatch.setattr(gateway, "_context", original_context)
    monkeypatch.setattr(gateway, "_record", AsyncMock())
    reply = await gateway.handle(request)
    assert reply.body["data"]["task_id"] == "task-verified"
    assert len(calls) == 1


async def test_historical_receipt_cannot_rebind_a_new_project_attempt(
    sdk_gateway, monkeypatch
):
    gateway, request, calls, _ = sdk_gateway
    reference = ProjectTaskReference(
        project_id="project", task_id="train", attempt=1, plan_sequence=1
    )
    address = (
        TaskCorrelation.model_validate_json(request.body["out_id"])
        .model_copy(update={"execution": reference})
        .to_out_id()
    )
    request = request.model_copy(update={"body": {**request.body, "out_id": address}})
    entry = {
        "project_id": "project",
        "task_id": "train",
        "attempt": 1,
        "out_ids": {"workflow_run": address},
        "is_current_turn": True,
        "platform_task_ids": [],
    }
    context = {
        "PYROMIND_TASK_CONTEXTS": "{}",
        "PYROMIND_PROJECT_EXECUTIONS": json.dumps([entry]),
        "PYROMIND_TASK_ASSOCIATIONS": "[]",
    }
    monkeypatch.setattr(gateway, "_context", AsyncMock(return_value=context))
    guard = AsyncMock()
    monkeypatch.setattr(gateway, "_guard", guard)
    await gateway.handle(request)
    context["PYROMIND_PROJECT_EXECUTIONS"] = json.dumps(
        [{**entry, "attempt": 2, "out_ids": {}}]
    )
    context["PYROMIND_TASK_ASSOCIATIONS"] = '[{"task_id":"task-verified"}]'
    with pytest.raises(PermissionError, match="Historical"):
        await gateway.handle(request)
    guard.assert_awaited_once()
    assert len(calls) == 1


@pytest.mark.parametrize("current", [None, False, True])
async def test_project_create_requires_current_turn(sdk_gateway, monkeypatch, current):
    gateway, request, calls, _ = sdk_gateway
    entry = {
        "project_id": "project",
        "task_id": "train",
        "attempt": 1,
        "out_ids": {"workflow_run": request.body["out_id"]},
    }
    if current is not None:
        entry["is_current_turn"] = current
    monkeypatch.setattr(
        gateway,
        "_context",
        AsyncMock(
            return_value={
                "PYROMIND_TASK_CONTEXTS": json.dumps(entry["out_ids"]),
                "PYROMIND_PROJECT_EXECUTIONS": json.dumps([entry]),
            }
        ),
    )
    if current:
        await gateway.handle(request)
        assert len(calls) == 1
    else:
        with pytest.raises(PermissionError):
            await gateway.handle(request)
        assert not calls


async def test_context_endpoint_returns_only_current_task_authorization(
    sdk_gateway, monkeypatch
):
    gateway, _, calls, _ = sdk_gateway
    monkeypatch.setattr(
        gateway,
        "_context",
        AsyncMock(
            return_value={
                "PYROMIND_TASK_CONTEXTS": '{"workflow_run":"new-context"}',
                "PYROMIND_API_KEY": "forbidden-key",
            }
        ),
    )
    reply = await gateway.handle(
        SDKRequest(method="GET", path="/__context", cluster="cn-east-1")
    )
    assert reply.body["data"]["PYROMIND_TASK_CONTEXTS"] == (
        '{"workflow_run":"new-context"}'
    )
    assert "forbidden-key" not in json.dumps(reply.body)
    assert not calls


async def test_node_metadata_preserves_schema_field_names(sdk_gateway, monkeypatch):
    gateway, _, _, _ = sdk_gateway
    schema = {"success": True, "data": {"tokenizer": {"type": "string"}}}
    monkeypatch.setattr(
        gateway, "_forward", AsyncMock(return_value=SDKReply(200, schema))
    )
    reply = await gateway.handle(
        SDKRequest(
            method="GET", path="/nodes?names=ModelTrainSFTNode", cluster="cn-east-1"
        )
    )
    assert reply.body == schema


async def test_node_metadata_removes_credential_defaults_without_mutating_schema(
    sdk_gateway, monkeypatch
):
    gateway, _, _, _ = sdk_gateway
    inputs = {
        "required": {
            "wandb_api_key": ["STRING", {"default": "private-wandb-key"}],
            "tokenizer": ["TOKENIZER", {}],
            "max_new_tokens": ["INT", {"default": 512}],
        },
        "optional": {"access_token": ["STRING", {"default": "private-token"}]},
    }
    schema = {"success": True, "data": {"nodes": [{"input": inputs}]}}
    monkeypatch.setattr(
        gateway, "_forward", AsyncMock(return_value=SDKReply(200, schema))
    )
    reply = await gateway.handle(
        SDKRequest(method="GET", path="/nodes", cluster="cn-east-1")
    )
    assert reply.body["data"]["nodes"][0]["input"] == {
        "required": {
            "wandb_api_key": ["STRING", {}],
            "tokenizer": ["TOKENIZER", {}],
            "max_new_tokens": ["INT", {"default": 512}],
        },
        "optional": {"access_token": ["STRING", {}]},
    }
    assert inputs["required"]["wandb_api_key"][1]["default"] == "private-wandb-key"
    assert "private-" not in json.dumps(reply.body)


@pytest.mark.parametrize("credential", ["inline-private-key", None, ""])
async def test_sdk_submission_rejects_literal_or_missing_wandb_reference(
    sdk_gateway, credential
):
    gateway, request, calls, _ = sdk_gateway
    body = dict(request.body)
    body["workflow"] = {
        "nodes": [
            {
                "data": {
                    "nodeType": "PyroMindWandbConfigBuilderNode",
                    "config": {"wandb_api_key": credential},
                }
            }
        ],
        "edges": [],
    }
    with pytest.raises(PermissionError, match="WANDB_API_KEY reference"):
        await gateway.handle(request.model_copy(update={"body": body}))
    assert not calls
    assert not gateway._ledger.receipts()


async def test_sdk_unknown_create_is_not_retried_after_reconnect(sdk_gateway):
    gateway, request, calls, state = sdk_gateway
    state["uncertain"] = True
    with pytest.raises(SubmissionUncertain):
        await gateway.handle(request)
    state["uncertain"] = False
    with pytest.raises(SubmissionUncertain):
        await gateway.handle(request)
    assert len(calls) == 1


async def test_queued_sdk_submit_checks_authorization_after_acquiring_its_lock(
    sdk_gateway,
):
    gateway, request, calls, state = sdk_gateway
    await gateway._submit_lock.acquire()
    queued = asyncio.create_task(gateway.handle(request))
    try:
        await asyncio.sleep(0)
        state["context_available"] = False
    finally:
        gateway._submit_lock.release()
    with pytest.raises(PermissionError):
        await queued
    assert not calls


@pytest.mark.parametrize(
    "target",
    [
        "https://other.invalid/studio/tasks",
        "//other.invalid/studio/tasks",
        "/studio/%74asks",
        "/studio/../find_access_key",
        "/find_access_key",
        "/storage_info",
        "/studio/tasks/foreign",
        "/studio/tasks?user_id=foreign",
    ],
)
async def test_sdk_rejects_secret_endpoints_and_foreign_targets(sdk_gateway, target):
    gateway, request, calls, _ = sdk_gateway
    with pytest.raises(PermissionError):
        await gateway.handle(
            request.model_copy(update={"method": "GET", "path": target, "body": None})
        )
    assert not calls


async def test_sdk_rejects_other_cluster_and_forged_submission_address(sdk_gateway):
    gateway, request, calls, state = sdk_gateway
    with pytest.raises(PermissionError):
        await gateway.handle(request.model_copy(update={"cluster": "us-west-2"}))
    body = dict(request.body)
    body["out_id"] = TaskCorrelation(
        conversation_id="foreign", task_kind="workflow_run", cluster="cn-east-1"
    ).to_out_id()
    with pytest.raises(PermissionError):
        await gateway.handle(request.model_copy(update={"body": body}))
    state["context_available"] = False
    with pytest.raises(PermissionError):
        await gateway.handle(request)
    assert not calls


async def test_sdk_reads_only_associated_task_metadata(sdk_gateway):
    gateway, request, calls, _ = sdk_gateway
    await gateway.handle(request)
    response = await gateway.handle(
        SDKRequest(
            method="GET", path="/studio/tasks/task-verified", cluster="cn-east-1"
        )
    )
    assert response.status == 200
    assert "workflow" not in response.body["data"]
    assert len(calls) == 2


async def test_sdk_node_output_masks_encoded_credentials_after_a_new_lease(
    sdk_gateway, monkeypatch
):
    gateway, request, _, _ = sdk_gateway
    await gateway.handle(request)
    value = json.dumps(
        {
            "WANDB_API_KEY": "old-worker-key",
            "config": {"api_key": "another-private-key", "project": "test"},
        }
    )
    monkeypatch.setattr(
        gateway,
        "_forward",
        AsyncMock(
            return_value=SDKReply(
                200,
                {
                    "success": True,
                    "data": {"parameters": [{"name": "wandb_config", "value": value}]},
                },
            )
        ),
    )
    reply = await gateway.handle(
        SDKRequest(
            method="GET",
            path="/studio/tasks/task-verified/nodes/wandb/output",
            cluster="cn-east-1",
        )
    )
    output = json.loads(reply.body["data"]["parameters"][0]["value"])
    assert output == {
        "WANDB_API_KEY": "<redacted>",
        "config": {"api_key": "<redacted>", "project": "test"},
    }
    assert "old-worker-key" not in json.dumps(reply.body)
    assert "another-private-key" not in json.dumps(reply.body)
