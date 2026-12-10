from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from harness_adapter.submission_ledger import (
    SubmissionLedger,
    SubmissionOwner,
    SubmissionReceipt,
    SubmissionRejected,
    SubmissionUncertain,
)
from pyromind_runtime.domain.content import JsonObject


@pytest.fixture
def ledger_setup(tmp_path):
    owner = SubmissionOwner(
        user_id="owner",
        profile_id="agent-a",
        cluster="cluster#pre",
        conversation_id="conversation-1",
    )
    receipt = SubmissionReceipt(task_id="task-1", name="train", status="pending")
    return tmp_path / "receipts", owner, receipt


async def test_concurrent_create_and_new_worker_replay_the_same_receipt(ledger_setup):
    root, owner, receipt = ledger_setup
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def create(payload):
        calls.append(payload)
        entered.set()
        await release.wait()
        return receipt

    payload = {"out_id": "approved-attempt-1", "workflow": {"name": "train"}}
    first = asyncio.create_task(
        SubmissionLedger(root, owner).submit(
            payload, authorized_out_ids={payload["out_id"]}, create=create
        )
    )
    try:
        await entered.wait()
        second = asyncio.create_task(
            SubmissionLedger(root, owner).submit(
                payload, authorized_out_ids={payload["out_id"]}, create=create
            )
        )
        release.set()
        results = await asyncio.gather(first, second)
        assert results == [receipt, receipt]
        assert calls == [payload]
        different = {**payload, "workflow": {"name": "another-train"}}
        with pytest.raises(ValueError, match="another request"):
            await SubmissionLedger(root, owner).submit(
                different, authorized_out_ids={payload["out_id"]}, create=create
            )
    finally:
        release.set()
        await first


async def test_response_loss_needs_verified_platform_receipt(ledger_setup):
    root, owner, receipt = ledger_setup
    payload = {"out_id": "approved-1", "workflow": {"secret": "never-persist-this"}}
    create = AsyncMock(side_effect=TimeoutError)
    with pytest.raises(SubmissionUncertain):
        await SubmissionLedger(root, owner).submit(
            payload, authorized_out_ids={"approved-1"}, create=create
        )
    new_worker = SubmissionLedger(root, owner)
    with pytest.raises(SubmissionUncertain):
        await new_worker.submit(
            payload, authorized_out_ids={"approved-1"}, create=create
        )
    with pytest.raises(SubmissionUncertain, match="earlier"):
        await new_worker.submit(
            {"out_id": "renewed-address"},
            authorized_out_ids={"renewed-address"},
            create=create,
        )
    create.assert_awaited_once()
    await new_worker.accept_verified_receipt("approved-1", receipt)
    assert (
        await new_worker.submit(
            payload, authorized_out_ids={"approved-1"}, create=create
        )
        == receipt
    )
    assert all("never-persist-this" not in p.read_text() for p in root.glob("*.json"))


async def test_early_callback_preserves_the_concurrent_create_receipt(ledger_setup):
    root, owner, receipt = ledger_setup
    ledger = SubmissionLedger(root, owner)
    callbacks: list[asyncio.Task[None]] = []

    async def create(payload):
        callbacks.append(
            asyncio.create_task(
                ledger.accept_verified_receipt(
                    "approved-1",
                    receipt.model_copy(
                        update={"name": "Recovered", "status": "succeeded"}
                    ),
                )
            )
        )
        await asyncio.sleep(0)
        return receipt

    assert (
        await ledger.submit(
            {"out_id": "approved-1"}, authorized_out_ids={"approved-1"}, create=create
        )
        == receipt
    )
    assert len(callbacks) == 1
    await callbacks[0]
    assert ledger.receipt_for("approved-1") == receipt
    with pytest.raises(ValueError, match="conflicts"):
        await ledger.accept_verified_receipt(
            "approved-1", receipt.model_copy(update={"task_id": "another-task"})
        )


async def test_cancelled_inflight_create_is_not_reissued(ledger_setup):
    root, owner, receipt = ledger_setup
    started = asyncio.Event()

    async def create(payload):
        started.set()
        await asyncio.Future()
        return receipt

    payload: JsonObject = {"out_id": "approved-1"}
    task = asyncio.create_task(
        SubmissionLedger(root, owner).submit(
            payload, authorized_out_ids={"approved-1"}, create=create
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(SubmissionUncertain):
        await SubmissionLedger(root, owner).submit(
            payload, authorized_out_ids={"approved-1"}, create=create
        )


async def test_rejected_submission_allows_an_authorized_correction(ledger_setup):
    root, owner, receipt = ledger_setup
    create = AsyncMock(side_effect=SubmissionRejected(422))
    ledger = SubmissionLedger(root, owner)
    with pytest.raises(SubmissionRejected):
        await ledger.submit(
            {"out_id": "approved-1"}, authorized_out_ids={"approved-1"}, create=create
        )
    create.side_effect = None
    create.return_value = receipt
    assert (
        await ledger.submit(
            {"out_id": "approved-1", "workflow": {"corrected": True}},
            authorized_out_ids={"approved-1"},
            create=create,
        )
        == receipt
    )


async def test_owner_and_current_task_scope_are_enforced_on_replay(ledger_setup):
    root, owner, receipt = ledger_setup
    payload: JsonObject = {"out_id": "approved-1"}
    create = AsyncMock(return_value=receipt)
    await SubmissionLedger(root, owner).submit(
        payload, authorized_out_ids={"approved-1"}, create=create
    )
    for changes in (
        {"user_id": "other"},
        {"profile_id": "agent-b"},
        {"cluster": "other#pre"},
        {"conversation_id": "conversation-2"},
    ):
        other = SubmissionLedger(root, owner.model_copy(update=changes))
        with pytest.raises(PermissionError):
            await other.submit(
                payload, authorized_out_ids={"approved-1"}, create=create
            )
    with pytest.raises(PermissionError):
        await SubmissionLedger(root, owner).submit(
            payload, authorized_out_ids=set(), create=create
        )
    create.assert_awaited_once()
