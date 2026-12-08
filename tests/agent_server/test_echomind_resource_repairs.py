from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from pyromind_sdk.client.base import PyroMindAPIError

from pyromind_agent_server.echomind_inference_models import ModelPreparationError
from pyromind_agent_server.echomind_resource_repairs import (
    record_resource_setup_failure,
    refresh_resource_repair_status,
    request_resource_setup_repair,
)
from pyromind_agent_server.echomind_runtime_slots import (
    InferenceModelPreparation,
    RuntimeResourcePending,
    ServingInferenceRuntime,
)
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.snapshot import ConversationSnapshot, ExternalTaskState

from .test_echomind_inference_model_routes import (
    model_deployment_setup as model_deployment_setup,
)
from .test_echomind_resource_proposals import (
    resource_proposal_setup as resource_proposal_setup,
)


@pytest.fixture
async def failed_resource_setup(model_deployment_setup):
    project, release, setup, service, _, context, _ = model_deployment_setup
    context = replace(context, cookie="auth_token=private-login-value")
    error = ModelPreparationError(
        "validation",
        "resources_unavailable",
        "GPU not available; private-login-value",
        {"http_status": 400},
    )
    slot = await record_resource_setup_failure(
        service.store, project, release, setup, error, context, "proposal-one"
    )
    runtime = Mock(spec=ConversationRuntime)
    runtime.request_echomind_resource_repair = AsyncMock()
    return project, release, setup, service.store, context, slot, runtime


async def test_resource_failure_preserves_phase_and_notifies_main_once(
    failed_resource_setup,
):
    project, _, _, store, context, slot, runtime = failed_resource_setup
    failure = slot.resource_failure
    assert failure is not None and failure.phase == "validation"
    assert failure.code == "resources_unavailable"
    assert failure.details["http_status"] == 400
    assert not failure.retryable
    assert "private-login-value" not in slot.model_dump_json()

    working = await request_resource_setup_repair(store, project, runtime, context)
    assert working.resource_repair is not None
    assert working.resource_repair.status == "working"
    assert (
        await request_resource_setup_repair(store, project, runtime, context) == working
    )
    runtime.request_echomind_resource_repair.assert_awaited_once()
    call = runtime.request_echomind_resource_repair.call_args
    assert call.args == (project.project.conversation_id,)
    assert call.kwargs["failure_id"] == failure.failure_id
    assert call.kwargs["evidence"]["failure"]["proposal_digest"] == "proposal-one"
    assert "private-login-value" not in str(call.kwargs["evidence"])


@pytest.mark.parametrize(
    "error",
    [
        ModelPreparationError(
            "validation",
            "storage_unavailable",
            "Temporary Storage failure",
            {"http_status": 502},
        ),
        PyroMindAPIError("Owner access needs renewal", status_code=401),
        PyroMindAPIError("Temporary platform failure", status_code=502),
    ],
)
async def test_temporary_failure_keeps_the_proposal_retryable_without_agent_repair(
    failed_resource_setup, error
):
    project, release, setup, store, context, previous, _ = failed_resource_setup
    assert previous.resource_repair is not None
    slot = await record_resource_setup_failure(
        store, project, release, setup, error, context, "proposal-one"
    )
    assert slot.resource_failure is not None and slot.resource_failure.retryable
    assert slot.resource_failure.proposal_digest == "proposal-one"
    assert slot.resource_repair is None


async def test_known_resource_wait_clears_old_failure_and_blocked_agent_repair(
    failed_resource_setup,
):
    project, release, setup, store, context, previous, _ = failed_resource_setup
    assert previous.resource_repair is not None
    previous = store.save(
        previous.model_copy(
            update={
                "serving_inference": ServingInferenceRuntime(
                    resource_id="known-inference", model_uri="/workspace/model"
                ),
                "resource_repair": previous.resource_repair.model_copy(
                    update={"status": "blocked"}
                ),
            }
        )
    )
    slot = await record_resource_setup_failure(
        store,
        project,
        release,
        setup,
        RuntimeResourcePending("Continue setup to check the same resource"),
        context,
        "proposal-one",
    )
    assert slot.status == "degraded" and slot.error
    assert slot.resource_failure is None and slot.resource_repair is None
    assert slot.serving_inference == previous.serving_inference


async def test_unconfirmed_notification_retries_the_same_handoff(failed_resource_setup):
    project, _, _, store, context, _, runtime = failed_resource_setup
    runtime.request_echomind_resource_repair.side_effect = [TimeoutError(), None]

    pending = await request_resource_setup_repair(store, project, runtime, context)
    assert pending.resource_repair is not None
    assert pending.resource_repair.status == "pending"
    working = await request_resource_setup_repair(store, project, runtime, context)
    assert working.resource_repair is not None
    assert working.resource_repair.status == "working"
    assert working.resource_repair.command_id == pending.resource_repair.command_id
    calls = runtime.request_echomind_resource_repair.call_args_list
    assert calls[0].kwargs["failure_id"] == calls[1].kwargs["failure_id"]


async def test_uncertain_platform_submission_does_not_start_agent_repairs(
    model_deployment_setup,
):
    project, release, setup, service, _, context, slot = model_deployment_setup
    slot = service.store.save(
        slot.model_copy(
            update={
                "model_preparation": InferenceModelPreparation(
                    source_uri="/workspace/adapter",
                    base_model_uri="/workspace/base",
                    output_uri="/workspace/merged",
                    task_name="one-merge",
                    status="uncertain",
                    submission_pending=True,
                )
            }
        )
    )
    result = await record_resource_setup_failure(
        service.store,
        project,
        release,
        setup,
        ModelPreparationError(
            "validation",
            "storage_unavailable",
            "Temporary Storage failure",
            {"http_status": 502},
        ),
        context,
        "proposal-one",
    )
    assert result == slot
    assert result.resource_failure is None and result.resource_repair is None


@pytest.mark.parametrize(
    "pending_field",
    ["serving_inference_submission_pending", "tracer_submission_pending"],
)
async def test_uncertain_resource_creation_is_reconciled_without_agent_repairs(
    model_deployment_setup, pending_field
):
    project, release, setup, service, _, context, slot = model_deployment_setup
    slot = service.store.save(slot.model_copy(update={pending_field: True}))
    result = await record_resource_setup_failure(
        service.store,
        project,
        release,
        setup,
        PyroMindAPIError("Temporary platform failure", status_code=502),
        context,
        "proposal-one",
    )
    assert result == slot
    assert result.resource_failure is None and result.resource_repair is None


async def test_main_can_be_requested_again_after_ending_without_a_revised_plan(
    failed_resource_setup,
):
    project, _, _, store, context, _, runtime = failed_resource_setup
    working = await request_resource_setup_repair(store, project, runtime, context)
    repair = working.resource_repair
    assert repair is not None and repair.command_id is not None
    snapshot = ConversationSnapshot(
        conversation_id=project.project.conversation_id,
        capabilities=HarnessCapabilities(),
        status="idle",
        external_tasks=(
            ExternalTaskState(
                task_id=repair.command_id,
                kind="echomind_resource_repair",
                status="failed",
                submitted_at="now",
                updated_at="now",
                resume_pending=False,
            ),
        ),
    )
    blocked = await refresh_resource_repair_status(store, working, snapshot)
    assert blocked.resource_repair is not None
    assert blocked.resource_repair.status == "blocked"
    assert (
        await request_resource_setup_repair(store, project, runtime, context) == blocked
    )
    retried = await request_resource_setup_repair(
        store, project, runtime, context, retry=True
    )
    assert retried.resource_repair is not None
    assert retried.resource_repair.command_id != repair.command_id
    assert runtime.request_echomind_resource_repair.await_count == 2


@pytest.mark.parametrize("waiting", ["running", "confirmation", "callback"])
async def test_active_or_waiting_main_is_not_marked_as_missing_a_plan(
    failed_resource_setup, waiting
):
    project, _, _, store, context, _, runtime = failed_resource_setup
    working = await request_resource_setup_repair(store, project, runtime, context)
    repair = working.resource_repair
    assert repair is not None and repair.command_id is not None
    snapshot = ConversationSnapshot(
        conversation_id=project.project.conversation_id,
        capabilities=HarnessCapabilities(),
        status="waiting_for_confirmation" if waiting == "confirmation" else "running",
        active_run_id="resource-repair" if waiting == "running" else None,
        external_tasks=(
            ExternalTaskState(
                task_id=repair.command_id,
                kind="echomind_resource_repair",
                status="failed",
                submitted_at="now",
                updated_at="now",
                resume_pending=waiting == "callback",
            ),
        ),
    )
    assert await refresh_resource_repair_status(store, working, snapshot) == working
