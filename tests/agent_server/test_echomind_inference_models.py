import asyncio
from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pyromind_sdk.client.base import PyroMindAPIError

from pyromind_agent_server.echomind_inference_models import (
    InferenceModelPreparer,
    ModelPreparationError,
)
from pyromind_agent_server.echomind_resource_proposals import prepare_runtime_resources
from pyromind_agent_server.echomind_runtime_contracts import (
    RuntimeCredentialUnavailableError,
    RuntimeSubmissionNotAttemptedError,
)
from pyromind_agent_server.echomind_runtime_slots import (
    RuntimeSlot,
    RuntimeSlotEnsureError,
    RuntimeSlotStore,
    ServingInferenceRuntime,
)
from pyromind_agent_server.echomind_train_runtime import (
    TrainTaskState,
    TrainWorkflowBackend,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_resources import (
    RuntimeModelPreparationPlan,
    RuntimeResourceProposalArguments,
)
from pyromind_runtime.domain.versions import fingerprint
from pyromind_runtime.ports.storage import WorkflowStorageReader

from .test_echomind_resource_proposals import (
    resource_proposal_setup as resource_proposal_setup,
)


@pytest.fixture
def freeze_preparation_plan():
    def freeze(workflow):
        digest = fingerprint(workflow)
        return RuntimeModelPreparationPlan(
            workflow_path=f"public_data/workflow-validation/{digest}.json",
            workflow_sha256=digest,
            workflow=workflow,
            output_model_path="/workspace/deployment/complete-model",
        )

    return freeze


@pytest.fixture
def inference_preparation(resource_proposal_setup, freeze_preparation_plan):
    root, project, release = resource_proposal_setup
    base_setup = prepare_runtime_resources(
        root,
        project,
        release,
        RuntimeResourceProposalArguments(model_name="serving", gpu_card="H20"),
    ).setup
    config = base_setup.serving_inference_create
    assert config is not None
    validated = {
        "name": "validated preparation",
        "nodes": [
            {
                "id": "prepare",
                "data": {
                    "nodeType": "CustomCommandCPUNode",
                    "config": {
                        "command": "python3 /workspace/prepare_model.py "
                        "--output-dir /workspace/deployment/complete-model",
                        "cpu": 8,
                        "memory": 64,
                    },
                },
            }
        ],
        "edges": [],
    }
    plan = freeze_preparation_plan(validated)
    adapter_setup = base_setup.model_copy(
        update={
            "serving_inference_create": config.model_copy(
                update={"model_path": "/workspace/train/adapter"}
            ),
            "model_preparation": plan,
        }
    )
    files = {
        "/models/approved-base": {"config.json", "model.safetensors"},
        "/train/full": {"config.json", "model.safetensors"},
        "/train/adapter": {"adapter_config.json", "adapter_model.safetensors"},
    }
    storage = Mock(spec=WorkflowStorageReader)
    storage.list.side_effect = lambda path: files.get(
        path.removeprefix("/workspace").rstrip("/"), set()
    )
    backend = Mock(spec=TrainWorkflowBackend)
    backend.find_task_by_name.return_value = None
    backend.submit_workflow.return_value = "merge-1"
    backend.query_task.return_value = TrainTaskState(
        status="running", message="Preparation is running"
    )
    context = RequestContext(
        user_id=project.project.owner_user_id, x_cluster=project.project.cluster
    )

    def create():
        return InferenceModelPreparer(root, storage=storage, backend=backend)

    async def prepare(setup=adapter_setup, *, retry_failed=False):
        return await create().prepare(
            project, release, setup, context, retry_failed=retry_failed
        )

    return SimpleNamespace(
        project=project,
        release=release,
        base_setup=base_setup,
        adapter_setup=adapter_setup,
        backend=backend,
        files=files,
        validated=validated,
        plan=plan,
        freeze_plan=freeze_preparation_plan,
        preparer=create(),
        context=context,
        prepare=prepare,
        store=RuntimeSlotStore(root),
        storage=storage,
    )


@pytest.mark.parametrize("explicit_full", [False, True])
async def test_full_model_bypasses_preparation_backend(
    inference_preparation, explicit_full
):
    case = inference_preparation
    setup = case.base_setup
    if explicit_full:
        config = setup.serving_inference_create
        assert config is not None
        setup = setup.model_copy(
            update={
                "serving_inference_create": config.model_copy(
                    update={"model_path": "/workspace/train/full"}
                )
            }
        )
    assert await case.prepare(setup) is setup
    assert case.backend.mock_calls == []


async def test_adapter_without_a_plan_requests_resource_planning(inference_preparation):
    case = inference_preparation
    setup = case.adapter_setup.model_copy(update={"model_preparation": None})
    with pytest.raises(ModelPreparationError) as failure:
        await case.prepare(setup)
    assert failure.value.phase == "planning"
    assert failure.value.code == "model_preparation_required"
    assert case.backend.mock_calls == []
    assert case.store.load_optional(case.project.project.project_id) is None


async def test_frozen_preparation_does_not_require_project_base_model_metadata(
    inference_preparation,
):
    case = inference_preparation
    release = case.release.model_copy(update={"nodes": []})
    assert (
        await case.preparer.prepare(
            case.project, release, case.adapter_setup, case.context
        )
        is None
    )
    spec = case.backend.submit_workflow.call_args.kwargs["spec"]
    assert spec.workflow == case.plan.workflow
    saved = case.store.load(case.project.project.project_id).model_preparation
    assert saved is not None and saved.base_model_uri is None
    assert saved.workflow_path == case.plan.workflow_path
    assert saved.workflow_sha256 == case.plan.workflow_sha256


async def test_frozen_preparation_is_submitted_once_and_restored_before_deploying(
    inference_preparation,
):
    case = inference_preparation
    initial = RuntimeSlot(
        project_id=case.project.project.project_id,
        updated_at=datetime(2020, 1, 1, tzinfo=UTC),
    )
    case.store.save(initial)
    original = deepcopy(case.validated)

    def submit(*, spec, request_context):
        slot = case.store.load(case.project.project.project_id)
        assert slot.active_release_id == case.release.release_id
        assert slot.updated_at > initial.updated_at
        saved = slot.model_preparation
        assert saved is not None and saved.submission_pending
        assert saved.task_id is None and saved.task_name == spec.task_name
        assert saved.workflow == original
        assert spec.workflow_prepared and spec.workflow == original
        assert spec.output_uri == case.plan.output_model_path
        return "merge-1"

    case.backend.submit_workflow.side_effect = submit
    assert await case.prepare() is None
    pending = case.store.load(case.project.project.project_id).model_preparation
    assert pending is not None and pending.task_id == "merge-1"
    assert pending.plan_digest is not None
    spec = case.backend.submit_workflow.call_args.kwargs["spec"]
    assert len(spec.task_name) <= 42
    assert spec.artifact_selection == "merged_model"
    assert case.validated == original
    case.backend.query_task.return_value = TrainTaskState(
        status="succeeded",
        message="Complete model verified",
        output_uri=pending.output_uri,
    )
    effective = await case.prepare()
    assert effective is not None and effective.serving_inference_create is not None
    assert effective.serving_inference_create.model_path == pending.output_uri
    assert effective.model_preparation is None
    assert await case.prepare() == effective
    case.backend.submit_workflow.assert_called_once()
    assert case.plan.workflow == original
    completed = case.store.load(case.project.project.project_id).model_preparation
    assert completed is not None and completed.status == "succeeded"
    assert completed.workflow == original


async def test_uncertain_preparation_reconciles_without_submitting_again(
    inference_preparation,
):
    case = inference_preparation
    case.backend.submit_workflow.side_effect = RuntimeError("submission result unknown")
    assert await case.prepare() is None
    pending = case.store.load(case.project.project.project_id).model_preparation
    assert (
        pending is not None
        and pending.submission_pending
        and pending.status == "uncertain"
    )
    assert await case.prepare() is None
    case.backend.submit_workflow.assert_called_once()
    case.backend.find_task_by_name.return_value = "merge-recovered"
    case.backend.query_task.return_value = TrainTaskState(
        status="succeeded",
        message="Complete model verified",
        output_uri=pending.output_uri,
    )
    assert await case.prepare() is not None
    assert case.backend.query_task.call_args.kwargs["task_id"] == "merge-recovered"
    case.backend.submit_workflow.assert_called_once()


async def test_submission_preserves_safe_platform_rejection(inference_preparation):
    case = inference_preparation
    case.backend.submit_workflow.side_effect = PyroMindAPIError(
        "The workflow name is invalid; api_key='private-owner-credential'",
        status_code=400,
    )
    with pytest.raises(ModelPreparationError, match="HTTP 400") as error:
        await case.prepare()
    assert error.value.phase == "submission"
    assert error.value.details["http_status"] == 400
    failed = case.store.load(case.project.project.project_id)
    assert (
        failed.model_preparation is not None
        and failed.model_preparation.status == "failed"
    )
    assert not failed.model_preparation.submission_pending
    assert "The workflow name is invalid" in str(error.value)
    assert "private-owner-credential" not in failed.model_dump_json() + str(error.value)


async def test_task_names_are_scoped_to_each_project(inference_preparation):
    case = inference_preparation
    assert await case.prepare() is None
    original = case.backend.submit_workflow.call_args.kwargs["spec"].task_name
    other_id = "a" * 32
    other = case.project.model_copy(
        update={
            "project": case.project.project.model_copy(update={"project_id": other_id})
        }
    )
    release = case.release.model_copy(update={"project_id": other_id})
    assert (
        await case.preparer.prepare(other, release, case.adapter_setup, case.context)
        is None
    )
    name = case.backend.submit_workflow.call_args.kwargs["spec"].task_name
    assert name != original and len(name) <= 42


async def test_failed_preparation_requires_explicit_retry(inference_preparation):
    case = inference_preparation
    assert await case.prepare() is None
    original = case.backend.submit_workflow.call_args.kwargs["spec"]
    case.backend.query_task.return_value = TrainTaskState(
        status="failed",
        message="Merged model files are incomplete; token='synthetic-private-token'",
        failure_category="validation",
    )
    with pytest.raises(ModelPreparationError) as failure:
        await case.prepare()
    assert failure.value.phase == "artifact_verification"
    assert failure.value.details["task_id"] == "merge-1"
    assert failure.value.details["failure_category"] == "validation"
    assert "Merged model files are incomplete" in str(failure.value)
    failed = case.store.load(case.project.project.project_id)
    assert failed.status == "failed" and failed.error
    assert "synthetic-private-token" not in failed.model_dump_json() + str(
        failure.value
    )
    with pytest.raises(ModelPreparationError):
        await case.prepare()
    case.backend.submit_workflow.assert_called_once()
    case.backend.submit_workflow.return_value = "merge-2"
    case.backend.query_task.return_value = TrainTaskState(
        status="running", message="Preparation is running"
    )
    assert await case.prepare(retry_failed=True) is None
    retried = case.store.load(case.project.project.project_id).model_preparation
    assert retried is not None and retried.attempt == 2 and retried.task_id == "merge-2"
    assert retried.task_name != original.task_name
    assert case.backend.submit_workflow.call_count == 2


async def test_concurrent_preparers_submit_only_once(inference_preparation):
    case = inference_preparation
    results = await asyncio.gather(
        case.prepare(), case.prepare(), return_exceptions=True
    )
    assert any(result is None for result in results)
    assert all(
        result is None or isinstance(result, RuntimeSlotEnsureError)
        for result in results
    )
    case.backend.submit_workflow.assert_called_once()


@pytest.mark.parametrize(
    "error",
    [
        RuntimeCredentialUnavailableError("refresh credentials"),
        RuntimeSubmissionNotAttemptedError("no create"),
    ],
)
async def test_not_attempted_submission_can_resume_the_same_attempt(
    inference_preparation, error
):
    case = inference_preparation
    case.backend.submit_workflow.side_effect = error
    with pytest.raises(ModelPreparationError) as failure:
        await case.prepare()
    assert failure.value.code == "submission_not_attempted"
    pending = case.store.load(case.project.project.project_id).model_preparation
    assert (
        pending is not None
        and pending.status == "preparing"
        and not pending.submission_pending
    )
    case.backend.submit_workflow.side_effect = None
    assert await case.prepare() is None
    state = case.store.load(case.project.project.project_id).model_preparation
    assert (
        state is not None
        and state.task_id == "merge-1"
        and state.attempt == pending.attempt
    )
    assert state.task_name == pending.task_name


@pytest.mark.parametrize("status", ["succeeded", "failed", "running", "uncertain"])
async def test_new_graph_replaces_only_terminal_preparation(
    inference_preparation, status
):
    case = inference_preparation
    assert await case.prepare() is None
    slot = case.store.load(case.project.project.project_id)
    preparation = slot.model_preparation
    assert preparation is not None
    saved = slot.model_copy(
        update={
            "model_preparation": preparation.model_copy(
                update={"status": status, "submission_pending": status == "uncertain"}
            )
        }
    )
    case.store.save(saved)
    revised = deepcopy(case.validated)
    revised["nodes"][0]["data"]["config"]["command"] += " --verified-revision"
    plan = case.freeze_plan(revised)
    setup = case.adapter_setup.model_copy(update={"model_preparation": plan})
    case.backend.reset_mock()
    if status in {"running", "uncertain"}:
        with pytest.raises(RuntimeSlotEnsureError, match="existing model preparation"):
            await case.prepare(setup)
        assert case.store.load(case.project.project.project_id) == saved
        assert case.backend.mock_calls == []
    else:
        assert await case.prepare(setup) is None
        spec = case.backend.submit_workflow.call_args.kwargs["spec"]
        assert spec.workflow == revised and spec.workflow != case.validated
        replacement = case.store.load(case.project.project.project_id).model_preparation
        assert replacement is not None and replacement.attempt == 2
        assert replacement.plan_digest != preparation.plan_digest
        assert replacement.task_name != preparation.task_name


async def test_existing_inference_conflict_is_rejected_before_preparation(
    inference_preparation,
):
    case = inference_preparation
    case.store.save(
        RuntimeSlot(
            project_id=case.project.project.project_id,
            serving_inference=ServingInferenceRuntime(
                resource_id="already-serving", model_uri="/workspace/models/old"
            ),
            serving_inference_create=case.base_setup.serving_inference_create,
        )
    )
    with pytest.raises(RuntimeSlotEnsureError):
        await case.prepare()
    assert case.backend.mock_calls == []


@pytest.mark.parametrize("status", ["succeeded", "failed", "running", "uncertain"])
async def test_full_model_switch_clears_only_finished_preparation(
    inference_preparation, status
):
    case = inference_preparation
    assert await case.prepare() is None
    slot = case.store.load(case.project.project.project_id)
    preparation = slot.model_preparation
    assert preparation is not None
    saved = slot.model_copy(
        update={
            "model_preparation": preparation.model_copy(
                update={"status": status, "submission_pending": status == "uncertain"}
            ),
            "error": "Previous preparation diagnostic",
            "updated_at": datetime(2020, 1, 1, tzinfo=UTC),
        }
    )
    case.store.save(saved)
    case.backend.reset_mock()
    if status in {"running", "uncertain"}:
        with pytest.raises(RuntimeSlotEnsureError, match="existing model preparation"):
            await case.prepare(case.base_setup)
        assert case.store.load(case.project.project.project_id) == saved
    else:
        assert await case.prepare(case.base_setup) is case.base_setup
        cleared = case.store.load(case.project.project.project_id)
        assert cleared.model_preparation is None and cleared.error is None
        assert cleared.updated_at > saved.updated_at
    assert case.backend.mock_calls == []


async def test_missing_model_without_a_plan_does_not_submit(inference_preparation):
    case = inference_preparation
    case.files["/train/adapter"] = set()
    setup = case.adapter_setup.model_copy(update={"model_preparation": None})
    with pytest.raises(ModelPreparationError) as failure:
        await case.prepare(setup)
    assert failure.value.code == "model_configuration_missing"
    case.backend.submit_workflow.assert_not_called()


async def test_successful_task_with_wrong_output_is_not_deployable(
    inference_preparation,
):
    case = inference_preparation
    assert await case.prepare() is None
    case.backend.query_task.return_value = TrainTaskState(
        status="succeeded",
        message="Platform completed",
        output_uri="/workspace/unrelated-model",
    )
    with pytest.raises(ModelPreparationError) as failure:
        await case.prepare()
    assert failure.value.phase == "artifact_verification"
    assert failure.value.code == "model_output_mismatch"
    assert case.store.load(case.project.project.project_id).status == "failed"
