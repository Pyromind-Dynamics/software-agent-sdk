import json
from hashlib import sha256
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import BackgroundTasks, HTTPException, Request
from filelock import AsyncFileLock
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.models import GpuInfo, InferenceJobResponse

from pyromind_agent_server import echomind_resource_preflight as preflight
from pyromind_agent_server.api import echomind_projects as project_api
from pyromind_agent_server.config import Config
from pyromind_agent_server.echomind_inference_models import ModelPreparationError
from pyromind_agent_server.echomind_resource_proposals import (
    prepare_runtime_resources,
    read_runtime_resource_proposal,
)
from pyromind_agent_server.echomind_runtime_slots import (
    EchoMindTracerProvider,
    RuntimeResourcePending,
    RuntimeSlot,
    RuntimeSlotEnsureError,
    RuntimeSlotStore,
    ServingInferenceRuntime,
)
from pyromind_agent_server.echomind_storage import project_directory
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_resources import RuntimeResourceProposalArguments
from pyromind_runtime.ports.storage import (
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)

from ..pyromind_runtime.test_native_evaluation_evidence import (
    approved_evidence as approved_evidence,
    evidence_store as evidence_store,
    inference_graph as inference_graph,
    native_evidence as native_evidence,
)
from .test_echomind_resource_proposals import (
    resource_proposal_setup as resource_proposal_setup,
)


@pytest.fixture
def model_deployment_setup(resource_proposal_setup, monkeypatch):
    root, project, release = resource_proposal_setup
    proposal = prepare_runtime_resources(
        root,
        project,
        release,
        RuntimeResourceProposalArguments(
            model_name="serving", model_path="/workspace/train/adapter", gpu_card="H20"
        ),
    )
    store = RuntimeSlotStore(root)
    slot = store.save(
        RuntimeSlot(
            project_id=project.project.project_id,
            active_release_id=release.release_id,
            status="initializing",
        )
    )
    service = Mock(store=store, setup=AsyncMock(return_value=slot))
    preparer = Mock(prepare=AsyncMock())
    monkeypatch.setattr(
        project_api, "build_inference_model_preparer", Mock(return_value=preparer)
    )
    monkeypatch.setattr(
        project_api, "_discover_tracer_batch_access", AsyncMock(return_value=slot)
    )
    monkeypatch.setattr(project_api, "_runtime_setup_release", lambda *_: release)
    context = RequestContext(user_id="42", x_cluster=project.project.cluster)
    return project, release, proposal.setup, service, preparer, context, slot


@pytest.fixture
def resource_apply(model_deployment_setup, monkeypatch):
    project, release, setup, service, _, context, _ = model_deployment_setup
    monkeypatch.setattr(
        project_api,
        "_load_project",
        lambda *_, **__: (
            context,
            project,
            Mock(root=service.store.projects_root),
        ),
    )
    monkeypatch.setattr(
        project_api, "_runtime_slot_service", AsyncMock(return_value=service)
    )
    monkeypatch.setattr(
        project_api, "_check_inference_model", AsyncMock(return_value=False)
    )
    runtime = Mock(request_echomind_resource_repair=AsyncMock())
    monkeypatch.setattr(project_api, "get_product_runtime", lambda _: runtime)
    proposal = read_runtime_resource_proposal(
        service.store.projects_root, project.project.project_id, release.release_id
    )
    assert proposal is not None
    request = cast(
        Request,
        SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(config=Config()))),
    )
    return SimpleNamespace(
        project=project,
        release=release,
        setup=setup,
        service=service,
        context=context,
        runtime=runtime,
        proposal=proposal,
        request=request,
    )


@pytest.mark.parametrize(
    ("files", "needs_merge"),
    [
        ({"config.json", "model.safetensors"}, False),
        ({"adapter_config.json", "adapter_model.safetensors"}, True),
    ],
)
async def test_model_preflight_accepts_full_models_and_lora_for_deployment(
    model_deployment_setup, monkeypatch, files, needs_merge
):
    _, _, setup, _, _, context, _ = model_deployment_setup
    storage = Mock()
    storage.list.return_value = files
    monkeypatch.setattr(project_api, "build_evaluation_storage", lambda _: storage)

    assert (
        await project_api._check_inference_model(setup, context=context) is needs_merge
    )
    storage.list.assert_called_once_with("/train/adapter")


async def test_model_preflight_rejects_a_directory_without_model_configuration(
    model_deployment_setup, monkeypatch
):
    _, _, setup, _, _, context, _ = model_deployment_setup
    storage = Mock()
    storage.list.return_value = {"README.md"}
    monkeypatch.setattr(project_api, "build_evaluation_storage", lambda _: storage)

    with pytest.raises(HTTPException) as failure:
        await project_api._check_inference_model(setup, context=context)
    assert failure.value.status_code == 409


async def test_resource_setup_deploys_only_after_merge_returns_a_complete_model(
    model_deployment_setup,
):
    project, release, setup, service, preparer, context, slot = model_deployment_setup
    inference = setup.serving_inference_create
    assert inference is not None
    resolved = setup.model_copy(
        update={
            "serving_inference_create": inference.model_copy(
                update={"model_path": "/workspace/deploy/merged-model"}
            )
        }
    )

    async def prepare(*args, **kwargs):
        service.setup.assert_not_awaited()
        return None if preparer.prepare.await_count == 1 else resolved

    preparer.prepare.side_effect = prepare
    result = await project_api._setup_runtime_slot(
        service, project, release, setup, Config(), context, model_poll_seconds=0
    )

    assert result == slot
    assert setup.serving_inference_create == inference
    service.setup.assert_awaited_once_with(
        project_id=project.project.project_id,
        release_id=release.release_id,
        request=resolved,
    )
    assert [
        call.kwargs["retry_failed"] for call in preparer.prepare.await_args_list
    ] == [
        True,
        False,
    ]


async def test_pending_model_merge_keeps_its_state_without_starting_inference(
    model_deployment_setup,
):
    project, release, setup, service, preparer, context, slot = model_deployment_setup
    preparer.prepare.return_value = None

    result = await project_api._setup_runtime_slot(
        service, project, release, setup, Config(), context, model_timeout_seconds=0
    )

    assert result == slot
    service.setup.assert_not_awaited()
    preparer.prepare.assert_awaited_once()


async def test_failed_merge_does_not_start_inference(model_deployment_setup):
    project, release, setup, service, preparer, context, _ = model_deployment_setup
    preparer.prepare.side_effect = RuntimeSlotEnsureError("Merge task failed")

    with pytest.raises(RuntimeSlotEnsureError, match="Merge task failed"):
        await project_api._setup_runtime_slot(
            service, project, release, setup, Config(), context
        )

    service.setup.assert_not_awaited()


async def test_existing_inference_binding_skips_model_preparation(
    model_deployment_setup,
):
    project, release, setup, service, preparer, context, _ = model_deployment_setup
    existing = setup.model_copy(
        update={"serving_inference_create": None, "serving_inference_id": "existing"}
    )

    await project_api._setup_runtime_slot(
        service, project, release, existing, Config(), context
    )

    preparer.prepare.assert_not_awaited()
    service.setup.assert_awaited_once_with(
        project_id=project.project.project_id,
        release_id=release.release_id,
        request=existing,
    )


async def test_resource_apply_accepts_adapter_and_schedules_model_preparation(
    model_deployment_setup, monkeypatch
):
    project, release, setup, service, preparer, context, _ = model_deployment_setup
    project_id = project.project.project_id
    store = Mock(root=service.store.projects_root)
    monkeypatch.setattr(
        project_api, "_load_project", lambda *_, **__: (context, project, store)
    )
    monkeypatch.setattr(
        project_api, "_runtime_slot_service", AsyncMock(return_value=service)
    )
    monkeypatch.setattr(
        project_api, "_prepare_tracer_script", AsyncMock(return_value=setup)
    )
    storage = Mock()
    storage.list.return_value = {"adapter_config.json", "adapter_model.safetensors"}
    monkeypatch.setattr(project_api, "build_evaluation_storage", lambda _: storage)
    proposal = read_runtime_resource_proposal(
        store.root, project_id, release.release_id
    )
    assert proposal is not None
    request = cast(
        Request,
        SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(config=Config()))),
    )
    tasks = BackgroundTasks()

    result = await project_api.confirm_echomind_runtime_resource_proposal(
        project_id,
        project_api.ConfirmRuntimeResourceProposal(expected_digest=proposal.digest),
        request,
        tasks,
    )

    assert result == {"status": "accepted"}
    assert len(tasks.tasks) == 1
    assert tasks.tasks[0].func == project_api._run_confirmed_resource_proposal
    assert tasks.tasks[0].args[-3] == context
    assert tasks.tasks[0].args[-2] is request
    assert tasks.tasks[0].args[-1] == proposal.digest
    preparer.prepare.assert_not_awaited()
    service.setup.assert_not_awaited()


async def test_model_merge_cannot_deploy_after_the_execution_plan_changes(
    model_deployment_setup, monkeypatch
):
    project, release, setup, service, preparer, context, _ = model_deployment_setup
    preparer.prepare.return_value = setup
    changed = release.model_copy(update={"release_id": "changed"})
    monkeypatch.setattr(project_api, "_runtime_setup_release", lambda *_: changed)

    with pytest.raises(RuntimeSlotEnsureError, match="执行方案已变化"):
        await project_api._setup_runtime_slot(
            service, project, release, setup, Config(), context
        )

    service.setup.assert_not_awaited()


async def test_repeated_setup_does_not_start_another_preparation_worker(
    model_deployment_setup,
):
    project, release, setup, service, preparer, context, slot = model_deployment_setup
    path = project_directory(service.store.projects_root, project.project.project_id)
    async with AsyncFileLock(str(path / "resource_setup.lock"), timeout=0):
        result = await project_api._setup_runtime_slot(
            service, project, release, setup, Config(), context
        )

    assert result == slot
    preparer.prepare.assert_not_awaited()
    service.setup.assert_not_awaited()


async def test_background_preparation_errors_are_visible_without_request_details(
    model_deployment_setup, monkeypatch
):
    project, release, setup, service, _, context, slot = model_deployment_setup
    monkeypatch.setattr(
        project_api,
        "_setup_runtime_slot",
        AsyncMock(side_effect=ValueError("request-body-private-value")),
    )

    await project_api._run_confirmed_resource_proposal(
        service, project, release, setup, Config(), context
    )

    failed = service.store.load(project.project.project_id)
    assert failed.status == "failed"
    assert failed.error is not None and "ValueError" in failed.error
    assert "request-body-private-value" not in failed.model_dump_json()
    assert failed.updated_at > slot.updated_at


async def test_background_failure_is_handed_to_the_original_main_agent(
    model_deployment_setup, monkeypatch
):
    project, release, setup, service, _, context, _ = model_deployment_setup
    monkeypatch.setattr(
        project_api,
        "_setup_runtime_slot",
        AsyncMock(
            side_effect=ModelPreparationError(
                "planning", "model_preparation_required", "Prepare a verified workflow"
            )
        ),
    )
    runtime = Mock(request_echomind_resource_repair=AsyncMock())
    monkeypatch.setattr(project_api, "get_product_runtime", lambda _: runtime)
    request = cast(Request, SimpleNamespace())

    await project_api._run_confirmed_resource_proposal(
        service, project, release, setup, Config(), context, request, "proposal-one"
    )

    slot = service.store.load(project.project.project_id)
    assert slot.resource_repair is not None
    assert slot.resource_repair.status == "working"
    assert slot.resource_failure is not None
    assert slot.resource_failure.proposal_digest == "proposal-one"
    call = runtime.request_echomind_resource_repair.call_args
    assert call.args == (project.project.conversation_id,)
    assert call.kwargs["evidence"]["failure"]["phase"] == "planning"
    service.setup.assert_not_awaited()


async def test_confirming_a_failed_proposal_repairs_it_instead_of_resubmitting(
    model_deployment_setup, monkeypatch
):
    project, release, setup, service, preparer, context, _ = model_deployment_setup
    project_id = project.project.project_id
    proposal = read_runtime_resource_proposal(
        service.store.projects_root, project_id, release.release_id
    )
    assert proposal is not None
    await project_api.record_resource_setup_failure(
        service.store,
        project,
        release,
        setup,
        ModelPreparationError("execution", "failed", "The existing workflow failed"),
        context,
        proposal.digest,
    )
    monkeypatch.setattr(
        project_api,
        "_load_project",
        lambda *_, **__: (context, project, Mock(root=service.store.projects_root)),
    )
    runtime = Mock(request_echomind_resource_repair=AsyncMock())
    monkeypatch.setattr(project_api, "get_product_runtime", lambda _: runtime)
    tasks = BackgroundTasks()
    result = await project_api.confirm_echomind_runtime_resource_proposal(
        project_id,
        project_api.ConfirmRuntimeResourceProposal(expected_digest=proposal.digest),
        cast(Request, SimpleNamespace()),
        tasks,
    )

    assert result == {"status": "repairing"}
    assert not tasks.tasks
    preparer.prepare.assert_not_awaited()
    service.setup.assert_not_awaited()
    runtime.request_echomind_resource_repair.assert_awaited_once()


@pytest.fixture
def resource_catalog(resource_apply):
    case = resource_apply
    client = Mock()
    client.inference.get.return_value = {"data": {"inference_jobs": []}}
    client.get_gpu_info.return_value = [GpuInfo(name="NVIDIA-H20", available=True)]
    client.echomind.list.return_value = [
        SimpleNamespace(name="other", status=status)
        for status in ("Running", "Pending", "Stopped")
    ]
    case.runtime.project_flywheel_storage_binding = AsyncMock(return_value=None)
    case.service.provider = EchoMindTracerProvider(
        client=client, cluster=case.project.project.cluster
    )
    return case, client


async def test_proposal_preflight_is_read_only_and_checks_digest(resource_catalog):
    case, client = resource_catalog
    project_id = case.proposal.project_id
    store = case.service.store
    before = store.load(project_id)
    with pytest.raises(HTTPException) as changed:
        await project_api.preflight_echomind_runtime_resources(
            project_id, "stale", case.request
        )
    assert changed.value.status_code == 409
    client.get_gpu_info.assert_not_called()
    checks = await project_api.preflight_echomind_runtime_resources(
        project_id, case.proposal.digest, case.request
    )
    by_name = {row.name: row for row in checks}
    assert by_name["GPU"].status == by_name["模型目录"].status == "ok"
    assert by_name["后台 Storage"].status == "warning"
    assert "运行中 1 个，启动中 1 个" in by_name["Tracer"].message
    assert "未提供实时配额" in by_name["Tracer"].message
    assert store.load(project_id) == before
    client.inference.create.assert_not_called()
    client.echomind.create.assert_not_called()


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
async def test_preflight_checks_only_bound_eval_and_rechecks_digest_on_apply(
    resource_catalog, native_evidence, monkeypatch
):
    case, _ = resource_catalog
    project = case.project.project
    _, _, evidence = native_evidence
    path = "/workspace/data/validation.jsonl"
    raw = b'{"images":["a.jpg","b.jpg"]}\n'
    native = evidence.model_dump(mode="json")
    native.update(
        project_id=project.project_id,
        conversation_id=project.conversation_id,
        cluster=project.cluster,
        dataset_sha256=sha256(raw).hexdigest(),
    )
    native["config"].update(
        training_run=f"{project.project_id}:train:1",
        expected_cluster=project.cluster,
        sample_data=json.dumps(
            {
                "dataset_path": path,
                "dataset_mapping": {"media_field": "images"},
                "generation": {"max_tokens": 8},
            }
        ),
    )
    train = case.release.nodes[0]
    port = train.inputs["base_model"]
    binding = port.binding.model_copy(update={"value": path})
    evaluator = train.model_copy(
        update={
            "type": "evaluator",
            "executor": "evaluator_runtime",
            "inputs": {
                "validation_dataset": port.model_copy(update={"binding": binding})
            },
            "config": {"evaluator_runtime": {"native_evaluation": native}},
        }
    )
    case.release.nodes.append(evaluator)
    storage = Mock()
    storage.read_bounded.return_value = raw
    storage.read_evidence_range.return_value = b"image"
    monkeypatch.setattr(preflight, "build_evaluation_storage", lambda *a, **kw: storage)
    checks = await project_api.preflight_echomind_runtime_resources(
        project.project_id, case.proposal.digest, case.request
    )
    rows = {check.name: check for check in checks}
    assert rows["固定验证集"].status == rows["验证集媒体"].status == "ok"
    assert rows["输入长度"].status == "warning"
    assert "max_tokens=8" in rows["输入长度"].message
    assert "max_model_len=8192" in rows["输入长度"].message
    storage.read_evidence_range.assert_called_once_with("/data/a.jpg", 0, 32)
    storage.read_bounded.return_value = b"changed"
    with pytest.raises(HTTPException) as error:
        await project_api.confirm_echomind_runtime_resource_proposal(
            project.project_id,
            project_api.ConfirmRuntimeResourceProposal(
                expected_digest=case.proposal.digest
            ),
            case.request,
            BackgroundTasks(),
        )
    assert error.value.status_code == 409 and "固定验证集" in error.value.detail
    case.service.setup.assert_not_awaited()
    native.update(conversation_id="other")
    storage.reset_mock()
    await project_api.preflight_echomind_runtime_resources(
        project.project_id, case.proposal.digest, case.request
    )
    storage.read_bounded.assert_not_called()


@pytest.mark.parametrize(
    "media", ["https://invalid/a.jpg", "../a.jpg", "/workspace/b/a.jpg"]
)
def test_preflight_media_stays_below_dataset_directory(media):
    storage = Mock()
    result = preflight._media_sample(
        storage,
        "/workspace/data/validation.jsonl",
        json.dumps({"images": [media]}).encode(),
        {"media_field": "images"},
    )
    assert result.status == "warning"
    storage.read_evidence_range.assert_not_called()


def test_preflight_lengths_ignore_unconnected_builders():
    def node(identifier, kind, **params):
        return {"id": identifier, "data": {"nodeType": kind, "config": params}}

    def edge(source, target, port):
        return {
            "source": source,
            "target": target,
            "sourceHandle": port,
            "targetHandle": port,
        }

    workflow = {
        "nodes": [
            node(1, "ModelTrainGRPONode"),
            node(2, "DatasetConfigBuilderNode"),
            node(3, "DatasetExtraConfigBuilderNode", max_seq_length=9216),
            node(4, "GRPOTrainingExtraConfigBuilderNode", max_prompt_length=8192),
            node(5, "DatasetExtraConfigBuilderNode", max_seq_length=128),
        ],
        "edges": [
            edge(2, 1, "dataset_config"),
            edge(3, 2, "dataset_extra_config"),
            edge(4, 1, "grpo_extra_config"),
        ],
    }
    assert preflight._train_limits({"workflow": workflow, "output_node_id": "1"}) == {
        "Train max_seq_length": 9216,
        "Train max_prompt_length": 8192,
    }


async def test_preflight_reuses_bound_inference_and_protects_credentials(
    resource_catalog,
):
    case, client = resource_catalog
    project_id = case.proposal.project_id
    store = case.service.store
    store.save(
        store.load(project_id).model_copy(
            update={
                "serving_inference": ServingInferenceRuntime(resource_id="inf-bound"),
                "error": "EchoMind 实例配额已满（7/7）。",
            }
        )
    )
    client.inference.get_job.return_value = InferenceJobResponse(
        job_id="inf-bound",
        name="bound",
        model_path="/workspace/train/adapter",
        endpoint_url="https://model.invalid",
        status="Running",
        inf_sk="private-key",
    )
    checks = await project_api.preflight_echomind_runtime_resources(
        project_id, case.proposal.digest, case.request
    )
    assert "复用" in checks[0].message
    assert "上次平台返回配额已满（7/7）" in checks[1].message
    assert all(row.status != "blocked" for row in checks)
    assert "private-key" not in str(checks)
    client.inference.get_job.assert_called_once_with("inf-bound")
    client.get_gpu_info.assert_not_called()


async def test_disabled_gpu_blocks_before_preparation_even_after_preview(
    resource_catalog, monkeypatch
):
    case, client = resource_catalog
    project_id = case.proposal.project_id
    client.get_gpu_info.return_value = [GpuInfo(name="H20", status="exhausted")]
    checks = await project_api.preflight_echomind_runtime_resources(
        project_id, case.proposal.digest, case.request
    )
    assert checks[0].status == "warning"
    client.get_gpu_info.return_value = [GpuInfo(name="H20", disable=True)]
    prepare = AsyncMock()
    monkeypatch.setattr(project_api, "_prepare_tracer_script", prepare)
    tasks = BackgroundTasks()
    with pytest.raises(HTTPException) as blocked:
        await project_api.confirm_echomind_runtime_resource_proposal(
            project_id,
            project_api.ConfirmRuntimeResourceProposal(
                expected_digest=case.proposal.digest
            ),
            case.request,
            tasks,
        )
    assert blocked.value.status_code == 409
    assert "未启用 H20" in blocked.value.detail
    assert not tasks.tasks
    prepare.assert_not_awaited()
    case.service.setup.assert_not_awaited()


@pytest.mark.parametrize("http_status", [400, 502])
async def test_preflight_failure_reuses_only_temporary_proposals(
    resource_apply, monkeypatch, http_status
):
    case = resource_apply
    check = AsyncMock(
        side_effect=HTTPException(http_status, "Storage preflight failed")
    )
    monkeypatch.setattr(project_api, "_prepare_tracer_script", check)
    project_id = case.project.project.project_id
    body = project_api.ConfirmRuntimeResourceProposal(
        expected_digest=case.proposal.digest
    )
    tasks = BackgroundTasks()
    with pytest.raises(HTTPException) as error:
        await project_api.confirm_echomind_runtime_resource_proposal(
            project_id, body, case.request, tasks
        )
    assert error.value.status_code == http_status
    assert not tasks.tasks
    failed = case.service.store.load(project_id)
    failure = failed.resource_failure
    assert failure is not None and failure.retryable is (http_status == 502)
    assert failure.proposal_digest == case.proposal.digest
    if http_status == 502:
        assert failed.resource_repair is None
        case.runtime.request_echomind_resource_repair.assert_not_awaited()
        with pytest.raises(HTTPException) as repair_error:
            await project_api.repair_echomind_runtime_resources(
                project_id,
                project_api.ResourceRepairRequest(
                    expected_failure_id=failure.failure_id
                ),
                case.request,
            )
        assert repair_error.value.status_code == 409
    else:
        case.runtime.request_echomind_resource_repair.assert_awaited_once()
    check.side_effect = None
    check.return_value = case.setup
    result = await project_api.confirm_echomind_runtime_resource_proposal(
        project_id, body, case.request, tasks
    )
    if http_status == 502:
        assert result == {"status": "accepted"}
        assert len(tasks.tasks) == 1
        assert case.service.store.load(project_id).resource_failure is None
        case.runtime.request_echomind_resource_repair.assert_not_awaited()
    else:
        assert result == {"status": "repairing"}
        assert not tasks.tasks
        check.assert_awaited_once()
        case.runtime.request_echomind_resource_repair.assert_awaited_once()


async def test_temporary_background_failure_does_not_notify_main(
    resource_apply, monkeypatch
):
    case = resource_apply
    monkeypatch.setattr(
        project_api,
        "_setup_runtime_slot",
        AsyncMock(
            side_effect=(
                PyroMindAPIError("Temporary platform failure", status_code=502)
            )
        ),
    )
    await project_api._run_confirmed_resource_proposal(
        case.service,
        case.project,
        case.release,
        case.setup,
        Config(),
        case.context,
        case.request,
        case.proposal.digest,
    )
    slot = case.service.store.load(case.project.project.project_id)
    assert slot.resource_failure is not None and slot.resource_failure.retryable
    assert slot.resource_repair is None
    case.runtime.request_echomind_resource_repair.assert_not_awaited()


@pytest.mark.parametrize("pending", [True, False])
async def test_background_startup_wait_does_not_request_agent_repairs(
    resource_apply, monkeypatch, pending
):
    case = resource_apply
    error = (
        RuntimeResourcePending("Resource is still starting")
        if pending
        else (RuntimeSlotEnsureError("Resource entered terminal failed status"))
    )
    monkeypatch.setattr(
        project_api, "_setup_runtime_slot", AsyncMock(side_effect=error)
    )
    await project_api._run_confirmed_resource_proposal(
        case.service,
        case.project,
        case.release,
        case.setup,
        Config(),
        case.context,
        case.request,
        case.proposal.digest,
    )
    slot = case.service.store.load(case.project.project.project_id)
    if pending:
        assert slot.status == "degraded"
        assert slot.resource_failure is None and slot.resource_repair is None
        case.runtime.request_echomind_resource_repair.assert_not_awaited()
    else:
        assert slot.status == "failed"
        assert slot.resource_failure is not None and not slot.resource_failure.retryable
        assert (
            slot.resource_repair is not None
            and slot.resource_repair.status == "working"
        )
        case.runtime.request_echomind_resource_repair.assert_awaited_once()


@pytest.mark.parametrize(
    ("error", "http_status"),
    [
        (EvaluationStorageMissingError("missing"), 424),
        (EvaluationStorageUnavailableError("temporarily unavailable"), 502),
    ],
)
async def test_tracer_preflight_distinguishes_missing_and_unavailable_storage(
    model_deployment_setup, monkeypatch, error, http_status
):
    project, _, setup, _, _, context, _ = model_deployment_setup
    monkeypatch.setattr(project_api, "build_evaluation_storage", lambda _: Mock())
    monkeypatch.setattr(
        project_api, "prepare_platform_tracer_setup", Mock(side_effect=error)
    )
    with pytest.raises(HTTPException) as failure:
        await project_api._prepare_tracer_script(
            setup, project_id=project.project.project_id, context=context
        )
    assert failure.value.status_code == http_status
