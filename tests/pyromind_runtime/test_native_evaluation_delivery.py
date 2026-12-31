import asyncio
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_common.platform.evaluation_jobs import CheckpointEvalRequest
from pyromind_runtime.application.checkpoint_summary import (
    comparison_evidence,
    comparison_watch,
)
from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_eval_tasks,
    checkpoint_watch_task,
)
from pyromind_runtime.application.native_evaluation_delivery import (
    verified_checkpoint_selection,
    verified_checkpoint_validation,
)
from pyromind_runtime.application.plan_execution import (
    CHECKPOINT_SELECTION_PENDING,
    report_input_paths,
)
from pyromind_runtime.application.project_observations import project_observations
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.snapshot import ConversationSnapshot, ExternalTaskState
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    TaskCorrelation,
)
from pyromind_runtime.domain.versions import SaveVersion, SnapshotResult
from pyromind_runtime.domain.workflow_execution import (
    DatasetRecipeAsset,
    DatasetRecipeReceipt,
    WorkflowExecutionRequest,
)
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)

from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_sdk_task_callbacks import sdk_project_runtime as sdk_project_runtime
from .test_version_integration import version_runtime as version_runtime


def _project(document):
    for group in ("resources", "stages", "tasks"):
        for item in document["plan"].get(group, []):
            item.setdefault("name", item["id"])
    return ProjectView.model_validate(document)


def _publish_serving_copy(
    runtime, context, conversation_id, *, foreign=False, changed=False
):
    versions = runtime.versions
    assert versions is not None
    project = versions.project("foreign" if foreign else conversation_id, context)
    assert project is not None
    parent = None
    for name, path in [("source", "/workspace/base"), ("copy", "/workspace/copy")]:
        weights = {"model.bin": ("b" if changed and parent else "a") * 64}
        request = SaveVersion.model_validate(
            {
                "kind": "model",
                "logical_key": name,
                "source": {"storage_ref": path, "reference_only": True},
                "summary": {"weight_files_sha256": weights},
                "parents": [{"version_id": parent, "relation": "serving_copy_of"}]
                if parent
                else [],
            }
        )
        artifact = versions.store.reserve_version(
            project,
            name,
            request,
        )
        artifact = versions.store.complete_version(
            project.id,
            artifact.id,
            SnapshotResult(storage_ref=path, reference_only=True),
        )
        parent = artifact.id


@pytest.mark.parametrize(
    "evidence",
    [
        "submitted",
        "submitted_with_report",
        "failed",
        "wrong_owner",
        "wrong_project",
        "wrong_conversation",
        "wrong_route",
        "unrelated_run",
        "wrong_model",
        "wrong_data",
        "registered_copy",
        "unregistered_copy",
        "foreign_copy",
        "changed_copy_weights",
        "wrong_copy_checkpoint",
    ],
)
@pytest.mark.parametrize("model_binding", ["resource", "producer"])
async def test_independent_model_eval_tracks_its_execution_and_scope(
    sdk_project_runtime, version_runtime, tmp_path, evidence, model_binding, monkeypatch
):
    runtime, context, original = sdk_project_runtime
    project = _project(
        {
            **original.model_dump(),
            "plan": {
                "resources": [
                    {"id": "model", "storage_path": "/workspace/base"},
                    {"id": "data", "storage_path": "/workspace/validation.jsonl"},
                    {"id": "training", "storage_path": "/workspace/train.jsonl"},
                ],
                "stages": [
                    {"id": "train", "kind": "train"},
                    {"id": "eval", "kind": "eval"},
                ],
                "tasks": [
                    *(
                        [
                            {
                                "id": "train",
                                "stage_id": "train",
                                "kind": "train_run",
                                "inputs": [
                                    {"name": "training_data", "resource_id": "training"}
                                ],
                                "outputs": [{"name": "model", "kind": "model"}],
                            }
                        ]
                        if model_binding == "producer"
                        else []
                    ),
                    {
                        "id": "baseline",
                        "stage_id": "eval",
                        "kind": "model_eval",
                        "inputs": [
                            {"name": "model", "resource_id": "model"}
                            if model_binding == "resource"
                            else {
                                "name": "model",
                                "task_id": "train",
                                "output_name": "model",
                            },
                            {"name": "dataset", "resource_id": "data"},
                        ],
                        "outputs": [
                            {"name": "predictions", "kind": "evaluation"},
                            *(
                                [{"name": "report", "kind": "report"}]
                                if evidence == "submitted_with_report"
                                else []
                            ),
                        ],
                    },
                ],
            },
        }
    )
    store = runtime._store(project.conversation_id)
    if "copy" in evidence:
        runtime.versions = version_runtime[0].versions
        if evidence != "unregistered_copy":
            _publish_serving_copy(
                runtime,
                context,
                project.conversation_id,
                foreign=evidence == "foreign_copy",
                changed=evidence == "changed_copy_weights",
            )
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval",),
        )
    )
    run = runtime._ensure_plan_attempt(store, project, "baseline")
    assert run is not None
    origin = run
    if model_binding == "producer":
        origin = runtime._ensure_plan_attempt(store, project, "train")
        assert origin is not None
        runtime._record_execution(
            store,
            origin.model_copy(
                update={
                    "state": "succeeded",
                    "execution_outputs": {"model": "/workspace/base"},
                }
            ),
        )
    ledger = CheckpointEvaluations(tmp_path)
    runtime.checkpoint_evaluations = ledger
    binding = (
        origin.run_id + ":unrelated" if evidence == "unrelated_run" else origin.run_id
    )
    config = {
        "training_run": binding,
        "node_id": "baseline",
        "model_path": "/workspace/other"
        if evidence == "wrong_model"
        else "/workspace/base",
        "sample_data": "/workspace/other.jsonl"
        if evidence == "wrong_data"
        else "/workspace/validation.jsonl",
        "checkpoint": "/workspace/base",
        "step": None,
    }
    if "copy" in evidence:
        config["model_path"] = "/workspace/copy"
    if evidence == "wrong_copy_checkpoint":
        config["checkpoint"] = "/workspace/unrelated"
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    assert project.cluster
    context = replace(context, x_cluster=project.cluster)
    request = CheckpointEvalRequest.model_validate(
        {
            **config,
            "kind": "test",
            "recipe": "accuracy",
            "rubric": "exact",
            "gpu_product": "GPU",
        }
    )
    preflight = runtime.validate_evaluation_submission(
        project.conversation_id, context, request
    )
    if evidence in {
        "wrong_model",
        "wrong_data",
        "unrelated_run",
        "unregistered_copy",
        "foreign_copy",
        "changed_copy_weights",
        "wrong_copy_checkpoint",
    }:
        with pytest.raises(ValueError, match="baseline"):
            await preflight
    else:
        await preflight
    key, _ = ledger.register(
        owner="other" if evidence == "wrong_owner" else context.user_id,
        conversation="other"
        if evidence == "wrong_conversation"
        else project.conversation_id,
        project="other" if evidence == "wrong_project" else project.project_id,
        route="other" if evidence == "wrong_route" else project.cluster,
        training_run=binding,
        node="baseline",
        checkpoint=config["checkpoint"],
        step=None,
        kind="test",
        attempt=1,
        config=config,
    )
    ledger.record(
        key,
        {
            "phase": "failed" if evidence == "failed" else "submitted",
            "task_id": "123",
            "run_id": 10,
            "task_status": "Failed" if evidence == "failed" else "Running",
            **({"error": "Scorer preparation failed"} if evidence == "failed" else {}),
        },
    )
    progress = await runtime._checkpoint_test_executions(
        store, store.load_snapshot(), project
    )
    if evidence == "failed":
        monkeypatch.setattr(runtime, "_schedule_notification_retry", Mock())
        for _ in range(2):
            await runtime.queue_evaluation_failure(
                project.conversation_id, context, key
            )
        messages = [
            entry
            for entry in store.load_snapshot().experiment_queue or ()
            if entry["kind"] == "evaluation_failure"
        ]
        assert len(messages) == 1 and key in messages[0]["instruction"]
        instruction = messages[0]["instruction"]
        assert "eval_inspect when listed" in instruction
        assert "otherwise use the inspect operation" in instruction
        assert "Do not pass training_run" in instruction
        ledger.register(
            owner=context.user_id,
            conversation=project.conversation_id,
            project=project.project_id,
            route=project.cluster,
            training_run=binding,
            node="baseline",
            checkpoint=config["checkpoint"],
            step=None,
            kind="test",
            attempt=2,
            config=config,
        )
        assert not await runtime._current_evaluation_failure(store, context, key)
    if evidence not in {
        "submitted",
        "submitted_with_report",
        "failed",
        "registered_copy",
    }:
        assert progress == {}
        return
    assert set(progress) == {run.run_id}
    assert progress[run.run_id].platform_task_ids == ("123",)
    assert progress[run.run_id].state == (
        "failed" if evidence == "failed" else "waiting_platform"
    )


@pytest.mark.parametrize(
    "evidence",
    [
        "valid",
        "watched_final_model",
        "previous_plan_alias",
        "unknown_plan_alias",
        "watched_sibling_merge",
        "watched_running",
        "watched_succeeded",
        "watched_failed",
        "watched_cancelled",
        "wrong_dataset",
        "wrong_checkpoint",
        "wrong_model",
        "wrong_training",
        "wrong_identity",
        "waiting_report",
        "retry_pending",
    ],
)
async def test_checkpoint_report_is_registered_without_completing_selection(
    sdk_project_runtime, version_runtime, tmp_path, monkeypatch, evidence
):
    runtime, context, original = sdk_project_runtime
    watched = evidence.startswith("watched_")
    output = "final_model" if watched else "checkpoints"
    project = _project(
        {
            **original.model_dump(),
            "plan": {
                "resources": [
                    {"id": "val", "storage_path": "/workspace/val.jsonl"},
                    {"id": "test", "storage_path": "/workspace/test.jsonl"},
                ],
                "stages": [
                    {"id": "train", "kind": "train"},
                    {"id": "eval", "kind": "eval"},
                ],
                "tasks": [
                    {
                        "id": "train",
                        "stage_id": "train",
                        "kind": "train_run",
                        "inputs": [{"name": "validation", "resource_id": "val"}],
                        "outputs": [{"name": output, "kind": "model"}],
                    },
                    {
                        "id": "validation",
                        "stage_id": "eval",
                        "kind": "model_eval",
                        "inputs": [
                            {
                                "name": "model",
                                "task_id": "train",
                                "output_name": output,
                            },
                            {"name": "dataset", "resource_id": "val"},
                        ],
                        "outputs": [
                            {"name": "selected_model", "kind": "model"},
                            {"name": "report", "kind": "report"},
                        ],
                    },
                    {
                        "id": "heldout",
                        "stage_id": "eval",
                        "kind": "model_eval",
                        "inputs": [
                            {
                                "name": "model",
                                "task_id": "validation",
                                "output_name": "selected_model",
                            },
                            {"name": "dataset", "resource_id": "test"},
                        ],
                    },
                    {
                        "id": "compare",
                        "stage_id": "eval",
                        "kind": "analysis",
                        "inputs": [
                            {
                                "name": "report",
                                "task_id": "validation",
                                "output_name": "report",
                            }
                        ],
                    },
                ],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    store = runtime._store(project.conversation_id)
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval",),
        )
    )
    runtime.versions = version_runtime[0].versions
    assert runtime.versions is not None
    ledger = CheckpointEvaluations(tmp_path)
    runtime.checkpoint_evaluations = ledger
    train = runtime._ensure_plan_attempt(store, project, "train")
    assert train is not None
    platform_status = {
        "watched_running": "running",
        "watched_succeeded": "succeeded",
        "watched_failed": "failed",
        "watched_cancelled": "running",
    }.get(evidence)
    if platform_status:
        train = train.model_copy(
            update={
                "state": "cancelled"
                if evidence == "watched_cancelled"
                else "preparing",
                "platform_task_id": "3125",
            }
        )
    else:
        train = train.model_copy(
            update={
                "state": "succeeded",
                "report_state": "ready",
                "delivery_outputs": {
                    output: "/workspace/train/final_model"
                    if watched
                    else "/workspace/train"
                },
            }
        )
    runtime._record_execution(store, train)
    config = {
        "training_run": train.run_id,
        "node_id": "eval" if watched else "validation",
        "checkpoint": "/workspace/train/checkpoint-8",
        "model_path": "/workspace/train/merged-8"
        if evidence == "watched_sibling_merge"
        else "/workspace/train/checkpoint-8/merged",
        "sample_data": "/workspace/val.jsonl",
        "step": 8,
    }
    if evidence == "wrong_dataset":
        config["sample_data"] = "/workspace/test.jsonl"
    if evidence == "wrong_checkpoint":
        config["checkpoint"] = "/workspace/other/checkpoint-8"
    if evidence == "wrong_model":
        config["model_path"] = "/workspace/other/merged"
    if evidence == "wrong_training":
        config["training_run"] = "older-train:1"
    if evidence in {"previous_plan_alias", "unknown_plan_alias"}:
        config.update(training_run="previous-train:1", node_id="eval")
        if evidence == "previous_plan_alias":
            earlier = train.model_copy(
                update={
                    "task_id": "other-train",
                    "run_id": "previous-train:1",
                    "plan_sequence": project.plan_sequence,
                    "state": "succeeded",
                }
            )
            runtime._record_execution(store, earlier)
            project = project.model_copy(
                update={"plan_sequence": project.plan_sequence + 1}
            )
            monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    scope: dict = dict(
        owner=context.user_id,
        conversation=project.conversation_id,
        project=project.project_id,
        route=project.cluster,
        training_run=config["training_run"],
        node=config["node_id"],
        checkpoint=config["checkpoint"],
        step=8,
        kind="checkpoint",
    )
    key, _ = ledger.register(**scope, attempt=1, config=config)
    if watched:
        assert project.cluster
        context = replace(context, x_cluster=project.cluster)
        ledger.watch(
            context.user_id,
            project.conversation_id,
            project.project_id,
            project.cluster,
            train.run_id,
            "train",
            "/workspace/train",
            {"node_id": "eval", "managed": True, "sample_data": config["sample_data"]},
        )
        [watch] = ledger.watches(context.user_id, project.cluster)
        request = CheckpointEvalRequest.model_validate(
            {
                **config,
                "recipe": "exact",
                "rubric": "Exact",
                "gpu_product": "NVIDIA-H20",
            }
        )
        submit = runtime.validate_native_evaluation_submission
        with pytest.raises(ValueError, match="approved training output"):
            await submit(project.conversation_id, context, request)
        ledger.remember_watch_steps(watch, {8})
        if platform_status:
            with pytest.raises(ValueError, match="approved training output"):
                await submit(project.conversation_id, context, request)
            runtime.register_external_task(
                project.conversation_id,
                {
                    "task_id": "3125",
                    "kind": "workflow_run",
                    "status": platform_status,
                },
            )
            if evidence in {"watched_failed", "watched_cancelled"}:
                with pytest.raises(ValueError, match="approved training output"):
                    await submit(project.conversation_id, context, request)
                return
        await submit(project.conversation_id, context, request)
        if platform_status:
            saved_train = runtime._plan_attempt(store.load_snapshot(), project, "train")
            assert saved_train is not None and saved_train.state == "preparing"
        await submit(
            project.conversation_id,
            context,
            request.model_copy(update={"node_id": "validation", "attempt": 2}),
        )
        for change in (
            {"model_path": "/workspace/train/merged-9"},
            {"model_path": "/workspace/train/checkpoint-8/unregistered"},
            {"model_path": "/workspace/train/checkpoint-9/merged"},
            {"step": 9},
        ):
            with pytest.raises(ValueError, match="approved training output"):
                await submit(
                    project.conversation_id, context, request.model_copy(update=change)
                )
    receipt = {
        "phase": "waiting_report" if evidence == "waiting_report" else "report_ready",
        "run_id": 10,
        "task_id": "123",
        "task_status": "Succeeded",
        "verified_sample_ids_sha256": "a" * 64,
        "report_path": "/native/checkpoint.html",
        "metrics_path": "/native/metrics.json",
        "predictions_path": "/workspace/native/predictions.jsonl",
        "verified_execution": {
            "run_id": 10,
            "training_run": config["training_run"],
            "stage": config["node_id"],
            "step": 8,
            "checkpoint": config["checkpoint"],
            "model_path": config["model_path"],
        },
    }
    if evidence == "wrong_identity":
        receipt["verified_execution"] = {}
    ledger.record(key, receipt)
    if evidence == "retry_pending":
        ledger.register(**scope, attempt=2, config=config)
    path = runtime.versions.snapshots.path(receipt["report_path"], context)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<!doctype html><html>Verified checkpoint report</html>")
    await runtime._register_native_evaluation_reports(store, context)
    saved = runtime._plan_attempt(store.load_snapshot(), project, "validation")
    if evidence == "previous_plan_alias":
        assert saved is None
        return
    if evidence in {"wrong_dataset", "wrong_training", "unknown_plan_alias"}:
        assert saved is not None and saved.state == "needs_input"
        assert saved.blockers == ("evaluation_input_binding_mismatch",)
        assert saved.waiting_reason
        assert not saved.registered_report_ids and not saved.delivery_outputs
        return
    if evidence != "valid" and not watched:
        assert saved is None
        return
    assert saved is not None
    assert saved.state == "waiting_analysis" and saved.report_state == "ready"
    assert saved.platform_task_id == "123" and saved.registered_report_ids
    assert saved.blockers == (CHECKPOINT_SELECTION_PENDING,)
    assert not saved.execution_outputs and not saved.delivery_outputs
    stale = saved.model_copy(
        update={
            "state": "waiting_receipt",
            "blockers": (),
            "report_state": "not_started",
            "report_uri": None,
            "artifacts": (),
        }
    )
    runtime._record_execution(store, stale, projected_from=stale)
    assert runtime._plan_attempt(store.load_snapshot(), project, "validation") == saved
    overview = project_observations(
        store.load_snapshot().model_copy(update={"project": project}),
        project.project_id,
    )
    node = next(node for node in overview.nodes if node.id == "eval")
    assert saved.run_id in node.current_run_ids
    assert set(saved.registered_report_ids).issubset(node.report_version_ids)
    assert not node.execution_complete
    assert saved.run_id not in await runtime._verified_checkpoint_evaluations(
        store, store.load_snapshot(), project
    )
    for consumer in project.plan.tasks[2:]:
        assert runtime._submission_prerequisites(
            store, store.load_snapshot(), project, consumer
        ) == ["validation"]
    await runtime._register_native_evaluation_reports(store, context)
    assert runtime._plan_attempt(store.load_snapshot(), project, "validation") == saved

    if evidence == "watched_succeeded":
        assert project.cluster
        [watch] = ledger.watches(context.user_id, project.cluster)

        # A provisional report has a platform task ID of its own. A failed
        # comparison must remain visible without discarding that report.
        async def projection():
            snapshot = store.load_snapshot().model_copy(update={"project": project})
            current = await runtime._project_execution_status(snapshot, store)
            result = runtime._plan_attempt(current, project, "validation")
            assert (
                result and result.registered_report_ids == saved.registered_report_ids
            )
            assert not result.delivery_outputs
            return result

        ledger.record_summary(
            watch, {"attempt_ids": [key], "error": "invalid_response"}
        )
        blocked = await projection()
        assert blocked.state == "failed"
        assert "选模" in blocked.waiting_reason and "格式" in blocked.waiting_reason
        assert "等待选模" not in blocked.waiting_reason
        ledger.record_summary(
            watch, {"attempt_ids": ["old"], "error": "invalid_response"}
        )
        assert (await projection()).state == "waiting_analysis"
        assert (
            runtime._plan_attempt(store.load_snapshot(), project, "validation") == saved
        )

    # A workspace claim of completion cannot select this checkpoint implicitly.
    plan = store.conversation_dir / "public_data/workflowPLAN.json"
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(
        json.dumps(
            {
                "runtime": {
                    "tasks": {
                        "validation": {
                            "business_status": "completed",
                            "verified_outputs": {
                                "selected_model": config["model_path"]
                            },
                        }
                    }
                }
            }
        )
    )
    await runtime._capture_plan_progress(
        runtime._active[project.conversation_id], store
    )
    assert runtime._plan_attempt(store.load_snapshot(), project, "validation") == saved


@pytest.mark.parametrize(
    "evidence",
    [
        "valid",
        "wrong_model",
        "wrong_data",
        "wrong_identity",
        "unverified_ids",
        "waiting_report",
        "retry_pending",
        "single_checkpoint",
        "checkpoint_stale_ids",
        "checkpoint_no_browser",
        "checkpoint_ambiguous",
        "checkpoint_wrong_identity",
        "checkpoint_unregistered_copy",
        "registered_copy",
        "foreign_copy",
    ],
)
async def test_native_report_clears_old_blocker_and_releases_only_verified_inputs(
    sdk_project_runtime, version_runtime, tmp_path, monkeypatch, evidence
):
    runtime, context, original = sdk_project_runtime
    project = _project(
        {
            **original.model_dump(),
            "plan": {
                "resources": [
                    {"id": "model", "storage_path": "/workspace/base"},
                    {"id": "data", "storage_path": "/workspace/test.jsonl"},
                ],
                "stages": [{"id": "eval", "kind": "eval"}],
                "tasks": [
                    {
                        "id": "baseline",
                        "stage_id": "eval",
                        "kind": "model_eval",
                        "inputs": [
                            {"name": "model", "resource_id": "model"},
                            {"name": "dataset", "resource_id": "data"},
                        ],
                        "outputs": [
                            {"name": "predictions", "kind": "evaluation"},
                            {"name": "report", "kind": "report"},
                        ],
                    },
                    {
                        "id": "compare",
                        "stage_id": "eval",
                        "kind": "analysis",
                        "inputs": [
                            {
                                "name": "baseline",
                                "task_id": "baseline",
                                "output_name": "report",
                            }
                        ],
                    },
                ],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    store = runtime._store(project.conversation_id)
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval",),
        )
    )
    runtime.versions = version_runtime[0].versions
    assert runtime.versions is not None
    if evidence in {"registered_copy", "foreign_copy"}:
        _publish_serving_copy(
            runtime,
            context,
            project.conversation_id,
            foreign=evidence == "foreign_copy",
        )
    ledger = CheckpointEvaluations(tmp_path)
    runtime.checkpoint_evaluations = ledger
    run = runtime._ensure_plan_attempt(store, project, "baseline")
    assert run is not None
    runtime._record_execution(
        store,
        run.model_copy(
            update={"state": "needs_input", "waiting_reason": "Playwright unavailable"}
        ),
    )
    scope: dict = dict(
        owner=context.user_id,
        conversation=project.conversation_id,
        project=project.project_id,
        route=project.cluster,
        training_run=run.run_id,
        node="baseline",
        checkpoint="/workspace/base",
        step=None,
        kind="test",
    )
    config = {
        "training_run": run.run_id,
        "node_id": "baseline",
        "model_path": "/workspace/base",
        "sample_data": "/workspace/test.jsonl",
        "checkpoint": "/workspace/base",
        "step": None,
    }
    if evidence == "wrong_model":
        config["model_path"] = "/workspace/another-model"
    if evidence in {"registered_copy", "foreign_copy"}:
        config["model_path"] = "/workspace/copy"
    if evidence == "wrong_data":
        config["sample_data"] = "/workspace/train.jsonl"
    if "checkpoint" in evidence:
        scope.update(kind="checkpoint", step=12)
        config.update(kind="checkpoint", step=12)
        if evidence == "checkpoint_unregistered_copy":
            config["model_path"] = "/workspace/copy"
    key, _ = ledger.register(**scope, attempt=1, config=config)
    receipt = {
        "phase": "report_ready",
        "run_id": 10,
        "task_id": "123",
        "task_status": "Succeeded",
        "verified_sample_ids_sha256": "a" * 64,
        "report_path": "/native/report.html",
        "metrics_path": "/native/metrics.json",
        "predictions_path": "/workspace/native/predictions.jsonl",
        "verified_execution": {
            "run_id": 10,
            "training_run": run.run_id,
            "stage": "baseline",
            "step": None,
            "checkpoint": "/workspace/base",
            "model_path": config["model_path"],
        },
    }
    if "checkpoint" in evidence:
        receipt["verified_execution"]["step"] = 12
        receipt["expected_sample_ids_sha256"] = "a" * 64
        receipt["report_browser_validation"] = {"engine": "chromium"}
        if evidence == "checkpoint_stale_ids":
            receipt["expected_sample_ids_sha256"] = "b" * 64
        if evidence == "checkpoint_no_browser":
            receipt.pop("report_browser_validation")
        if evidence == "checkpoint_wrong_identity":
            receipt["verified_execution"]["step"] = 13
    if evidence == "wrong_identity":
        receipt["verified_execution"] = {}
    if evidence == "unverified_ids":
        receipt.pop("verified_sample_ids_sha256")
    if evidence == "waiting_report":
        receipt["phase"] = "waiting_report"
    ledger.record(key, receipt)
    if evidence in {"retry_pending", "checkpoint_ambiguous"}:
        ledger.register(**scope, attempt=2, config=config)
    source = runtime.versions.snapshots.path(receipt["report_path"], context)
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("<html>Verified evaluation report</html>")
    await runtime._register_native_evaluation_reports(store, context)
    saved = runtime._plan_attempt(store.load_snapshot(), project, "baseline")
    assert saved is not None
    if evidence not in {"valid", "registered_copy", "single_checkpoint"}:
        assert saved.state == "needs_input" and saved.report_state == "not_started"
        assert runtime._submission_prerequisites(
            store, store.load_snapshot(), project, project.plan.tasks[1]
        ) == ["baseline"]
        return
    assert saved.state == "succeeded" and saved.report_state == "ready"
    assert saved.waiting_reason is None and saved.registered_report_ids
    expected_paths = (
        "/workspace/native/predictions.jsonl",
        "/workspace/native/metrics.json",
        "/workspace/test.jsonl",
    )
    assert saved.report_input_paths == expected_paths
    assert report_input_paths(
        project,
        project.plan.tasks[1],
        {"baseline": "/workspace/native/report.html"},
        store.load_snapshot().experiment_executions or (),
    ) == ("/workspace/native/report.html", *expected_paths)
    assert (
        saved.delivery_outputs["predictions"] == "/workspace/native/predictions.jsonl"
    )
    assert (
        runtime._submission_prerequisites(
            store, store.load_snapshot(), project, project.plan.tasks[1]
        )
        == []
    )
    await runtime._register_native_evaluation_reports(store, context)
    assert runtime._plan_attempt(store.load_snapshot(), project, "baseline") == saved
    runtime._record_execution(
        store, saved.model_copy(update={"report_input_paths": ()})
    )
    await runtime._register_native_evaluation_reports(store, context)
    restored = runtime._plan_attempt(store.load_snapshot(), project, "baseline")
    assert restored == saved
    assert restored.registered_report_ids == saved.registered_report_ids
    # A stale workspace record must not overwrite the verified delivery.
    path = store.conversation_dir / "public_data/workflowPLAN.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"runtime": {"tasks": {"baseline": {"business_status": "in_progress"}}}}
        )
    )
    active = runtime._active[project.conversation_id]
    await runtime._capture_plan_progress(active, store)
    assert runtime._plan_attempt(store.load_snapshot(), project, "baseline") == saved


async def test_result_changes_reconcile_even_without_a_new_user_request(
    sdk_project_runtime, monkeypatch
):
    runtime, context, project = sdk_project_runtime
    entered, release = asyncio.Event(), asyncio.Event()

    async def reconcile(*_args):
        entered.set()
        await release.wait()
        return True

    versions = AsyncMock(side_effect=reconcile)
    continuation = AsyncMock()
    monkeypatch.setattr(runtime, "reconcile_versions", versions)
    monkeypatch.setattr(runtime, "_recover_saved_project_step", continuation)
    runtime.checkpoint_evaluation_changed(project.conversation_id, None)
    await entered.wait()
    runtime.checkpoint_evaluation_changed(project.conversation_id, None)
    release.set()
    await runtime._checkpoint_rechecks[project.conversation_id]
    assert versions.await_count == continuation.await_count == 2
    assert versions.await_args is not None
    assert versions.await_args.args == (project.conversation_id, context)


@pytest.mark.parametrize("old_attempt", [1, 3])
def test_manual_task_retry_replaces_legacy_stage_failure_without_crossing_datasets(
    old_attempt,
):
    watch = {
        "training_run": "train:1",
        "config": {
            "node_id": "eval",
            "node_aliases": ["validation"],
            "sample_data": "/workspace/val.jsonl",
            "recipe": "frozen",
            "layout": "single-turn",
        },
    }

    def row(node, status, data):
        return {
            "id": node,
            "training_run": "train:1",
            "node": node,
            "step": 1,
            "kind": "checkpoint",
            "attempt": 1,
            "checkpoint": "/checkpoint-1",
            "status": status,
            "config": {
                "sample_data": data,
                "recipe": "frozen",
                "layout": "single-turn",
            },
            "receipt": {"phase": "report_ready" if status == "completed" else "failed"},
        }

    old = row("eval", "failed", "/workspace/val.jsonl")
    old["attempt"] = old_attempt
    repaired = row("validation", "completed", "/workspace/val.jsonl")
    wrong = row("validation", "completed", "/workspace/test.jsonl")
    repaired_evidence = comparison_evidence(watch, [old, repaired, wrong], {1})
    assert repaired_evidence is not None
    assert repaired_evidence[0]["attempt_id"] == "validation"
    failed_evidence = comparison_evidence(watch, [old, wrong], {1})
    assert failed_evidence is not None
    assert failed_evidence[0]["status"] == "failed"


def test_legacy_watch_accepts_only_a_complete_consistent_task_rescore():
    config = dict(node_id="eval", managed=True, rubric="old", sample_data="val")
    watch: dict = dict(
        training_run="train", config={**config, "node_aliases": ["score"]}
    )

    def attempt(step: int, node: str) -> dict:
        path = f"/checkpoint-{step}"
        identity = dict(training_run="train", step=step, checkpoint=path)
        return dict(
            **identity,
            id=f"{node}-{step}",
            node=node,
            kind="checkpoint",
            status="failed" if node == "eval" else "completed",
            config=dict(
                **identity,
                node_id=node,
                model_path=path,
                sample_data="val",
                rubric="old" if node == "eval" else "new",
            ),
            receipt=dict(
                phase="report_ready",
                run_id=step,
                report_path=f"/report/{step}",
                verified_execution=dict(
                    **identity, run_id=step, stage=node, model_path=path
                ),
                script_sha256="a" * 64,
                verified_sample_ids_sha256="b" * 64,
                expected_sample_ids_sha256="b" * 64,
            ),
        )

    steps = {1, 2}
    rows = [attempt(step, node) for node in ("eval", "score") for step in (1, 2)]
    summary = dict(
        path="/comparison",
        selected_step=1,
        selected_model="/checkpoint-1",
        attempt_ids=["score-1", "score-2"],
    )
    assert verified_checkpoint_selection(watch, rows, steps, summary) == rows[2]
    assert watch["config"]["rubric"] == "old"
    assert comparison_watch(watch, rows[:-1], steps) is watch
    for section, key, value in [
        ("config", "sample_data", "other"),
        ("config", "rubric", "different"),
        ("receipt", "script_sha256", "c" * 64),
        ("receipt", "verified_sample_ids_sha256", "d" * 64),
        ("receipt", "verified_execution", {}),
    ]:
        retry = attempt(2, "score")
        retry[section][key] = value
        assert (
            verified_checkpoint_selection(watch, [*rows, retry], steps, summary) is None
        )
    retry = attempt(2, "score")
    retry["config"]["model_path"] = retry["receipt"]["verified_execution"][
        "model_path"
    ] = "/other"
    assert comparison_watch(watch, [*rows, retry], steps) is watch


def test_watch_binds_its_dataset_task_instead_of_stage_final_analysis():
    project = _project(
        {
            "project_id": "project",
            "conversation_id": "chat",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {
                "stages": [
                    {"id": "train", "kind": "train"},
                    {"id": "eval", "kind": "eval"},
                ],
                "resources": [
                    {"id": "val", "storage_path": "/workspace/val.jsonl"},
                    {"id": "test", "storage_path": "/workspace/test.jsonl"},
                ],
                "tasks": [
                    {
                        "id": "train",
                        "stage_id": "train",
                        "kind": "train_run",
                        "inputs": [{"name": "validation", "resource_id": "val"}],
                        "outputs": [{"name": "model", "kind": "model"}],
                    },
                    *[
                        {
                            "id": name,
                            "stage_id": "eval",
                            "kind": "model_eval",
                            "outputs": [{"name": "scores", "kind": "report"}],
                            "inputs": [
                                {
                                    "name": "model",
                                    "task_id": "train",
                                    "output_name": "model",
                                },
                                {"name": "dataset", "resource_id": data},
                            ],
                        }
                        for name, data in [("validation", "val"), ("heldout", "test")]
                    ],
                    {
                        "id": "compare",
                        "stage_id": "eval",
                        "kind": "analysis",
                        "outputs": [{"name": "report", "kind": "report"}],
                        "inputs": [
                            {
                                "name": "scores",
                                "task_id": "validation",
                                "output_name": "scores",
                            }
                        ],
                    },
                ],
            },
        }
    )
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert checkpoint_eval_tasks(project, policy) == {"validation": "train"}
    watch = {
        "training_node": "train",
        "config": {"node_id": "eval", "sample_data": "/workspace/val.jsonl"},
    }
    selected = checkpoint_watch_task(project, policy, watch)
    assert selected is not None and selected.id == "validation"
    watch["config"]["sample_data"] = json.dumps(
        {"dataset_path": "/workspace/val.jsonl"}
    )
    selected = checkpoint_watch_task(project, policy, watch)
    assert selected is not None and selected.id == "validation"
    watch["config"]["node_id"] = "heldout"
    assert checkpoint_watch_task(project, policy, watch) is None


@pytest.mark.parametrize(
    "evidence",
    [
        "valid",
        "other_model",
        "other_training",
        "other_dataset",
        "unverified_selection",
        "selection_retry",
        "older_final_retry",
    ],
)
async def test_selected_checkpoint_heldout_report_uses_verified_selection(
    sdk_project_runtime, version_runtime, monkeypatch, evidence
):
    runtime, context, original = sdk_project_runtime
    project = _project(
        {
            **original.model_dump(),
            "plan": {
                "resources": [
                    {"id": "val", "storage_path": "/workspace/val.jsonl"},
                    {"id": "test", "storage_path": "/workspace/test.jsonl"},
                ],
                "stages": [
                    {"id": "train", "kind": "train"},
                    {"id": "eval", "kind": "eval"},
                ],
                "tasks": [
                    {
                        "id": "train",
                        "stage_id": "train",
                        "kind": "train_run",
                        "inputs": [{"name": "validation", "resource_id": "val"}],
                        "outputs": [{"name": "final_model", "kind": "model"}],
                    },
                    *[
                        {
                            "id": task,
                            "stage_id": "eval",
                            "kind": "model_eval",
                            "inputs": [
                                {
                                    "name": "model",
                                    "task_id": "train",
                                    "output_name": "final_model",
                                },
                                {"name": "dataset", "resource_id": data},
                            ],
                            "outputs": [{"name": "scores", "kind": "evaluation"}],
                        }
                        for task, data in [("validation", "val"), ("heldout", "test")]
                    ],
                    {
                        "id": "compare",
                        "stage_id": "eval",
                        "kind": "analysis",
                        "inputs": [
                            {
                                "name": "scores",
                                "task_id": "heldout",
                                "output_name": "scores",
                            }
                        ],
                    },
                ],
            },
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    store = runtime._store(project.conversation_id)
    store.apply_configuration(
        SessionPolicy(
            preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            tool_allowlist=("run_checkpoint_eval",),
        )
    )
    runtime.versions = version_runtime[0].versions
    assert runtime.versions is not None
    train = runtime._ensure_plan_attempt(store, project, "train")
    heldout = runtime._ensure_plan_attempt(store, project, "heldout")
    assert train is not None and heldout is not None
    runtime._record_execution(
        store,
        train.model_copy(
            update={
                "state": "succeeded",
                "report_state": "ready",
                "delivery_outputs": {"final_model": "/workspace/train/final_model"},
            }
        ),
    )
    model, checkpoint = (
        "/workspace/train/checkpoint-8/merged",
        "/workspace/train/checkpoint-8",
    )

    def evaluation(node, kind, data):
        config = {
            "training_run": train.run_id,
            "node_id": node,
            "checkpoint": checkpoint,
            "step": 8,
            "model_path": model,
            "sample_data": data,
        }
        return {
            "id": node,
            "node": node,
            "training_run": train.run_id,
            "checkpoint": checkpoint,
            "step": 8,
            "kind": kind,
            "attempt": 1,
            "status": "completed",
            "config": config,
            "receipt": {
                "phase": "report_ready",
                "run_id": 12,
                "verified_sample_ids_sha256": "a" * 64,
                "report_path": "/native/heldout.html",
                "metrics_path": "/native/metrics.json",
                "predictions_path": "/workspace/native/heldout.jsonl",
                "verified_execution": {
                    "run_id": 12,
                    "training_run": train.run_id,
                    "stage": node,
                    "checkpoint": checkpoint,
                    "step": 8,
                    "model_path": model,
                },
            },
        }

    selection = evaluation("validation", "checkpoint", "/workspace/val.jsonl")
    test = evaluation("heldout", "test", "/workspace/test.jsonl")
    if evidence == "other_model":
        test["config"]["model_path"] = test["receipt"]["verified_execution"][
            "model_path"
        ] = "/workspace/train/checkpoint-9/merged"
    if evidence == "other_training":
        test["config"]["training_run"] = test["receipt"]["verified_execution"][
            "training_run"
        ] = "other-training:1"
    if evidence == "other_dataset":
        test["config"]["sample_data"] = "/workspace/val.jsonl"
    if evidence == "unverified_selection":
        selection["receipt"]["verified_execution"] = {}
    ledger = Mock()
    ledger.watches.return_value = [
        {
            "project": project.project_id,
            "training_node": "train",
            "training_run": train.run_id,
            "config": {
                "node_id": "validation",
                "managed": True,
                "sample_data": "/workspace/val.jsonl",
            },
        }
    ]
    ledger.attempts.return_value = [selection, test]
    if evidence == "older_final_retry":
        older = json.loads(json.dumps(test))
        older.update(id="older-final", attempt=3)
        for identity in [older["config"], older["receipt"]["verified_execution"]]:
            identity.update(
                model_path="/workspace/train/final_model",
                checkpoint="/workspace/train/final_model",
                step=None,
            )
        older.update(checkpoint="/workspace/train/final_model", step=None)
        ledger.attempts.return_value = [older, selection, test]
    ledger.remember_watch_steps.return_value = {8}
    ledger.summary.return_value = {
        "path": "/native/comparison.json",
        "selected_step": 8,
        "selected_model": model,
        "attempt_ids": ["validation"],
    }
    if evidence == "selection_retry":
        retry = {
            **selection,
            "id": "selection-retry",
            "attempt": 2,
            "status": "running",
            "receipt": {},
        }
        ledger.attempts.return_value = [selection, test, retry]
    runtime.checkpoint_evaluations = ledger
    request = CheckpointEvalRequest.model_validate(
        {
            **test["config"],
            "kind": "test",
            "recipe": "accuracy",
            "rubric": "exact",
            "gpu_product": "GPU",
        }
    )
    preflight = runtime.validate_evaluation_submission(
        project.conversation_id, replace(context, x_cluster=project.cluster), request
    )
    if evidence in {"valid", "older_final_retry"}:
        await preflight
    else:
        with pytest.raises(ValueError):
            await preflight
    source = runtime.versions.snapshots.path("/native/heldout.html", context)
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("<html>Held-out evaluation</html>")
    request = CheckpointEvalRequest.model_validate(
        {
            **test["config"],
            "kind": "test",
            "recipe": "exact",
            "rubric": "Exact",
            "gpu_product": "NVIDIA-H20",
        }
    )
    context = replace(context, x_cluster=project.cluster)
    if evidence in {"valid", "older_final_retry"}:
        await runtime.validate_native_evaluation_submission(
            project.conversation_id, context, request
        )
    else:
        with pytest.raises(ValueError):
            await runtime.validate_native_evaluation_submission(
                project.conversation_id, context, request
            )
    await runtime._register_native_evaluation_reports(store, context)
    snapshot = store.load_snapshot()
    saved = runtime._plan_attempt(snapshot, project, "heldout")
    assert saved is not None
    verified = await runtime._verified_checkpoint_evaluations(store, snapshot, project)
    if evidence not in {"valid", "older_final_retry"}:
        assert saved.report_state == "not_started" and saved.run_id not in verified
        return
    assert saved.state == "succeeded" and saved.report_state == "ready"
    assert saved.run_id in verified
    assert saved.delivery_outputs["scores"] == "/workspace/native/heldout.jsonl"
    assert (
        runtime._submission_prerequisites(
            store, snapshot, project, project.plan.tasks[-1]
        )
        == []
    )
    await runtime._register_native_evaluation_reports(store, context)
    assert runtime._plan_attempt(store.load_snapshot(), project, "heldout") == saved


async def test_project_validators_use_authorized_conversation_and_approved_plan(
    sdk_project_runtime,
):
    runtime, context, project = sdk_project_runtime
    scope = project.conversation_id
    task_id = project.plan.tasks[0].id
    content = json.dumps({"runtime": {"tasks": {task_id: {"attempt": 1}}}})
    await runtime.validate_workflow_plan(scope, context, content)
    with pytest.raises(ValueError, match="plan.goal"):
        await runtime.validate_workflow_plan(
            scope,
            context,
            json.dumps(
                {
                    **json.loads(content),
                    "plan": {"goal": project.plan.goal + " changed"},
                }
            ),
        )
    with pytest.raises(ValueError, match="current task IDs"):
        await runtime.validate_workflow_plan(
            scope, context, json.dumps({"runtime": {"tasks": {"obsolete": {}}}})
        )
    request = CheckpointEvalRequest(
        kind="test",
        training_run="project:eval:1",
        node_id="eval",
        checkpoint="/workspace/model",
        model_path="/workspace/model",
        sample_data="/workspace/data.jsonl",
        recipe="exact",
        rubric="score",
        gpu_product="GPU",
    )
    for foreign in (
        replace(context, user_id="foreign"),
        replace(context, profile_id="foreign"),
    ):
        with pytest.raises(PermissionError):
            await runtime.validate_workflow_plan(scope, foreign, content)
        with pytest.raises(PermissionError):
            await runtime.validate_evaluation_submission(scope, foreign, request)


@pytest.fixture(
    params=[
        {"messages_field": "messages"},
        {
            "image_field": "images",
            "user_prompt_field": "question",
            "assistant_response_field": "answer",
        },
    ]
)
def fixed_validation_export(request):
    project = _project(
        {
            "project_id": "project",
            "conversation_id": "chat",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "cluster": "test",
            "plan": {
                "resources": [
                    {"id": name, "storage_path": f"/workspace/{name}.jsonl"}
                    for name in ("dev", "test")
                ],
                "stages": [
                    {"id": name, "kind": name} for name in ("dataset", "train", "eval")
                ],
                "tasks": [
                    {
                        "id": "prepare",
                        "stage_id": "dataset",
                        "kind": "clean_label",
                        "inputs": [
                            {"name": "fixed_dev", "resource_id": "dev"},
                            {"name": "fixed_test", "resource_id": "test"},
                        ],
                        "outputs": [{"name": "validation_data", "kind": "dataset"}],
                    },
                    {
                        "id": "train",
                        "stage_id": "train",
                        "kind": "train_run",
                        "inputs": [
                            {
                                "name": "validation_data",
                                "task_id": "prepare",
                                "output_name": "validation_data",
                            }
                        ],
                        "outputs": [{"name": "checkpoints", "kind": "model"}],
                        "training_data": {
                            "splits": {
                                "train": "/workspace/export/train_messages.jsonl",
                                "val": "/workspace/export/val_messages.jsonl",
                            },
                            "train_fields": request.param,
                            "split_unit": "record",
                        },
                    },
                    {
                        "id": "selection",
                        "stage_id": "eval",
                        "kind": "model_eval",
                        "inputs": [
                            {
                                "name": "model",
                                "task_id": "train",
                                "output_name": "checkpoints",
                            },
                            {
                                "name": "fixed_dev",
                                "resource_id": "dev",
                                "evaluation_role": "dataset",
                            },
                        ],
                        "outputs": [{"name": "selected_model", "kind": "model"}],
                    },
                ],
            },
        }
    )
    run = ExperimentExecutionView(
        run_id="dataset-run",
        project_id="project",
        plan_sequence=1,
        task_id="prepare",
        stage_id="dataset",
        task_name="Prepare",
        role_id="main",
        state="succeeded",
        report_state="ready",
        plan_attempt=2,
        platform_task_id="dataset-task",
        delivery_outputs={"validation_data": "/workspace/export/val_messages.jsonl"},
    )
    snapshot = ConversationSnapshot(
        conversation_id="chat",
        capabilities=HarnessCapabilities(),
        experiment_executions=(run,),
        external_tasks=(
            ExternalTaskState(
                task_id="dataset-task",
                kind="data_preparation",
                status="succeeded",
                submitted_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:01Z",
            ),
        ),
    )
    receipt = WorkflowExecutionRequest(
        request_id="submission",
        conversation_id="chat",
        workflow_path="workflow.py",
        fingerprint="validated",
        workflow={},
        summary={},
        status="submitted",
        task_id="dataset-task",
        correlation=TaskCorrelation(
            conversation_id="chat",
            task_kind="data_preparation",
            cluster="test",
            execution=ProjectTaskReference(
                project_id="project", plan_sequence=1, task_id="prepare", attempt=2
            ),
        ),
        dataset_recipe=DatasetRecipeReceipt(
            source_path="/workspace/train.jsonl",
            output_directory="/workspace/export",
            fixed_validation_path="/workspace/dev.jsonl",
            command_template="verified recipe",
            assets=(
                DatasetRecipeAsset(
                    role="verifier", path="/workspace/verify.py", sha256="a" * 64
                ),
            ),
            uses_labeling_gateway=False,
        ),
    )
    return project, snapshot, receipt


def test_fixed_validation_lineage_requires_successful_recipe_evidence(
    fixed_validation_export,
):
    project, snapshot, receipt = fixed_validation_export
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert checkpoint_eval_tasks(project, policy) == {"selection": "train"}
    assert verified_checkpoint_validation(
        project, snapshot, project.plan.tasks[1], project.plan.tasks[2], [receipt]
    )
    assert not verified_checkpoint_validation(
        project, snapshot, project.plan.tasks[1], project.plan.tasks[2], []
    )


@pytest.mark.parametrize(
    "invalid",
    [
        "failed_dataset",
        "no_report",
        "old_attempt",
        "other_project",
        "other_cluster",
        "missing_recipe",
        "other_source",
        "changed_output",
        "missing_verifier",
        "failed_platform",
    ],
)
def test_fixed_validation_lineage_rejects_unverified_exports(
    fixed_validation_export, invalid
):
    project, snapshot, receipt = fixed_validation_export
    run = snapshot.experiment_executions[0]
    recipe = receipt.dataset_recipe
    assert recipe is not None and receipt.correlation is not None
    reference = receipt.correlation.execution
    assert reference is not None
    if invalid in {"failed_dataset", "no_report", "changed_output"}:
        changes = (
            {"state": "failed"}
            if invalid == "failed_dataset"
            else {"report_state": "not_started"}
            if invalid == "no_report"
            else {"delivery_outputs": {"validation_data": "/workspace/changed.jsonl"}}
        )
        snapshot = snapshot.model_copy(
            update={"experiment_executions": (run.model_copy(update=changes),)}
        )
    elif invalid in {"old_attempt", "other_project", "other_cluster"}:
        change = {"attempt": 1} if invalid == "old_attempt" else {"project_id": "other"}
        correlation = (
            receipt.correlation.model_copy(update={"cluster": "other"})
            if invalid == "other_cluster"
            else receipt.correlation.model_copy(
                update={"execution": reference.model_copy(update=change)}
            )
        )
        receipt = receipt.model_copy(update={"correlation": correlation})
    elif invalid in {"missing_recipe", "other_source", "missing_verifier"}:
        replacement = (
            None
            if invalid == "missing_recipe"
            else recipe.model_copy(
                update={"fixed_validation_path": "/workspace/test.jsonl"}
                if invalid == "other_source"
                else {"assets": ()}
            )
        )
        receipt = receipt.model_copy(update={"dataset_recipe": replacement})
    else:
        snapshot = snapshot.model_copy(
            update={
                "external_tasks": (
                    snapshot.external_tasks[0].model_copy(update={"status": "failed"}),
                )
            }
        )
    assert not verified_checkpoint_validation(
        project, snapshot, project.plan.tasks[1], project.plan.tasks[2], [receipt]
    )


@pytest.mark.parametrize("alias", [False, True])
def test_dataset_lineage_does_not_make_holdout_a_selection_set(
    fixed_validation_export, alias
):
    project, snapshot, receipt = fixed_validation_export
    selection = project.plan.tasks[2]
    dataset = selection.inputs[1].model_copy(update={"resource_id": "test"})
    selection = selection.model_copy(update={"inputs": (selection.inputs[0], dataset)})
    project = project.model_copy(
        update={
            "plan": project.plan.model_copy(
                update={"tasks": (*project.plan.tasks[:2], selection)}
            )
        }
    )
    if alias:
        resources = tuple(
            resource.model_copy(update={"storage_path": "/workspace/dev.jsonl"})
            if resource.id == "test"
            else resource
            for resource in project.plan.resources
        )
        selection = selection.model_copy(
            update={
                "inputs": (
                    selection.inputs[0],
                    selection.inputs[1].model_copy(update={"resource_id": "dev"}),
                )
            }
        )
        project = project.model_copy(
            update={
                "plan": project.plan.model_copy(
                    update={
                        "resources": resources,
                        "tasks": (*project.plan.tasks[:2], selection),
                    }
                )
            }
        )
    assert not checkpoint_eval_tasks(
        project, ECHOMIND_PRODUCT_PROFILE.preparation_policy
    )
    assert not verified_checkpoint_validation(
        project, snapshot, project.plan.tasks[1], selection, [receipt]
    )


def test_fixed_validation_accepts_verified_export_instead_of_planned_path(
    fixed_validation_export,
):
    project, snapshot, receipt = fixed_validation_export
    train = project.plan.tasks[1]
    assert train.training_data is not None
    train = train.model_copy(
        update={
            "training_data": train.training_data.model_copy(
                update={
                    "splits": {
                        "train": "/workspace/planned/train.jsonl",
                        "val": "/workspace/planned/val.jsonl",
                    }
                }
            )
        }
    )
    project = project.model_copy(
        update={
            "plan": project.plan.model_copy(
                update={"tasks": (project.plan.tasks[0], train, project.plan.tasks[2])}
            )
        }
    )
    assert verified_checkpoint_validation(
        project, snapshot, train, project.plan.tasks[2], [receipt]
    )


@pytest.mark.parametrize("exported", [False, True])
async def test_checkpoint_watch_uses_verified_dataset_path(
    sdk_project_runtime, fixed_validation_export, exported
):
    runtime, _, _ = sdk_project_runtime
    project, snapshot, _ = fixed_validation_export
    train = project.plan.tasks[1]
    assert train.training_data is not None
    train = train.model_copy(
        update={
            "training_data": train.training_data.model_copy(
                update={
                    "splits": {
                        "train": "/workspace/planned/train.jsonl",
                        "val": "/workspace/planned/val.jsonl",
                    }
                }
            )
        }
    )
    selection = project.plan.tasks[2]
    selection = selection.model_copy(
        update={
            "inputs": (
                selection.inputs[0],
                selection.inputs[1].model_copy(
                    update={
                        "resource_id": None,
                        "task_id": "prepare",
                        "output_name": "validation_data",
                    }
                ),
            )
        }
    )
    project = project.model_copy(
        update={
            "plan": project.plan.model_copy(
                update={"tasks": (project.plan.tasks[0], train, selection)}
            )
        }
    )
    config = {
        "node_id": "eval",
        "sample_data": "/workspace/export/val_messages.jsonl"
        if exported
        else "/workspace/planned/val.jsonl",
    }
    assert (
        runtime._approved_checkpoint_watch(
            snapshot,
            project,
            ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            train,
            config,
        )
        is exported
    )
