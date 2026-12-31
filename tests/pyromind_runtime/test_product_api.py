from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from pydantic import JsonValue, SecretStr

import harness_adapter.pi_adapter.adapter as pi_adapter_module
from harness_adapter.pi_adapter import PiAdapter
from pyromind_agent_server import echomind_consolidation
from pyromind_agent_server.api import echomind_projects as echomind_project_api
from pyromind_agent_server.api.echomind_projects import router as echomind_router
from pyromind_agent_server.api.router import (
    _resolve_cursor,
    _sse_stream,
    create_product_router,
)
from pyromind_agent_server.app import create_app
from pyromind_agent_server.bootstrap import install_product_api
from pyromind_agent_server.config import Config
from pyromind_agent_server.echomind_graph_runs import (
    GraphRunStore,
    RuntimeFailure,
    TaskRun,
)
from pyromind_agent_server.echomind_projects import (
    ProjectGraph,
    ProjectInfo,
    ProjectNode,
    ProjectRecord,
    ProjectStore,
)
from pyromind_agent_server.echomind_publication import (
    ProjectPublicationService,
    PromotionPolicy,
    PublicationStore,
    PublishedGraph,
    RuntimeRequirements,
)
from pyromind_agent_server.echomind_resource_proposals import prepare_runtime_resources
from pyromind_agent_server.echomind_runtime_slots import (
    RuntimeSlot,
    RuntimeSlotStore,
    TracerBufferConfig,
    TracerRuntime,
)
from pyromind_agent_server.echomind_script_consolidation import ConsolidationCompilation
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore
from pyromind_agent_server.echomind_storage import ProjectLease
from pyromind_agent_server.echomind_tracer_admin import (
    load_tracer_admin_key,
    save_tracer_admin_key,
)
from pyromind_agent_server.profiles import (
    ECHOMIND_PRODUCT_PROFILE,
    ConversationProfile,
)
from pyromind_agent_server.service_context import ProductServiceContext
from pyromind_runtime.application.consolidation_evidence import (
    ConsolidationEvidence,
    ConsolidationStageEvidence,
)
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import UserMessageCommand
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_chat import CHAT_PREFIX, CHAT_PROFILE
from pyromind_runtime.domain.echomind_resources import RuntimeResourceProposalArguments
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    PlanOwner,
    PlanResource,
)
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.infrastructure.sql_preparation import SQLPreparationStore
from pyromind_runtime.infrastructure.sql_project_store import metadata
from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore
from pyromind_runtime.ports.harness import SessionSpec
from pyromind_runtime.ports.storage import EvaluationStorageMissingError

from .fake_adapter import FakeAdapter


def _app(tmp_path, runtime: ConversationRuntime) -> FastAPI:
    app = FastAPI()
    app.state.config = Config(
        conversations_path=tmp_path / "conversations",
        workspace_path=tmp_path / "workspace",
        enable_session_api_key_auth=False,
        enable_pyromind_jwt_auth=False,
    )
    app.state.conversation_service = ProductServiceContext(
        conversations_dir=tmp_path / "conversations"
    )
    app.state.product_runtime = runtime
    from pyromind_agent_server.api.router import create_product_router

    app.include_router(create_product_router())
    return app


async def test_composed_app_mounts_product_router(tmp_path) -> None:
    app = create_app(
        Config(
            conversations_path=tmp_path / "conversations",
            workspace_path=tmp_path / "workspace",
            enable_session_api_key_auth=False,
            enable_pyromind_jwt_auth=False,
        )
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/api/v2/pyromind/conversations",
            headers={"x-pyromind-debug-user-id": "42"},
        )

    # Lifespan is intentionally not entered, so the runtime is unavailable;
    # 503 proves the composed app matched the Product route instead of 404.
    assert response.status_code == 503


@pytest.mark.parametrize("kind", ["development", "flywheel"])
async def test_round_cleanup_only_exposes_safe_storage_errors(
    tmp_path, kind, monkeypatch
):
    from pyromind_agent_server.echomind_storage_cleanup import StorageCleanupError

    root = tmp_path / "conversations"
    cid = uuid4().hex
    directory = root / cid
    directory.mkdir(parents=True)
    (directory / ".agent-profile").write_text(
        ECHOMIND_PRODUCT_PROFILE.conversation_marker or ""
    )
    FileProductStore(directory).create(
        ConversationSnapshot(conversation_id=cid, capabilities=HarnessCapabilities()),
        user_id="42",
        profile_id="echomind",
    )
    runtime = ConversationRuntime(root, {"pi": FakeAdapter()})
    reason = "Storage 删除目录失败（delete，HTTP 503）服务暂不可用"
    monkeypatch.setattr(
        runtime,
        "manage_lifecycle",
        AsyncMock(
            side_effect=[
                StorageCleanupError(reason),
                RuntimeError("private diagnostic"),
            ]
        ),
    )
    app = _app(tmp_path, runtime)
    app.include_router(create_product_router(ECHOMIND_PRODUCT_PROFILE))
    url = f"/api/v2/echomind/conversations/{cid}/lifecycle/{kind}/1"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={
            "x-pyromind-debug-user-id": "42",
            "X-Cleanup-Confirmation": "confirmed",
        },
    ) as client:
        response = await client.post(url)
        assert response.status_code == 409 and response.json()["detail"] == reason
        response = await client.post(url)
        assert response.status_code == 409 and "private diagnostic" not in response.text


async def test_delete_echomind_conversation_archives_its_projects(tmp_path) -> None:
    root = tmp_path / "sessions"
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'experiments.sqlite3'}")
    metadata.create_all(engine)
    preparations = SQLPreparationStore(engine)
    runtime = ConversationRuntime(
        root, {"pi": FakeAdapter()}, preparation_store=preparations
    )
    app = _app(tmp_path, runtime)
    app.state.conversation_service = ProductServiceContext(conversations_dir=root)
    app.include_router(create_product_router(ECHOMIND_PRODUCT_PROFILE))
    app.include_router(echomind_router)
    projects = ProjectStore.for_conversations_dir(root)
    conversation_id, unrelated_id = uuid4().hex, uuid4().hex
    for identity in (conversation_id, unrelated_id):
        directory = root / identity
        directory.mkdir(parents=True)
        (directory / ".agent-profile").write_text(
            ECHOMIND_PRODUCT_PROFILE.conversation_marker or ""
        )
        FileProductStore(directory).create(
            ConversationSnapshot(
                conversation_id=identity, capabilities=HarnessCapabilities()
            ),
            user_id="42",
            profile_id="echomind",
        )

    def create_project(identity: str) -> str:
        project_id = str(uuid4())
        projects.save(
            ProjectInfo(
                project=ProjectRecord(
                    project_id=project_id,
                    name="Project",
                    description="",
                    skill="experiment-planning",
                    owner_user_id="42",
                    conversation_id=identity,
                    cluster="us-west-1#pre",
                ),
                graph=ProjectGraph(graph_id=str(uuid4()), project_id=project_id),
            )
        )
        return project_id

    first, duplicate = create_project(conversation_id), create_project(conversation_id)
    unrelated = create_project(unrelated_id)
    chat_id = CHAT_PREFIX + conversation_id
    chat_directory = root / chat_id
    chat_directory.mkdir()
    chat = FileProductStore(chat_directory)
    chat.create(
        ConversationSnapshot(
            conversation_id=chat_id, capabilities=HarnessCapabilities()
        ),
        user_id="42",
        profile_id=CHAT_PROFILE,
    )
    store = FileProductStore(root / conversation_id)
    base = "/api/v2/echomind/conversations"
    project_base = "/api/echomind/projects"
    transport = httpx.ASGITransport(app=app)
    headers = {"x-pyromind-debug-user-id": "42"}
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers=headers
    ) as client:
        path = f"{base}/{conversation_id}"
        preview_url = f"{path}/deletion/preview"
        report_path = f"/.pyromind-agent/{conversation_id}/report.json"
        prediction_path = "/evaluations/run-1/predictions.jsonl"
        for identity, user, paths in (
            (conversation_id, "42", ("/datasets/original.jsonl",)),
            (unrelated_id, "42", (report_path,)),
            (uuid4().hex, "7", (prediction_path,)),
        ):
            owner = PlanOwner(
                conversation_id=identity,
                user_id=user,
                profile_id=ECHOMIND_PRODUCT_PROFILE.profile_id,
            )
            preparations.initialize(owner)
            preparations.ensure_identity(owner, "us-west-1#pre")
            original = preparations.get(owner)
            plan = ExperimentContext(
                resources=tuple(
                    PlanResource(
                        id=str(i), name="Input", storage_path=f"/workspace{entry}"
                    )
                    for i, entry in enumerate(paths)
                )
            )
            preparations.save(
                owner,
                original.model_copy(update={"plan": plan, "phase": "ready"}),
                original.revision,
            )
        assert (
            await client.get(
                preview_url,
                headers={
                    "x-pyromind-debug-user-id": "7",
                },
            )
        ).status_code == 404
        store.append(
            ProductEvent(
                conversation_id=conversation_id,
                type="experiment_execution.changed",
                payload={
                    "execution": {
                        "run_id": "run-1",
                        "project_id": first,
                        "task_id": "test",
                        "task_name": "Test",
                        "role_id": "main",
                        "state": "succeeded",
                        "report_state": "ready",
                        "execution_outputs": {
                            "report": f"/workspace{report_path}",
                            "predictions": f"/workspace{prediction_path}",
                            "invalid": "/workspace/../exports",
                        },
                    }
                },
            )
        )
        preview = await client.get(preview_url)
        assert preview.status_code == 200
        assert preview.json() == {
            "workspace": f"/.pyromind-agent/{conversation_id}",
            "registered_in_workspace": [report_path],
            "registered_outside_workspace": [prediction_path],
            "plan_input_paths": ["/datasets/original.jsonl"],
            "referenced_by_other_plans": [report_path],
        }
        assert (await client.delete(f"{path}?cleanup=storage")).status_code == 503
        assert not store.is_workspace_archived()
        assert (
            await client.delete(path, headers={"x-pyromind-debug-user-id": "7"})
        ).status_code == 404
        store.append(
            ProductEvent(
                conversation_id=conversation_id,
                event_id="running",
                type="status.changed",
                run_id="test-run",
                payload={"status": "running"},
            )
        )
        busy = await client.delete(path)
        assert (
            busy.status_code == 409
            and busy.json()["detail"]["code"] == "conversation_busy"
        )
        blocked = await client.get(preview_url)
        assert blocked.status_code == 200
        assert blocked.json()["blocked"] == busy.json()["detail"]["message"]
        assert "正在执行或排队" in blocked.json()["blocked"]
        assert not blocked.json().get("confirmation")
        assert not store.is_workspace_archived()
        store.append(
            ProductEvent(
                conversation_id=conversation_id,
                event_id="idle",
                type="status.changed",
                run_id="test-run",
                payload={"status": "idle"},
            )
        )
        assert not store.archive_workspace(
            "42", "echomind", expected_sequence=0, expected_command_bytes=0
        )
        assert not store.archive_workspace(
            "42", "echomind", expected_sequence=2, expected_command_bytes=1
        )
        published = projects.load(first, owner_user_id="42")
        projects.save(
            ProjectInfo(
                project=published.project.model_copy(update={"lifecycle": "frozen"}),
                graph=published.graph.model_copy(update={"lifecycle": "frozen"}),
            )
        )
        blocked = await client.delete(path)
        assert blocked.status_code == 409
        assert "已发布" in blocked.json()["detail"]
        projects.save(published)
        with ProjectLease(projects.root, first).acquire():
            assert (await client.delete(path)).status_code == 409
        assert not store.is_workspace_archived()
        assert (await client.delete(path)).json() == {"deleted": True}
        assert (await client.delete(path)).json() == {"deleted": True}
        assert (await client.get(f"{path}/snapshot")).status_code == 404
        assert (await client.get(f"{project_base}/{first}")).status_code == 404
        assert (await client.get(f"{project_base}/{duplicate}")).status_code == 404
        assert [
            item["conversation_id"]
            for item in (await client.get(f"{base}/summaries")).json()
        ] == [unrelated_id]
        assert [
            item["project_id"] for item in (await client.get(project_base)).json()
        ] == [unrelated]
    with pytest.raises(PermissionError):
        await runtime.submit_command(
            chat_id,
            UserMessageCommand(command_id="late", content=(TextContent(text="Late"),)),
            RequestContext(user_id="42", profile_id=CHAT_PROFILE),
        )
    assert chat.load_snapshot().through_seq == 0
    assert store.events_path.is_file()
    assert (projects.root / first / "graph.json").is_file()
    await runtime.close()


def test_composed_app_mounts_echomind_project_routes(tmp_path) -> None:
    app = create_app(
        Config(
            conversations_path=tmp_path / "conversations",
            workspace_path=tmp_path / "workspace",
            enable_session_api_key_auth=False,
            enable_pyromind_jwt_auth=False,
        )
    )
    paths = set(app.openapi()["paths"])

    assert "/api/v2/echomind/conversations" in paths
    assert "/api/echomind/projects/{project_id}" in paths
    assert "/api/echomind/projects" in paths
    assert "/api/echomind/projects/{project_id}/runtime-contract/draft" in paths
    assert "/api/echomind/projects/{project_id}/runtime-contract/apply" in paths
    assert "/api/echomind/projects/{project_id}/runtime-implementation/adopt" in paths
    assert "/api/echomind/projects/{project_id}/publish" in paths
    assert "/api/echomind/projects/{project_id}/reopen" in paths
    assert "/api/echomind/projects/{project_id}/publication/preflight" in paths
    assert "/api/echomind/projects/{project_id}/publication/compile" in paths
    assert "/api/echomind/projects/{project_id}/runtime-slot" in paths
    assert "/api/echomind/projects/{project_id}/runtime-slot/ensure" in paths
    assert "/api/echomind/projects/{project_id}/runtime-slot/health" in paths
    assert "/api/echomind/projects/{project_id}/runtime-slot/tracer-admin" in paths
    assert "/api/echomind/projects/{project_id}/runtime-slot/proposal" in paths
    assert "/api/echomind/projects/{project_id}/runtime-slot/proposal/apply" in paths
    assert "/api/echomind/projects/{project_id}/collection-simulations" in paths
    assert (
        "/api/echomind/projects/{project_id}/collection-simulations/"
        "{simulation_id}" in paths
    )
    assert "/api/echomind/projects/{project_id}/graph-runs" in paths
    assert "/api/echomind/projects/{project_id}/graph-runs/debug" in paths
    assert "/api/echomind/projects/{project_id}/graph-runs/{run_id}/advance" in paths
    assert "/api/echomind/projects/{project_id}/graph-runs/{run_id}/retry" in paths
    assert "/api/echomind/conversations" not in paths
    assert not any("project-request" in path for path in paths)


async def test_project_consolidation_rejects_other_owner_and_stale_review(
    tmp_path, monkeypatch
):
    versions = Versions(
        SQLiteVersionStore(tmp_path / "versions.sqlite3"),
        FileArtifactSnapshots(tmp_path / "storage"),
    )
    runtime = ConversationRuntime(
        tmp_path / "conversations", FakeAdapter(), versions=versions
    )
    app = _app(tmp_path, runtime)
    app.include_router(echomind_router)
    projects = ProjectStore.for_conversations_dir(tmp_path / "conversations")
    project_id = str(uuid4())
    conversation_id = uuid4().hex
    cluster = "us-west-1#pre"
    project = projects.save(
        ProjectInfo(
            project=ProjectRecord(
                project_id=project_id,
                name="PCB AVI",
                description="Development",
                skill="experiment-planning",
                owner_user_id="42",
                conversation_id=conversation_id,
                cluster=cluster,
            ),
            graph=ProjectGraph(graph_id=str(uuid4()), project_id=project_id),
        )
    )
    (tmp_path / "conversations" / conversation_id).mkdir(parents=True)
    await runtime.create_conversation(
        SessionSpec(
            conversation_id=conversation_id,
            user_id="42",
            workspace_root=str(tmp_path),
            profile_id="echomind",
        ),
        RequestContext(user_id="42", profile_id="echomind"),
    )
    versions.project(
        conversation_id, RequestContext(user_id="42", profile_id="echomind")
    )
    receipt = ConsolidationStageEvidence(
        task_id="101",
        source="workflow_execution_request",
        definition_sha256="sha256:" + "a" * 64,
        revision=2,
    )
    evidence = ConsolidationEvidence(
        conversation_id=conversation_id,
        dataset=receipt,
        train=receipt.model_copy(update={"task_id": "102"}),
        eval=receipt.model_copy(update={"task_id": "103", "source": "pipeline_run"}),
    )
    context = echomind_consolidation.ConsolidationContext(
        project_id=project_id,
        evidence=evidence,
        source_graph_sha256="sha256:" + "b" * 64,
        evidence_sha256="sha256:" + "c" * 64,
        source_batch="/workspace/images",
        validation_dataset="/workspace/validation.jsonl",
        base_model="/workspace/models/base",
    )
    proposal = echomind_consolidation.ConsolidationProposal(
        evidence_sha256=context.evidence_sha256,
        dataset_runtime={},
        train_runtime={},
        evaluator_runtime={},
    )
    load_context = Mock(return_value=context)
    monkeypatch.setattr(echomind_project_api, "consolidation_context", load_context)
    monkeypatch.setattr(echomind_consolidation, "consolidation_context", load_context)
    read = AsyncMock(side_effect=[TimeoutError(), proposal.model_dump_json()])
    monkeypatch.setattr(runtime, "read_persisted_workspace_text", read)
    monkeypatch.setattr(echomind_project_api, "_require_profile", Mock())
    monkeypatch.setattr(echomind_project_api, "configure_session", AsyncMock())
    monkeypatch.setattr(
        echomind_project_api, "consolidation_references", Mock(return_value={})
    )
    command = AsyncMock(return_value=Mock(status="accepted", command_id="requested"))
    monkeypatch.setattr(runtime, "submit_command", command)
    scheduler = Mock(side_effect=AssertionError("Consolidation must not start tasks"))
    monkeypatch.setattr(echomind_project_api, "_runtime_scheduler", scheduler)

    url = f"/api/echomind/projects/{project_id}/runtime-contract/consolidation"
    headers = {"x-pyromind-debug-user-id": "42", "x-cluster": cluster}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
    ) as client:
        denied = await client.get(url, headers={"x-pyromind-debug-user-id": "7"})
        assert denied.status_code == 404
        read.assert_not_awaited()
        review = await client.get(url, params={"dataset_task_id": "101"})
        assert review.status_code == 200
        assert review.json()["context"]["evidence"]["dataset"]["task_id"] == "101"
        assert "超时" in review.json()["issue"]
        assert load_context.call_args.kwargs["task_ids"] == {"dataset": "101"}
        requested = await client.post(
            url,
            json={"task_ids": {"train": "102"}, "review_note": "保留固定验证集"},
        )
        assert requested.status_code == 202
        assert requested.json() == {
            "command_id": "requested",
            "proposal_path": context.proposal_path,
        }
        command.assert_awaited_once()
        assert "保留固定验证集" in command.call_args.args[1].content[0].text
        command.side_effect = ProductRuntimeError("conversation_busy", "Active turn.")
        conflict = await client.post(url, json={"task_ids": {"train": "102"}})
        assert conflict.status_code == 409
        assert conflict.json()["detail"]["code"] == "conversation_busy"
        stale = await client.post(
            url + "/apply", json={"proposal_sha256": "sha256:" + "d" * 64}
        )
        assert stale.status_code == 409
        assert "changed" in stale.json()["detail"]
        compiled = ConsolidationCompilation(
            evidence_sha256=context.evidence_sha256,
            stages=(
                echomind_consolidation.ConsolidationStageStatus(
                    stage="dataset", status="blocked"
                ),
            ),
            blockers=(
                echomind_consolidation.ConsolidationBlocker(
                    stage="dataset", code="recipe_required", message="缺少配方"
                ),
            ),
        )
        build = Mock(return_value=compiled)
        monkeypatch.setattr(echomind_project_api, "build_script_compilation", build)
        monkeypatch.setattr(
            echomind_project_api,
            "save_script_compilation",
            Mock(return_value=compiled.review(project, context)),
        )
        result = await client.post(
            url + "/compile", json={"task_ids": {"train": "102"}}
        )
        assert result.status_code == 200, result.text
        assert result.json()["blockers"][0]["code"] == "recipe_required"
        assert result.json()["draft"] is None
        assert build.call_args.kwargs["recipe"] is None
        assert command.await_count == 2
        conversation = FileProductStore(tmp_path / "conversations" / conversation_id)
        command.side_effect = lambda _id, work, ctx: conversation.claim_command(work)[0]
        first = await client.post(url + "/generate", json={})
        assert first.status_code == 200, first.text
        active = first.json()["repair"]
        assert active["stage"] == "dataset" and active["status"] == "working"
        assert command.await_count == 3
        read.side_effect = None
        read.return_value = None
        duplicate = await client.post(url + "/generate", json={})
        assert duplicate.status_code == 200, duplicate.text
        assert duplicate.json()["repair"]["command_id"] == active["command_id"]
        assert command.await_count == 3
        wrong_owner = await client.post(
            url + "/generate", headers={"x-pyromind-debug-user-id": "7"}, json={}
        )
        assert wrong_owner.status_code == 404
    scheduler.assert_not_called()
    assert projects.load(project_id, owner_user_id="42") == project
    await runtime.close()


async def test_tracer_admin_is_verified_and_scoped_to_the_project(
    tmp_path, monkeypatch
):
    runtime = ConversationRuntime(tmp_path / "conversations", FakeAdapter())
    app = _app(tmp_path, runtime)
    app.state.config = app.state.config.model_copy(
        update={"secret_key": SecretStr("test")}
    )
    app.include_router(echomind_router)
    projects = ProjectStore.for_conversations_dir(tmp_path / "conversations")
    project_id = str(uuid4())
    projects.save(
        ProjectInfo(
            project=ProjectRecord(
                project_id=project_id,
                name="PCB AVI",
                description="Batch acceptance",
                skill="experiment-planning",
                owner_user_id="42",
                conversation_id=uuid4().hex,
                cluster="us-west-1#pre",
            ),
            graph=ProjectGraph(
                graph_id=str(uuid4()),
                project_id=project_id,
                nodes=[
                    ProjectNode(id="dataset", type="dataset", title="Dataset"),
                ],
            ),
        )
    )
    RuntimeSlotStore(projects.root).save(
        RuntimeSlot(
            project_id=project_id,
            tracer=TracerRuntime(
                resource_id="tracer-owned",
                buffer_config=TracerBufferConfig(
                    trajectory_buffer_size=30,
                    batch_size=10,
                    time_per_round_seconds=60,
                    training_save_path="/workspace/models",
                ),
            ),
        )
    )
    provider = Mock()
    provider.verify_batch_admin.side_effect = [False, True]
    monkeypatch.setattr(
        echomind_project_api,
        "_runtime_slot_service",
        AsyncMock(return_value=Mock(provider=provider)),
    )
    url = f"/api/echomind/projects/{project_id}/runtime-slot/tracer-admin"
    headers = {"x-pyromind-debug-user-id": "42", "x-cluster": "us-west-1#pre"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers=headers,
    ) as client:
        invalid = await client.post(url, json={"admin_key": "bad-test-key"})
        forbidden = await client.post(
            url,
            headers={"x-pyromind-debug-user-id": "7"},
            json={"admin_key": "test-admin-key"},
        )
        saved = await client.post(url, json={"admin_key": "test-admin-key"})

    assert invalid.status_code == 409
    assert forbidden.status_code == 404
    assert saved.status_code == 200, saved.text
    assert saved.json()["batch_execution_available"] is True
    assert "test-admin-key" not in saved.text
    assert provider.verify_batch_admin.call_count == 2
    assert provider.verify_batch_admin.call_args.kwargs["resource_id"] == "tracer-owned"
    assert (
        "test-admin-key"
        not in (projects.root / project_id / "tracer_admin.json").read_text()
    )
    assert (
        load_tracer_admin_key(
            projects_root=projects.root,
            project_id=project_id,
            resource_id="tracer-owned",
            cipher=app.state.config.cipher,
        )
        == "test-admin-key"
    )
    assert (
        load_tracer_admin_key(
            projects_root=projects.root,
            project_id=project_id,
            resource_id="other-tracer",
            cipher=app.state.config.cipher,
        )
        is None
    )
    save_tracer_admin_key(
        projects_root=projects.root,
        project_id=project_id,
        resource_id="candidate-tracer",
        cipher=app.state.config.cipher,
        key="candidate-admin-key",
        candidate=True,
    )
    for resource_id, key in (
        ("tracer-owned", "test-admin-key"),
        ("candidate-tracer", "candidate-admin-key"),
    ):
        assert (
            load_tracer_admin_key(
                projects_root=projects.root,
                project_id=project_id,
                resource_id=resource_id,
                cipher=app.state.config.cipher,
            )
            == key
        )
    await runtime.close()


async def test_agent_resource_proposal_only_provisions_after_matching_confirmation(
    tmp_path, monkeypatch
):
    runtime = ConversationRuntime(tmp_path / "conversations", FakeAdapter())
    app = _app(tmp_path, runtime)
    app.include_router(echomind_router)
    project_id, graph_id, release_id = (str(uuid4()) for _ in range(3))
    projects = ProjectStore.for_conversations_dir(tmp_path / "conversations")
    node = ProjectNode(
        id="dataset", type="dataset", title="Dataset", executor="dataset_runtime"
    )
    project = projects.save(
        ProjectInfo(
            project=ProjectRecord(
                project_id=project_id,
                name="PCB AVI",
                description="Runtime resources",
                skill="experiment-planning",
                owner_user_id="42",
                conversation_id=uuid4().hex,
                cluster="us-west-1#pre",
                lifecycle="frozen",
                active_release_id=release_id,
            ),
            graph=ProjectGraph(
                graph_id=graph_id,
                project_id=project_id,
                nodes=[node],
                lifecycle="frozen",
            ),
        )
    )
    publications = PublicationStore(projects.root)
    release = publications.save(
        PublishedGraph.build(
            project_id=project_id,
            release_id=release_id,
            source_graph_id=graph_id,
            source_graph_digest="sha256:" + "a" * 64,
            runtime_requirements=RuntimeRequirements(),
            promotion_policy=PromotionPolicy(metric="accuracy"),
            publication_mode="production",
            nodes=[node],
            edges=[],
            published_by="42",
        )
    )
    publications.activate(release)
    proposal = prepare_runtime_resources(
        projects.root,
        project,
        release,
        RuntimeResourceProposalArguments(
            model_name="pcb-avi",
            model_path="/workspace/models/pcb-avi",
            gpu_card="L40S",
        ),
    )
    app.state.config = app.state.config.model_copy(
        update={"secret_key": SecretStr("test-cipher-key")}
    )
    slot = RuntimeSlot(
        project_id=project_id,
        active_release_id=release_id,
        tracer=TracerRuntime(
            resource_id="tracer-created",
            buffer_config=TracerBufferConfig(
                trajectory_buffer_size=60,
                batch_size=20,
                time_per_round_seconds=60,
                training_save_path="/workspace/models",
            ),
        ),
    )
    slot_store = RuntimeSlotStore(projects.root)
    provider = Mock()
    files: dict[str, bytes] = {}

    def read(path: str) -> bytes:
        if path not in files:
            raise EvaluationStorageMissingError(path)
        return files[path]

    async def save_provisioned_slot(*, project_id, release_id, request):
        assert project_id == project.project.project_id
        assert release_id == release.release_id
        script = request.tracer.custom_runtime_script_path
        assert script is not None and script.startswith(
            "/app/trigger/echomind-project-"
        )
        assert f"/EchoMind/trigger/{Path(script).name}" in files
        provider.tracer_script_path.return_value = script
        assert slot.tracer is not None
        return slot_store.save(
            slot.model_copy(
                update={
                    "tracer": slot.tracer.model_copy(
                        update={"custom_runtime_script_path": script}
                    ),
                }
            )
        )

    setup = AsyncMock(side_effect=save_provisioned_slot)
    service = Mock(store=slot_store, setup=setup, provider=provider)
    monkeypatch.setattr(
        echomind_project_api,
        "_runtime_slot_service",
        AsyncMock(return_value=service),
    )
    storage = Mock()
    storage.list.return_value = {"config.json", "model.safetensors"}
    storage.read.side_effect = read
    storage.write.side_effect = files.__setitem__
    build_storage = Mock(return_value=storage)
    monkeypatch.setattr(echomind_project_api, "build_evaluation_storage", build_storage)
    path = f"/api/echomind/projects/{project_id}/runtime-slot/proposal"
    headers = {"x-pyromind-debug-user-id": "42", "x-cluster": "us-west-1#pre"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
    ) as client:
        preview = await client.get(path)
        assert preview.status_code == 200, preview.text
        assert preview.json()["digest"] == proposal.digest
        assert preview.json()["setup"]["serving_inference_create"]["gpu_count"] == 1
        wrong_owner = await client.post(
            f"{path}/apply",
            json={"expected_digest": proposal.digest},
            headers={"x-pyromind-debug-user-id": "7"},
        )
        stale = await client.post(
            f"{path}/apply", json={"expected_digest": "sha256:" + "b" * 64}
        )
        assert wrong_owner.status_code == 404
        assert stale.status_code == 409
        setup.assert_not_awaited()
        provider.batch_admin_key.assert_not_called()
        owner_cookie = "auth_token=test-owner-browser-token"
        confirmed = await client.post(
            f"{path}/apply",
            json={"expected_digest": proposal.digest},
            headers={"cookie": owner_cookie},
        )
        assert confirmed.status_code == 202, confirmed.text
        setup.assert_awaited_once()
        assert [invocation.args[0] for invocation in build_storage.call_args_list] == [
            RequestContext(
                user_id="42",
                profile_id="echomind",
                cookie=owner_cookie,
                x_cluster="us-west-1#pre",
            )
        ] * 2
        storage.list.assert_called_once_with("/models/pcb-avi")
        storage.write.assert_called_once()
        provider.tracer_script_path.assert_called_once_with("tracer-created")
        provider.batch_admin_key.assert_not_called()
        assert slot_store.load(project_id).batch_execution_available
    await runtime.close()


async def test_debug_graph_run_http_uses_inactive_snapshot(
    tmp_path, monkeypatch
) -> None:
    runtime = ConversationRuntime(tmp_path / "conversations", FakeAdapter())
    app = _app(tmp_path, runtime)
    app.include_router(echomind_router)
    project_store = ProjectStore.for_conversations_dir(tmp_path / "conversations")
    project_id = str(uuid4())
    graph_id = str(uuid4())
    release_id = str(uuid4())
    contract_digest = "sha256:" + "a" * 64
    node = ProjectNode(
        id="dataset", type="dataset", title="Dataset", executor="contract_probe"
    )
    project = ProjectInfo(
        project=ProjectRecord(
            project_id=project_id,
            name="Debug GraphRun",
            description="Original Project",
            skill="experiment-planning",
            owner_user_id="42",
            conversation_id=str(uuid4()),
            cluster="us-west-1#pre",
        ),
        graph=ProjectGraph(graph_id=graph_id, project_id=project_id, nodes=[node]),
    )
    project_store.save(project)
    snapshot = PublishedGraph.build(
        project_id=project_id,
        release_id=release_id,
        source_graph_id=graph_id,
        source_graph_digest=contract_digest,
        nodes=[node],
        edges=[],
        runtime_requirements=RuntimeRequirements(),
        promotion_policy=PromotionPolicy(metric="accuracy"),
        published_by="42",
    )
    expected_validation_project_id = str(uuid4())

    def prepare_debug(
        self,
        *,
        project: ProjectInfo,
        reviewed_by: str,
        expected_contract_sha256: str,
        validation_project_id: str,
    ) -> PublishedGraph:
        assert project.project.project_id == project_id
        assert reviewed_by == "42"
        assert expected_contract_sha256 == contract_digest
        assert validation_project_id == expected_validation_project_id
        return PublicationStore(project_store.root).save(snapshot)

    monkeypatch.setattr(ProjectPublicationService, "prepare_debug", prepare_debug)
    path = f"/api/echomind/projects/{project_id}/graph-runs"
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"x-pyromind-debug-user-id": "42", "x-cluster": "us-west-1#pre"},
    ) as client:
        started = await client.post(
            f"{path}/debug",
            json={
                "request_id": "debug-http",
                "expected_contract_sha256": contract_digest,
                "validation_project_id": expected_validation_project_id,
            },
        )
        assert started.status_code == 202, started.text
        run = started.json()
        assert run["execution_mode"] == "debug"
        assert run["release_id"] == release_id
        run_path = f"{path}/{run['run_id']}"
        advanced = await client.post(f"{run_path}/advance")
        resumed = await client.post(f"{run_path}/resume")
        retried = await client.post(f"{run_path}/retry", json={})
        callback = await client.post(
            f"{run_path}/callback",
            json={"provider_run_id": "unknown-task", "status": "Succeeded"},
        )

    assert advanced.status_code == 200
    assert resumed.status_code == 200
    assert advanced.json() == resumed.json() == run
    assert retried.status_code == 409
    assert retried.json()["detail"] == "Only paused GraphRuns can be retried"
    assert callback.status_code == 404
    assert (
        callback.json()["detail"] == "Unknown provider task for callback: unknown-task"
    )
    assert project_store.load(project_id, owner_user_id="42") == project
    await runtime.close()


async def test_debug_repair_http_hands_off_failed_attempt_once(
    tmp_path, monkeypatch
) -> None:
    conversations = tmp_path / "conversations"
    conversation_id = uuid4().hex
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter)
    context = RequestContext(user_id="42", profile_id="echomind")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id=conversation_id,
            user_id=context.user_id,
            profile_id=context.profile_id,
            workspace_root=str(conversations),
        ),
        context,
    )
    (conversations / conversation_id / ".agent-profile").write_text("echomind")
    app = _app(tmp_path, runtime)
    app.include_router(echomind_router)
    project_store = ProjectStore.for_conversations_dir(conversations)
    project_id = str(uuid4())
    graph_id = str(uuid4())
    command = "python evaluate.py --report-assets-dir {output_uri}"
    node = ProjectNode(
        id="eval",
        type="evaluator",
        title="Eval",
        executor="evaluator_runtime",
        config={"evaluator_runtime": {"command_template": command}},
    )
    project = project_store.save(
        ProjectInfo(
            project=ProjectRecord(
                project_id=project_id,
                name="Fixture",
                description="",
                skill="experiment-planning",
                owner_user_id=context.user_id,
                conversation_id=conversation_id,
                cluster="us-west-1#pre",
            ),
            graph=ProjectGraph(graph_id=graph_id, project_id=project_id, nodes=[node]),
        )
    )
    digest = "sha256:" + "a" * 64
    snapshot = PublicationStore(project_store.root).save(
        PublishedGraph.build(
            project_id=project_id,
            release_id=str(uuid4()),
            source_graph_id=graph_id,
            source_graph_digest=digest,
            nodes=[node],
            edges=[],
            runtime_requirements=RuntimeRequirements(),
            promotion_policy=PromotionPolicy(metric="accuracy"),
            published_by=context.user_id,
        )
    )
    graph_runs = GraphRunStore(project_store.root)
    run = graph_runs.create(
        project_id=project_id,
        release_id=snapshot.release_id,
        release_digest=snapshot.content_sha256,
        request_id="debug-repair-http",
        trigger="manual",
        execution_mode="debug",
        inputs={},
    )
    stage_runs = ProjectRunStore(project_store.root)
    stage = stage_runs.start(
        project=project, node=node, graph_run_id=run.run_id, mode="published_run"
    )
    now = datetime.now(UTC)
    task = TaskRun(
        task_run_id=str(uuid4()),
        stage_run_id=stage.run_id,
        provider="studio",
        provider_run_id="10316",
        idempotency_key="fixture-task",
        request_digest=digest,
        status="failed",
        finished_at=now,
        error="CPU node failed",
    )
    stage_runs.save(
        stage.model_copy(
            update={
                "status": "failed",
                "error": task.error,
                "task_runs": [task],
                "finished_at": now,
            }
        )
    )
    graph_runs.save(
        run.model_copy(
            update={
                "status": "paused",
                "started_at": now,
                "current_stage_ids": [stage.run_id],
                "failure": RuntimeFailure(
                    category="external", message="CPU node failed"
                ),
            }
        )
    )
    observed_tasks: list[str] = []

    def diagnostics(project, task_id, context, *, credential_store):
        observed_tasks.append(task_id)
        return "FileNotFoundError: evaluation_report.css"

    monkeypatch.setattr(
        "pyromind_agent_server.api.echomind_projects.read_graph_failure_diagnostics",
        diagnostics,
    )
    path = f"/api/echomind/projects/{project_id}/graph-runs/{run.run_id}/repair"
    headers = {"x-pyromind-debug-user-id": "42", "x-cluster": "us-west-1#pre"}
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers=headers,
        ) as client:
            denied = await client.post(path, headers={"x-pyromind-debug-user-id": "7"})
            wrong_cluster = await client.post(path, headers={"x-cluster": "us-west-2"})
            accepted = await client.post(path)
            repeated = await client.post(path)
        assert denied.status_code == 404
        assert wrong_cluster.status_code == 409
        assert accepted.status_code == repeated.status_code == 202, accepted.text
        assert accepted.json() == repeated.json()
        assert observed_tasks == ["10316"]
        handoff = graph_runs.get_repair_handoff(project_id, run.run_id)
        assert handoff is not None and handoff.delivered_at is not None
        [(recipient, notice, _)] = adapter.external_task_notifications
        assert recipient == conversation_id
        assert notice.trigger_turn
        assert "FileNotFoundError: evaluation_report.css" in notice.hidden_text
        assert command in notice.hidden_text
        proposal_path = f"public_data/graph-repairs/{handoff.handoff_id}.json"
        assert proposal_path in notice.hidden_text
        proposal_file = conversations / conversation_id / proposal_path
        proposal_file.parent.mkdir()
        proposal = {
            "release_digest": snapshot.content_sha256,
            "node_id": "eval",
            "reason": "Use the verified report assets.",
            "runtime_config": {"workflow_bindings": {"eval": {"input_paths": []}}},
        }
        proposal_file.write_text(json.dumps(proposal))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers=headers,
        ) as client:
            invalid = await client.get(f"{path}/proposal")
            assert invalid.status_code == 422
            field = "runtime_config.workflow_bindings.eval"
            assert field in invalid.json()["detail"]
            body = {"revise_invalid_proposal": True}
            correction = await client.post(path, json=body)
            duplicate = await client.post(path, json=body)
            assert correction.status_code == duplicate.status_code == 202
            assert correction.json() == duplicate.json()
            assert correction.json() != accepted.json()
            assert len(adapter.external_task_notifications) == 2
            _, correction_notice, _ = adapter.external_task_notifications[-1]
            assert field in correction_notice.hidden_text
            assert proposal_path in correction_notice.hidden_text
            proposal["runtime_config"] = {"command_template": "evaluate {output_dir}"}
            proposal_file.write_text(json.dumps(proposal))
            invalid_template = await client.get(f"{path}/proposal")
            assert invalid_template.status_code == 422
            assert "output_dir" in invalid_template.json()["detail"]
            proposal["runtime_config"] = {"command_template": command + "/assets"}
            proposal_file.write_text(json.dumps(proposal))
            ready = await client.get(f"{path}/proposal")
            assert ready.status_code == 200
            assert ready.json()["changed_fields"] == ["command_template"]
    finally:
        await runtime.close()


async def test_snapshot_clears_interrupted_terminal_permission(tmp_path) -> None:
    root = tmp_path / "conversations"
    runtime = ConversationRuntime(root, {"pi": FakeAdapter()})
    context = RequestContext(user_id="42")
    directory = root / "interrupted"
    directory.mkdir(parents=True)
    store = FileProductStore(directory)
    store.create(
        ConversationSnapshot(
            conversation_id="interrupted", capabilities=HarnessCapabilities()
        ),
        user_id=context.user_id,
        harness_id="pi",
    )
    for permission_id, operation_id in (
        ("terminal-permission", "terminal-operation"),
        ("workflow-run:approval", "workflow-operation"),
    ):
        store.append(
            ProductEvent(
                conversation_id="interrupted",
                run_id="run",
                type="permission.requested",
                payload={
                    "permission_id": permission_id,
                    "operation_ids": [operation_id],
                },
            )
        )
    assert (
        len((await runtime.get_snapshot("interrupted", context)).pending_permissions)
        == 2
    )
    store.append(
        ProductEvent(
            conversation_id="interrupted",
            run_id="run",
            type="status.changed",
            payload={"status": "paused"},
        )
    )
    snapshot = await runtime.get_snapshot("interrupted", context)
    assert snapshot.status == "paused"
    assert [item.permission_id for item in snapshot.pending_permissions] == [
        "workflow-run:approval"
    ]
    assert (await runtime.get_snapshot("interrupted", context)).through_seq == (
        snapshot.through_seq
    )
    await runtime.close()


async def test_http_create_list_snapshot_and_command(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter)
    transport = httpx.ASGITransport(app=_app(tmp_path, runtime))
    headers = {"x-pyromind-debug-user-id": "42"}
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers=headers
    ) as client:
        created = await client.post(
            "/api/v2/pyromind/conversations",
            json={"llm": {"model": "test-model"}, "message": "hello"},
        )
        assert created.status_code == 201
        conversation_id = created.json()["conversation_id"]
        listed = await client.get("/api/v2/pyromind/conversations")
        summaries = await client.get("/api/v2/pyromind/conversations/summaries")
        snapshot = await client.get(
            f"/api/v2/pyromind/conversations/{conversation_id}/snapshot"
        )
        command = await client.post(
            f"/api/v2/pyromind/conversations/{conversation_id}/commands",
            json={
                "command_id": "command-1",
                "type": "user_message",
                "content": [{"type": "text", "text": "continue"}],
            },
        )
        retry = await client.post(
            f"/api/v2/pyromind/conversations/{conversation_id}/commands",
            json={
                "command_id": "command-1",
                "type": "user_message",
                "content": [{"type": "text", "text": "continue"}],
            },
        )

    assert [item["conversation_id"] for item in listed.json()] == [conversation_id]
    assert snapshot.json()["timeline"][0]["kind"] == "message"
    assert summaries.status_code == 200
    assert summaries.json()[0]["conversation_id"] == conversation_id
    assert summaries.json()[0]["title"] == "hello"
    assert "timeline" not in summaries.json()[0]
    assert command.status_code == 202
    assert command.json() == retry.json()
    assert adapter.created_specs[0].workspace_root == str(
        conversations / conversation_id
    )
    await runtime.close()


async def test_product_profiles_isolate_conversations_with_the_same_profile_id(
    tmp_path,
) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    runtime = ConversationRuntime(conversations, FakeAdapter())
    first_profile = ConversationProfile(
        route_prefix="/api/first/conversations",
        profile_id="shared-profile",
        conversation_marker="first",
    )
    second_profile = ConversationProfile(
        route_prefix="/api/second/conversations",
        profile_id="shared-profile",
        conversation_marker="second",
    )
    app = _app(tmp_path, runtime)
    from pyromind_agent_server.api.router import create_product_router

    app.include_router(create_product_router(first_profile))
    app.include_router(create_product_router(second_profile))
    transport = httpx.ASGITransport(app=app)
    headers = {"x-pyromind-debug-user-id": "42"}
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers=headers
    ) as client:
        first = await client.post(
            "/api/first/conversations",
            json={"llm": {"model": "test-model"}},
        )
        second = await client.post(
            "/api/second/conversations",
            json={"llm": {"model": "test-model"}},
        )
        first_id = first.json()["conversation_id"]
        second_id = second.json()["conversation_id"]
        for conversation_id in (first_id, second_id):
            metadata_path = conversations / conversation_id / "product" / "meta.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["profile_id"] = None
            metadata_path.write_text(json.dumps(metadata))

        assert (
            await client.get("/api/v2/pyromind/conversations/summaries")
        ).json() == []
        assert [
            item["conversation_id"]
            for item in (await client.get("/api/first/conversations")).json()
        ] == [first_id]
        assert [
            item["conversation_id"]
            for item in (await client.get("/api/second/conversations")).json()
        ] == [second_id]
        for prefix, expected in (("first", first_id), ("second", second_id)):
            response = await client.get(f"/api/{prefix}/conversations/summaries")
            assert response.status_code == 200
            assert [item["conversation_id"] for item in response.json()] == [expected]
        assert (
            await client.get(f"/api/first/conversations/{second_id}/events")
        ).status_code == 404
        assert (await client.get("/api/v2/pyromind/conversations")).json() == []
        assert (
            await client.get("/api/v2/pyromind/conversations/summaries")
        ).json() == []
        assert (
            await client.get(f"/api/first/conversations/{second_id}/snapshot")
        ).status_code == 404
        assert (
            await client.get(f"/api/second/conversations/{first_id}/snapshot")
        ).status_code == 404

    await runtime.close()


async def test_authenticated_snapshot_updates_old_profile_after_active_turn(tmp_path):
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter)
    app = _app(tmp_path, runtime)
    prefix = "/api/profile/conversations"
    app.include_router(
        create_product_router(
            ConversationProfile(route_prefix=prefix, configuration_version=37)
        )
    )
    transport = httpx.ASGITransport(app=app)
    headers = {"x-pyromind-debug-user-id": "42"}
    authenticated = {"Authorization": "Bearer test-credential"}
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test", headers=headers
        ) as client:
            created = await client.post(prefix, json={"llm": {"model": "test-model"}})
            cid = created.raise_for_status().json()["conversation_id"]
            store = FileProductStore(conversations / cid)
            path = f"{prefix}/{cid}/snapshot"
            initial_version = store.configuration_version()
            assert initial_version < 37
            (await client.get(path)).raise_for_status()
            assert store.configuration_version() == initial_version

            for status in ("running", "idle"):
                store.append(
                    ProductEvent(
                        conversation_id=cid,
                        type="status.changed",
                        payload={"status": status},
                    )
                )
                (await client.get(path, headers=authenticated)).raise_for_status()
                expected_version = 37 if status == "idle" else initial_version
                assert store.configuration_version() == expected_version
            (await client.get(path, headers=authenticated)).raise_for_status()
            assert len(adapter.session_policies) == 1
    finally:
        await runtime.close()


async def test_execution_profile_hides_internal_text_from_snapshot_and_stream(
    tmp_path,
) -> None:
    root = tmp_path / "conversations"
    root.mkdir()
    runtime = ConversationRuntime(root, FakeAdapter())
    app = _app(tmp_path, runtime)
    profile = ConversationProfile(
        route_prefix="/api/execution/conversations",
        profile_id="execution",
        execution_only=True,
    )
    app.include_router(create_product_router(profile))
    user = {"x-pyromind-debug-user-id": "42"}
    private = "internal reasoning not for display"
    safe = "task completed"
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", headers=user
        ) as client:
            created = await client.post(
                profile.route_prefix, json={"llm": {"model": "test"}}
            )
            assert created.status_code == 201
            conversation_id = created.json()["conversation_id"]
            store = FileProductStore(root / conversation_id)
            after_seq = store.load_snapshot().through_seq
            assistant: JsonObject = {"message_id": "assistant", "role": "assistant"}
            blocks: list[JsonValue] = [{"type": "text", "text": private}]
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    type="message.started",
                    payload=assistant,
                )
            )
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    type="message.delta",
                    payload={"message_id": "assistant", "text": private},
                )
            )
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    type="message.completed",
                    payload={**assistant, "content": blocks},
                )
            )
            public_answer = "visible preparation answer"
            for task_id in (None, "execution-task"):
                store.append(
                    ProductEvent(
                        conversation_id=conversation_id,
                        task_id=task_id,
                        type="message.completed",
                        payload={
                            "role": "assistant",
                            "message_id": task_id or "preparation",
                            "content": blocks,
                            "preparation_reply": private if task_id else public_answer,
                        },
                    )
                )
            callback_answer = (
                "Calibration stopped after certificate verification failed"
            )
            callback_id = "preparation-evidence:baseline"
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    task_id=callback_id,
                    type="message.completed",
                    payload={
                        "role": "assistant",
                        "message_id": "callback",
                        "content": blocks,
                        "preparation_reply": callback_answer,
                    },
                )
            )
            project_answer = "Project evaluation is complete"
            first_chunk = "Project evaluation"
            reasoning = "display block"
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    task_id="execution-task",
                    type="message.delta",
                    payload={
                        "message_id": "display",
                        "text": private,
                        "reasoning_delta": reasoning,
                    },
                )
            )
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    task_id="execution-task",
                    type="message.delta",
                    payload={
                        "message_id": "project-answer",
                        "text": private,
                        "project_reply_delta": first_chunk,
                    },
                )
            )
            path = f"{profile.route_prefix}/{conversation_id}/snapshot"
            partial = await client.get(path)
            assert partial.status_code == 200
            assert private not in partial.text
            assert first_chunk in partial.text
            assert partial.json()["timeline"][-2]["reasoning"] == reasoning
            assert partial.json()["timeline"][-2]["content"] == []
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    task_id="execution-task",
                    type="message.completed",
                    payload={
                        "role": "assistant",
                        "message_id": "display",
                        "content": blocks,
                        "preparation_reply": private,
                        "reasoning": reasoning + "!",
                    },
                )
            )
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    task_id="execution-task",
                    type="message.completed",
                    payload={
                        "role": "assistant",
                        "message_id": "project-answer",
                        "content": blocks,
                        "project_reply": project_answer,
                        "reasoning": reasoning,
                    },
                )
            )
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    type="operation.started",
                    payload={
                        "operation_id": "operation",
                        "name": "write",
                        "thought": blocks,
                    },
                )
            )
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    type="operation.completed",
                    payload={
                        "operation_id": "operation",
                        "name": "write",
                        "output": [{"type": "text", "text": "long output" * 100}],
                        "details": {"task_id": "123", "diff": "old -> new"},
                    },
                )
            )
            store.append(
                ProductEvent(
                    conversation_id=conversation_id,
                    type="notice.raised",
                    payload={"code": "test", "message": safe},
                )
            )
            view = await client.get(path)
            assert view.status_code == 200
            assert private not in view.text
            assert safe in view.text
            messages = [i for i in view.json()["timeline"] if i["kind"] == "message"]
            assert [m["content"] for m in messages] == [
                [{"type": "text", "text": public_answer}],
                [{"type": "text", "text": callback_answer}],
                [],
                [{"type": "text", "text": project_answer}],
            ]
            assert messages[2]["reasoning"] == reasoning + "!"
            assert messages[3]["reasoning"] == reasoning
            assert messages[1]["task_id"] == callback_id
            assert messages[1]["preparation_reply"] == callback_answer
            compact = await client.get(path, params={"compact_tools": True})
            summary = next(
                i for i in compact.json()["timeline"] if i["kind"] == "operation"
            )
            assert summary["output_deferred"] and not summary["output"]
            assert summary["details"] == {"task_id": "123"}
            assert private not in compact.text
            assert reasoning + "!" in compact.text
            url = f"{profile.route_prefix}/{conversation_id}/operation"
            url += "?operation_id=operation"
            detail = await client.get(url)
            assert detail.json() == next(
                i for i in view.json()["timeline"] if i["kind"] == "operation"
            )
            assert detail.json()["details"]["diff"] == "old -> new"
            assert detail.json()["output"][0]["text"] == "long output" * 100
            assert private not in detail.text
            other = await client.get(url, headers={"x-pyromind-debug-user-id": "43"})
            assert other.status_code == 404
            assert store.load_snapshot().timeline[0].kind == "message"
            context = RequestContext(user_id="42", profile_id=profile.profile_id)
            events = _sse_stream(
                runtime, conversation_id, after_seq, context, execution_only=True
            )
            try:
                assert await anext(events) == ": connected\n\n"
                frames = []
                for seq in range(after_seq + 1, store.load_snapshot().through_seq + 1):
                    frame = await asyncio.wait_for(anext(events), 1)
                    assert f"id: {seq}\n" in frame
                    assert private not in frame
                    frames.append(frame)
                assert any(public_answer in frame for frame in frames)
                assert any(
                    "event: message.delta" in frame and first_chunk in frame
                    for frame in frames
                )
                assert any(
                    callback_answer in frame and callback_id in frame
                    for frame in frames
                )
                assert any(project_answer in frame for frame in frames)
                display_frames = [
                    json.loads(frame.split("data: ")[1])["payload"]
                    for frame in frames
                    if '"message_id":"display"' in frame
                ]
                assert display_frames == [
                    {
                        "message_id": "display",
                        "role": "assistant",
                        "text": "",
                        "reasoning_delta": reasoning,
                    },
                    {
                        "message_id": "display",
                        "role": "assistant",
                        "content": [],
                        "reasoning": reasoning + "!",
                    },
                ]
                assert safe in frames[-1]
            finally:
                await events.aclose()
    finally:
        await runtime.close()


async def test_http_workflow_execution_submits_without_confirmation(
    tmp_path,
) -> None:
    class Submission:
        def __init__(self) -> None:
            self.submitted = False

        async def prepare(self, workflow_path, context):
            return {
                "workflow": {"name": "sft", "nodes": []},
                "fingerprint": "abcdef1234567890",
                "summary": {"name": "sft", "node_count": 0},
            }

        async def validate_resources(self, workflow, context):
            pass

        async def submit(self, workflow, conversation_id, context, *, correlation=None):
            self.submitted = True
            return "task-1"

    conversations = tmp_path / "conversations"
    conversations.mkdir()
    submission = Submission()
    runtime = ConversationRuntime(
        conversations, FakeAdapter(), workflow_submission=submission
    )
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="workflow-api",
            user_id="42",
            workspace_root=str(conversations / "workflow-api"),
        ),
        context,
    )
    transport = httpx.ASGITransport(app=_app(tmp_path, runtime))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v2/pyromind/conversations/workflow-api/workflow-executions",
            headers={"x-pyromind-debug-user-id": "42"},
            json={
                "workflow_path": "/workspace/project/workflow.py",
                "request_id": "r",
            },
        )
    assert response.status_code == 200
    assert response.json()["status"] == "submitted"
    assert response.json()["task_id"] == "task-1"
    assert submission.submitted is True
    assert not (await runtime.get_snapshot("workflow-api", context)).pending_permissions
    await runtime.close()


async def test_create_conversation_reports_capacity_exceeded_as_429(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    adapter = FakeAdapter()
    runtime = ConversationRuntime(conversations, adapter, max_active_conversations=1)
    transport = httpx.ASGITransport(app=_app(tmp_path, runtime))
    headers = {"x-pyromind-debug-user-id": "42"}
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers=headers
    ) as client:
        created = await client.post(
            "/api/v2/pyromind/conversations", json={"llm": {"model": "test-model"}}
        )
        assert created.status_code == 201
        runtime.register_external_task(
            created.json()["conversation_id"],
            {
                "task_id": "task-1",
                "kind": "data_cleaning",
                "run_id": "run-1",
                "status": "running",
                "output_dir": "/outputs/run-1",
                "submitted_at": "2026-09-01T00:00:00+00:00",
                "updated_at": "2026-09-01T00:00:00+00:00",
                "resume_pending": False,
            },
        )

        rejected = await client.post(
            "/api/v2/pyromind/conversations", json={"llm": {"model": "test-model"}}
        )

    assert rejected.status_code == 429
    assert rejected.json()["detail"]["code"] == "capacity_exceeded"
    await runtime.close()


async def test_sse_uses_persisted_sequence_as_event_id(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    runtime = ConversationRuntime(conversations, FakeAdapter())
    context = RequestContext(user_id="42")
    from pyromind_runtime.ports.harness import SessionSpec

    snapshot = await runtime.create_conversation(
        SessionSpec(
            conversation_id="conversation-sse",
            user_id="42",
            workspace_root=str(conversations),
        ),
        context,
    )
    stream = _sse_stream(runtime, snapshot.conversation_id, 0, context)
    first = await asyncio.wait_for(anext(stream), timeout=1)
    assert first == ": connected\n\n"
    event_frame = await asyncio.wait_for(anext(stream), timeout=1)
    assert "id: 1\n" in event_frame
    assert "event: conversation.created\n" in event_frame
    assert '"seq":1' in event_frame
    await stream.aclose()
    await runtime.close()


async def test_live_stream_delivers_events_appended_during_replay_once(
    tmp_path, monkeypatch
) -> None:
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    context = RequestContext(user_id="42")
    snapshot = await runtime.create_conversation(
        SessionSpec(conversation_id="race", user_id="42", workspace_root=str(tmp_path)),
        context,
    )
    store = FileProductStore(tmp_path / snapshot.conversation_id)
    original_replay = FileProductStore.replay

    def replay_and_append(self, after_seq=0):
        events = original_replay(self, after_seq)
        loop.call_soon_threadsafe(runtime._publish, events[-1])
        event, _ = store.append(
            ProductEvent(
                conversation_id=snapshot.conversation_id,
                type="status.changed",
                payload={"status": "running"},
            )
        )
        loop.call_soon_threadsafe(runtime._publish, event)
        return events

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(FileProductStore, "replay", replay_and_append)
    stream = runtime.stream_events(snapshot.conversation_id, 0, context)
    try:
        for seq in (1, 2):
            assert (await asyncio.wait_for(anext(stream), 1)).seq == seq
    finally:
        await stream.aclose()
        await runtime.close()


async def test_snapshot_and_event_replay_return_while_archive_is_pending(
    tmp_path, monkeypatch
) -> None:
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    runtime = ConversationRuntime(conversations, FakeAdapter())
    context = RequestContext(user_id="42", cookie="test-cookie")
    archive_started = asyncio.Event()
    unblock_archive = asyncio.Event()

    async def archive(conversation_id, request_context):
        assert request_context == context
        archive_started.set()
        await unblock_archive.wait()
        return True

    monkeypatch.setattr(runtime, "_evaluation_storage_factory", object())
    monkeypatch.setattr(runtime, "reconcile_versions", archive)
    snapshot = await runtime.create_conversation(
        SessionSpec(
            conversation_id="archive-pending",
            user_id="42",
            workspace_root=str(conversations),
        ),
        context,
    )
    stream = runtime.stream_events(snapshot.conversation_id, 0, context)
    try:
        await asyncio.wait_for(
            runtime.get_snapshot(snapshot.conversation_id, context), 1
        )
        await asyncio.wait_for(archive_started.wait(), 1)
        recovery = runtime._read_recoveries[snapshot.conversation_id]
        await asyncio.wait_for(
            runtime.authorize_event_stream(snapshot.conversation_id, context), 1
        )
        assert (await asyncio.wait_for(anext(stream), 1)).seq == 1
        assert runtime._read_recoveries[snapshot.conversation_id] is recovery
        assert not recovery.done()
    finally:
        unblock_archive.set()
        await stream.aclose()
        await runtime.close()


def test_sse_cursor_prefers_after_seq_and_validates_last_event_id() -> None:
    assert _resolve_cursor(4, "2") == 4
    assert _resolve_cursor(None, "2") == 2


def test_install_product_api_wraps_app_lifespan() -> None:
    app = FastAPI()
    original = app.router.lifespan_context
    installed = install_product_api(app)
    assert installed is app
    assert app.router.lifespan_context is not original


async def test_product_api_creates_pi_metadata_and_reports_missing_checkpoint(
    tmp_path, monkeypatch
) -> None:
    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            self.running = True

        async def start(self, _config) -> None:
            return None

        async def request(self, method, params):
            if method == "context.append":
                return {"checkpoint_entry_id": "workflow-checkpoint"}
            if method == "fork":
                target = Path(params["target_session_dir"]) / "branched.jsonl"
                target.write_text('{"type":"session"}\n', encoding="utf-8")
                return {"session_path": str(target)}
            raise AssertionError(f"unexpected runner request: {method}")

        async def close(self) -> None:
            self.running = False

    monkeypatch.setattr(pi_adapter_module, "PiRunnerProcess", FakeRunner)
    conversations = tmp_path / "conversations"
    conversations.mkdir()
    runtime = ConversationRuntime(
        conversations,
        {
            "other-harness": FakeAdapter(),
            "pi": PiAdapter(conversations, terminal_backend="os-sandbox"),
        },
        default_harness_id="pi",
    )
    transport = httpx.ASGITransport(app=_app(tmp_path, runtime))
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"x-pyromind-debug-user-id": "42"},
    ) as client:
        created = await client.post(
            "/api/v2/pyromind/conversations",
            json={
                "llm": {"model": "gpt-4o", "api_key": "request-secret"},
                "workflow_xyflow": {
                    "name": "Workflow",
                    "nodes": [
                        {"id": "n1", "data": {"nodeType": "CloneAndCacheDataset"}}
                    ],
                    "edges": [],
                },
            },
        )
        assert created.status_code == 201
        conversation_id = created.json()["conversation_id"]
        forked = await client.post(
            f"/api/v2/pyromind/conversations/{conversation_id}/forks",
            json={"eventId": "event-1"},
        )
        assert created.json()["current_workflow"] is None
        adapter = runtime.adapters["pi"]
        assert isinstance(adapter, PiAdapter)
        session = adapter._session(conversation_id)
        frame = {
            "protocolVersion": 2,
            "type": "pi.event",
            "sessionId": conversation_id,
            "runId": "edited-run",
            "eventId": "edit-final",
            "kind": "tool.completed",
            "payload": {
                "tool_call_id": "edit",
                "tool_name": "edit",
                "arguments": {"path": "public_data/workflow_canvas/workflow.py"},
                "content": [],
            },
        }
        await adapter._runner_event(session, frame)
        await adapter._runner_event(
            session,
            {
                **frame,
                "eventId": "finish-final",
                "kind": "run.finished",
                "payload": {
                    "outcome": {"status": "completed"},
                    "checkpoint_entry_id": "workflow-checkpoint",
                },
            },
        )
        async with asyncio.timeout(2):
            while (
                not FileProductStore(conversations / conversation_id)
                .load_snapshot()
                .current_workflow
            ):
                await asyncio.sleep(0.01)
        workflow_event = next(
            event
            for event in FileProductStore(conversations / conversation_id).replay()
            if event.type == "workflow.updated"
        )
        valid_fork = await client.post(
            f"/api/v2/pyromind/conversations/{conversation_id}/forks",
            json={"eventId": workflow_event.event_id, "title": "Pi fork"},
        )
    metadata = (conversations / conversation_id / "product" / "meta.json").read_text()
    assert '"harness_id":"pi"' in metadata
    assert "request-secret" not in metadata
    workflow = (
        conversations
        / conversation_id
        / "public_data"
        / "workflow_canvas"
        / "workflow.py"
    )
    workflow_text = workflow.read_text()
    assert workflow_text.startswith("# workflow: Workflow")
    assert 'CloneAndCacheDataset(id="n1")' in workflow_text
    canvas = workflow_event.payload["canvas"]
    assert isinstance(canvas, dict) and canvas["nodes"]
    assert forked.status_code == 404
    assert forked.json()["detail"]["code"] == "checkpoint_not_found"
    assert valid_fork.status_code == 201
    target_id = valid_fork.json()["conversation_id"]
    assert target_id != conversation_id
    assert (
        valid_fork.json()["current_workflow"]["version"]
        == workflow_event.payload["version"]
    )
    assert (conversations / target_id / "pi" / "session.jsonl").is_file()
    await runtime.close()


async def test_evidence_http_checks_owner_and_digest(tmp_path) -> None:
    conversations = tmp_path / "conversations"
    runtime = ConversationRuntime(conversations, FakeAdapter())
    context = RequestContext(user_id="42")
    await runtime.create_conversation(
        SessionSpec(
            conversation_id="evidence",
            user_id="42",
            workspace_root=str(conversations / "evidence"),
        ),
        context,
    )
    content = b'{"content":"immutable evidence"}'
    digest = hashlib.sha256(content).hexdigest()
    directory = conversations / "evidence" / ".observability"
    directory.mkdir()
    path = directory / f"{digest}.json"
    path.write_bytes(content)
    transport = httpx.ASGITransport(app=_app(tmp_path, runtime))
    url = f"/api/v2/pyromind/conversations/evidence/execution-evidence/{digest}"
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            owner = await client.get(url, headers={"x-pyromind-debug-user-id": "42"})
            stranger = await client.get(url, headers={"x-pyromind-debug-user-id": "99"})
            assert owner.status_code == 200
            assert owner.content == content
            assert stranger.status_code == 404
            path.write_bytes(b"changed")
            corrupt = await client.get(url, headers={"x-pyromind-debug-user-id": "42"})
            assert corrupt.status_code == 404
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    "name", ["set_preparation_plan", "set_iteration_plan", "write"]
)
def test_compact_plan_status_preserves_only_a_confirmed_save(name):
    from pyromind_agent_server.api.execution_view import _tool_summary
    from pyromind_runtime.domain.snapshot import TimelineOperation

    receipt = {"phase": "ready", "approval_required": True}
    operation = TimelineOperation.model_validate(
        {
            "kind": "operation",
            "category": "tool",
            "status": "completed",
            "name": name,
            "item_id": "save",
            "started_seq": 1,
            "details": {**receipt, "plan": {"goal": "large plan"}},
            "arguments": {},
        }
    )
    compact = _tool_summary(operation)
    assert compact.output_deferred
    assert compact.details == ({} if name == "write" else receipt)
    for partial in ({"phase": "ready"}, {"phase": "failed", "approval_required": True}):
        assert (
            _tool_summary(operation.model_copy(update={"details": partial})).details
            == {}
        )
