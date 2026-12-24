from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from pyromind_agent_server.api.echomind_projects import router
from pyromind_agent_server.config import Config
from pyromind_agent_server.echomind_acquisition import (
    AcquisitionSimulationStore,
    AcquisitionSource,
)
from pyromind_agent_server.echomind_publication import ProjectPublicationService
from pyromind_agent_server.echomind_release_management import ReleaseManager
from pyromind_agent_server.echomind_release_versions import (
    DraftProjectStore,
    ReleaseVersions,
)
from pyromind_agent_server.echomind_runtime_scheduler import RuntimeGraphScheduler
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlotStore
from pyromind_agent_server.service_context import ProductServiceContext
from pyromind_runtime.infrastructure.file_batch_schedule_store import (
    FileBatchScheduleStore,
)
from pyromind_runtime.infrastructure.file_deployment_store import FileDeploymentStore

from .test_echomind_runtime_contract_upgrade import (
    _golden_shape_project,
    _ready_test_slot,
    _runtime_validation_project,
)


async def test_release_history_and_isolated_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APP_ENV", "dev")
    store, project = _golden_shape_project(tmp_path)
    project_id = project.project.project_id
    source = store.save(_runtime_validation_project(project))
    server = ProjectPublicationService(store.root)
    release = server.publish(
        project=project,
        published_by="42",
        publication_mode="production",
        expected_contract_sha256=server.runtime_contract_draft(
            project, source.project.project_id
        ).content_sha256,
        validation_project_id=source.project.project_id,
    )
    slots = RuntimeSlotStore(store.root)
    slot = slots.save(_ready_test_slot(project_id, release.release_id))
    frozen = store.load(project_id, owner_user_id="42")
    app = FastAPI()
    app.state.config = Config(
        conversations_path=store.conversations_dir,
        workspace_path=tmp_path / "workspace",
        enable_session_api_key_auth=False,
        enable_pyromind_jwt_auth=False,
    )
    app.state.conversation_service = ProductServiceContext(
        conversations_dir=store.conversations_dir
    )
    app.include_router(router)
    base = f"/api/echomind/projects/{project_id}"
    path = f"{base}/publication"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={
            "x-pyromind-debug-user-id": "42",
            "x-cluster": project.project.cluster,
        },
    ) as client:

        async def history():
            return (await client.get(f"{path}/versions")).raise_for_status().json()

        async def create(base_version, source_version):
            return (
                (
                    await client.post(
                        f"{path}/draft",
                        json={
                            "base_version": base_version,
                            "source_version": source_version,
                        },
                    )
                )
                .raise_for_status()
                .json()
            )

        async def publish(draft, *, schedule=False):
            headers = {"X-EchoMind-Draft": draft["draft_id"]}
            response = await client.get(
                f"{base}/runtime-contract/draft", headers=headers
            )
            review = response.raise_for_status().json()
            assert not review["issues"], review["issues"]
            return await client.post(
                f"{path}/schedule" if schedule else f"{base}/publish",
                headers=headers,
                json={
                    "publication_mode": "production",
                    "expected_base_version": draft["base_version"],
                    "expected_contract_sha256": review["content_sha256"],
                },
            )

        assert (await history())["active_version"] == 1
        unauthorized = await client.get(
            f"{path}/versions", headers={"x-pyromind-debug-user-id": "43"}
        )
        assert unauthorized.status_code == 404
        draft = await create(1, 1)
        assert draft["project"]["project"]["lifecycle"] == "development"
        assert await create(1, 1) == draft
        patch = await client.patch(
            f"{path}/draft",
            json={"draft_id": draft["draft_id"], "step": 3, "summary": "验证方案调整"},
        )
        assert patch.status_code == 200
        assert (await history())["draft"]["step"] == 3
        assert (
            await client.delete(f"{path}/draft?draft_id={uuid4()}")
        ).status_code == 409
        scoped = DraftProjectStore(store, project_id, draft["draft_id"])
        current = scoped.load(project_id, owner_user_id="42")
        first, *others = current.graph.nodes
        changed = first.model_copy(update={"title": "新版节点"})
        scoped.save(
            current.model_copy(
                update={
                    "graph": current.graph.model_copy(
                        update={"nodes": [changed, *others]}
                    )
                }
            )
        )
        assert store.load(project_id, owner_user_id="42") == frozen
        assert server.publication_store.load_active(project_id) == release
        assert slots.load(project_id) == slot
        slots.save(slot.model_copy(update={"status": "initializing"}))
        assert (await publish(draft)).status_code == 409
        assert (await history())["active_version"] == 1
        slots.save(slot)
        with FileBatchScheduleStore(store.root).lease(project_id):
            assert (await publish(draft)).status_code == 409
        with monkeypatch.context() as failure:

            def unavailable(*args, **kwargs):
                raise ValueError("History unavailable")

            failure.setattr(ReleaseVersions, "record", unavailable)
            assert (await publish(draft)).status_code == 409
        assert (await history())["active_version"] == 1
        assert store.load(project_id, owner_user_id="42") == frozen
        assert server.publication_store.load_active(project_id) == release
        assert slots.load(project_id) == slot
        second = (await publish(draft)).raise_for_status().json()
        assert any(node["title"] == "新版节点" for node in second["nodes"])
        assert slots.load(project_id).active_release_id == second["release_id"]
        assert slots.load(project_id).serving_inference == slot.serving_inference
        assert (await history())["draft"] is None
        stale = await client.get(
            f"{base}/runtime-contract/draft",
            headers={"X-EchoMind-Draft": draft["draft_id"]},
        )
        assert stale.status_code == 409
        rollback = await create(2, 1)
        third = (await publish(rollback)).raise_for_status().json()
        assert third["nodes"] == release.model_dump(mode="json")["nodes"]
        assert slots.load(project_id).serving_inference == slot.serving_inference
        versions = (await history())["versions"]
        assert [entry["version"] for entry in versions] == [1, 2, 3]
        assert versions[1]["summary"] == "验证方案调整"
        assert versions[2]["source_version"] == 1
        assert len({entry["release_id"] for entry in versions}) == 3
        assert (await client.get(f"{path}/versions/1")).json()[
            "release_id"
        ] == release.release_id
        assert (await client.get(f"{path}/versions/2")).json() == second
        discarded = await create(3, 1)
        result = await client.delete(
            f"{path}/draft", params={"draft_id": discarded["draft_id"]}
        )
        assert result.status_code == 200
        assert (await history())["draft"] is None

        run = server.graph_run_store.create(
            project_id=project_id,
            release_id=third["release_id"],
            release_digest=third["content_sha256"],
            trigger="manual",
            inputs={},
            request_id="in-progress",
        )
        queued = await create(3, 2)
        assert (await publish(queued)).status_code == 409
        assert (await publish(queued, schedule=True)).status_code == 200
        assert (await history())["draft"]["scheduled_at"]
        collection = await client.post(
            f"{base}/collection-simulations",
            json={
                "request_id": "new-during-schedule",
                "limit": 20,
                "rounds": 1,
                "source": {"train_uri": "train", "val_uri": "val", "image_root": "."},
            },
        )
        assert collection.status_code == 409
        assert "等待生效" in collection.json()["detail"]
        assert not AcquisitionSimulationStore(store.root).list(project_id)
        assert (
            await client.patch(
                f"{path}/draft",
                json={
                    "draft_id": queued["draft_id"],
                    "summary": "locked",
                },
            )
        ).status_code == 409
        manager = ReleaseManager(store, frozen)
        manager.activate_scheduled()
        assert (await history())["active_version"] == 3
        server.graph_run_store.save(
            run.model_copy(
                update={
                    "status": "succeeded",
                    "outcome": "candidate_recorded",
                    "finished_at": run.created_at,
                }
            )
        )
        scheduler = RuntimeGraphScheduler(projects_root=store.root)
        with FileDeploymentStore(store.root).lease(project_id):
            manager.activate_scheduled()
        assert (await history())["active_version"] == 3
        simulations = AcquisitionSimulationStore(store.root)
        waiting = simulations.create(
            project_id=project_id,
            request_id="reserved",
            release_id=third["release_id"],
            source=AcquisitionSource(train_uri="train", val_uri="val", image_root="."),
            requested_rounds=1,
            requested_samples=20,
            splits=["train"],
            auto_start_graph_run=True,
        )
        manager.activate_scheduled()
        assert (await history())["active_version"] == 3
        simulations.save(
            waiting.model_copy(
                update={"status": "canceled", "finished_at": waiting.created_at}
            )
        )
        scheduler.recover_all()
        scheduler.recover_all()
        latest = await history()
        assert latest["active_version"] == 4
        assert latest["versions"][2]["run_ids"] == [run.run_id]
        assert latest["versions"][3]["run_ids"] == []
        assert latest["draft"] is None
        with monkeypatch.context() as light:

            def no_scan(*args):
                pytest.fail("Version summary must not scan run records")

            light.setattr(type(server.graph_run_store), "list", no_scan)
            summary = await client.get(f"{path}/versions?include_runs=false")
            assert summary.json()["active_version"] == 4
            assert summary.json()["versions"][2]["run_ids"] == []


def test_release_history_excludes_debug_and_coalesces_model_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, project = _golden_shape_project(tmp_path)
    service = ProjectPublicationService(store.root)
    manager = ReleaseManager(store, project)
    validation = store.save(_runtime_validation_project(project))
    reviewed = service.runtime_contract_draft(project, validation.project.project_id)
    service.prepare_debug(
        project=project,
        reviewed_by="42",
        expected_contract_sha256=reviewed.content_sha256,
        validation_project_id=validation.project.project_id,
    )
    assert not manager.catalog().versions

    def publish():
        return service.publish(
            project=project,
            published_by="42",
            publication_mode="production",
            expected_contract_sha256=reviewed.content_sha256,
            validation_project_id=validation.project.project_id,
        )

    with monkeypatch.context() as interrupted:

        def fail_record(*args, **kwargs):
            raise OSError("Interrupted version write")

        interrupted.setattr(ReleaseVersions, "record", fail_record)
        with pytest.raises(OSError, match="Interrupted version write"):
            publish()
    assert store.load(project.project.project_id, owner_user_id="42") == project
    assert not manager.catalog().versions
    with pytest.raises(FileNotFoundError):
        service.publication_store.load_active(project.project.project_id)
    published = publish()
    manager.versions.path.unlink()
    assert manager.catalog().active_version == 1
    revision = str(uuid4())
    manager.versions.follow_deployment(published.release_id, revision)
    history = manager.versions.history()
    assert history.active_version == 1
    assert history.versions[0].release_ids == (published.release_id, revision)
