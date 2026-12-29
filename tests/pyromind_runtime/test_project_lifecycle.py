import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from pyromind_agent_server import echomind_storage_cleanup as portal
from pyromind_agent_server.echomind_lineage_storage import ArchiveOutbox
from pyromind_agent_server.echomind_runtime_slots import (
    RuntimeSlot,
    ServingInferenceRuntime,
)
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.application.round_cleanup import filtered, remove_plan
from pyromind_runtime.domain.cleanup import CleanupScope
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_chat import MANAGER_PROFILE
from pyromind_runtime.domain.echomind_deployments import (
    DeploymentRecord,
    DeploymentRequest,
    DeploymentTarget,
)
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    PlanConflictError,
    PlanResource,
)

from .test_conversation_storage_cleanup import FakeDeleter, _seed_conversation
from .test_iteration_plan import next_request
from .test_platform_deployments import platform_deployment as platform_deployment
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_project_flywheel_api import flywheel as flywheel
from .test_versions import code_request, versions as versions


def test_copy_only_complete_verified_weights(monkeypatch):
    storage = portal.PlatformStorageDeleter("cn-east-1", "cookie")
    source = "/.pyromind-agent/test/checkpoint"
    files = {
        source + "/config.json": b"{}",
        source + "/adapter_model.safetensors": b"adapter",
    }
    uploads = []

    def digest(path, dest=None):
        if dest:
            dest.write_bytes(files[path])
        return hashlib.sha256(files[path]).hexdigest()

    def upload(*, local_path, target_dir, **kwargs):
        uploads.append(local_path.name)
        files[target_dir + "/" + local_path.name] = local_path.read_bytes()

    monkeypatch.setattr(storage, "_digest", digest)
    monkeypatch.setattr(
        storage, "_lookup", lambda path: any(k.startswith(path + "/") for k in files)
    )
    monkeypatch.setattr(
        storage,
        "_files",
        lambda root: {k[len(root) + 1 :] for k in files if k.startswith(root + "/")},
    )
    monkeypatch.setattr(portal, "upload_local_file_to_pyromind", upload)
    args = (str(uuid4()), "abc", "/workspace" + source)
    with pytest.raises(ValueError, match="适配器"):
        storage.persist_model(*args)
    del files[source + "/adapter_model.safetensors"]
    files[source + "/model.safetensors.index.json"] = (
        b'{"weight_map":{"k":"shard.safetensors"}}'
    )
    with pytest.raises(ValueError, match="分片"):
        storage.persist_model(*args)
    files[source + "/shard.safetensors"] = b"123"
    result = storage.persist_model(*args)
    assert result.startswith("/workspace/datasets/echomind/" + args[0] + "/")
    assert storage.persist_model(*args) == result and len(uploads) == 4
    receipt = json.loads(
        files[result.removeprefix("/workspace") + "/echomind-source.json"]
    )
    assert receipt["source"] == args[2]
    assert receipt["sha256"]["shard.safetensors"] == hashlib.sha256(b"123").hexdigest()
    assert files[source + "/shard.safetensors"] == b"123"
    files[result.removeprefix("/workspace") + "/shard.safetensors"] = b"wrong"
    with pytest.raises(ValueError, match="不一致"):
        storage.persist_model(*args)


def test_removing_latest_restores_plan_and_next_id(preparation_setup, ready_request):
    store, owner, policy = preparation_setup
    service = Preparations(store)
    first = service.set_plan(owner, ready_request, policy, 0)
    store.activate(owner, first.revision, "first")
    second = service.set_iteration_plan(
        owner, next_request(ready_request), policy, first.revision
    )
    with pytest.raises(ValueError):
        remove_plan(second, first.revision)
    store.activate(owner, second.revision, "second")
    state = store.get(owner).model_copy(
        update={
            "next_reward_approval_id": "editing-latest",
            "active_plan_sequence": second.revision,
        }
    )
    remaining, removed = remove_plan(state, second.revision)
    assert remaining.next_reward_approval_id is None
    assert remaining.active_plan_sequence is None
    assert removed == {second.revision}
    store.cleanup_plan(owner, expected_revision=second.revision, remaining=remaining)
    assert store.project(owner).plan_sequence == first.revision
    assert store.project(owner).deleted_rounds == (2,)
    with pytest.raises(PlanConflictError):
        store.cleanup_plan(
            owner, expected_revision=second.revision, remaining=remaining
        )
    third = service.set_iteration_plan(
        owner, next_request(ready_request), policy, remaining.revision
    )
    store.activate(owner, third.revision, "third")
    assert store.project(owner).plan_sequence > second.revision
    assert store.project(owner).plan_history[0].plan_sequence == first.revision
    store.cleanup_plan(owner)
    assert not store.identity(owner)


def test_scoped_purge_keeps_db_guards_and_numbers(versions):
    service, _, project, context = versions
    one = service.save(project, "first", code_request(), context)
    two = service.save(project, "second", code_request(), context)
    service.store.purge(project.conversation_id, context.user_id, version_ids={two.id})
    assert service.store.list_versions(project.id) == [one]
    third = service.save(project, "third", code_request(), context)
    assert third.id == "v3"
    with (
        service.store.connection(write=True) as db,
        pytest.raises(sqlite3.IntegrityError),
    ):
        db.execute("DELETE FROM artifact_versions")
    service.store.purge(project.conversation_id, context.user_id)
    assert not service.store.bound_project(project.conversation_id)
    assert service.project("replacement", context).id != "p1"


class CleanupStorage(FakeDeleter):
    def estimate(self, *args):
        pytest.fail("Preview and confirmation must not estimate Storage size")


def setup_project(flywheel):
    app, service, candidate, *_ = flywheel
    pid = candidate.project_id
    context = RequestContext(
        user_id="42",
        profile_id=MANAGER_PROFILE,
        x_cluster="cn-east-1",
        cookie="only-memory",
    )
    cid = service.projects.load(pid, owner_user_id="42").project.conversation_id
    store = _seed_conversation(service.conversations_dir, cid, user_id="42")
    store.save_x_cluster("cn-east-1")
    runtime = app.state.product_runtime
    fake = CleanupStorage()
    runtime._storage_deleter_factory = lambda *args: fake
    return runtime, service, pid, cid, context, fake, store


async def test_cleanup_cluster_mismatch_is_visible_only_to_owner(flywheel):
    import httpx

    from pyromind_agent_server.api.router import create_product_router
    from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
    from pyromind_agent_server.service_context import ProductServiceContext

    app = flywheel[0]
    _, service, _, cid, _, storage, store = setup_project(flywheel)
    app.state.conversation_service = ProductServiceContext(
        conversations_dir=service.conversations_dir
    )
    (store.conversation_dir / ".agent-profile").write_text(
        ECHOMIND_PRODUCT_PROFILE.conversation_marker or ""
    )
    app.include_router(create_product_router(ECHOMIND_PRODUCT_PROFILE))
    url = f"/api/v2/echomind/conversations/{cid}"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"x-pyromind-debug-user-id": "42", "x-cluster": "cn-east-1#pre2"},
    ) as client:
        for method, route in (
            ("GET", "/deletion/preview"),
            ("DELETE", "?cleanup=storage"),
            ("GET", "/lifecycle/development/1"),
            ("POST", "/lifecycle/flywheel/1"),
        ):
            response = await client.request(method, url + route)
            assert response.status_code == 409, response.text
            assert "切换到项目所属集群「cn-east-1」" in response.json()["detail"]
        response = await client.get(
            url + "/deletion/preview", headers={"x-pyromind-debug-user-id": "other"}
        )
        assert response.status_code == 404 and "cn-east-1" not in response.text
    assert not storage.calls
    assert not store.is_workspace_archived(owner_user_id="42")


async def test_flywheel_round_and_project_cleanup(flywheel):
    runtime, service, pid, cid, context, storage, store = setup_project(flywheel)
    runs = service.lifecycle.runs
    args = dict(
        project_id=pid,
        release_id=str(uuid4()),
        release_digest="sha256:" + "0" * 64,
        request_id="req1",
        trigger="tracer_batch",
        inputs={},
        source_tracer_resource_id="tracer",
        source_batch_id="batch1",
    )
    run = runs.create(**args)
    scope = await runtime.manage_lifecycle(cid, context, "flywheel", run.run_id)
    assert scope.blocked
    with pytest.raises(ProductRuntimeError):
        await runtime.manage_lifecycle(
            cid, context, "flywheel", run.run_id, scope.confirmation()
        )
    runs.save(
        run.model_copy(
            update={
                "status": "canceled",
                "outcome": "canceled",
                "finished_at": datetime.now(UTC),
            }
        )
    )
    scope = await runtime.manage_lifecycle(cid, context, "flywheel", run.run_id)
    with pytest.raises(ProductRuntimeError):
        await runtime.manage_lifecycle(cid, context, "flywheel", run.run_id, "stale")
    assert not storage.calls
    await runtime.manage_lifecycle(
        cid, context, "flywheel", run.run_id, scope.confirmation()
    )
    assert runs.list(pid) == []
    assert not store.is_workspace_archived()
    with pytest.raises(ValueError, match="重复消费"):
        runs.create(**args)
    next_run = runs.create(**{**args, "request_id": "new", "source_batch_id": "batch2"})
    assert next_run.round_no == 2
    runs.save(
        next_run.model_copy(
            update={
                "status": "canceled",
                "outcome": "canceled",
                "finished_at": datetime.now(UTC),
            }
        )
    )
    preview = await runtime.preview_echomind_storage_cleanup(cid, context)
    with pytest.raises(ProductRuntimeError):
        await runtime.start_echomind_storage_cleanup(cid, context, confirmation="bad")
    await runtime.start_echomind_storage_cleanup(
        cid,
        context,
        confirmation=preview.confirmation,
        persisted_cluster_lookup=lambda: "cn-east-1",
    )
    if task := runtime._storage_cleanup_tasks.get(cid):
        await task
    status = await runtime.get_echomind_storage_cleanup_status(cid, context)
    assert status.status == "completed", status.error
    assert not (service.root / pid).exists()
    assert store.is_workspace_archived()
    await runtime.close()


async def test_confirmed_project_cleanup_deletes_private_directories_once(
    flywheel, preparation_setup
):
    runtime, _, pid, cid, context, storage, store = setup_project(flywheel)
    sql, other, _ = preparation_setup
    runtime._preparations = Preparations(sql)
    workspace = f"/.pyromind-agent/{cid}"
    archive = f"/.pyromind-agent/projects/{pid}"
    predictions = f"{workspace}/public_data/init/predictions.jsonl"
    raw = "/datasets/source/train.jsonl"
    neighbor = f"{workspace}-other/public_data/train.jsonl"
    for owner, paths in (
        (store.plan_owner(), (raw, neighbor, f"{workspace}/public_data/train.jsonl")),
        (other, (predictions, f"{archive}/dev/report.json")),
    ):
        sql.initialize(owner)
        sql.ensure_identity(owner, context.x_cluster)
        state = sql.get(owner)
        plan = ExperimentContext(
            resources=tuple(
                PlanResource(id=str(i), name="Input", storage_path="/workspace" + path)
                for i, path in enumerate(paths)
            )
        )
        sql.save(
            owner,
            state.model_copy(update={"plan": plan, "phase": "ready"}),
            state.revision,
        )

    other_plan = sql.get(other).plan
    preview = await runtime.preview_echomind_storage_cleanup(cid, context)
    assert set(preview.delete_paths) == {workspace, archive}
    assert set(preview.plan_input_paths) == {raw, neighbor}
    assert not preview.referenced_by_other_plans
    await runtime.start_echomind_storage_cleanup(
        cid,
        context,
        confirmation=preview.confirmation,
        persisted_cluster_lookup=store.load_x_cluster,
    )
    if task := runtime._storage_cleanup_tasks.get(cid):
        await task
    status = await runtime.get_echomind_storage_cleanup_status(cid, context)
    assert status.status == "completed", status.error
    assert sorted(storage.calls) == sorted([(workspace, ()), (archive, ())])
    assert {i.path for i in status.items if i.action == "retain"} == {raw, neighbor}
    assert sql.get(other).plan == other_plan
    await runtime.close()


@pytest.mark.parametrize("root", ["/datasets/echomind", "/models/echomind"])
async def test_online_tracks_only_successful_current_candidate(flywheel, root):
    runtime, service, pid, cid, context, _, _ = setup_project(flywheel)
    target = DeploymentTarget(resource_id="new", model_uri=f"/workspace{root}/test/m1")
    previous = DeploymentTarget(resource_id="old", model_uri="/workspace/models/base")
    record = DeploymentRecord(
        project_id=pid,
        deployment_id=uuid4().hex,
        request=DeploymentRequest(request_id="first", candidate_id="a"),
        candidate_id="a",
        previous=previous,
        target=target,
        status="succeeded",
        model_uri=target.model_uri,
    )
    service.deployment_store.save(record)
    assert not (await runtime.manage_lifecycle(cid, context, "offline", pid)).online
    service.lifecycle.slots.save(
        RuntimeSlot(
            project_id=pid,
            serving_inference=ServingInferenceRuntime(
                resource_id=target.resource_id, model_uri=target.model_uri
            ),
        )
    )
    preview = await runtime.preview_echomind_storage_cleanup(cid, context)
    assert preview.online
    assert f"{root}/test/m1" in preview.referenced_by_other_plans
    assert not any(p.startswith(root + "/") for p in preview.delete_paths)
    await runtime.close()


def test_round_cleanup_preserves_adopted_models_only_within_their_roots():
    models = ("/datasets/echomind/p/v1", "/models/echomind/p/v0")
    output = "/datasets/echomind-other/run-1"
    scope = filtered(CleanupScope(kind="flywheel", target="1", owned=(*models, output)))
    assert scope.owned == (output,)
    assert scope.protected == models


def test_round_event_replay_cannot_resurrect_deleted_execution(tmp_path):
    store = _seed_conversation(tmp_path, "test")
    for n in [1, 2]:
        execution = ExperimentExecutionView(
            run_id=str(n),
            project_id="p",
            plan_sequence=n,
            task_id=str(n),
            task_name="train",
            role_id="train",
            state="succeeded",
            report_state="ready",
        )
        store.append(
            ProductEvent(
                conversation_id="test",
                type="experiment_execution.changed",
                payload={"execution": execution.model_dump(mode="json")},
            )
        )
    store.append(
        ProductEvent(
            conversation_id="test",
            type="project.changed",
            payload={"deleted_sequences": [1]},
        )
    )
    store.snapshot_path.unlink()
    assert [
        r.plan_sequence for r in store.load_snapshot().experiment_executions or ()
    ] == [2]


async def test_development_cleanup_keeps_references_and_resumes(
    flywheel, preparation_setup, ready_request
):
    runtime, flywheel_service, pid, cid, context, storage, store = setup_project(
        flywheel
    )
    runs = flywheel_service.lifecycle.runs
    sql, _, policy = preparation_setup
    owner = store.plan_owner()
    sql.initialize(owner)
    service = Preparations(sql)
    runtime._preparations = service
    first = service.set_plan(owner, ready_request, policy, 0)
    project = sql.activate(owner, first.revision, "first", cluster="cn-east-1")
    updated = service.set_iteration_plan(
        owner, next_request(ready_request), policy, first.revision
    )
    sql.activate(owner, updated.revision, "second", cluster="cn-east-1")
    base = f"/.pyromind-agent/{cid}/public_data/"
    for n in (1, 2):
        run = ExperimentExecutionView(
            run_id=f"run-{n}",
            project_id=project.project_id,
            plan_sequence=n,
            task_id="first" if n == 1 else "second",
            task_name="train",
            role_id="train",
            state="succeeded",
            report_state="ready",
            report_input_paths=(base + "model-1/weights",) if n == 2 else (),
            execution_outputs={
                "model": base + f"model-{n}",
                "weights": base + f"model-{n}/weights",
                "data": base + "shared",
                "unverified": "/datasets/unverified",
                "plan": base + "workflowPLAN.json",
                "foreign": "/.pyromind-agent/another/public_data/other",
            },
        )
        store.append(
            ProductEvent(
                conversation_id=cid,
                type="experiment_execution.changed",
                payload={"execution": run.model_dump(mode="json")},
            )
        )
    preview = await runtime.manage_lifecycle(cid, context, "development", "1")
    assert preview.owned == (base + "model-1",)
    assert base + "shared" in preview.protected
    assert base + "workflowPLAN.json" in preview.unknown
    assert "/.pyromind-agent/another/public_data/other" in preview.unknown
    # A new, unrelated workflow started between preview and confirmation.
    job = runs.create(
        project_id=pid,
        release_id=str(uuid4()),
        release_digest="sha256:" + "0" * 64,
        request_id="unrelated",
        trigger="manual",
        inputs={},
    )
    assert (await runtime.manage_lifecycle(cid, context, "development", "1")).blocked
    with pytest.raises(ProductRuntimeError):
        await runtime.manage_lifecycle(
            cid, context, "development", "1", preview.confirmation()
        )
    runs.save(
        job.model_copy(
            update={
                "status": "canceled",
                "outcome": "canceled",
                "finished_at": datetime.now(UTC),
            }
        )
    )
    assert not storage.calls
    storage.fail_paths.add(base + "model-1")
    with pytest.raises(RuntimeError):
        await runtime.manage_lifecycle(
            cid, context, "development", "1", preview.confirmation()
        )
    assert len(sql.project(owner).plan_history) == 1
    storage.fail_paths.clear()
    await runtime.manage_lifecycle(
        cid, context, "development", "1", preview.confirmation()
    )
    assert sql.project(owner).deleted_rounds == (1,)
    assert [r.run_id for r in store.load_snapshot().experiment_executions or ()] == [
        "run-2"
    ]
    await runtime.close()


async def test_active_workflow_blocks_older_flywheel_batch(flywheel):
    runtime, service, pid, cid, context, storage, store = setup_project(flywheel)
    runs = service.lifecycle.runs
    args = dict(
        project_id=pid,
        release_id=str(uuid4()),
        release_digest="sha256:" + "0" * 64,
        trigger="manual",
        inputs={},
    )
    old = runs.create(**args, request_id="old")
    runs.save(
        old.model_copy(
            update={
                "status": "canceled",
                "outcome": "canceled",
                "finished_at": datetime.now(UTC),
            }
        )
    )
    target = (cid, context, "flywheel", old.run_id)
    store.append(
        ProductEvent(
            conversation_id=cid,
            type="external_task.submitted",
            payload={
                "task_id": "202",
                "kind": "workflow_run",
                "status": "running",
                "submitted_at": "t",
                "updated_at": "t",
            },
        )
    )
    assert (await runtime.manage_lifecycle(*target)).blocked
    store.append(
        ProductEvent(
            conversation_id=cid,
            type="external_task.completed",
            payload={"task_id": "202", "status": "failed"},
        )
    )
    preview = await runtime.manage_lifecycle(*target)
    assert not preview.blocked
    runs.create(**args, request_id="new")
    assert (await runtime.manage_lifecycle(*target)).blocked
    with pytest.raises(ProductRuntimeError):
        await runtime.manage_lifecycle(*target, preview.confirmation())
    assert not storage.calls and len(runs.list(pid)) == 2
    await runtime.close()


async def test_failed_cleanup_stays_visible_and_retries(flywheel):
    runtime, service, pid, cid, context, storage, _ = setup_project(flywheel)
    preview = await runtime.preview_echomind_storage_cleanup(cid, context)
    storage.fail_paths.add(preview.workspace)
    await runtime.start_echomind_storage_cleanup(
        cid,
        context,
        confirmation=preview.confirmation,
        persisted_cluster_lookup=lambda: "cn-east-1",
    )
    if task := runtime._storage_cleanup_tasks.get(cid):
        await task
    assert (service.root / pid).exists()
    assert (await runtime.list_summaries(context))[0].cleanup_pending
    storage.fail_paths.clear()
    await runtime.start_echomind_storage_cleanup(cid, context)
    if task := runtime._storage_cleanup_tasks.get(cid):
        await task
    assert not (service.root / pid).exists()
    assert not await runtime.list_summaries(context)
    await runtime.close()


async def test_preview_and_stale_confirmation_never_open_storage(flywheel):
    runtime, _, _, cid, context, _, store = setup_project(flywheel)

    def unexpected_storage(*args):
        pytest.fail("Storage must not be opened before confirming the cleanup scope")

    runtime._storage_deleter_factory = unexpected_storage
    preview = await runtime.preview_echomind_storage_cleanup(cid, context)
    assert preview.delete_paths and preview.confirmation
    with pytest.raises(ProductRuntimeError, match="清理范围已变化"):
        await runtime.start_echomind_storage_cleanup(
            cid,
            context,
            confirmation="stale",
            persisted_cluster_lookup=lambda: "cn-east-1",
        )
    assert not store.is_workspace_archived()
    await runtime.close()


def test_offline_stops_exclusive_stack_and_confirms_removal(platform_deployment):
    from pyromind_sdk.client.base import PyroMindAPIError

    provider, client, _, pid = platform_deployment
    slot = provider.slots.load(pid)
    missing = PyroMindAPIError("Gone", status_code=404)
    tracer = client.echomind.get_job.return_value
    inference = client.inference.get_job.return_value.model_copy(
        update={
            "id": "inf-old",
            "model_path": "/workspace/old",
            "endpoint_url": "https://old.test",
        }
    )
    client.echomind.get_job.side_effect = [tracer, tracer, tracer, missing]
    client.inference.get_job.side_effect = [inference, missing]
    client.echomind.list.return_value = []
    with pytest.raises(ValueError, match="still stopping"):
        provider.offline(slot, switched=True)
    client.inference.delete.assert_not_called()
    provider.offline(slot, switched=True)
    client.inference.delete.assert_called_once_with("inf-old")


def test_attached_resources_are_not_released(platform_deployment):
    provider, client, _, pid = platform_deployment
    slot = provider.slots.load(pid)
    attached = slot.model_copy(
        update={
            "serving_inference_create": None,
            "tracer": slot.tracer.model_copy(update={"project_owned": False}),
        }
    )
    provider.offline(attached, switched=False)
    client.inference.delete.assert_not_called()
    client.echomind.delete.assert_not_called()


async def test_archive_removal_never_requeues_or_removes_other_rounds(flywheel):
    runtime, service, pid, *_ = setup_project(flywheel)
    outbox = ArchiveOutbox(service.root, pid)
    paths = ["dev/train/1-run/a", "dev/train/1-run-b/a", "dev/train/2-run/a"]
    with outbox._connection() as db:
        db.executemany(
            "INSERT INTO objects(path,identity,scope,state) "
            "VALUES (?, 'id', 'scope', 'pending')",
            [(p,) for p in paths],
        )
    scope = CleanupScope(
        kind="development",
        target="1",
        projects=(pid,),
        owned=(f"/.pyromind-agent/projects/{pid}/dev/train/1-run",),
    )
    service.lifecycle.discard_development(scope)
    service.lifecycle.discard_development(scope)
    with outbox._connection() as db:
        assert {r[0] for r in db.execute("SELECT path FROM objects")} == set(paths[1:])
    await runtime.close()
