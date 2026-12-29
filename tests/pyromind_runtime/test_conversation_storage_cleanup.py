from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.conversation_storage_cleanup import (
    SQLiteStorageCleanupStore,
    build_storage_cleanup_items,
    cleanup_local_conversation_files,
    execute_storage_cleanup_job,
    resolve_persisted_conversation_cluster,
)
from pyromind_runtime.application.conversation_storage_inventory import (
    ConversationStorageInventory,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_chat import (
    CHAT_PREFIX,
    CHAT_PROFILE,
    MANAGER_PROFILE,
)
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.snapshot import ConversationSnapshot, ExternalTaskState
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    TaskCorrelation,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore


class FakeDeleter:
    def __init__(self, fail_paths: set[str] | None = None) -> None:
        self.fail_paths = set(fail_paths or ())
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def delete_path(
        self, path: str, *, protected_prefixes: tuple[str, ...] = ()
    ) -> None:
        self.calls.append((path, protected_prefixes))
        if path in self.fail_paths:
            raise RuntimeError(f"permission denied for {path}")


def _seed_conversation(
    root: Path,
    conversation_id: str,
    *,
    user_id: str = "u1",
    status: str = "idle",
    mtime: datetime | None = None,
) -> FileProductStore:
    (root / conversation_id).mkdir(parents=True, exist_ok=True)
    store = FileProductStore(root / conversation_id)
    store.create(
        ConversationSnapshot(
            conversation_id=conversation_id,
            status="idle",
            capabilities=HarnessCapabilities(),
        ),
        user_id=user_id,
        profile_id=MANAGER_PROFILE,
        harness_id="pi",
    )
    if status != "idle":
        store.append(
            ProductEvent(
                conversation_id=conversation_id,
                type="status.changed",
                payload={"status": status},
            )
        )
    (store.conversation_dir / "pi").mkdir(exist_ok=True)
    (store.conversation_dir / "pi" / "session.jsonl").write_text(
        "{}\n", encoding="utf-8"
    )
    (store.conversation_dir / "public_data").mkdir(exist_ok=True)
    (store.conversation_dir / "public_data" / "plan.json").write_text(
        "{}\n", encoding="utf-8"
    )
    chat_dir = root / f"{CHAT_PREFIX}{conversation_id}"
    chat_dir.mkdir(exist_ok=True)
    (chat_dir / "dummy.txt").write_text("x", encoding="utf-8")
    if mtime is not None:
        ts = mtime.timestamp()
        for path in (
            store.metadata_path,
            store.events_path,
            store.commands_path,
            store.snapshot_path,
            store.conversation_dir,
        ):
            if path.exists():
                os.utime(path, (ts, ts))
        snap = store.load_snapshot().model_copy(
            update={"created_at": mtime, "updated_at": mtime}
        )
        store.snapshot_path.write_text(snap.model_dump_json(), encoding="utf-8")
        os.utime(store.snapshot_path, (ts, ts))
    return store


def test_build_storage_cleanup_items_classifies_all_categories():
    cid = "conv-classify-1"
    snapshot = ConversationSnapshot(
        conversation_id=cid,
        status="idle",
        capabilities=HarnessCapabilities(),
        external_tasks=(
            ExternalTaskState(
                task_id="2658",
                kind="workflow_run",
                status="succeeded",
                output_dir="/workspace/runs/conv-classify-1",
                submitted_at="2026-12-14T00:00:00Z",
                updated_at="2026-12-14T00:00:00Z",
                correlation=TaskCorrelation(
                    conversation_id=cid,
                    task_kind="workflow_run",
                    execution=ProjectTaskReference(
                        project_id="p1", plan_sequence=1, task_id="t1", attempt=1
                    ),
                ),
            ),
            ExternalTaskState(
                task_id="9999",
                kind="workflow_run",
                status="succeeded",
                output_dir="/workspace/evaluations/runs",
                submitted_at="2026-12-14T00:00:00Z",
                updated_at="2026-12-14T00:00:00Z",
                correlation=TaskCorrelation(
                    conversation_id="other-conversation-id",
                    task_kind="workflow_run",
                ),
            ),
        ),
        experiment_executions=(
            ExperimentExecutionView(
                run_id="p1:t1:1",
                project_id="p1",
                plan_sequence=1,
                stage_id="train",
                task_id="t1",
                task_name="Train",
                role_id="main",
                state="succeeded",
                report_state="not_started",
                platform_task_id="2658",
                execution_outputs={
                    "model": "/runs/conv-classify-1/model.bin",
                    "spoofed_shared_model": "/models/shared-model/weights.bin",
                    "legacy_uri": "s3://unknown-bucket/orphan",
                },
            ),
            ExperimentExecutionView(
                run_id="p1:t3:1",
                project_id="p1",
                plan_sequence=1,
                stage_id="eval",
                task_id="t3",
                task_name="Foreign Receipt",
                role_id="main",
                state="succeeded",
                report_state="not_started",
                platform_task_id="9999",
                execution_outputs={
                    "foreign_eval_dir": "/evaluations/runs",
                },
            ),
            ExperimentExecutionView(
                run_id="p1:t2:1",
                project_id="p1",
                plan_sequence=1,
                stage_id="eval",
                task_id="t2",
                task_name="Unowned Output",
                role_id="main",
                state="succeeded",
                report_state="not_started",
                execution_outputs={
                    "unverified_outside": "/runs/unverified/out.jsonl",
                    "other_conv": "/.pyromind-agent/other-conv-id/public_data/ckpt",
                },
            ),
        ),
    )
    inventory = ConversationStorageInventory(
        workspace=f"/.pyromind-agent/{cid}",
        registered_in_workspace=(f"/.pyromind-agent/{cid}/public_data/out.jsonl",),
        registered_outside_workspace=(
            "/runs/conv-classify-1/model.bin",
            "/models/shared-model/weights.bin",
            "/evaluations/runs",
            "/runs/unverified/out.jsonl",
            "/.pyromind-agent/other-conv-id/public_data/ckpt",
            "/datasets/shared_ref.jsonl",
            "/datasets",
        ),
        plan_input_paths=("/datasets/raw_train.jsonl",),
        referenced_by_other_plans=(
            f"/.pyromind-agent/{cid}/public_data/shared_ckpt",
            "/datasets/shared_ref.jsonl",
        ),
    )
    items, protected_in_ws = build_storage_cleanup_items(snapshot, inventory)
    by_path = {(item.path, item.action): item for item in items}

    assert protected_in_ws == (f"/.pyromind-agent/{cid}/public_data/shared_ckpt",)
    assert by_path[(f"/.pyromind-agent/{cid}", "retain")].status == "retained"
    assert (
        by_path[("/runs/conv-classify-1/model.bin", "delete")].kind
        == "registered_outside_workspace"
    )
    assert by_path[("/datasets/shared_ref.jsonl", "retain")].status == "retained"
    assert by_path[("/datasets", "retain")].status == "retained"
    assert by_path[("/datasets/raw_train.jsonl", "retain")].status == "retained"
    assert (
        by_path[("/.pyromind-agent/other-conv-id/public_data/ckpt", "retain")].status
        == "retained"
    )
    assert by_path[("/runs/unverified/out.jsonl", "retain")].status == "unverified"
    assert by_path[("/models/shared-model/weights.bin", "retain")].status == "retained"
    assert by_path[("/evaluations/runs", "retain")].status == "retained"
    assert by_path[("s3://unknown-bucket/orphan", "retain")].status == "unverified"


def test_whole_workspace_reference_retains_entire_workspace():
    cid = "conv-whole-ref"
    inventory = ConversationStorageInventory(
        workspace=f"/.pyromind-agent/{cid}",
        registered_in_workspace=(),
        registered_outside_workspace=(),
        plan_input_paths=(),
        referenced_by_other_plans=(f"/.pyromind-agent/{cid}",),
    )
    items, protected = build_storage_cleanup_items(
        ConversationSnapshot(
            conversation_id=cid,
            status="idle",
            capabilities=HarnessCapabilities(),
        ),
        inventory,
    )
    assert protected == ()
    assert not any(item.action == "delete" for item in items)
    assert any(
        item.path == f"/.pyromind-agent/{cid}" and item.status == "retained"
        for item in items
    )


def test_sqlite_exclusive_claim_prevents_concurrent_double_execution(tmp_path):
    store = SQLiteStorageCleanupStore(tmp_path / ".storage-cleanup.sqlite3")
    inventory = ConversationStorageInventory(
        workspace="/.pyromind-agent/conv-claim",
        registered_in_workspace=(),
        registered_outside_workspace=(),
        plan_input_paths=(),
        referenced_by_other_plans=(),
    )
    items, protected = build_storage_cleanup_items(
        ConversationSnapshot(
            conversation_id="conv-claim",
            status="idle",
            capabilities=HarnessCapabilities(),
        ),
        inventory,
    )
    store.create_or_resume(
        conversation_id="conv-claim",
        owner_user_id="u1",
        profile_id=MANAGER_PROFILE,
        cluster="c1",
        items=items,
        protected_paths=protected,
    )
    first = store.claim_running("conv-claim")
    assert first is not None and first.status == "running"
    second = store.claim_running("conv-claim")
    assert second is None
    # Active worker (current PID) must NOT be stolen even if lease timestamp expired.
    with store._connect() as conn:
        conn.execute(
            """
            UPDATE storage_cleanup_jobs
            SET lease_expires_at = '2020-01-01T00:00:00Z'
            WHERE conversation_id = 'conv-claim'
            """
        )
    assert store.reset_interrupted_to_pending("conv-claim") is None


async def test_startup_recovery_discards_unarchived_admitting_and_preserves_live_worker(
    tmp_path,
):
    _seed_conversation(tmp_path, "conv-admitting", user_id="u1", status="idle")
    _seed_conversation(tmp_path, "conv-live", user_id="u1", status="idle")
    deleter = FakeDeleter()
    runtime = ConversationRuntime(
        tmp_path,
        Mock(),
        storage_deleter_factory=lambda owner, cluster, ctx: deleter,
    )
    inv_admit = ConversationStorageInventory(
        workspace="/.pyromind-agent/conv-admitting",
        registered_in_workspace=(),
        registered_outside_workspace=(),
        plan_input_paths=(),
        referenced_by_other_plans=(),
    )
    items_admit, _ = build_storage_cleanup_items(
        ConversationSnapshot(
            conversation_id="conv-admitting",
            status="idle",
            capabilities=HarnessCapabilities(),
        ),
        inv_admit,
    )
    runtime._storage_cleanup_store.create_or_resume(
        conversation_id="conv-admitting",
        owner_user_id="u1",
        profile_id=MANAGER_PROFILE,
        cluster="cn-east-1#pre2",
        items=items_admit,
        initial_status="admitting",
    )
    runtime._storage_cleanup_store.create_or_resume(
        conversation_id="conv-live",
        owner_user_id="u1",
        profile_id=MANAGER_PROFILE,
        cluster="cn-east-1#pre2",
        items=items_admit,
        initial_status="pending",
    )
    assert runtime._storage_cleanup_store.claim_running("conv-live") is not None

    recovered = runtime.recover_storage_cleanups()
    assert recovered == 0
    # Unarchived admitting job was rolled back instead of bypassing admission.
    assert runtime._storage_cleanup_store.get("conv-admitting") is None
    # Live worker's running job was NOT reset or stolen.
    live = runtime._storage_cleanup_store.get("conv-live")
    assert live is not None and live.status == "running"
    await runtime.close()


def test_sqlite_cleanup_partial_failure_retry_and_local_cleanup(tmp_path):
    store = SQLiteStorageCleanupStore(tmp_path / ".storage-cleanup.sqlite3")
    _seed_conversation(tmp_path, "conv-retry")
    inventory = ConversationStorageInventory(
        workspace="/.pyromind-agent/conv-retry",
        registered_in_workspace=(),
        registered_outside_workspace=("/runs/conv-retry/ckpt",),
        plan_input_paths=("/datasets/raw.jsonl",),
        referenced_by_other_plans=(),
    )
    items, protected = build_storage_cleanup_items(
        ConversationSnapshot(
            conversation_id="conv-retry",
            status="idle",
            capabilities=HarnessCapabilities(),
            external_tasks=(
                ExternalTaskState(
                    task_id="3001",
                    kind="workflow_run",
                    status="succeeded",
                    output_dir="/workspace/runs/conv-retry",
                    submitted_at="2026-12-14T00:00:00Z",
                    updated_at="2026-12-14T00:00:00Z",
                    correlation=TaskCorrelation(
                        conversation_id="conv-retry",
                        task_kind="workflow_run",
                        execution=ProjectTaskReference(
                            project_id="p1", plan_sequence=1, task_id="t1", attempt=1
                        ),
                    ),
                ),
            ),
            experiment_executions=(
                ExperimentExecutionView(
                    run_id="p1:t1:1",
                    project_id="p1",
                    plan_sequence=1,
                    stage_id="train",
                    task_id="t1",
                    task_name="Train",
                    role_id="main",
                    state="succeeded",
                    report_state="not_started",
                    platform_task_id="3001",
                    execution_outputs={"ckpt": "/runs/conv-retry/ckpt"},
                ),
            ),
        ),
        inventory,
    )
    store.create_or_resume(
        conversation_id="conv-retry",
        owner_user_id="u1",
        profile_id=MANAGER_PROFILE,
        cluster="c1",
        items=items,
        protected_paths=protected,
    )

    deleter_fail = FakeDeleter(fail_paths={"/runs/conv-retry/ckpt"})
    failed = execute_storage_cleanup_job(
        store,
        "conv-retry",
        deleter_fail,
        local_cleaner=lambda: cleanup_local_conversation_files(tmp_path, "conv-retry"),
    )
    assert failed.status == "failed"
    assert failed.to_public().deleted_count == 1
    assert failed.to_public().failed_count == 1
    assert failed.to_public().retained_count == 1
    assert not failed.local_cleaned
    # Local files must remain intact until Storage cleanup succeeds.
    assert (tmp_path / "conv-retry" / "pi" / "session.jsonl").is_file()

    # Retry after fixing the failure: only the failed item should be retried.
    resumed, should_schedule = store.create_or_resume(
        conversation_id="conv-retry",
        owner_user_id="u1",
        profile_id=MANAGER_PROFILE,
        cluster="c1",
        items=items,
        protected_paths=protected,
    )
    assert should_schedule is True
    assert resumed.status == "pending"

    deleter_ok = FakeDeleter()
    completed = execute_storage_cleanup_job(
        store,
        "conv-retry",
        deleter_ok,
        local_cleaner=lambda: cleanup_local_conversation_files(tmp_path, "conv-retry"),
    )
    assert completed.status == "completed"
    assert completed.local_cleaned is True
    assert [path for path, _ in deleter_ok.calls] == ["/runs/conv-retry/ckpt"]
    assert not (tmp_path / "conv-retry" / "pi").exists()
    assert not (tmp_path / f"{CHAT_PREFIX}conv-retry").exists()
    assert (tmp_path / "conv-retry" / "product" / "meta.json").is_file()


@pytest.mark.parametrize(
    ("linked_chat", "task_run_id", "action"),
    [
        (False, None, "取消并暂停"),
        (True, None, "取消并暂停"),
        (False, "background-task", "取消提问"),
    ],
)
async def test_pending_question_blocks_preview_and_both_deletions(
    tmp_path, linked_chat, task_run_id, action
):
    cid = "conv-question"
    manager = _seed_conversation(
        tmp_path, cid, status="running" if task_run_id else "idle"
    )
    deleter = FakeDeleter()
    runtime = ConversationRuntime(
        tmp_path, Mock(), storage_deleter_factory=lambda owner, cluster, ctx: deleter
    )
    ctx = RequestContext(user_id="u1", profile_id=MANAGER_PROFILE, x_cluster="c1")
    store = manager
    target = cid
    if linked_chat:
        target = CHAT_PREFIX + cid
        store = FileProductStore(tmp_path / target)
        store.create(
            ConversationSnapshot(
                conversation_id=target,
                status="idle",
                capabilities=HarnessCapabilities(),
            ),
            user_id="u1",
            profile_id=CHAT_PROFILE,
            harness_id="pi",
        )
    store.append(
        ProductEvent(
            conversation_id=target,
            type="input.requested",
            run_id="question",
            payload={
                "request_id": "q1",
                "task_run_id": task_run_id,
                "questions": [{"id": "sample", "prompt": "请选择数据集"}],
            },
        )
    )
    preview = await runtime.preview_echomind_storage_cleanup(cid, ctx)
    assert action in (preview.blocked or "")
    assert not preview.confirmation
    for delete in (
        runtime.delete_echomind_conversation,
        runtime.start_echomind_storage_cleanup,
    ):
        with pytest.raises(ProductRuntimeError) as caught:
            await delete(cid, ctx)
        assert caught.value.code == "conversation_busy"
        assert caught.value.message == preview.blocked
    assert not manager.is_workspace_archived()
    assert not deleter.calls


async def test_runtime_storage_cleanup_blocks_busy_non_owner_and_is_idempotent(
    tmp_path,
):
    _seed_conversation(tmp_path, "conv-busy", user_id="u1", status="running")
    _seed_conversation(tmp_path, "conv-ok", user_id="u1", status="idle")
    deleter = FakeDeleter()
    runtime = ConversationRuntime(
        tmp_path,
        Mock(),
        storage_deleter_factory=lambda owner, cluster, ctx: deleter,
    )
    ctx_u1 = RequestContext(user_id="u1", profile_id=MANAGER_PROFILE, x_cluster="c1")
    ctx_u2 = RequestContext(user_id="u2", profile_id=MANAGER_PROFILE, x_cluster="c1")

    with pytest.raises(ProductRuntimeError, match="正在执行或排队"):
        await runtime.start_echomind_storage_cleanup("conv-busy", ctx_u1)

    with pytest.raises(PermissionError):
        await runtime.start_echomind_storage_cleanup("conv-ok", ctx_u2)

    # Without persisted cluster, manual deletion must refuse request x_cluster.
    with pytest.raises(ProductRuntimeError, match="持久化集群"):
        await runtime.start_echomind_storage_cleanup("conv-ok", ctx_u1)

    status_resp, completed_flag = await runtime.start_echomind_storage_cleanup(
        "conv-ok",
        ctx_u1,
        persisted_cluster_lookup=lambda: "cn-east-1#pre2",
    )
    assert completed_flag is False
    assert status_resp.status in {"pending", "running"}

    # Wait for background cleanup task to complete.
    task = runtime._storage_cleanup_tasks.get("conv-ok")
    if task is not None:
        await asyncio.wait_for(task, timeout=5)

    final = await runtime.get_echomind_storage_cleanup_status("conv-ok", ctx_u1)
    assert final.status == "completed"
    assert final.deleted_count == 1
    assert final.local_cleaned is True

    # Non-owner still cannot query deletion status.
    with pytest.raises(FileNotFoundError):
        await runtime.get_echomind_storage_cleanup_status("conv-ok", ctx_u2)

    # Repeat DELETE returns already_completed=True (200 OK).
    again, completed_again = await runtime.start_echomind_storage_cleanup(
        "conv-ok", ctx_u1
    )
    assert completed_again is True
    assert again.status == "completed"
    await runtime.close()


def test_scheduled_cleanup_script_dry_run_and_execute(tmp_path):
    from pyromind_agent_server.echomind_projects import ProjectStore
    from pyromind_agent_server.echomind_storage_cleanup import (
        build_storage_deleter,
    )
    from pyromind_runtime.domain.preparation import ProjectIdentity
    from scripts.cleanup_expired_conversations import run_expired_cleanup

    with pytest.raises(ValueError, match="缺少会话所属集群信息"):
        build_storage_deleter(owner_user_id="u1", cluster="")

    now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC)
    old = now - timedelta(days=45)
    recent = now - timedelta(days=5)

    _seed_conversation(tmp_path, "conv-expired", user_id="u1", mtime=old)
    _seed_conversation(tmp_path, "conv-no-cluster", user_id="u1", mtime=old)
    _seed_conversation(tmp_path, "conv-recent", user_id="u1", mtime=recent)
    _seed_conversation(tmp_path, "conv-kept", user_id="u1", mtime=old)
    (tmp_path / "conv-kept" / ".keep").write_text("", encoding="utf-8")
    _seed_conversation(
        tmp_path, "conv-running", user_id="u1", status="running", mtime=old
    )
    # Persist explicit cluster for conv-expired via ProjectStore.
    ProjectStore.for_conversations_dir(tmp_path).bind_identity(
        ProjectIdentity(
            project_id="11111111-1111-4111-8111-111111111111",
            name="Expired Project",
            cluster="cn-east-1#pre2",
        ),
        conversation_id="conv-expired",
        user_id="u1",
    )

    preview = run_expired_cleanup(tmp_path, retention_days=30, execute=False, now=now)
    assert preview["mode"] == "dry_run"
    assert [c["conversation_id"] for c in preview["eligible"]] == ["conv-expired"]
    assert preview["eligible"][0]["cluster"] == "cn-east-1#pre2"
    skip_map = {c["conversation_id"]: c["skip_reason"] for c in preview["skipped"]}
    assert skip_map["conv-no-cluster"] == "missing_cluster"
    assert skip_map["conv-recent"] == "within_retention"
    assert skip_map["conv-kept"] == "explicitly_kept"
    assert skip_map["conv-running"] == "conversation_busy"
    assert (tmp_path / "conv-expired" / "pi" / "session.jsonl").is_file()

    deleter = FakeDeleter()
    executed = run_expired_cleanup(
        tmp_path,
        retention_days=30,
        execute=True,
        now=now,
        deleter_factory=lambda owner, cluster: deleter,
    )
    assert executed["mode"] == "execute"
    assert len(executed["outcomes"]) == 1
    assert executed["outcomes"][0]["status"] == "completed"
    assert not (tmp_path / "conv-expired" / "pi").exists()
    assert (tmp_path / "conv-recent" / "pi" / "session.jsonl").is_file()
    assert (tmp_path / "conv-kept" / "pi" / "session.jsonl").is_file()


def test_similar_id_and_project_id_mid_path_are_retained_as_unverified():
    cid = "conv-similar-id"
    snapshot = ConversationSnapshot(
        conversation_id=cid,
        status="idle",
        capabilities=HarnessCapabilities(),
        external_tasks=(
            ExternalTaskState(
                task_id="123",
                kind="workflow_run",
                status="succeeded",
                output_dir="/workspace/evaluations/runs/91234",
                submitted_at="2026-12-14T00:00:00Z",
                updated_at="2026-12-14T00:00:00Z",
                correlation=TaskCorrelation(
                    conversation_id=cid,
                    task_kind="workflow_run",
                    execution=ProjectTaskReference(
                        project_id="p1", plan_sequence=1, task_id="t1", attempt=1
                    ),
                ),
            ),
            ExternalTaskState(
                task_id="456",
                kind="workflow_run",
                status="succeeded",
                output_dir="/workspace/runs/p1/shared",
                submitted_at="2026-12-14T00:00:00Z",
                updated_at="2026-12-14T00:00:00Z",
                correlation=TaskCorrelation(
                    conversation_id=cid,
                    task_kind="workflow_run",
                    execution=ProjectTaskReference(
                        project_id="p1", plan_sequence=1, task_id="t2", attempt=1
                    ),
                ),
            ),
        ),
        experiment_executions=(
            ExperimentExecutionView(
                run_id="p1:t1:1",
                project_id="p1",
                plan_sequence=1,
                stage_id="eval",
                task_id="t1",
                task_name="Eval",
                role_id="main",
                state="succeeded",
                report_state="not_started",
                platform_task_id="123",
                execution_outputs={"out": "/evaluations/runs/91234/result.json"},
            ),
            ExperimentExecutionView(
                run_id="p1:t2:1",
                project_id="p1",
                plan_sequence=1,
                stage_id="train",
                task_id="t2",
                task_name="Train",
                role_id="main",
                state="succeeded",
                report_state="not_started",
                platform_task_id="456",
                execution_outputs={"out": "/runs/p1/shared/out.bin"},
            ),
        ),
    )
    inventory = ConversationStorageInventory(
        workspace=f"/.pyromind-agent/{cid}",
        registered_in_workspace=(),
        registered_outside_workspace=(
            "/evaluations/runs/91234/result.json",
            "/runs/p1/shared/out.bin",
        ),
        plan_input_paths=(),
        referenced_by_other_plans=(),
    )
    items, _ = build_storage_cleanup_items(snapshot, inventory)
    by_path = {(item.path, item.action): item for item in items}
    assert (
        by_path[("/evaluations/runs/91234/result.json", "retain")].status
        == "unverified"
    )
    assert by_path[("/runs/p1/shared/out.bin", "retain")].status == "unverified"
    assert ("/evaluations/runs/91234/result.json", "delete") not in by_path
    assert ("/runs/p1/shared/out.bin", "delete") not in by_path


def test_retry_stops_on_cluster_mismatch_and_rejects_incomplete_cluster(tmp_path):
    from pyromind_agent_server.echomind_projects import ProjectStore
    from pyromind_agent_server.echomind_storage_cleanup import (
        build_storage_deleter,
    )
    from pyromind_runtime.domain.preparation import ProjectIdentity
    from scripts.cleanup_expired_conversations import run_expired_cleanup

    with pytest.raises(ValueError, match="缺少有效集群名"):
        build_storage_deleter(owner_user_id="u1", cluster="#pre2")

    now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC)
    old = now - timedelta(days=45)
    _seed_conversation(tmp_path, "conv-cluster-drift", user_id="u1", mtime=old)
    ProjectStore.for_conversations_dir(tmp_path).bind_identity(
        ProjectIdentity(
            project_id="22222222-2222-4222-8222-222222222222",
            name="Drifted Project",
            cluster="us-west-1#prod",
        ),
        conversation_id="conv-cluster-drift",
        user_id="u1",
    )
    ledger = SQLiteStorageCleanupStore(tmp_path / ".storage-cleanup.sqlite3")
    inv = ConversationStorageInventory(
        workspace="/.pyromind-agent/conv-cluster-drift",
        registered_in_workspace=(),
        registered_outside_workspace=(),
        plan_input_paths=(),
        referenced_by_other_plans=(),
    )
    items, _ = build_storage_cleanup_items(
        ConversationSnapshot(
            conversation_id="conv-cluster-drift",
            status="idle",
            capabilities=HarnessCapabilities(),
        ),
        inv,
    )
    ledger.create_or_resume(
        conversation_id="conv-cluster-drift",
        owner_user_id="u1",
        profile_id=MANAGER_PROFILE,
        cluster="cn-east-1#pre2",
        items=items,
        initial_status="pending",
    )
    ledger.mark_failed("conv-cluster-drift", "previous transient error")

    deleter = FakeDeleter()
    result = run_expired_cleanup(
        tmp_path,
        retention_days=30,
        execute=True,
        now=now,
        deleter_factory=lambda owner, cluster: deleter,
        cleanup_store=ledger,
    )
    assert len(result["outcomes"]) == 1
    assert result["outcomes"][0]["status"] == "failed"
    assert "集群冲突" in result["outcomes"][0]["error"]
    assert deleter.calls == []


@pytest.mark.parametrize(
    "outcome",
    [
        "success",
        "denied",
        "denied_html",
        "expired_403",
        "partial",
        "expired",
        "failed",
        "timeout_removed",
        "timeout_present",
        "incomplete_listing",
        "recheck_failed",
        "unconfirmed",
        "accepted",
        "malformed",
    ],
)
def test_owner_cookie_portal_cleanup(outcome, monkeypatch, caplog):
    import httpx

    from pyromind_agent_server import echomind_storage_cleanup as cleanup
    from pyromind_runtime.domain.context import RequestContext

    paths = {
        "/workspace": "Folder",
        "/.pyromind-agent": "Folder",
        "/.pyromind-agent/c": "Folder",
        "/.pyromind-agent/c/input": "Folder",
        "/.pyromind-agent/c/input/shared.jsonl": "File",
        "/.pyromind-agent/c/out": "Folder",
    }
    calls = []
    checks = []

    def post(self, url, *, headers, json, timeout):
        assert headers["cookie"] == "test-cookie"
        assert "authorization" not in {k.lower() for k in headers}
        path = json["path"]
        data = {}
        if url.endswith("/file_list"):
            if calls:
                checks.append(path)
                if outcome == "recheck_failed":
                    return httpx.Response(
                        502,
                        json={"detail": "gateway busy"},
                        request=httpx.Request("POST", url),
                    )
            data = {
                "list": [
                    {
                        "path": k if path == "/" else k.lstrip("/"),
                        "type": v,
                        "name": Path(k).name,
                    }
                    for k, v in paths.items()
                    if str(Path(k).parent) == path
                ],
                "has_more": bool(calls) and outcome == "incomplete_listing",
            }
        else:
            assert url.endswith("/delete")
            assert json == {"path": "/.pyromind-agent/c/out", "type": "Folder"}
            calls.append(path)
            if outcome in ("success", "timeout_removed", "incomplete_listing"):
                paths.pop(path)
            if outcome in (
                "timeout_removed",
                "timeout_present",
                "incomplete_listing",
                "recheck_failed",
            ):
                raise httpx.ReadTimeout("no reply test-cookie token=hidden-token")
            if outcome == "expired":
                return httpx.Response(
                    200,
                    json={"success": False, "data": {"isLoggedIn": False}},
                    request=httpx.Request("POST", url),
                )
            elif outcome == "expired_403":
                return httpx.Response(
                    403, json={"isLoggedIn": False}, request=httpx.Request("POST", url)
                )
            elif outcome == "denied_html":
                return httpx.Response(
                    403,
                    text="<body>private-content</body>",
                    request=httpx.Request("POST", url),
                )
            elif outcome == "partial":
                data = {
                    "failed_files": [{"path": "hidden-file", "reason": "file locked"}]
                }
            elif outcome == "failed":
                data = False
            elif outcome == "unconfirmed":
                return httpx.Response(200, json={}, request=httpx.Request("POST", url))
            elif outcome == "accepted":
                return httpx.Response(
                    202, json={"success": True}, request=httpx.Request("POST", url)
                )
            elif outcome == "malformed":
                return httpx.Response(200, text="?", request=httpx.Request("POST", url))
        return httpx.Response(
            403 if outcome == "denied" and url.endswith("/delete") else 200,
            json={"success": True, "data": data},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(cleanup.httpx.Client, "post", post)
    factory = cleanup.build_storage_deleter
    for request in (
        None,
        RequestContext(user_id="another", cookie="test-cookie"),
        RequestContext(user_id="u"),
    ):
        with pytest.raises(RuntimeError):
            factory(owner_user_id="u", cluster="cn-east-1#pre2", request=request)
    storage = factory(
        owner_user_id="u",
        cluster="cn-east-1#pre2",
        request=RequestContext(user_id="u", cookie="test-cookie"),
    )

    assert (
        storage.delete_path(
            "/.pyromind-agent/c",
            protected_prefixes=("/.pyromind-agent/c/input/shared.jsonl",),
        )
        == "retained"
    )
    assert not calls

    def delete():
        return storage.delete_path("/.pyromind-agent/c/out")

    with storage.cleanup_session():
        if outcome in ("success", "timeout_removed"):
            delete()
        else:
            with pytest.raises(cleanup.StorageCleanupError) as failure:
                delete()
            message = str(failure.value)
            assert "删除目录" in message
            assert "test-cookie" not in message and "hidden-token" not in message
            if outcome in ("timeout_present", "incomplete_listing", "recheck_failed"):
                assert "未收到 HTTP 响应" in message
                assert "ReadTimeout" in message and "no reply" in message
            if outcome == "recheck_failed":
                assert (
                    "复查失败" in message
                    and "HTTP 502" in message
                    and "gateway busy" in message
                )
            if outcome == "incomplete_listing":
                assert (
                    "复查失败" in message
                    and "HTTP 200" in message
                    and "目录清单不完整" in message
                )
            if outcome in ("denied", "denied_html"):
                assert "HTTP 403" in message and "权限不足" in message
                assert "管理员" in message and "重新登录" not in message
                assert "private-content" not in message
            if outcome in ("expired", "expired_403"):
                assert "重新登录" in message and "权限不足" not in message
            if outcome == "partial":
                assert "file locked" in message and "hidden-file" not in message
            if outcome == "malformed":
                assert "HTTP 200" in message and "JSONDecodeError" in message
            if outcome == "accepted":
                assert "HTTP 202" in message
    if outcome.startswith("timeout"):
        assert "error=ReadTimeout" in caplog.text
        assert "test-cookie" not in caplog.text
        assert "hidden-token" not in caplog.text
    assert calls == ["/.pyromind-agent/c/out"]
    if outcome in (
        "success",
        "denied",
        "denied_html",
        "partial",
        "expired",
        "expired_403",
        "failed",
    ):
        assert checks == []
    else:
        assert checks == ["/.pyromind-agent/c"]
    if outcome == "success":
        with storage.cleanup_session():
            delete()
        assert calls == ["/.pyromind-agent/c/out"]
    assert "/.pyromind-agent/c/input/shared.jsonl" in paths
    assert "/workspace" in paths


def test_cleanup_retry_distinguishes_missing_cookie_from_wrong_cluster():
    from pyromind_agent_server.echomind_storage_cleanup import (
        StorageCleanupError,
        build_storage_deleter,
    )

    with pytest.raises(StorageCleanupError, match="重新登录"):
        build_storage_deleter(
            owner_user_id="u",
            cluster="cn-east-1#pre2",
            request=RequestContext(user_id="u"),
        )
    with pytest.raises(StorageCleanupError, match="权限不足") as denied:
        build_storage_deleter(
            owner_user_id="u",
            cluster="cn-east-1#pre2",
            request=RequestContext(
                user_id="other", cookie="private-cookie", x_cluster="cn-east-1"
            ),
        )
    assert "pre2" not in str(denied.value)
    with pytest.raises(StorageCleanupError, match="切换.*cn-east-1#pre2") as failure:
        build_storage_deleter(
            owner_user_id="u",
            cluster="cn-east-1#pre2",
            request=RequestContext(
                user_id="u", cookie="private-cookie", x_cluster="cn-east-1"
            ),
        )
    assert "private-cookie" not in str(failure.value)


@pytest.mark.parametrize("status", [200, 401, 403, 404, 503])
def test_storage_failure_is_redacted_before_logging_and_persistence(
    tmp_path, monkeypatch, caplog, status
):
    import httpx

    from pyromind_agent_server.echomind_storage_cleanup import PlatformStorageDeleter
    from pyromind_runtime.application.conversation_storage_cleanup import (
        StorageCleanupItem,
    )

    def post(self, url, **kwargs):
        assert url.endswith("/file_list")
        return httpx.Response(
            status,
            request=httpx.Request("POST", url),
            json={
                "success": False,
                "error_code": "OBJECT_FORBIDDEN",
                "data": {
                    "error": {
                        "message": (
                            "AccessDenied for hidden-session at "
                            "https://files.example/a?token=x&sig=hidden-signature "
                            "password=hidden-password "
                            "Authorization: Bearer hidden-bearer"
                        )
                    }
                },
                "debug": "hidden-debug",
            },
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    storage = PlatformStorageDeleter("cn-east-1", "sid=hidden-session; foo=bar")
    store = SQLiteStorageCleanupStore(tmp_path / "cleanup.sqlite3")
    store.create_or_resume(
        conversation_id="c",
        owner_user_id="owner",
        profile_id=MANAGER_PROFILE,
        cluster="cn-east-1",
        items=(
            StorageCleanupItem(
                path="/.pyromind-agent/c",
                kind="workspace",
                action="delete",
                status="pending",
            ),
        ),
    )
    local = Mock()
    execute_storage_cleanup_job(store, "c", storage, local_cleaner=local)
    local.assert_not_called()
    saved = store.get("c")
    assert saved is not None and saved.status == "failed"
    for message in (saved.items[0].error, saved.to_public().error, caplog.text):
        assert message is not None
        assert "查询目录" in message and f"HTTP {status}" in message
        assert "OBJECT_FORBIDDEN" in message
        assert "AccessDenied" in message and "hidden-" not in message
        if status == 401:
            assert "重新登录" in message and "权限不足" not in message
        elif status == 403:
            assert "权限不足" in message and "重新登录" not in message
        elif status == 404:
            assert "集群不匹配" not in message and "重新登录" not in message


def test_cleanup_reuses_only_verified_ancestors_and_one_client(
    tmp_path, monkeypatch, caplog
):
    import httpx

    from pyromind_agent_server import echomind_storage_cleanup as cleanup
    from pyromind_runtime.application.conversation_storage_cleanup import (
        StorageCleanupItem,
    )

    root = "/.pyromind-agent"
    conversation, projects = root + "/c", root + "/projects"
    project = projects + "/p"
    rows = {"/": [root], root: [conversation, projects], projects: [project]}
    calls, clients = [], []

    def post(self, url, *, json, **kwargs):
        operation, path = url.rsplit("/", 1)[1], json["path"]
        clients.append(self)
        calls.append((operation, path))
        data = {}
        if operation == "file_list":
            data["list"] = [{"type": "Folder", "path": p} for p in rows[path]]
        return httpx.Response(
            200,
            json={"success": True, "data": data},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    caplog.set_level("INFO", logger=cleanup.__name__)
    store = SQLiteStorageCleanupStore(tmp_path / "jobs.sqlite3")
    storage = cleanup.PlatformStorageDeleter("cn-east-1", "test-cookie")
    store.create_or_resume(
        conversation_id="c",
        owner_user_id="u",
        profile_id=MANAGER_PROFILE,
        cluster="cn-east-1",
        items=(
            StorageCleanupItem(
                path=conversation, kind="workspace", action="delete", status="pending"
            ),
            StorageCleanupItem(
                path=project,
                kind="registered_outside_workspace",
                action="delete",
                status="pending",
            ),
        ),
    )
    assert execute_storage_cleanup_job(store, "c", storage).status == "completed"
    assert calls == [
        ("file_list", "/"),
        ("file_list", root),
        ("delete", conversation),
        ("file_list", projects),
        ("delete", project),
    ]
    assert len(set(clients)) == 1 and clients[0].is_closed
    logs = [r.message for r in caplog.records if r.name == cleanup.__name__]
    assert len(logs) == len(calls)
    for msg, (op, path) in zip(logs, calls, strict=True):
        assert f"operation={op} path={path!r} elapsed_ms=" in msg
        assert "status=200 error=None" in msg and "test-cookie" not in msg

    calls.clear()
    rows["/"] = []
    with storage.cleanup_session():
        storage.delete_path(project)
    assert calls == [("file_list", "/")]
    assert clients[-1] is not clients[0] and clients[-1].is_closed


def test_cached_sibling_is_rechecked_before_delete(monkeypatch):
    from pyromind_agent_server.echomind_storage_cleanup import PlatformStorageDeleter

    storage = PlatformStorageDeleter("cn-east-1", "test-cookie")
    folders = {"/": {"/a": "Folder"}, "/a": {"/a/b": "Folder", "/a/c": "Folder"}}
    deleted = []

    def post(operation, *, path, **kwargs):
        if operation == "delete":
            deleted.append(path)
            folders["/a"]["/a/c"] = "File"
            return {}
        return 200, {"list": [{"path": p, "type": t} for p, t in folders[path].items()]}

    monkeypatch.setattr(storage, "_post", post)
    with storage.cleanup_session():
        storage.delete_path("/a/b")
        assert storage.delete_path("/a/c") == "retained"
    assert deleted == ["/a/b"]


@pytest.mark.parametrize("relative", [True, False])
def test_storage_root_entries_are_literal_and_never_deletion_targets(
    monkeypatch, relative
):
    from pyromind_agent_server.echomind_storage_cleanup import PlatformStorageDeleter

    storage = PlatformStorageDeleter("cn-east-1", "test-cookie")
    archive = "/.pyromind-agent/projects/p"
    rows = {
        "/": ["/workspace/", "/.pyromind-agent", "/models"],
        "/.pyromind-agent": ["/.pyromind-agent/projects"],
        "/.pyromind-agent/projects": [archive],
    }
    deleted = []

    def post(operation, *, path, **kwargs):
        if operation == "file_list":
            return 200, {
                "list": [
                    {
                        "path": p.lstrip("/") if relative and path != "/" else p,
                        "type": "Folder",
                    }
                    for p in rows[path]
                ]
            }
        assert operation == "delete"
        deleted.append(path)
        rows["/.pyromind-agent/projects"].remove(path)
        return {}

    monkeypatch.setattr(storage, "_post", post)
    for path in (
        "/",
        "/workspace",
        "/.pyromind-agent",
        "/models/echomind/p",
        "/datasets/echomind",
        "/workspace/datasets/echomind/p/v1/model.safetensors",
    ):
        with pytest.raises(ValueError):
            storage.delete_path(path)
    storage.delete_path(archive)
    storage.delete_path(archive)
    assert deleted == [archive]


@pytest.mark.parametrize(
    "listing",
    [
        ["another/c"],
        ["c"],
        [".pyromind-agent/../c"],
        [".pyromind-agent//c"],
        [".pyromind-agent/c", "/.pyromind-agent/c"],
        [".pyromind-agent/c/data"],
    ],
)
def test_nested_listing_must_have_unique_direct_children(monkeypatch, listing):
    from pyromind_agent_server.echomind_storage_cleanup import PlatformStorageDeleter

    storage = PlatformStorageDeleter("cn-east-1", "test-cookie")

    def post(operation, *, path, **kwargs):
        assert operation == "file_list"
        paths = ["/.pyromind-agent"] if path == "/" else listing
        return 200, {"list": [{"path": p, "type": "Folder"} for p in paths]}

    monkeypatch.setattr(storage, "_post", post)
    with pytest.raises(ValueError):
        storage.delete_path("/.pyromind-agent/c")


@pytest.mark.parametrize("bad", ["/other/path", "/../escape", "/..", "/", "relative"])
def test_invalid_listing_cannot_authorize_deletion(bad, monkeypatch):
    from pyromind_agent_server.echomind_storage_cleanup import PlatformStorageDeleter

    storage = PlatformStorageDeleter("cn-east-1", "test-cookie")

    def post(operation, *, path, **kwargs):
        assert operation == "file_list"
        return 200, {"list": [{"path": bad, "type": "Folder"}]}

    monkeypatch.setattr(storage, "_post", post)
    with pytest.raises(ValueError):
        storage.delete_path("/.pyromind-agent/c")


@pytest.mark.parametrize("root", ["/.pyromind-agent/c", "/.pyromind-agent/projects/p"])
@pytest.mark.parametrize("kind", ["Folder", "File"])
def test_confirmed_delete_finishes_without_relisting(root, kind, monkeypatch, tmp_path):
    from pyromind_agent_server.echomind_storage_cleanup import PlatformStorageDeleter
    from pyromind_runtime.application.conversation_storage_cleanup import (
        StorageCleanupItem,
    )

    storage = PlatformStorageDeleter("cn-east-1", "test-cookie")
    tree = {str(p): "Folder" for p in Path(root).parents if str(p) != "/"}
    tree[root] = kind
    removed = []
    listed = []

    def post(operation, *, path, **kwargs):
        if operation == "file_list":
            listed.append(path)
            rows = [
                {"type": t, "path": p if path == "/" else p.lstrip("/")}
                for p, t in tree.items()
                if str(Path(p).parent) == path
            ]
            return 200, {"list": rows}
        assert operation == "delete" and path == root
        removed.append(path)
        # The portal can still display a folder after confirming deletion.
        return {}

    monkeypatch.setattr(storage, "_post", post)
    store = SQLiteStorageCleanupStore(tmp_path / "cleanup.sqlite3")

    def submit():
        return store.create_or_resume(
            conversation_id="c",
            owner_user_id="owner",
            profile_id=MANAGER_PROFILE,
            cluster="cn-east-1",
            items=(
                StorageCleanupItem(
                    path=root, kind="workspace", action="delete", status="pending"
                ),
            ),
        )

    submit()
    local = Mock()
    result = execute_storage_cleanup_job(store, "c", storage, local_cleaner=local)
    assert removed == ([root] if kind == "Folder" else [])
    assert listed == [str(p) for p in reversed(Path(root).parents)]
    assert result.status == "completed"
    assert result.to_public().deleted_count == int(kind == "Folder")
    assert result.to_public().retained_count == int(kind == "File")
    assert result.to_public().cleared_count == 0
    assert not submit()[1]
    local.assert_called_once()


def test_cleanup_never_follows_links_or_ignores_local_errors(tmp_path, monkeypatch):
    shared = tmp_path / "retained"
    shared.mkdir()
    marker = shared / "untouched"
    marker.write_text("test")
    conversation = tmp_path / "test"
    conversation.mkdir()
    (conversation / "product").symlink_to(shared, target_is_directory=True)
    with pytest.raises(ValueError, match="归属"):
        cleanup_local_conversation_files(tmp_path, "test")
    assert marker.read_text() == "test"
    (conversation / "product").unlink()
    (conversation / "pi").mkdir()
    monkeypatch.setattr("shutil.rmtree", Mock(side_effect=PermissionError("denied")))
    with pytest.raises(PermissionError):
        cleanup_local_conversation_files(tmp_path, "test")


def test_cluster_conflict_cannot_select_storage(tmp_path):
    snapshot = _seed_conversation(tmp_path, "test").load_snapshot()
    assert not resolve_persisted_conversation_cluster(
        snapshot,
        preparation_cluster="cn-east-1",
        project_store_cluster="cn-east-1#pre2",
    )
