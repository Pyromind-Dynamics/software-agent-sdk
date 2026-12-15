#!/usr/bin/env python3
"""Scheduled retention cleanup CLI for expired EchoMind conversations.

Defaults to read-only dry-run preview. Pass ``--execute`` to run the exact same
SQLite-backed Storage + local cleanup pipeline used by manual deletion.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pyromind_agent_server.api.router import _guard_project_deletion
from pyromind_agent_server.config import get_default_config
from pyromind_agent_server.echomind_graph_runs import GraphRunStore
from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_runtime_access import build_runtime_credential_store
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore
from pyromind_agent_server.echomind_storage import ProjectLeaseTimeout
from pyromind_agent_server.echomind_storage_cleanup import build_storage_deleter
from pyromind_agent_server.plan_database import build_experiment_plan_store
from pyromind_runtime.application.conversation_storage_cleanup import (
    SQLiteStorageCleanupStore,
    StorageDeleter,
    build_storage_cleanup_items,
    cleanup_local_conversation_files,
    execute_storage_cleanup_job,
    resolve_persisted_conversation_cluster,
)
from pyromind_runtime.application.conversation_storage_inventory import (
    conversation_storage_inventory,
)
from pyromind_runtime.domain.echomind_chat import CHAT_PREFIX, MANAGER_PROFILE
from pyromind_runtime.infrastructure.file_product_store import (
    FileProductStore,
    ProductStoreError,
)


@dataclass(frozen=True)
class CleanupCandidate:
    conversation_id: str
    owner_user_id: str
    cluster: str
    last_activity_at: str
    eligible: bool
    skip_reason: str | None = None
    delete_item_count: int = 0
    retain_item_count: int = 0


def _parse_iso(value: datetime | str | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except ValueError:
        return None


def _last_activity_at(store: FileProductStore) -> datetime:
    candidates: list[datetime] = []
    try:
        snapshot = store.load_snapshot()
        for raw in (snapshot.updated_at, snapshot.created_at):
            parsed = _parse_iso(raw)
            if parsed is not None:
                candidates.append(parsed)
    except (FileNotFoundError, ProductStoreError, ValueError):
        pass
    for path in (store.events_path, store.commands_path, store.metadata_path):
        if path.is_file():
            candidates.append(datetime.fromtimestamp(path.stat().st_mtime, tz=UTC))
    if not candidates:
        return datetime.fromtimestamp(store.conversation_dir.stat().st_mtime, tz=UTC)
    return max(candidates)


def _load_keep_ids(keep_ids: list[str] | None, keep_file: Path | None) -> set[str]:
    result = {item.strip() for item in (keep_ids or []) if item.strip()}
    if keep_file is not None and keep_file.is_file():
        for line in keep_file.read_text(encoding="utf-8").splitlines():
            cleaned = line.strip()
            if cleaned and not cleaned.startswith("#"):
                result.add(cleaned)
    return result


def _resolve_persisted_cluster(
    conversations_dir: Path,
    conversation_id: str,
    owner_user_id: str,
    snapshot: Any,
    preparation_store: Any,
    owner: Any,
) -> str:
    project_store_cluster: str | None = None
    project_store = ProjectStore.for_conversations_dir(conversations_dir)
    for item in project_store.list(owner_user_id=owner_user_id):
        if item.conversation_id == conversation_id and item.cluster:
            project_store_cluster = str(item.cluster).strip()
            break
    prep_cluster: str | None = None
    if preparation_store is not None:
        try:
            proj = preparation_store.project(owner)
        except Exception:
            proj = None
        if proj is not None and getattr(proj, "cluster", None):
            prep_cluster = str(proj.cluster).strip()
    return resolve_persisted_conversation_cluster(
        snapshot,
        preparation_cluster=prep_cluster,
        project_store_cluster=project_store_cluster,
    )


def _project_skip_reason(
    conversations_dir: Path, conversation_id: str, owner_user_id: str
) -> str | None:
    project_store = ProjectStore.for_conversations_dir(conversations_dir)
    graph_runs = GraphRunStore(project_store.root)
    stage_runs = ProjectRunStore(project_store.root)
    for item in project_store.list(owner_user_id=owner_user_id):
        if item.conversation_id != conversation_id:
            continue
        project = project_store.load(item.project_id, owner_user_id=owner_user_id)
        if project.project.lifecycle == "frozen":
            return "published_project"
        if graph_runs.active(item.project_id) or any(
            run.status in {"pending", "running", "waiting_external"}
            for run in stage_runs.list(item.project_id)
        ):
            return "project_running"
    return None


def _conversation_busy_reason(
    conversations_dir: Path, store: FileProductStore, conversation_id: str
) -> str | None:
    chat = FileProductStore(conversations_dir / (CHAT_PREFIX + conversation_id))
    sessions = (store, chat) if chat.metadata_path.is_file() else (store,)
    for session in sessions:
        snapshot = session.load_snapshot()
        if (
            snapshot.active_run_id
            or snapshot.status in {"running", "waiting_for_external_task"}
            or snapshot.experiment_queue
            or any(
                task.status in {"pending", "running", "waiting"}
                for task in snapshot.external_tasks
            )
            or any(job.status == "queued" for job in snapshot.stage_analyses)
        ):
            return "conversation_busy"
    return None


def scan_expired_conversations(
    conversations_dir: Path,
    *,
    retention_days: int = 30,
    now: datetime | None = None,
    keep_ids: set[str] | None = None,
    cleanup_store: SQLiteStorageCleanupStore | None = None,
    preparation_store: Any = None,
) -> list[CleanupCandidate]:
    """Scan conversations and classify eligible vs skipped expired candidates."""
    current_time = now or datetime.now(UTC)
    cutoff = current_time - timedelta(days=retention_days)
    kept = keep_ids or set()
    ledger = cleanup_store or SQLiteStorageCleanupStore(
        conversations_dir / ".storage-cleanup.sqlite3"
    )
    results: list[CleanupCandidate] = []
    if not conversations_dir.is_dir():
        return results

    for entry in sorted(conversations_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if entry.name.startswith(CHAT_PREFIX):
            continue
        conversation_id = entry.name
        store = FileProductStore(conversations_dir / conversation_id)
        if not store.metadata_path.is_file():
            continue
        try:
            owner = store.plan_owner()
        except (FileNotFoundError, ProductStoreError, ValueError):
            continue
        if owner.profile_id != MANAGER_PROFILE:
            continue

        last_active = _last_activity_at(store)
        last_active_iso = last_active.isoformat().replace("+00:00", "Z")
        existing = ledger.get(conversation_id)
        if existing is not None and existing.status == "completed":
            results.append(
                CleanupCandidate(
                    conversation_id=conversation_id,
                    owner_user_id=owner.user_id,
                    cluster=existing.cluster,
                    last_activity_at=last_active_iso,
                    eligible=False,
                    skip_reason="already_cleaned",
                )
            )
            continue

        if conversation_id in kept or (entry / ".keep").exists():
            results.append(
                CleanupCandidate(
                    conversation_id=conversation_id,
                    owner_user_id=owner.user_id,
                    cluster="",
                    last_activity_at=last_active_iso,
                    eligible=False,
                    skip_reason="explicitly_kept",
                )
            )
            continue

        if last_active > cutoff:
            results.append(
                CleanupCandidate(
                    conversation_id=conversation_id,
                    owner_user_id=owner.user_id,
                    cluster="",
                    last_activity_at=last_active_iso,
                    eligible=False,
                    skip_reason="within_retention",
                )
            )
            continue

        busy_reason = _conversation_busy_reason(
            conversations_dir, store, conversation_id
        )
        if busy_reason is not None:
            results.append(
                CleanupCandidate(
                    conversation_id=conversation_id,
                    owner_user_id=owner.user_id,
                    cluster="",
                    last_activity_at=last_active_iso,
                    eligible=False,
                    skip_reason=busy_reason,
                )
            )
            continue

        proj_reason = _project_skip_reason(
            conversations_dir, conversation_id, owner.user_id
        )
        if proj_reason is not None:
            results.append(
                CleanupCandidate(
                    conversation_id=conversation_id,
                    owner_user_id=owner.user_id,
                    cluster="",
                    last_activity_at=last_active_iso,
                    eligible=False,
                    skip_reason=proj_reason,
                )
            )
            continue

        snapshot = store.load_snapshot()
        plan, other_plans = (
            preparation_store.storage_reference_plans(owner)
            if preparation_store is not None
            else (None, ())
        )
        if plan is None and snapshot.project:
            plan = snapshot.project.plan
        if plan is None and snapshot.preparation:
            plan = snapshot.preparation.plan
        cluster = _resolve_persisted_cluster(
            conversations_dir,
            conversation_id,
            owner.user_id,
            snapshot,
            preparation_store,
            owner,
        )
        if not cluster:
            results.append(
                CleanupCandidate(
                    conversation_id=conversation_id,
                    owner_user_id=owner.user_id,
                    cluster="",
                    last_activity_at=last_active_iso,
                    eligible=False,
                    skip_reason="missing_cluster",
                )
            )
            continue
        inventory = conversation_storage_inventory(snapshot, plan, other_plans)
        items, _ = build_storage_cleanup_items(snapshot, inventory)
        results.append(
            CleanupCandidate(
                conversation_id=conversation_id,
                owner_user_id=owner.user_id,
                cluster=cluster,
                last_activity_at=last_active_iso,
                eligible=True,
                delete_item_count=sum(1 for item in items if item.action == "delete"),
                retain_item_count=sum(1 for item in items if item.action == "retain"),
            )
        )
    return results


def run_expired_cleanup(
    conversations_dir: Path,
    *,
    retention_days: int = 30,
    execute: bool = False,
    now: datetime | None = None,
    keep_ids: set[str] | None = None,
    deleter_factory=None,
    cleanup_store: SQLiteStorageCleanupStore | None = None,
    preparation_store: Any = None,
) -> dict[str, Any]:
    """Preview or execute retention cleanup for expired EchoMind conversations."""
    ledger = cleanup_store or SQLiteStorageCleanupStore(
        conversations_dir / ".storage-cleanup.sqlite3"
    )
    candidates = scan_expired_conversations(
        conversations_dir,
        retention_days=retention_days,
        now=now,
        keep_ids=keep_ids,
        cleanup_store=ledger,
        preparation_store=preparation_store,
    )
    eligible = [item for item in candidates if item.eligible]
    skipped = [item for item in candidates if not item.eligible]
    outcomes: list[dict[str, Any]] = []

    if execute:
        if deleter_factory is None:
            projects_root = conversations_dir.parent / "projects"
            credential_store = build_runtime_credential_store(
                projects_root, get_default_config()
            )

            def _default_factory(owner_user_id: str, cluster: str) -> StorageDeleter:
                return build_storage_deleter(
                    owner_user_id=owner_user_id,
                    cluster=cluster,
                    request=None,
                    credential_store=credential_store,
                )

            deleter_factory = _default_factory

        for candidate in eligible:
            cid = candidate.conversation_id
            store = FileProductStore(conversations_dir / cid)
            owner = store.plan_owner()
            # Re-verify busy & project status under the exact same ProjectLease
            # admission guard used by manual deletion, and persist the SQLite
            # record BEFORE archiving so no conversation can be orphaned.
            busy_now = _conversation_busy_reason(conversations_dir, store, cid)
            if busy_now is not None:
                outcomes.append(
                    {
                        "conversation_id": cid,
                        "status": "skipped",
                        "error": f"跳过：{busy_now}",
                    }
                )
                continue
            snapshot = store.load_snapshot()
            plan, other_plans = (
                preparation_store.storage_reference_plans(owner)
                if preparation_store is not None
                else (None, ())
            )
            if plan is None and snapshot.project:
                plan = snapshot.project.plan
            if plan is None and snapshot.preparation:
                plan = snapshot.preparation.plan
            inventory = conversation_storage_inventory(snapshot, plan, other_plans)
            items, protected_in_workspace = build_storage_cleanup_items(
                snapshot, inventory
            )
            existing_before = ledger.get(cid)
            if existing_before is not None and existing_before.status in {
                "running",
                "completed",
            }:
                outcomes.append(existing_before.to_public().model_dump(mode="json"))
                continue
            created_fresh = existing_before is None
            try:
                job_record, _ = ledger.create_or_resume(
                    conversation_id=cid,
                    owner_user_id=owner.user_id,
                    profile_id=MANAGER_PROFILE,
                    cluster=candidate.cluster,
                    items=items,
                    protected_paths=protected_in_workspace,
                    initial_status="admitting",
                )
            except ValueError as exc:
                outcomes.append(
                    {
                        "conversation_id": cid,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
                continue
            try:
                with _guard_project_deletion(conversations_dir, cid, owner.user_id):
                    if not store.is_workspace_archived():
                        expected_command_bytes = store.commands_path.stat().st_size
                        archived = store.archive_workspace(
                            owner.user_id,
                            MANAGER_PROFILE,
                            expected_sequence=snapshot.through_seq,
                            expected_command_bytes=expected_command_bytes,
                        )
                        if not archived:
                            if created_fresh:
                                ledger.rollback_unstarted(cid)
                            outcomes.append(
                                {
                                    "conversation_id": cid,
                                    "status": "skipped",
                                    "error": "会话状态在归档前发生变化，已跳过。",
                                }
                            )
                            continue
            except (ProjectLeaseTimeout, Exception) as exc:
                if created_fresh:
                    ledger.rollback_unstarted(cid)
                outcomes.append(
                    {
                        "conversation_id": cid,
                        "status": "skipped",
                        "error": f"准入校验未通过，已跳过：{exc}",
                    }
                )
                continue
            if created_fresh:
                ledger.confirm_admitted(cid)
            deleter = deleter_factory(owner.user_id, job_record.cluster)
            final = execute_storage_cleanup_job(
                ledger,
                cid,
                deleter,
                local_cleaner=lambda _cid=cid: cleanup_local_conversation_files(
                    conversations_dir, _cid, chat_prefix=CHAT_PREFIX
                ),
            )
            outcomes.append(final.to_public().model_dump(mode="json"))

    return {
        "mode": "execute" if execute else "dry_run",
        "retention_days": retention_days,
        "eligible_count": len(eligible),
        "skipped_count": len(skipped),
        "eligible": [item.__dict__ for item in eligible],
        "skipped": [item.__dict__ for item in skipped],
        "outcomes": outcomes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Preview or execute scheduled Storage cleanup for expired "
            "EchoMind conversations."
        )
    )
    parser.add_argument(
        "--conversations-dir",
        type=Path,
        default=Path(
            os.getenv("PYROMIND_CONVERSATIONS_DIR", "workspace/conversations")
        ),
        help="Path to EchoMind conversations directory.",
    )
    parser.add_argument(
        "--retention-days",
        type=int,
        default=int(os.getenv("ECHOMIND_CLEANUP_RETENTION_DAYS", "30")),
        help="Minimum days since last_activity_at before a conversation expires.",
    )
    parser.add_argument(
        "--keep-conversation-id",
        action="append",
        default=[],
        help="Conversation ID to explicitly retain (repeatable).",
    )
    parser.add_argument(
        "--keep-file",
        type=Path,
        default=None,
        help="Optional newline-separated file of conversation IDs to retain.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually run cleanup (default is read-only dry-run preview).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output machine-readable JSON.",
    )
    args = parser.parse_args(argv)
    if args.retention_days < 0:
        parser.error("--retention-days must be >= 0")

    keep_ids = _load_keep_ids(args.keep_conversation_id, args.keep_file)
    prep_store = build_experiment_plan_store()
    report = run_expired_cleanup(
        args.conversations_dir,
        retention_days=args.retention_days,
        execute=args.execute,
        keep_ids=keep_ids,
        preparation_store=prep_store,
    )
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        mode = "EXECUTE" if args.execute else "DRY-RUN PREVIEW"
        print(
            f"[{mode}] retention_days={report['retention_days']} "
            f"eligible={report['eligible_count']} skipped={report['skipped_count']}"
        )
        for item in report["eligible"]:
            print(
                f"  ELIGIBLE {item['conversation_id']} "
                f"(owner={item['owner_user_id']} "
                f"last_active={item['last_activity_at']} "
                f"delete={item['delete_item_count']} "
                f"retain={item['retain_item_count']})"
            )
        for item in report["outcomes"]:
            print(
                f"  OUTCOME  {item['conversation_id']} status={item['status']} "
                f"deleted={item.get('deleted_count', 0)} "
                f"retained={item.get('retained_count', 0)} "
                f"error={item.get('error')}"
            )
    if args.execute and any(
        outcome.get("status") == "failed" for outcome in report["outcomes"]
    ):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
