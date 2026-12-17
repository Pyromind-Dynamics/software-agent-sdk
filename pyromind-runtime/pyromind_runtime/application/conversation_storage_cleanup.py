from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Literal, Protocol

from pydantic import Field

from pyromind_runtime.application.conversation_storage_inventory import (
    ConversationStorageInventory,
)
from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.storage_paths import (
    AGENT_STORAGE_ROOT,
    StoragePathError,
    is_adopted_model_path,
    to_storage_api_path,
)


logger = logging.getLogger(__name__)

StorageCleanupItemKind = Literal[
    "workspace",
    "registered_in_workspace",
    "registered_outside_workspace",
    "retained_input",
    "retained_shared",
    "unverified",
]
StorageCleanupItemAction = Literal["delete", "retain"]
StorageCleanupItemStatus = Literal[
    "pending", "deleted", "cleared", "retained", "unverified", "failed"
]
StorageDeleteResult = Literal["cleared"] | None
StorageCleanupJobStatus = Literal["pending", "running", "failed", "completed"]
StorageCleanupInternalStatus = Literal[
    "admitting", "pending", "running", "failed", "completed"
]
_DEFAULT_LEASE_SECONDS = 300

_SHARED_ROOTS = frozenset(
    {
        "/",
        "/datasets",
        "/models",
        "/public",
        "/shared",
        "/checkpoints",
        "/evaluations",
        "/evaluations/runs",
        "/evaluations/output",
        "/evaluations/output/runs",
        "/runs",
        "/outputs",
        "/.pyromind-agent",
    }
)


class StorageCleanupItem(ContractModel):
    path: str
    kind: StorageCleanupItemKind
    action: StorageCleanupItemAction
    status: StorageCleanupItemStatus
    reason: str | None = None
    error: str | None = None


class ConversationStorageCleanupStatus(ContractModel):
    conversation_id: str
    status: StorageCleanupJobStatus
    deleted_count: int = Field(default=0, ge=0)
    cleared_count: int = Field(default=0, ge=0, exclude_if=lambda n: n == 0)
    retained_count: int = Field(default=0, ge=0)
    unverified_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    pending_count: int = Field(default=0, ge=0)
    error: str | None = None
    local_cleaned: bool = False
    created_at: str
    updated_at: str
    completed_at: str | None = None
    items: tuple[StorageCleanupItem, ...] = ()


class StorageCleanupJobRecord(ContractModel):
    conversation_id: str
    owner_user_id: str
    profile_id: str
    cluster: str
    status: StorageCleanupInternalStatus
    protected_paths: tuple[str, ...] = ()
    error: str | None = None
    local_cleaned: bool = False
    worker_pid: int | None = None
    lease_expires_at: str | None = None
    created_at: str
    updated_at: str
    completed_at: str | None = None
    items: tuple[StorageCleanupItem, ...] = ()

    def to_public(self) -> ConversationStorageCleanupStatus:
        deleted = sum(1 for item in self.items if item.status == "deleted")
        retained = sum(1 for item in self.items if item.status == "retained")
        unverified = sum(1 for item in self.items if item.status == "unverified")
        failed = sum(1 for item in self.items if item.status == "failed")
        pending = sum(1 for item in self.items if item.status == "pending")
        public_status: StorageCleanupJobStatus = (
            "pending" if self.status == "admitting" else self.status
        )
        return ConversationStorageCleanupStatus(
            conversation_id=self.conversation_id,
            status=public_status,
            deleted_count=deleted,
            cleared_count=sum(1 for item in self.items if item.status == "cleared"),
            retained_count=retained,
            unverified_count=unverified,
            failed_count=failed,
            pending_count=pending,
            error=self.error,
            local_cleaned=self.local_cleaned,
            created_at=self.created_at,
            updated_at=self.updated_at,
            completed_at=self.completed_at,
            items=self.items,
        )


class StorageDeleter(Protocol):
    def delete_path(
        self, path: str, *, protected_prefixes: tuple[str, ...] = ()
    ) -> StorageDeleteResult:
        """Return 'cleared' if verified empty directories remain visible."""
        ...


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _utc_after(seconds: int) -> str:
    return (
        (datetime.now(UTC) + timedelta(seconds=seconds))
        .isoformat()
        .replace("+00:00", "Z")
    )


def _pid_is_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_cleanup_worker_stale(record: StorageCleanupJobRecord) -> bool:
    """Return True only when a ``running`` cleanup worker process has exited."""
    if record.status != "running":
        return False
    if record.worker_pid is None:
        return True
    return not _pid_is_alive(record.worker_pid)


def validate_explicit_cluster(value: str | None) -> str:
    """Validate an explicit cluster string without falling back to a default."""
    cleaned = (value or "").strip()
    if not cleaned:
        raise ValueError("缺少会话所属集群信息，拒绝回退默认集群执行 Storage 删除。")
    cluster_name = cleaned.split("#", 1)[0].strip()
    if not cluster_name:
        raise ValueError(
            f"集群标识 {cleaned!r} 缺少有效集群名，拒绝回退默认集群执行 Storage 删除。"
        )
    return cleaned


def resolve_persisted_conversation_cluster(
    snapshot: ConversationSnapshot,
    *,
    preparation_cluster: str | None = None,
    project_store_cluster: str | None = None,
) -> str:
    """Resolve the conversation's cluster strictly from persisted records."""
    candidates: list[str | None] = [
        snapshot.project.cluster if snapshot.project else None,
        project_store_cluster,
        preparation_cluster,
    ]
    for task in snapshot.external_tasks:
        if task.x_cluster:
            candidates.append(task.x_cluster)
        if task.correlation and task.correlation.cluster:
            candidates.append(task.correlation.cluster)
    try:
        clusters = {validate_explicit_cluster(raw) for raw in candidates if raw}
    except ValueError:
        return ""
    return clusters.pop() if len(clusters) == 1 else ""


def _path_overlaps(candidate: str, protected: set[str]) -> bool:
    cand = PurePosixPath(candidate)
    for raw in protected:
        ref = PurePosixPath(raw)
        if cand == ref or cand.is_relative_to(ref) or ref.is_relative_to(cand):
            return True
    return False


def _is_shared_root(path: str) -> bool:
    normalized = PurePosixPath(path).as_posix()
    return (
        normalized.startswith("/models/")
        or is_adopted_model_path(normalized)
        or normalized in _SHARED_ROOTS
        or len(PurePosixPath(normalized).parts) <= 2
    )


def _is_other_conversation_workspace(path: str, workspace_path: PurePosixPath) -> bool:
    candidate = PurePosixPath(path)
    agent_root = PurePosixPath(AGENT_STORAGE_ROOT)
    return (
        candidate != agent_root
        and candidate.is_relative_to(agent_root)
        and not candidate.is_relative_to(workspace_path)
    )


def _is_task_exclusive_output_dir(
    output_dir: str,
    *,
    task_id: str,
    conversation_id: str,
) -> bool:
    """Return True only when the final path segment exactly names this task or run."""
    normalized = PurePosixPath(output_dir).as_posix()
    if _is_shared_root(normalized):
        return False
    parts = PurePosixPath(normalized).parts[1:]
    if len(parts) < 2:
        return False
    exact_owners = {tok for tok in (task_id, conversation_id) if tok}
    return parts[-1] in exact_owners


def _verified_platform_outputs(snapshot: ConversationSnapshot) -> set[str]:
    """Return Storage paths inside a receipt-verified, task-exclusive output_dir."""
    by_task_id = {task.task_id: task for task in snapshot.external_tasks}

    verified: set[str] = set()
    for run in snapshot.experiment_executions or ():
        task_ids = {
            tid
            for tid in (
                *(run.platform_task_ids or ()),
                *((run.platform_task_id,) if run.platform_task_id else ()),
            )
            if tid
        }
        receipt_dirs: list[PurePosixPath] = []
        for tid in task_ids:
            task = by_task_id.get(tid)
            if task is None or not task.output_dir:
                continue
            # Receipt must explicitly correlate to this conversation and task.
            corr = task.correlation
            if corr is None or corr.conversation_id != snapshot.conversation_id:
                continue
            if corr.execution is not None and (
                (
                    run.plan_sequence is not None
                    and corr.execution.plan_sequence != run.plan_sequence
                )
                or corr.execution.project_id != run.project_id
                or corr.execution.task_id != run.task_id
            ):
                continue
            try:
                normalized_dir = to_storage_api_path(task.output_dir)
            except StoragePathError:
                continue
            if not _is_task_exclusive_output_dir(
                normalized_dir,
                task_id=task.task_id,
                conversation_id=snapshot.conversation_id,
            ):
                continue
            receipt_dirs.append(PurePosixPath(normalized_dir))
        if not receipt_dirs:
            continue
        for raw in (*run.execution_outputs.values(), *run.delivery_outputs.values()):
            try:
                normalized = to_storage_api_path(raw)
            except StoragePathError:
                continue
            candidate = PurePosixPath(normalized)
            if any(candidate.is_relative_to(base) for base in receipt_dirs):
                verified.add(normalized)
    return verified


def build_storage_cleanup_items(
    snapshot: ConversationSnapshot,
    inventory: ConversationStorageInventory,
) -> tuple[tuple[StorageCleanupItem, ...], tuple[str, ...]]:
    """Classify inventory paths into delete, retain, and unverified items."""
    workspace = inventory.workspace
    workspace_path = PurePosixPath(workspace)
    plan_inputs = set(inventory.plan_input_paths)
    other_refs = set(inventory.referenced_by_other_plans)
    protected_all = plan_inputs | other_refs
    verified_outputs = _verified_platform_outputs(snapshot)

    items: dict[tuple[str, StorageCleanupItemAction], StorageCleanupItem] = {}

    def add(item: StorageCleanupItem) -> None:
        key = (item.path, item.action)
        if key not in items:
            items[key] = item

    # 1. Retain plan inputs and other-plan references explicitly.
    for path in sorted(plan_inputs):
        add(
            StorageCleanupItem(
                path=path,
                kind="retained_input",
                action="retain",
                status="retained",
                reason="用户原始数据或计划输入，已保留。",
            )
        )
    for path in sorted(other_refs - plan_inputs):
        add(
            StorageCleanupItem(
                path=path,
                kind="retained_shared",
                action="retain",
                status="retained",
                reason="其他项目或计划仍引用此路径，已保留。",
            )
        )

    # 2. Conversation workspace directory:
    #    - If the entire workspace (or an ancestor) is referenced by another plan
    #      or input, retain the entire workspace without deleting anything.
    #    - If specific paths inside workspace are protected, delete only
    #      non-protected objects inside it.
    workspace_fully_protected = any(
        workspace_path == PurePosixPath(ref)
        or workspace_path.is_relative_to(PurePosixPath(ref))
        for ref in protected_all
    )
    protected_in_workspace = tuple(
        sorted(
            path
            for path in protected_all
            if path != workspace and PurePosixPath(path).is_relative_to(workspace_path)
        )
    )
    if workspace_fully_protected:
        add(
            StorageCleanupItem(
                path=workspace,
                kind="retained_shared",
                action="retain",
                status="retained",
                reason="整个会话目录仍被其他计划或输入引用，已整体保留。",
            )
        )
    else:
        add(
            StorageCleanupItem(
                path=workspace,
                kind="workspace",
                action="delete",
                status="pending",
                reason=(
                    "目录内存在需保留文件，将按对象删除其余专属文件。"
                    if protected_in_workspace
                    else "会话专属工作目录。"
                ),
            )
        )

    # 3. Registered outputs outside workspace:
    #    - Never delete paths under another conversation's workspace.
    #    - Never delete shared roots, plan inputs, or paths referenced by other plans.
    #    - Require explicit platform task ownership (platform_task_id(s)); otherwise
    #      conservatively retain as unverified.
    for path in sorted(inventory.registered_outside_workspace):
        if _is_other_conversation_workspace(path, workspace_path):
            add(
                StorageCleanupItem(
                    path=path,
                    kind="retained_shared",
                    action="retain",
                    status="retained",
                    reason="路径位于其他会话的工作目录内，已保留。",
                )
            )
        elif _path_overlaps(path, protected_all) or _is_shared_root(path):
            add(
                StorageCleanupItem(
                    path=path,
                    kind="retained_shared",
                    action="retain",
                    status="retained",
                    reason="公共目录、计划输入或其他项目引用路径，已保留。",
                )
            )
        elif path not in verified_outputs:
            add(
                StorageCleanupItem(
                    path=path,
                    kind="unverified",
                    action="retain",
                    status="unverified",
                    reason="目录外产物缺少平台任务归属记录，已保守保留。",
                )
            )
        else:
            add(
                StorageCleanupItem(
                    path=path,
                    kind="registered_outside_workspace",
                    action="delete",
                    status="pending",
                    reason="会话平台任务已核验的目录外专属产物。",
                )
            )

    # 4. Unverified or non-normalizable outputs from execution records are retained.
    for run in snapshot.experiment_executions or ():
        for raw in (*run.execution_outputs.values(), *run.delivery_outputs.values()):
            if not isinstance(raw, str) or not raw.strip():
                continue
            try:
                to_storage_api_path(raw)
            except StoragePathError:
                add(
                    StorageCleanupItem(
                        path=raw.strip(),
                        kind="unverified",
                        action="retain",
                        status="unverified",
                        reason="路径格式无法确认为 Storage 专属对象，已保守保留。",
                    )
                )

    ordered = tuple(
        sorted(items.values(), key=lambda entry: (entry.action != "delete", entry.path))
    )
    return ordered, protected_in_workspace


class SQLiteStorageCleanupStore:
    """Persistent SQLite ledger for conversation Storage cleanup jobs and items."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _initialize(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS storage_cleanup_jobs (
                    conversation_id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    profile_id TEXT NOT NULL,
                    cluster TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error TEXT,
                    local_cleaned INTEGER NOT NULL DEFAULT 0,
                    protected_paths_json TEXT NOT NULL DEFAULT '[]',
                    worker_pid INTEGER,
                    lease_expires_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS storage_cleanup_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    path TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    action TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT,
                    error TEXT,
                    updated_at TEXT NOT NULL,
                    UNIQUE(conversation_id, path, action),
                    FOREIGN KEY(conversation_id)
                        REFERENCES storage_cleanup_jobs(conversation_id)
                        ON DELETE CASCADE
                );
                """
            )
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(storage_cleanup_jobs)")
            }
            if "worker_pid" not in columns:
                conn.execute(
                    "ALTER TABLE storage_cleanup_jobs ADD COLUMN worker_pid INTEGER"
                )
            if "lease_expires_at" not in columns:
                conn.execute(
                    "ALTER TABLE storage_cleanup_jobs ADD COLUMN lease_expires_at TEXT"
                )

    def _load_unlocked(
        self, conn: sqlite3.Connection, conversation_id: str
    ) -> StorageCleanupJobRecord | None:
        row = conn.execute(
            "SELECT * FROM storage_cleanup_jobs WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        if row is None:
            return None
        item_rows = conn.execute(
            """
            SELECT path, kind, action, status, reason, error
            FROM storage_cleanup_items
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()
        items = tuple(
            StorageCleanupItem(
                path=item["path"],
                kind=item["kind"],
                action=item["action"],
                status=item["status"],
                reason=item["reason"],
                error=item["error"],
            )
            for item in item_rows
        )
        protected = tuple(json.loads(row["protected_paths_json"] or "[]"))
        return StorageCleanupJobRecord(
            conversation_id=row["conversation_id"],
            owner_user_id=row["owner_user_id"],
            profile_id=row["profile_id"],
            cluster=row["cluster"],
            status=row["status"],
            protected_paths=protected,
            error=row["error"],
            local_cleaned=bool(row["local_cleaned"]),
            worker_pid=row["worker_pid"],
            lease_expires_at=row["lease_expires_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
            items=items,
        )

    def get(
        self,
        conversation_id: str,
        *,
        owner_user_id: str | None = None,
        profile_id: str | None = None,
    ) -> StorageCleanupJobRecord | None:
        with self._lock, self._connect() as conn:
            record = self._load_unlocked(conn, conversation_id)
            if record is None:
                return None
            if owner_user_id is not None and record.owner_user_id != owner_user_id:
                return None
            if profile_id is not None and record.profile_id != profile_id:
                return None
            return record

    def create_or_resume(
        self,
        *,
        conversation_id: str,
        owner_user_id: str,
        profile_id: str,
        cluster: str,
        items: tuple[StorageCleanupItem, ...],
        protected_paths: tuple[str, ...] = (),
        initial_status: Literal["admitting", "pending"] = "pending",
    ) -> tuple[StorageCleanupJobRecord, bool]:
        """Create a new cleanup job or resume a failed/interrupted one.

        Returns ``(record, should_schedule)``.
        """
        now = _utc_now()
        with self._lock, self._connect() as conn:
            existing = self._load_unlocked(conn, conversation_id)
            if existing is not None:
                if existing.owner_user_id != owner_user_id:
                    raise PermissionError("cleanup job belongs to another user")
                if cluster and existing.cluster and existing.cluster != cluster:
                    raise ValueError(
                        f"清理记录集群冲突：原记录为 {existing.cluster}，"
                        f"当前解析为 {cluster}，已停止执行。"
                    )
                if existing.status == "completed":
                    return existing, False
                if existing.status == "admitting":
                    return existing, False
                if existing.status == "failed":
                    conn.execute(
                        """
                        UPDATE storage_cleanup_items
                        SET status = 'pending', error = NULL, updated_at = ?
                        WHERE conversation_id = ?
                          AND action = 'delete'
                          AND status = 'failed'
                        """,
                        (now, conversation_id),
                    )
                    conn.execute(
                        """
                        UPDATE storage_cleanup_jobs
                        SET status = 'pending', error = NULL, worker_pid = NULL,
                            lease_expires_at = NULL, updated_at = ?
                        WHERE conversation_id = ?
                        """,
                        (now, conversation_id),
                    )
                    refreshed = self._load_unlocked(conn, conversation_id)
                    assert refreshed is not None
                    return refreshed, True
                return existing, True

            conn.execute(
                """
                INSERT INTO storage_cleanup_jobs (
                    conversation_id, owner_user_id, profile_id, cluster,
                    status, error, local_cleaned, protected_paths_json,
                    worker_pid, lease_expires_at,
                    created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, NULL, 0, ?, NULL, NULL, ?, ?, NULL)
                """,
                (
                    conversation_id,
                    owner_user_id,
                    profile_id,
                    cluster,
                    initial_status,
                    json.dumps(list(protected_paths)),
                    now,
                    now,
                ),
            )
            for item in items:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO storage_cleanup_items (
                        conversation_id, path, kind, action, status, reason, error,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conversation_id,
                        item.path,
                        item.kind,
                        item.action,
                        item.status,
                        item.reason,
                        item.error,
                        now,
                    ),
                )
            created = self._load_unlocked(conn, conversation_id)
            assert created is not None
            return created, initial_status == "pending"

    def confirm_admitted(self, conversation_id: str) -> StorageCleanupJobRecord | None:
        """Promote an ``admitting`` record to ``pending`` once archived."""
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE storage_cleanup_jobs
                SET status = 'pending', updated_at = ?
                WHERE conversation_id = ? AND status = 'admitting'
                """,
                (now, conversation_id),
            )
            return self._load_unlocked(conn, conversation_id)

    def claim_running(
        self,
        conversation_id: str,
        *,
        lease_seconds: int = _DEFAULT_LEASE_SECONDS,
    ) -> StorageCleanupJobRecord | None:
        """Atomically claim a pending job for exclusive execution."""
        now = _utc_now()
        lease_until = _utc_after(lease_seconds)
        pid = os.getpid()
        with self._lock:
            conn = self._connect()
            try:
                conn.isolation_level = None
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.execute(
                    """
                    UPDATE storage_cleanup_jobs
                    SET status = 'running', error = NULL, worker_pid = ?,
                        lease_expires_at = ?, updated_at = ?
                    WHERE conversation_id = ? AND status = 'pending'
                    """,
                    (pid, lease_until, now, conversation_id),
                )
                if cursor.rowcount != 1:
                    conn.execute("ROLLBACK")
                    return None
                record = self._load_unlocked(conn, conversation_id)
                conn.execute("COMMIT")
                return record
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def reset_interrupted_to_pending(
        self, conversation_id: str
    ) -> StorageCleanupJobRecord | None:
        """Reset a stale ``running`` job back to ``pending`` ONLY if worker is dead."""
        now = _utc_now()
        with self._lock, self._connect() as conn:
            record = self._load_unlocked(conn, conversation_id)
            if record is None or not is_cleanup_worker_stale(record):
                return None
            conn.execute(
                """
                UPDATE storage_cleanup_jobs
                SET status = 'pending', worker_pid = NULL,
                    lease_expires_at = NULL, updated_at = ?
                WHERE conversation_id = ? AND status = 'running'
                """,
                (now, conversation_id),
            )
            return self._load_unlocked(conn, conversation_id)

    def rollback_unstarted(self, conversation_id: str) -> None:
        """Delete a newly inserted admitting/pending job if admission fails."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                DELETE FROM storage_cleanup_jobs
                WHERE conversation_id = ?
                  AND status IN ('admitting', 'pending')
                  AND local_cleaned = 0
                """,
                (conversation_id,),
            )

    def list_admitting(self) -> tuple[StorageCleanupJobRecord, ...]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT conversation_id FROM storage_cleanup_jobs
                WHERE status = 'admitting'
                ORDER BY created_at ASC
                """
            ).fetchall()
            records = []
            for row in rows:
                record = self._load_unlocked(conn, row["conversation_id"])
                if record is not None:
                    records.append(record)
            return tuple(records)

    def update_item(
        self,
        conversation_id: str,
        path: str,
        action: StorageCleanupItemAction,
        status: StorageCleanupItemStatus,
        *,
        error: str | None = None,
    ) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE storage_cleanup_items
                SET status = ?, error = ?, updated_at = ?
                WHERE conversation_id = ? AND path = ? AND action = ?
                """,
                (status, error, now, conversation_id, path, action),
            )
            conn.execute(
                """
                UPDATE storage_cleanup_jobs
                SET updated_at = ?, lease_expires_at = ?
                WHERE conversation_id = ?
                """,
                (now, _utc_after(_DEFAULT_LEASE_SECONDS), conversation_id),
            )

    def owns_running_claim(self, conversation_id: str, *, worker_pid: int) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT status, worker_pid FROM storage_cleanup_jobs
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()
            return (
                row is not None
                and row["status"] == "running"
                and row["worker_pid"] == worker_pid
            )

    def mark_failed(
        self, conversation_id: str, error: str
    ) -> StorageCleanupJobRecord | None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE storage_cleanup_jobs
                SET status = 'failed', error = ?, worker_pid = NULL,
                    lease_expires_at = NULL, updated_at = ?
                WHERE conversation_id = ? AND status != 'completed'
                """,
                (error, now, conversation_id),
            )
            return self._load_unlocked(conn, conversation_id)

    def mark_local_cleaned(self, conversation_id: str) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE storage_cleanup_jobs
                SET local_cleaned = 1, updated_at = ?
                WHERE conversation_id = ?
                """,
                (now, conversation_id),
            )

    def mark_completed(self, conversation_id: str) -> StorageCleanupJobRecord | None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE storage_cleanup_jobs
                SET status = 'completed', error = NULL, local_cleaned = 1,
                    worker_pid = NULL, lease_expires_at = NULL,
                    updated_at = ?, completed_at = ?
                WHERE conversation_id = ?
                """,
                (now, now, conversation_id),
            )
            return self._load_unlocked(conn, conversation_id)

    def unfinished_for(
        self, user_id: str, profile_id: str
    ) -> list[tuple[str, str, str]]:
        with self._lock, self._connect() as db:
            return [
                tuple(row)
                for row in db.execute(
                    """SELECT conversation_id,cluster,status FROM storage_cleanup_jobs
                WHERE owner_user_id=? AND profile_id=?
                AND status IN ('pending','running','failed')""",
                    (user_id, profile_id),
                )
            ]

    def list_incomplete(self) -> tuple[StorageCleanupJobRecord, ...]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT conversation_id FROM storage_cleanup_jobs
                WHERE status IN ('pending', 'running')
                ORDER BY created_at ASC
                """
            ).fetchall()
            records = []
            for row in rows:
                record = self._load_unlocked(conn, row["conversation_id"])
                if record is not None:
                    records.append(record)
            return tuple(records)


def cleanup_local_conversation_files(
    conversations_dir: Path,
    conversation_id: str,
    *,
    chat_prefix: str = "echomind-chat-",
) -> None:
    """Remove conversation-owned local history, execution artifacts, and caches.

    Keeps minimal archived ``product/meta.json`` and ``.agent-profile`` metadata
    so profile/owner checks remain consistent while freeing disk space.
    """
    if (
        not conversation_id
        or conversation_id in (".", "..")
        or Path(conversation_id).name != conversation_id
    ):
        raise ValueError("会话目录无效。")
    conv_dir = conversations_dir / conversation_id
    if conv_dir.is_symlink() or (conv_dir / "product").is_symlink():
        raise ValueError("无法核验会话目录归属。")

    def remove(path: Path) -> None:
        if path.is_symlink() or not path.is_dir():
            path.unlink(missing_ok=True)
        else:
            shutil.rmtree(path)

    if conv_dir.is_dir():
        for subdir in ("pi", "public_data", ".observability"):
            remove(conv_dir / subdir)
        product_dir = conv_dir / "product"
        if product_dir.is_dir():
            for entry in list(product_dir.iterdir()):
                if entry.name in {"meta.json", ".lock"}:
                    continue
                remove(entry)

    remove(conversations_dir / f"{chat_prefix}{conversation_id}")

    key_hash = hashlib.sha256(conversation_id.encode()).hexdigest()
    key_file = conversations_dir / ".task-correlation-keys" / key_hash
    if key_file.is_file():
        key_file.unlink(missing_ok=True)


def execute_storage_cleanup_job(
    store: SQLiteStorageCleanupStore,
    conversation_id: str,
    deleter: StorageDeleter,
    *,
    local_cleaner: Callable[[], None] | None = None,
) -> StorageCleanupJobRecord:
    """Exclusively claim and execute pending Storage deletions, then clean local."""
    record = store.claim_running(conversation_id)
    if record is None:
        existing = store.get(conversation_id)
        if existing is None:
            raise FileNotFoundError(conversation_id)
        return existing
    if record.status == "completed":
        return record

    pid = os.getpid()
    errors: list[str] = []
    for item in record.items:
        if item.action != "delete" or item.status in ("deleted", "cleared"):
            continue
        if not store.owns_running_claim(conversation_id, worker_pid=pid):
            current = store.get(conversation_id)
            assert current is not None
            return current
        protected = record.protected_paths if item.kind == "workspace" else ()
        try:
            outcome = deleter.delete_path(item.path, protected_prefixes=protected)
        except Exception as exc:
            message = str(exc).strip() or exc.__class__.__name__
            if store.owns_running_claim(conversation_id, worker_pid=pid):
                store.update_item(
                    conversation_id,
                    item.path,
                    item.action,
                    "failed",
                    error=message,
                )
            errors.append(f"{item.path}: {message}")
        else:
            if store.owns_running_claim(conversation_id, worker_pid=pid):
                store.update_item(
                    conversation_id,
                    item.path,
                    item.action,
                    "cleared" if outcome == "cleared" else "deleted",
                    error=None,
                )

    if not store.owns_running_claim(conversation_id, worker_pid=pid):
        current = store.get(conversation_id)
        assert current is not None
        return current

    if errors:
        summary = f"部分 Storage 文件清理失败（{len(errors)} 项）：" + "; ".join(
            errors[:3]
        )
        failed = store.mark_failed(conversation_id, summary)
        assert failed is not None
        return failed

    if not record.local_cleaned and local_cleaner is not None:
        try:
            local_cleaner()
            store.mark_local_cleaned(conversation_id)
        except Exception as exc:
            message = f"本地清理失败：{str(exc).strip() or exc.__class__.__name__}"
            failed = store.mark_failed(conversation_id, message)
            assert failed is not None
            return failed

    completed = store.mark_completed(conversation_id)
    assert completed is not None
    return completed
