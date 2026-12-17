"""Durable Project-scoped delivery of immutable lineage evidence to Storage."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from filelock import FileLock, Timeout

from pyromind_agent_server.echomind_lineage_policy import lineage_enabled
from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_runtime_credentials import RuntimeCredentialStore
from pyromind_agent_server.echomind_sandbox_storage import (
    SandboxEvaluationStorage,
    build_bound_evaluation_storage,
)
from pyromind_agent_server.echomind_storage import (
    canonical_json_bytes,
    project_directory,
)
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ExecutionResource
from pyromind_runtime.domain.lineage_evidence import validate_archive_document
from pyromind_runtime.infrastructure.mounted_lineage import (
    MAX_DOCUMENT,
    MountedLineageWriter,
    archive_path,
    scoped_source,
)
from pyromind_runtime.ports.lineage_storage import (
    ArchiveConflict,
    ArchiveRejected,
    LineageStorageResolver,
    LineageWriter,
)


log = logging.getLogger(__name__)
_DB = "lineage/outbox.sqlite3"
_PREFIX = "(path = ? OR substr(path, 1, length(?) + 1) = ? || '/')"


class ArchiveOutbox:
    def __init__(self, projects_root: Path | str, project_id: str) -> None:
        self.root = Path(projects_root)
        self.project_id = str(UUID(project_id))
        self.db = project_directory(projects_root, project_id) / _DB
        self._project_version: tuple[int, int] | None = None
        self._encoded_scope: str | None = None

    @property
    def storage_uri(self) -> str:
        return f"/workspace/.pyromind-agent/projects/{self.project_id}"

    def _scope(self) -> tuple[str, str, str]:
        project = (
            ProjectStore(self.root).load(self.project_id, owner_user_id=None).project
        )
        if not project.owner_user_id or not project.cluster:
            raise PermissionError("Project has no archive owner or cluster")
        return project.owner_user_id, project.cluster, project.conversation_id

    def _read_scope(self) -> str | None:
        try:
            metadata = (self.root / self.project_id / "project.json").stat()
            version = (metadata.st_ino, metadata.st_mtime_ns)
            if version != self._project_version:
                self._encoded_scope = json.dumps(self._scope())
                self._project_version = version
        except (OSError, ValueError):
            return None
        return self._encoded_scope

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection | None]:
        conn = sqlite3.connect(
            self.db.absolute().as_uri() + "?mode=ro", uri=True, timeout=3
        )
        try:
            conn.row_factory = sqlite3.Row
            created = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='objects'"
            ).fetchone()
            yield conn if created else None
        finally:
            conn.close()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        self.db.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db, isolation_level=None, timeout=3)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("""CREATE TABLE IF NOT EXISTS objects (
                path TEXT PRIMARY KEY, identity TEXT NOT NULL, scope TEXT NOT NULL,
                payload BLOB, source TEXT, expected TEXT, revision INTEGER,
                prefix TEXT, digest TEXT, size INTEGER, state TEXT NOT NULL,
                reason TEXT, failures INTEGER NOT NULL DEFAULT 0,
                next_try REAL NOT NULL DEFAULT 0)""")
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _insert(
        self,
        db: sqlite3.Connection,
        path: str,
        scope: tuple[str, str, str],
        *,
        payload: bytes | None = None,
        source: str | None = None,
        expected: str | None = None,
        revision: int | None = None,
        prefix: str | None = None,
        identity: str,
    ) -> bool:
        previous = db.execute(
            "SELECT identity, scope FROM objects WHERE path = ?", (path,)
        ).fetchone()
        encoded_scope = json.dumps(scope)
        if previous:
            if previous["scope"] != encoded_scope:
                return False
            if previous["identity"] == identity:
                return True
            db.execute(
                "UPDATE objects SET state='conflict', reason='content_conflict' "
                "WHERE path=?",
                (path,),
            )
            return False
        db.execute(
            """INSERT INTO objects
            (path,identity,scope,payload,source,expected,revision,prefix,state)
            VALUES(?,?,?,?,?,?,?,?, 'pending')""",
            (
                path,
                identity,
                encoded_scope,
                payload,
                source,
                expected,
                revision,
                prefix,
            ),
        )
        return True

    def record(self, relative_path: str, document: dict[str, Any]) -> None:
        path = archive_path(relative_path)
        validate_archive_document(document)
        payload = canonical_json_bytes(document)
        if len(payload) > MAX_DOCUMENT:
            raise ArchiveRejected("Archive document exceeds limit")
        with self._connection() as db:
            same = self._insert(
                db,
                path,
                self._scope(),
                payload=payload,
                identity=hashlib.sha256(payload).hexdigest(),
            )
        if not same:
            raise ArchiveConflict("Archive identity has conflicting evidence")

    def capture_file(
        self,
        relative_path: str,
        storage_uri: str,
        *,
        expected_sha256: str | None = None,
    ) -> None:
        scope = self._scope()
        source = scoped_source(storage_uri, scope[2])
        path = archive_path(relative_path)
        if path.endswith(".proof.json"):
            raise ValueError("Archive proof names are reserved")
        digest = expected_sha256.removeprefix("sha256:") if expected_sha256 else None
        if digest is not None and not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid expected digest")
        identity = hashlib.sha256(canonical_json_bytes([source, digest])).hexdigest()
        with self._connection() as db:
            same = self._insert(
                db, path, scope, source=source, expected=digest, identity=identity
            )
        if not same:
            raise ArchiveConflict("Archive source conflicts with original evidence")

    def revision(self, prefix: str, document: dict[str, Any]) -> str:
        prefix = archive_path(prefix)
        validate_archive_document(document)
        if {"archive_revision", "previous_sha256"} & document.keys():
            raise ValueError("Reserved archive revision field")
        identity = hashlib.sha256(canonical_json_bytes(document)).hexdigest()
        scope = self._scope()
        with self._connection() as db:
            prev = db.execute(
                """SELECT * FROM objects WHERE prefix=? AND revision IS NOT NULL
                ORDER BY revision DESC LIMIT 1""",
                (prefix,),
            ).fetchone()
            if prev and prev["scope"] != json.dumps(scope):
                raise ArchiveConflict("Archive revision belongs to another binding")
            if prev and prev["identity"] == identity:
                return prev["path"]
            seq = prev["revision"] + 1 if prev else 1
            prior = hashlib.sha256(prev["payload"]).hexdigest() if prev else None
            payload = canonical_json_bytes(
                {
                    **document,
                    "archive_revision": seq,
                    "previous_sha256": prior,
                }
            )
            if len(payload) > MAX_DOCUMENT:
                raise ArchiveRejected("Archive revision exceeds limit")
            digest = hashlib.sha256(payload).hexdigest()
            path = f"{prefix}/revisions/{seq}-{digest}/manifest.json"
            self._insert(
                db,
                path,
                scope,
                payload=payload,
                identity=identity,
                revision=seq,
                prefix=prefix,
            )
            return path

    def record_resource(
        self, conversation_id: str, resource: ExecutionResource
    ) -> None:
        scope = self._scope()
        if (resource.cluster, conversation_id) != scope[1:]:
            raise PermissionError("Resource does not belong to this archive")
        data = resource.model_dump(mode="json")
        key = hashlib.sha256(canonical_json_bytes(data)).hexdigest()
        path = f"dev/resources/{key}.json"
        data.update(
            project_id=self.project_id,
            conversation_id=conversation_id,
            first_seen_at=datetime.now(UTC).isoformat(),
        )
        validate_archive_document(data)
        with self._connection() as db:
            # Replays preserve the first attachment timestamp.
            if not self._insert(
                db, path, scope, payload=canonical_json_bytes(data), identity=key
            ):
                raise ArchiveConflict("Resource belongs to a different archive binding")

    def resources(self) -> list[JsonObject]:
        if not self.db.exists():
            return []
        with self._reader() as db:
            if db is None:
                return []
            return [
                json.loads(row[0])
                for row in db.execute(
                    "SELECT payload FROM objects WHERE scope=? "
                    "AND path LIKE 'dev/resources/%' ORDER BY rowid",
                    (self._read_scope(),),
                )
            ]

    def entry(self, relative_path: str) -> dict[str, Any] | None:
        path = archive_path(relative_path)
        if not self.db.exists():
            return None
        with self._reader() as db:
            if db is None:
                return None
            row = db.execute(
                "SELECT state, digest, size, reason FROM objects WHERE path=? "
                "AND scope=?",
                (path, self._read_scope()),
            ).fetchone()
        if row is None:
            return None
        return {
            "relative_path": path,
            "status": row["state"],
            "sha256": row["digest"],
            "size_bytes": row["size"],
            "error": row["reason"],
            "storage_uri": self.storage_uri + "/" + path,
        }

    def status(self, prefix: str = "") -> str:
        if not self.db.exists():
            return "historical"
        prefix = archive_path(prefix) if prefix else ""
        with self._reader() as db:
            if db is None:
                return "historical"
            scope = self._read_scope()
            parameters = (scope, prefix, prefix, prefix) if prefix else (scope,)
            states = {
                r[0]
                for r in db.execute(
                    "SELECT DISTINCT CASE WHEN scope=? THEN state ELSE 'error' END "
                    "FROM objects" + (" WHERE " + _PREFIX if prefix else ""),
                    parameters,
                )
            }
        if not states:
            return "historical"
        if states == {"verified"}:
            return "verified"
        if "verified" in states:
            return "partial"
        if "error" in states or "conflict" in states:
            return "error"
        return "pending"

    def discard_run(self, run_id: str) -> None:
        self._discard_prefix(f"runs/{UUID(run_id)}")

    def discard_development(self, prefix: str) -> None:
        parts = prefix.split("/")
        if (
            len(parts) != 3
            or parts[0] != "dev"
            or any(p in ("", ".", "..") for p in parts)
        ):
            raise ValueError("无效的研发轮次归档路径。")
        self._discard_prefix(prefix)

    def _discard_prefix(self, prefix: str) -> None:
        if not self.db.exists():
            return
        with self._connection() as db:
            db.execute("DELETE FROM objects WHERE " + _PREFIX, (prefix, prefix, prefix))

    def due(self) -> bool:
        if not self.db.exists():
            return False
        with self._reader() as db:
            if db is None:
                return False
            return (
                db.execute(
                    "SELECT 1 FROM objects WHERE state='pending' "
                    "AND scope=? AND next_try<=? LIMIT 1",
                    (self._read_scope(), time.time()),
                ).fetchone()
                is not None
            )

    def flush(
        self,
        writer: LineageWriter,
        *,
        limit: int = 32,
        bound_scope: tuple[str, str, str] | None = None,
        stopping: Callable[[], bool] | None = None,
    ) -> None:
        if not self.db.exists():
            return
        try:
            with FileLock(str(self.db) + ".delivery.lock", timeout=0):
                self._flush(writer, limit, bound_scope or self._scope(), stopping)
        except Timeout:
            return

    def _flush(
        self,
        writer: LineageWriter,
        limit: int,
        bound_scope: tuple[str, str, str],
        stopping: Callable[[], bool] | None,
    ) -> None:
        scope = json.dumps(bound_scope)
        with self._connection() as db:
            rows = db.execute(
                """SELECT rowid, * FROM objects WHERE state='pending'
                AND scope=? AND next_try<=? ORDER BY next_try, rowid LIMIT ?""",
                (scope, time.time(), limit),
            ).fetchall()
        if bound_scope != self._scope():
            return
        for row in rows:
            if stopping and stopping():
                return
            path, digest, size, reason = row["path"], None, None, None
            state = "verified"
            try:
                if row["revision"]:
                    prefix = row["prefix"]
                    with self._connection() as db:
                        pending = db.execute(
                            "SELECT 1 FROM objects WHERE rowid < ? AND scope=? AND "
                            + _PREFIX
                            + " AND ((state = 'pending' AND "
                            "(source IS NULL OR reason IS NULL)) "
                            "OR (revision IS NOT NULL "
                            "AND state != 'verified')) LIMIT 1",
                            (row["rowid"], scope, prefix, prefix, prefix),
                        ).fetchone()
                    if pending:
                        with self._connection() as db:
                            db.execute(
                                "UPDATE objects SET next_try=? WHERE path=?",
                                (time.time() + 5, path),
                            )
                        continue
                if row["source"] is not None:
                    digest, size = writer.copy(path, row["source"], row["expected"])
                    if row["expected"] and digest != row["expected"]:
                        raise ArchiveConflict("Content differs from expected digest")
                    proof = canonical_json_bytes(
                        {
                            "relative_path": path,
                            "source_uri": row["source"],
                            "sha256": digest,
                            "size_bytes": size,
                        }
                    )
                    self._put(writer, path + ".proof.json", proof)
                else:
                    digest, size = self._put(writer, path, row["payload"])
            except ArchiveConflict:
                state, reason = "conflict", "content_conflict"
            except ArchiveRejected:
                state, reason = "error", "unarchivable"
                if row["source"] is not None:
                    try:
                        self._put(
                            writer,
                            path + ".proof.json",
                            canonical_json_bytes(
                                {
                                    "relative_path": path,
                                    "source_uri": row["source"],
                                    "status": "unarchivable",
                                }
                            ),
                        )
                    except ArchiveConflict:
                        state, reason = "conflict", "content_conflict"
                    except Exception:
                        state, reason = "pending", "storage_unavailable"
            except FileNotFoundError:
                state, reason = "pending", "source_missing"
            except Exception:
                state, reason = "pending", "storage_unavailable"
            attempts = row["failures"] + 1
            retry_at = time.time() + min(300, 2 ** min(8, attempts))
            with self._connection() as db:
                db.execute(
                    """UPDATE objects SET state=?,reason=?,digest=?,size=?,failures=?,
                    next_try=? WHERE path=? AND state='pending'""",
                    (state, reason, digest, size, attempts, retry_at, path),
                )
            if reason == "storage_unavailable":
                return

    @staticmethod
    def _put(writer: LineageWriter, path: str, payload: bytes) -> tuple[str, int]:
        digest, size = writer.put(path, payload)
        if size != len(payload) or digest != hashlib.sha256(payload).hexdigest():
            raise ArchiveConflict("Archive write was not verified")
        return digest, size


def _deliver(
    root: Path,
    credential_store: RuntimeCredentialStore | None,
    recorded_storage: LineageStorageResolver | None,
    stopping: Callable[[], bool],
) -> None:
    for db_path in root.glob("*/" + _DB):
        if stopping():
            return
        try:
            pid = db_path.parents[1].name
            if not lineage_enabled(pid):
                continue
            outbox = ArchiveOutbox(root, pid)
            if not outbox.due():
                continue
            owner, cluster, conversation = outbox._scope()
            context = RequestContext(
                user_id=owner,
                x_cluster=cluster,
                profile_id=ECHOMIND_PRODUCT_PROFILE.profile_id,
            )
            writer = (
                recorded_storage(conversation, context, pid)
                if recorded_storage
                else None
            )
            if writer is None:
                storage = build_bound_evaluation_storage(
                    projects_root=root,
                    project_id=pid,
                    context=context,
                    credential_store=credential_store,
                )
                if not isinstance(storage, SandboxEvaluationStorage):
                    continue
                writer = _sandbox_writer(storage, pid, conversation)
            outbox.flush(
                writer, bound_scope=(owner, cluster, conversation), stopping=stopping
            )
        except Exception as exc:
            log.warning(
                "Lineage delivery unavailable for Project %s (%s)",
                db_path.parents[1].name,
                type(exc).__name__,
            )


def _sandbox_writer(
    storage: SandboxEvaluationStorage, project_id: str, conversation: str
) -> MountedLineageWriter:
    def execute(argv: list[str]) -> str:
        result = storage.client.exec_command(
            storage.binding.config.sandbox_id, argv, timeout=120
        )
        if result.returncode:
            raise OSError("Bound archive Storage unavailable")
        return result.output

    return MountedLineageWriter(
        execute, storage.binding.config.mount_root, project_id, conversation
    )


async def run_lineage_delivery(
    projects_root: Path | str,
    credential_store: RuntimeCredentialStore | None,
    stop: asyncio.Event,
    *,
    recorded_storage: LineageStorageResolver | None = None,
) -> None:
    while not stop.is_set():
        await asyncio.to_thread(
            _deliver,
            Path(projects_root),
            credential_store,
            recorded_storage,
            stop.is_set,
        )
        try:
            await asyncio.wait_for(stop.wait(), timeout=10)
        except TimeoutError:
            pass
