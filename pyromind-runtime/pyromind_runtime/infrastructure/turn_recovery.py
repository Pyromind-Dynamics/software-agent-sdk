from __future__ import annotations

import fcntl
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from pyromind_runtime.domain.recovery import TurnRecovery


class ExecutionLease:
    """Held across the whole attached session, not just the initial claim."""

    def __init__(self, directory: Path):
        self.path = directory / ".execution.lock"
        self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class RecoveryIndex:
    """Scheduling hint only. The per-conversation journal always wins."""

    def __init__(self, root: Path):
        self.root = root
        self.path = root / ".turn-recovery.sqlite3"

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=2, isolation_level=None)
        db.execute("CREATE TABLE IF NOT EXISTS due (cid TEXT PRIMARY KEY, at REAL)")
        return db

    def register(self, cid: str, due: float | None) -> None:
        with closing(self.connect()) as db:
            if due is None:
                db.execute("DELETE FROM due WHERE cid=?", (cid,))
            else:
                db.execute("INSERT OR REPLACE INTO due VALUES (?,?)", (cid, due))

    def rebuild(self) -> None:
        with closing(self.connect()) as db:
            for path in self.root.glob("*/product/recovery/current.json"):
                if any(p.is_symlink() for p in (path, *path.parents[:3])):
                    continue
                try:
                    record = TurnRecovery.model_validate_json(path.read_bytes())
                except (ValueError, OSError):
                    continue
                if record.phase not in {"stopped", "blocked"}:
                    db.execute(
                        "INSERT OR REPLACE INTO due VALUES (?,?)",
                        (path.parents[2].name, record.due),
                    )

    def due(self) -> list[str]:
        with closing(self.connect()) as db:
            now = time.time()
            rows = db.execute(
                "SELECT cid FROM due WHERE at<=? ORDER BY at LIMIT 64", (now,)
            ).fetchall()
            db.executemany(
                "UPDATE due SET at=? WHERE cid=? AND at<=?",
                [(now + 10, cid, now) for (cid,) in rows],
            )
            return [cid for (cid,) in rows]
