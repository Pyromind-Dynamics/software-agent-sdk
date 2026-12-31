"""Checkpoint evaluation attempts, worker assignments and workflow correlations."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from time import time
from uuid import uuid4

from pyromind_common.platform.evaluation_jobs import (
    has_submission_evidence,
    rank_checkpoint_reports,
)
from pyromind_common.platform.inspection import workflow_execution_state
from pyromind_common.platform.workflows import deferred_run_submission
from pyromind_runtime.ports.checkpoint_evaluations import (
    CheckpointPreparationFailure,
    CheckpointSummaryClaim,
    current_eval_claim,
    legacy_summary_parse_failure,
)


class CheckpointEvaluations:
    def __init__(
        self, root: Path, *, on_event: Callable[[str], None] | None = None
    ) -> None:
        self.path = root / ".checkpoint-evaluations.sqlite3"
        self._on_event = on_event
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS eval_attempt (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL,
                    conversation TEXT NOT NULL,
                    project TEXT NOT NULL, route TEXT NOT NULL,
                    training_run TEXT NOT NULL,
                    node TEXT NOT NULL, checkpoint TEXT NOT NULL, step INTEGER,
                    kind TEXT NOT NULL, attempt INTEGER NOT NULL, worker TEXT NOT NULL,
                    config TEXT NOT NULL, receipt TEXT NOT NULL DEFAULT '{}',
                    workflow_id TEXT, status TEXT NOT NULL DEFAULT 'waiting',
                    updated_at REAL NOT NULL DEFAULT (unixepoch()),
                    UNIQUE(conversation, project, route, training_run,
                           node, kind, checkpoint, attempt)
                );
                CREATE INDEX IF NOT EXISTS eval_by_workflow
                    ON eval_attempt(route, workflow_id);
                CREATE TABLE IF NOT EXISTS eval_trainer_observation (
                    attempt_id TEXT PRIMARY KEY REFERENCES eval_attempt(id),
                    counters TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS eval_watch (
                    owner TEXT NOT NULL, conversation TEXT NOT NULL,
                    project TEXT NOT NULL,
                    route TEXT NOT NULL, training_run TEXT NOT NULL,
                    training_node TEXT NOT NULL,
                    directory TEXT NOT NULL, config TEXT NOT NULL,
                    PRIMARY KEY(owner, conversation, project, route,
                                training_run, training_node)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS eval_by_step ON eval_attempt(
                    conversation, project, route, training_run, node, step, attempt)
                    WHERE kind='checkpoint';
                CREATE TABLE IF NOT EXISTS eval_event (
                    route TEXT NOT NULL, workflow_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    node TEXT, payload TEXT NOT NULL,
                    PRIMARY KEY(route,workflow_id,message_id)
                );
                CREATE TABLE IF NOT EXISTS eval_summary (
                    owner TEXT NOT NULL, conversation TEXT NOT NULL,
                    project TEXT NOT NULL, route TEXT NOT NULL,
                    training_run TEXT NOT NULL, stage TEXT NOT NULL,
                    result TEXT NOT NULL,
                    PRIMARY KEY(owner,conversation,project,route,training_run,stage)
                );
                CREATE TABLE IF NOT EXISTS eval_summary_execution (
                    scope TEXT NOT NULL, input_key TEXT NOT NULL,
                    generation TEXT NOT NULL,
                    observed_at_ns INTEGER NOT NULL, lease_until REAL NOT NULL,
                    budget_until REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                    next_retry_at REAL NOT NULL DEFAULT 0,
                    is_current INTEGER NOT NULL, terminal INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(scope,input_key)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS eval_summary_current
                    ON eval_summary_execution(scope) WHERE is_current=1;
                CREATE TABLE IF NOT EXISTS eval_claim (
                    id TEXT PRIMARY KEY, generation TEXT NOT NULL, expires REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS eval_progress (
                    owner TEXT NOT NULL, conversation TEXT NOT NULL,
                    project TEXT NOT NULL,
                    route TEXT NOT NULL, training_run TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    step INTEGER NOT NULL, attempt INTEGER NOT NULL,
                    phase TEXT NOT NULL,
                    status TEXT NOT NULL, started_at REAL NOT NULL, ended_at REAL,
                    reason TEXT, pilot_step INTEGER, run_id INTEGER,
                    PRIMARY KEY(owner,conversation,project,route,
                    training_run,stage,step,attempt,phase)
                );
                CREATE TABLE IF NOT EXISTS eval_watch_step (
                    owner TEXT NOT NULL, conversation TEXT NOT NULL,
                    project TEXT NOT NULL, route TEXT NOT NULL,
                    training_run TEXT NOT NULL, stage TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    PRIMARY KEY(owner,conversation,project,route,
                                training_run,stage,step)
                );
            """)

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def register(
        self,
        preparation_failure: CheckpointPreparationFailure | None = None,
        /,
        *,
        owner: str,
        conversation: str,
        project: str,
        route: str,
        training_run: str,
        node: str,
        checkpoint: str,
        step: int | None,
        kind: str,
        attempt: int,
        config: dict,
        recovered_model: str | None = None,
        terminal_observation: dict | None = None,
    ) -> tuple[str, str]:
        if preparation_failure and (
            kind != "checkpoint" or step is None or attempt != 1
        ):
            raise ValueError("Preparation failures require an initial checkpoint")
        scope = (conversation, project, route, training_run, node, kind)
        keys = (
            "conversation=? AND project=? AND route=? AND training_run=? "
            "AND node=? AND kind=?"
        )
        payload = json.dumps(config, sort_keys=True, ensure_ascii=False)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if recovered_model is not None:
                original = db.execute(
                    f"SELECT * FROM eval_attempt WHERE {keys} "
                    "AND checkpoint=? AND attempt=1 AND owner=?",
                    (*scope, checkpoint, owner),
                ).fetchone()
                failed = json.loads(original["receipt"]) if original else {}
                model = config.get("model_path")
                if (
                    not original
                    or original["status"] != "failed"
                    or kind != "checkpoint"
                    or attempt != 2
                    or original["step"] != step
                    or failed.get("failure_category") != "model_preparation"
                    or has_submission_evidence(failed)
                    or not model
                    or model != recovered_model
                    or model == checkpoint
                    or failed.get("recovered_model_path", model) != model
                    or json.loads(original["config"])
                    != {**config, "model_path": checkpoint, "attempt": 1}
                ):
                    raise ValueError("Recovery does not match the failed preparation")
                if "recovered_model_path" not in failed:
                    failed["recovered_model_path"] = model
                    db.execute(
                        "UPDATE eval_attempt SET receipt=? WHERE id=?",
                        (json.dumps(failed, ensure_ascii=False), original["id"]),
                    )
                self._progress(
                    db,
                    (owner, conversation, project, route, training_run, node),
                    "merge",
                    step,
                    attempt,
                    "completed",
                )
            row = db.execute(
                f"SELECT * FROM eval_attempt WHERE {keys} "
                "AND checkpoint=? AND attempt=?",
                (*scope, checkpoint, attempt),
            ).fetchone()
            if row:
                # A late failed scan only knows the checkpoint directory, never
                # the merged model path already bound by a successful scan.
                stale_failure = (
                    preparation_failure
                    and row["step"] == step
                    and config.get("model_path") == checkpoint
                    and {**json.loads(row["config"]), "model_path": checkpoint}
                    == config
                )
                if row["owner"] != owner or (
                    row["config"] != payload and not stale_failure
                ):
                    raise ValueError(
                        "Evaluation attempt owner or configuration differs"
                    )
                return row["id"], row["worker"]
            existing = db.execute(
                "SELECT id, worker, attempt, status, receipt FROM eval_attempt "
                f"WHERE {keys} AND checkpoint=? ORDER BY attempt DESC",
                (*scope, checkpoint),
            ).fetchall()
            if existing and attempt <= existing[0]["attempt"]:
                raise ValueError("A retry must advance the evaluation attempt")
            for previous in existing:
                if previous["status"] in {"completed", "failed"}:
                    continue
                receipt = json.loads(previous["receipt"])
                if (
                    previous["status"] == "running"
                    or has_submission_evidence(receipt)
                    # The ledger may still say waiting while the owner of
                    # this lease is sending the platform request.
                    or db.execute(
                        "SELECT 1 FROM eval_claim WHERE id=? AND expires>?",
                        (previous["id"], time()),
                    ).fetchone()
                ):
                    raise ValueError(
                        f"Evaluation attempt {previous['attempt']} is still active; "
                        "continue that attempt before retrying"
                    )
                # Fence off delayed callbacks from an expired claim in the
                # same transaction that supersedes its attempt.
                db.execute("DELETE FROM eval_claim WHERE id=?", (previous["id"],))
                receipt.update(
                    phase="failed",
                    reason="superseded",
                    superseded_by_attempt=attempt,
                )
                db.execute(
                    "UPDATE eval_attempt SET receipt=?, status='failed', "
                    "updated_at=unixepoch() WHERE id=?",
                    (json.dumps(receipt, ensure_ascii=False), previous["id"]),
                )
            available = (existing[0] if existing else None) or db.execute(
                f"SELECT worker FROM eval_attempt WHERE {keys} GROUP BY worker "
                "HAVING count(DISTINCT checkpoint)<10 ORDER BY min(rowid) LIMIT 1",
                scope,
            ).fetchone()
            worker = available["worker"] if available else uuid4().hex
            key = uuid4().hex
            # A scanner failure must never be observable as claimable work.
            receipt = {}
            if preparation_failure:
                receipt = {
                    "phase": "failed",
                    "failure_category": preparation_failure.category,
                    "error": preparation_failure.error,
                }
            db.execute(
                "INSERT INTO eval_attempt (id,owner,conversation,project,route,"
                "training_run,node,checkpoint,"
                "step,kind,attempt,worker,config,status,receipt) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    owner,
                    conversation,
                    project,
                    route,
                    training_run,
                    node,
                    checkpoint,
                    step,
                    kind,
                    attempt,
                    worker,
                    payload,
                    "failed" if preparation_failure else "waiting",
                    json.dumps(receipt, ensure_ascii=False),
                ),
            )
            if kind == "checkpoint" and step is not None:
                if terminal_observation and not preparation_failure and attempt == 1:
                    db.execute(
                        "INSERT INTO eval_trainer_observation(attempt_id,counters) "
                        "VALUES (?,?)",
                        (key, json.dumps(terminal_observation, allow_nan=False)),
                    )
                self._progress(
                    db,
                    (owner, conversation, project, route, training_run, node),
                    "merge",
                    step,
                    1,
                    "failed" if preparation_failure else "completed",
                    preparation_failure.category if preparation_failure else None,
                )
            return key, worker

    def terminal_receipt(self, key: str) -> dict | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT receipt FROM eval_attempt WHERE id=? "
                "AND status IN ('completed','failed')",
                (key,),
            ).fetchone()
        return json.loads(row["receipt"]) if row else None

    def claim_attempt(self, key: str, receipt: dict | None) -> str | None:
        """Atomically claim a snapshot. Slow HTTP work runs outside this transaction."""
        generation = uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT receipt,status FROM eval_attempt WHERE id=?",
                (key,),
            ).fetchone()
            if not row or row["status"] in {"failed", "completed"}:
                return None
            current = json.loads(row["receipt"])
            if receipt is not None and current != receipt:
                return None
            now = time()
            # Only the same attempt conflicts. A concurrent manual submit and
            # the monitor still cannot both send the same job or Run.
            changed = db.execute(
                "INSERT INTO eval_claim VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "generation=excluded.generation,expires=excluded.expires WHERE "
                "expires<=?",
                (key, generation, now + 900, now),
            )
            return generation if changed.rowcount else None

    def release_attempt(self, key: str, generation: str) -> None:
        with closing(self.connect()) as db, db:
            db.execute(
                "DELETE FROM eval_claim WHERE id=? AND generation=?", (key, generation)
            )

    @staticmethod
    def _progress(
        db: sqlite3.Connection,
        scope: tuple,
        phase: str,
        step: int | None,
        attempt: int,
        status: str,
        reason: str | None = None,
        pilot_step: int | None = None,
        run_id: int | None = None,
    ) -> bool:
        now = time()
        result = db.execute(
            "INSERT INTO eval_progress VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(owner,conversation,project,route,training_run,stage,step,"
            "attempt,phase) "
            "DO UPDATE SET status=excluded.status,ended_at=excluded.ended_at,"
            "reason=excluded.reason, "
            "pilot_step=coalesce(excluded.pilot_step,pilot_step),"
            "run_id=coalesce(excluded.run_id,run_id) "
            "WHERE ended_at IS NULL AND (status!=excluded.status OR reason IS NOT "
            "excluded.reason "
            "OR (excluded.pilot_step IS NOT NULL AND pilot_step IS NOT "
            "excluded.pilot_step))",
            (
                *scope,
                step if step is not None else -1,
                attempt,
                phase,
                status,
                now,
                now if status in {"completed", "failed", "skipped"} else None,
                reason,
                pilot_step,
                run_id,
            ),
        )
        return bool(result.rowcount)

    def mark_progress(
        self,
        watch: dict,
        phase: str,
        step: int | None,
        *,
        status: str,
        reason: str | None = None,
        attempt: int = 1,
    ) -> bool:
        with closing(self.connect()) as db, db:
            scope = self._summary_scope(watch)
            if phase == "submission":
                db.execute("BEGIN IMMEDIATE")
                claim = current_eval_claim.get()
                if (
                    claim
                    and not db.execute(
                        "SELECT 1 FROM eval_claim WHERE id=? AND generation=?", claim
                    ).fetchone()
                ):
                    return False
                db.execute(
                    "UPDATE eval_progress SET status='completed',ended_at=? "
                    "WHERE owner=? AND conversation=? AND project=? AND route=? "
                    "AND training_run=? AND stage=? AND step=? AND attempt=? "
                    "AND phase IN ('pilot','capacity') AND ended_at IS NULL",
                    (time(), *scope, step, attempt),
                )
            return self._progress(db, scope, phase, step, attempt, status, reason)

    def progress(
        self, owner: str, conversation: str, project: str, route: str
    ) -> list[dict]:
        with closing(self.connect()) as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT training_run,stage,nullif(step,-1) AS step,attempt,phase,"
                    "status,started_at,ended_at,reason,pilot_step,run_id "
                    "FROM eval_progress WHERE owner=? AND conversation=? AND "
                    "project=? AND route=? ORDER BY started_at,rowid",
                    (owner, conversation, project, route),
                )
            ]

    @classmethod
    def _receipt_progress(cls, db: sqlite3.Connection, key: str, receipt: dict) -> None:
        row = db.execute(
            "SELECT owner,conversation,project,route,training_run,node,step,attempt "
            "FROM eval_attempt "
            "WHERE id=? AND kind='checkpoint' AND step IS NOT NULL",
            (key,),
        ).fetchone()
        if row is None:
            return
        scope = tuple(row)[:6]
        step, attempt = row["step"], row["attempt"]
        phase = receipt.get("phase")
        failed = phase == "failed"
        run = receipt.get("run_id")
        if receipt.get("preflight_reopened") is True:
            # Count only the new CPU interval. Training can run for minutes
            # between the successful probe and its invalidation at submission.
            db.execute(
                "UPDATE eval_progress SET status='waiting',reason=?,"
                "started_at=?,ended_at=NULL WHERE owner=? AND conversation=? "
                "AND project=? AND route=? AND training_run=? AND stage=? "
                "AND step=-1 AND attempt=? AND phase='preflight' "
                "AND status='completed' AND ended_at IS NOT NULL",
                (receipt["reason"], time(), *scope, attempt),
            )
            # Binding was rejected before the platform write. A fresh submission
            # interval starts only when the repaired scorer is dispatched.
            db.execute(
                "DELETE FROM eval_progress WHERE owner=? AND conversation=? "
                "AND project=? AND route=? AND training_run=? AND stage=? "
                "AND step=? AND attempt=? AND phase='submission' "
                "AND ended_at IS NULL AND run_id IS NULL",
                (*scope, step, attempt),
            )
            return
        if receipt.get("pilot_attempt_id") and not run:
            cls._progress(
                db,
                scope,
                "pilot",
                step,
                attempt,
                "waiting",
                receipt.get("reason"),
                receipt.get("pilot_step"),
            )
        elif run or failed:
            db.execute(
                "UPDATE eval_progress SET status=?,ended_at=? WHERE owner=? AND "
                "conversation=? AND project=? AND route=? "
                "AND training_run=? AND stage=? AND step=? AND attempt=? AND "
                "phase IN ('pilot','capacity','submission') AND ended_at IS NULL",
                ("failed" if failed else "completed", time(), *scope, step, attempt),
            )
        if not run:
            if not failed and not receipt.get("pilot_attempt_id"):
                db.execute(
                    "UPDATE eval_progress SET status='waiting',reason=? WHERE owner=? "
                    "AND conversation=? AND project=? AND route=? AND training_run=? "
                    "AND stage=? AND step=? AND attempt=? AND phase='submission' "
                    "AND ended_at IS NULL",
                    (receipt.get("reason"), *scope, step, attempt),
                )
            return
        passed = phase in {"waiting_report", "report_ready"}
        cls._progress(
            db,
            scope,
            "execution",
            step,
            attempt,
            "failed" if failed else "completed" if passed else "running",
            run_id=run,
        )
        if receipt.get("scoring_verified") is True:
            cls._progress(db, scope, "verified", step, attempt, "completed", run_id=run)
            cls._progress(
                db,
                scope,
                "publish",
                step,
                attempt,
                "completed" if phase == "report_ready" else "waiting",
                receipt.get("reason"),
                run_id=run,
            )
        elif phase == "waiting_report":
            cls._progress(db, scope, "verified", step, attempt, "running", run_id=run)
        elif failed:
            db.execute(
                "UPDATE eval_progress SET status='failed',ended_at=? WHERE owner=? "
                "AND conversation=? AND project=? AND route=? "
                "AND training_run=? AND stage=? AND step=? AND attempt=? AND phase IN "
                "('verified','publish')",
                (time(), *scope, step, attempt),
            )

    def record(self, key: str, receipt: dict) -> None:
        phase = str(receipt.get("phase") or "")
        task_status = str(receipt.get("task_status") or "")
        queued = workflow_execution_state(task_status) == "pending"
        status = {
            "submitted": "waiting" if queued else "running",
            "failed": "failed",
            "report_ready": "completed",
        }.get(phase, "waiting")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            claim = current_eval_claim.get()
            if (
                claim
                and claim[0] == key
                and not db.execute(
                    "SELECT 1 FROM eval_claim WHERE id=? AND generation=?", claim
                ).fetchone()
            ):
                return
            if receipt.get("preflight_reopened") is True:
                previous = db.execute(
                    "SELECT receipt FROM eval_attempt WHERE id=?", (key,)
                ).fetchone()
                if (
                    phase != "waiting_submission"
                    or receipt.get("reason") != "preflight_in_progress"
                    or has_submission_evidence(receipt)
                    or not previous
                    or has_submission_evidence(json.loads(previous["receipt"]))
                ):
                    return
            if phase == "failed" and (
                not receipt.get("run_id") or not receipt.get("task_id")
            ):
                # An incomplete callback cannot revoke evidence of an accepted
                # Studio task and thereby authorize a second Run.
                existing = db.execute(
                    "SELECT json_extract(receipt, '$.run_id') AS run_id, "
                    "json_extract(receipt, '$.task_id') AS task_id "
                    "FROM eval_attempt WHERE id=?",
                    (key,),
                ).fetchone()
                if existing:
                    receipt = {
                        **receipt,
                        **{
                            field: existing[field]
                            for field in ("run_id", "task_id")
                            if existing[field] and not receipt.get(field)
                        },
                    }
            change = db.execute(
                "UPDATE eval_attempt SET receipt=?, status=?, "
                "workflow_id=coalesce(?,workflow_id), "
                "updated_at=unixepoch() WHERE id=? "
                "AND (receipt!=?1 OR status!=?2) "
                "AND (json_extract(receipt,'$.run_id') IS NULL OR "
                "json_extract(receipt,'$.run_id')=json_extract(?1,'$.run_id')) "
                "AND (json_extract(receipt,'$.scoring_verified') IS NOT 1 OR "
                "json_extract(?1,'$.scoring_verified')=1 OR ?2='failed') "
                "AND (json_extract(?1,'$.pilot_attempt_id') IS NULL OR "
                "(json_extract(receipt,'$.job_id') IS NULL AND "
                "json_extract(receipt,'$.run_id') IS NULL AND "
                "coalesce(json_extract(receipt,'$.phase'),'') NOT IN "
                "('creating_job','creating_run'))) "
                "AND (status NOT IN ('completed','failed') "
                "OR (status='completed' AND ?) "
                # An inspected legacy report may change presentation only.
                "OR (status='completed' "
                "AND json_extract(receipt,'$.report_layout')='pcb' "
                "AND json_extract(?1,'$.report_layout')='multimodal' "
                "AND json_remove(receipt,'$.report_layout',"
                "'$.report_browser_validation',"
                "'$.hosted_template_sha256')=json_remove(?1,'$.report_layout',"
                "'$.report_browser_validation','$.hosted_template_sha256')))",
                (
                    json.dumps(receipt, ensure_ascii=False),
                    status,
                    receipt.get("workflow_id"),
                    key,
                    phase == "failed"
                    and receipt.get("result_validation_failed") is True,
                ),
            )

            if change.rowcount:
                self._receipt_progress(db, key, receipt)

                if claim and claim[0] == key and phase == "failed":
                    self._queue_run_successor(db, key, receipt)

    @classmethod
    def _queue_run_successor(
        cls, db: sqlite3.Connection, key: str, receipt: dict
    ) -> None:
        """Keep the rejected Run and enqueue its successor in the same transaction."""
        row = db.execute(
            "SELECT * FROM eval_attempt WHERE id=? AND kind='checkpoint' "
            "AND step IS NOT NULL AND workflow_id IS NULL",
            (key,),
        ).fetchone()
        if not row:
            return
        pending = deferred_run_submission(receipt, row["attempt"])
        if pending is None:
            return
        config = json.loads(row["config"])
        if config.get("attempt") != row["attempt"]:
            return
        config["attempt"] += 1
        successor = uuid4().hex
        created = db.execute(
            "INSERT INTO eval_attempt (id, owner, conversation, project, route, "
            "training_run, node, checkpoint, step, kind, attempt, worker, "
            "config, receipt) "
            "SELECT ?, owner, conversation, project, route, training_run, node, "
            "checkpoint, step, kind, attempt+1, worker, ?, ? FROM eval_attempt a "
            "WHERE a.id=? AND NOT EXISTS (SELECT 1 FROM eval_attempt b "
            "WHERE (b.conversation,b.project,b.route,b.training_run, "
            "b.node,b.kind,b.checkpoint) "
            "= (a.conversation,a.project,a.route,a.training_run, "
            "a.node,a.kind,a.checkpoint) "
            "AND b.attempt>a.attempt)",
            (
                successor,
                json.dumps(config, sort_keys=True, ensure_ascii=False),
                json.dumps(pending),
                key,
            ),
        )
        if created.rowcount:
            cls._receipt_progress(db, successor, pending)

    def trainer_observation(
        self, owner: str, conversation: str, project: str, route: str, training_run: str
    ) -> dict | None:
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT a.checkpoint,a.step,o.counters FROM eval_attempt a "
                "JOIN eval_trainer_observation o ON o.attempt_id=a.id "
                "WHERE a.owner=? AND a.conversation=? AND a.project=? AND a.route=? "
                "AND a.training_run=? AND a.kind='checkpoint' AND a.attempt=1 LIMIT 2",
                (owner, conversation, project, route, training_run),
            ).fetchall()
        if len(rows) != 1:
            return None
        row = rows[0]
        return {
            **json.loads(row["counters"]),
            "path": row["checkpoint"],
            "step": row["step"],
        }

    def attempts(
        self, owner: str, conversation: str, project: str, route: str
    ) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT id,training_run,kind,step,attempt,worker,node,checkpoint,"
                "config,receipt,status,updated_at FROM eval_attempt "
                "WHERE owner=? AND conversation=? AND project=? AND route=? "
                "ORDER BY rowid",
                (owner, conversation, project, route),
            )
            return [
                {
                    **dict(row),
                    "config": json.loads(row["config"]),
                    "receipt": json.loads(row["receipt"]),
                }
                for row in rows
            ]

    def checkpoint_overview(
        self, owner: str, conversation: str, project: str, route: str
    ) -> tuple[int, list[dict]]:
        """Return recent receipts without loading worker configurations or logs."""
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT id,training_run,kind,step,attempt,receipt,status,updated_at,"
                " count(*) OVER () AS total FROM eval_attempt "
                "WHERE owner=? AND conversation=? AND project=? AND route=? "
                "AND kind='checkpoint' ORDER BY updated_at DESC, rowid DESC LIMIT 16",
                (owner, conversation, project, route),
            ).fetchall()
        return (rows[0]["total"] if rows else 0), [
            {**dict(row), "receipt": json.loads(row["receipt"])}
            for row in reversed(rows)
        ]

    def has_active_attempts(self, owner: str, conversation: str, route: str) -> bool:
        with closing(self.connect()) as db:
            pending_watch = db.execute(
                "SELECT 1 FROM eval_watch AS watch "
                "WHERE owner=? AND conversation=? AND route=? "
                "AND NOT EXISTS (SELECT 1 FROM eval_summary AS summary "
                "WHERE summary.owner=watch.owner AND summary.project=watch.project "
                "AND summary.conversation=watch.conversation "
                "AND summary.route=watch.route "
                "AND summary.training_run=watch.training_run "
                "AND summary.stage=json_extract(watch.config, '$.node_id')) LIMIT 1",
                (owner, conversation, route),
            ).fetchone()
            if pending_watch:
                return True
            summaries = db.execute(
                "SELECT result FROM eval_summary "
                "WHERE owner=? AND conversation=? AND route=?",
                (owner, conversation, route),
            ).fetchall()
            rows = db.execute(
                "SELECT status FROM eval_attempt AS current "
                "WHERE owner=? AND conversation=? AND route=? "
                "AND NOT EXISTS (SELECT 1 FROM eval_attempt AS newer "
                "WHERE newer.conversation=current.conversation "
                "AND newer.project=current.project AND newer.route=current.route "
                "AND newer.training_run=current.training_run "
                "AND newer.node=current.node AND newer.kind=current.kind "
                "AND newer.checkpoint=current.checkpoint "
                "AND newer.attempt>current.attempt)",
                (owner, conversation, route),
            ).fetchall()
        for row in summaries:
            summary = json.loads(row["result"])
            if legacy_summary_parse_failure(summary):
                return True
            if summary.get("error"):
                continue
            ranking = rank_checkpoint_reports(
                summary.get("reports", []),
                approved_order=(
                    summary.get("ranking_order")
                    if summary.get("selection_criteria_sha256")
                    else None
                ),
            )
            if (
                ranking is not None
                and summary.get("selected_step") not in ranking["eligible_steps"]
            ):
                return True
        return any(row["status"] not in {"completed", "failed"} for row in rows)

    def has_managed_success_event(self, key: str) -> bool:
        """A task-level notification is a polling hint, never proof of a result."""
        uri = self.path.absolute().as_uri() + "?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=0)) as db:
                row = db.execute(
                    """
                    SELECT 1 FROM eval_attempt a
                    JOIN eval_watch w USING (
                        owner,conversation,project,route,training_run
                    )
                    JOIN eval_event e ON e.route=a.route AND e.workflow_id IN (
                        a.workflow_id, CAST(json_extract(a.receipt,'$.task_id') AS TEXT)
                    )
                    WHERE a.id=? AND a.kind='checkpoint'
                      AND json_extract(w.config,'$.managed')=1
                      AND json_extract(w.config,'$.node_id')=a.node
                      AND e.node IS NULL
                      AND json_extract(e.payload,'$.status')='Succeeded'
                    LIMIT 1
                    """,
                    (key,),
                ).fetchone()
        except sqlite3.OperationalError:
            # Never delay a status GET while this optional lookup is locked.
            return False
        return row is not None

    def add_event(
        self,
        *,
        route: str,
        workflow_id: str,
        owner: str,
        message_id: str,
        node: str | None,
        payload: dict,
        task_id: str | None = None,
    ) -> bool:
        # An unsourced out_id cannot bind an arbitrary platform task to a project.
        with closing(self.connect()) as db, db:
            match = db.execute(
                "SELECT conversation FROM eval_attempt WHERE route=? "
                "AND COALESCE("
                "CAST(json_extract(receipt, '$.platform_user_id') AS TEXT), owner)=? "
                "AND (workflow_id=? OR "
                "(CAST(json_extract(receipt, '$.task_id') AS TEXT)=? "
                "AND (workflow_id IS NULL OR workflow_id=? OR ?=?)))",
                (
                    route,
                    owner,
                    workflow_id,
                    task_id or workflow_id,
                    workflow_id,
                    task_id or workflow_id,
                    workflow_id,
                ),
            ).fetchall()
            if len(match) != 1:
                return False
            inserted = db.execute(
                "INSERT OR IGNORE INTO eval_event VALUES (?,?,?,?,?)",
                (
                    route,
                    workflow_id,
                    message_id,
                    node,
                    json.dumps(payload, ensure_ascii=False),
                ),
            ).rowcount
        if inserted and self._on_event is not None:
            self._on_event(match[0]["conversation"])
        return True

    def watch(
        self,
        owner: str,
        conversation: str,
        project: str,
        route: str,
        training_run: str,
        training_node: str,
        directory: str,
        config: dict,
    ) -> None:
        scope = (owner, conversation, project, route, training_run, training_node)
        spec = json.dumps(config, sort_keys=True, ensure_ascii=False)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if (
                config.get("managed")
                and db.execute(
                    "SELECT 1 FROM eval_watch WHERE owner=? AND route=? "
                    "AND directory=? AND (conversation<>? OR project<>? "
                    "OR training_run<>? OR training_node<>?)",
                    (
                        owner,
                        route,
                        directory,
                        conversation,
                        project,
                        training_run,
                        training_node,
                    ),
                ).fetchone()
            ):
                raise ValueError(
                    "Use a fresh checkpoint directory for each training attempt"
                )
            row = db.execute(
                "SELECT directory,config FROM eval_watch WHERE owner=? "
                "AND conversation=? AND project=? AND route=? "
                "AND training_run=? AND training_node=?",
                scope,
            ).fetchone()
            if row and (row["directory"], row["config"]) != (directory, spec):
                raise ValueError(
                    "Training watch configuration is frozen. Do not replace the Watch. "
                    "For failed frozen Reward runs use operation=retry_failed "
                    "with training_run only. For other checkpoint retries use "
                    "operation=submit with original inputs and the next attempt."
                )
            db.execute(
                "INSERT OR IGNORE INTO eval_watch VALUES(?,?,?,?,?,?,?,?)",
                (*scope, directory, spec),
            )

    def inherit_watch_samples(self, watch: dict, sample_data: str, layout: str) -> bool:
        """Fill an omitted Init descriptor only before the first Eval attempt."""
        config = watch["config"]
        path = config.get("sample_data", "")
        if (
            not config.get("managed")
            or not config.get("frozen_reward")
            or not path.startswith("/")
            or json.loads(sample_data).get("dataset_path") != path
        ):
            return False
        updated = {**config, "sample_data": sample_data, "layout": layout}
        with closing(self.connect()) as db, db:
            result = db.execute(
                """
                UPDATE eval_watch SET config=:updated
                WHERE owner=:owner AND conversation=:conversation AND project=:project
                  AND route=:route AND training_run=:training_run
                  AND training_node=:training_node AND directory=:directory
                  AND config=:original AND NOT EXISTS (
                    SELECT 1 FROM eval_attempt WHERE owner=:owner
                    AND conversation=:conversation AND project=:project
                    AND route=:route AND training_run=:training_run
                  )
                """,
                {
                    **watch,
                    "updated": json.dumps(updated, sort_keys=True, ensure_ascii=False),
                    "original": json.dumps(config, sort_keys=True, ensure_ascii=False),
                },
            )
            return result.rowcount == 1

    def watches(
        self, owner: str, route: str, *, conversation: str | None = None
    ) -> list[dict]:
        query = "SELECT * FROM eval_watch WHERE owner=? AND route=?"
        params = [owner, route]
        if conversation:
            query += " AND conversation=?"
            params.append(conversation)
        with closing(self.connect()) as db:
            return [
                {**dict(r), "config": json.loads(r["config"])}
                for r in db.execute(query, params)
            ]

    @staticmethod
    def _summary_scope(watch: dict) -> tuple:
        return (
            watch["owner"],
            watch["conversation"],
            watch["project"],
            watch["route"],
            watch["training_run"],
            watch["config"]["node_id"],
        )

    def summary(self, watch: dict) -> dict | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT result FROM eval_summary WHERE owner=? AND conversation=? "
                "AND project=? AND route=? AND training_run=? AND stage=?",
                self._summary_scope(watch),
            ).fetchone()
            return json.loads(row["result"]) if row else None

    def remember_watch_steps(self, watch: dict, steps: set[int]) -> set[int]:
        scope = self._summary_scope(watch)
        with closing(self.connect()) as db, db:
            db.executemany(
                "INSERT OR IGNORE INTO eval_watch_step VALUES(?,?,?,?,?,?,?)",
                ((*scope, step) for step in steps),
            )
            return {
                row["step"]
                for row in db.execute(
                    "SELECT step FROM eval_watch_step WHERE owner=? AND conversation=? "
                    "AND project=? AND route=? AND training_run=? AND stage=?",
                    scope,
                )
            }

    @staticmethod
    def _write_summary(db: sqlite3.Connection, scope: tuple, result: dict) -> None:
        db.execute(
            "INSERT INTO eval_summary VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(owner,conversation,project,route,training_run,stage) "
            "DO UPDATE SET result=excluded.result",
            (*scope, json.dumps(result, ensure_ascii=False)),
        )

    def record_summary(self, watch: dict, result: dict) -> None:
        with closing(self.connect()) as db, db:
            self._write_summary(db, self._summary_scope(watch), result)

    def reserve_summary_draft(self, watch: dict, input_key: str) -> bool:
        """Charge the first model call without owning the publication lease.

        A draft cannot supersede a publisher, write a summary or prevent the
        normal claim after a restart. Only the reservation survives a crash.
        """
        scope = json.dumps(self._summary_scope(watch))
        with closing(self.connect()) as db, db:
            return bool(
                db.execute(
                    "INSERT INTO eval_summary_execution "
                    "(scope,input_key,generation,observed_at_ns,lease_until,"
                    "budget_until,attempts,is_current) VALUES(?,?,'draft',0,0,?,1,0) "
                    "ON CONFLICT(scope,input_key) DO NOTHING",
                    (scope, input_key, time() + 240),
                ).rowcount
            )

    def cancel_unstarted_draft(self, watch: dict, input_key: str) -> None:
        """Release only the unconsumed reservation, never a real generation."""
        with closing(self.connect()) as db, db:
            db.execute(
                "DELETE FROM eval_summary_execution WHERE scope=? AND input_key=? "
                "AND generation='draft' AND is_current=0 AND attempts=1 "
                "AND next_retry_at=0",
                (json.dumps(self._summary_scope(watch)), input_key),
            )

    def defer_summary_draft(
        self, watch: dict, input_key: str, not_before: float
    ) -> None:
        """Honor a provider's backoff even if the monitor restarts."""
        with closing(self.connect()) as db, db:
            db.execute(
                "UPDATE eval_summary_execution SET next_retry_at=max(next_retry_at,?) "
                "WHERE scope=? AND input_key=? AND generation='draft' AND is_current=0",
                (not_before, json.dumps(self._summary_scope(watch)), input_key),
            )

    def claim_summary(
        self, watch: dict, input_key: str, observed_at_ns: int
    ) -> CheckpointSummaryClaim | None:
        scope = json.dumps(self._summary_scope(watch))
        generation = uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time()
            current = db.execute(
                "SELECT * FROM eval_summary_execution WHERE scope=? AND is_current=1",
                (scope,),
            ).fetchone()
            if current is not None and current["observed_at_ns"] > observed_at_ns:
                return None
            previous = db.execute(
                "SELECT * FROM eval_summary_execution WHERE scope=? AND input_key=?",
                (scope, input_key),
            ).fetchone()
            draft = previous is not None and previous["generation"] == "draft"
            if previous:
                if (
                    previous["terminal"]
                    or max(previous["lease_until"], previous["next_retry_at"]) > now
                ):
                    return None
                if not draft and (
                    previous["attempts"] >= 2 or previous["budget_until"] <= now
                ):
                    db.execute(
                        "UPDATE eval_summary_execution SET terminal=1 "
                        "WHERE scope=? AND input_key=?",
                        (scope, input_key),
                    )
                    if previous["is_current"]:
                        self._write_summary(
                            db,
                            self._summary_scope(watch),
                            {
                                "error": "checkpoint_summary_budget_exhausted",
                                "summary_input_key": input_key,
                            },
                        )
                    return None
            # Waiting for the HTML publisher must not consume the final
            # attempt's deadline. The draft already counts as attempt one.
            budget = previous["budget_until"] if previous and not draft else now + 240
            db.execute(
                "UPDATE eval_summary_execution SET is_current=0 "
                "WHERE scope=? AND is_current=1",
                (scope,),
            )
            db.execute(
                "INSERT INTO eval_summary_execution "
                "(scope,input_key,generation,observed_at_ns,"
                "lease_until,budget_until,is_current) "
                "VALUES(?,?,?,?,?,?,1) ON CONFLICT(scope,input_key) DO UPDATE SET "
                "generation=excluded.generation,"
                "observed_at_ns=excluded.observed_at_ns, "
                "budget_until=excluded.budget_until,"
                "lease_until=excluded.lease_until, is_current=1",
                (
                    scope,
                    input_key,
                    generation,
                    observed_at_ns,
                    # Adopting a draft skips reserve_summary_attempt. Allow
                    # the same materialization window as a regular analysis.
                    min(now + (205 if draft else 30), budget),
                    budget,
                ),
            )
        return CheckpointSummaryClaim(input_key, generation, budget, draft)

    def reserve_summary_attempt(
        self, watch: dict, claim: CheckpointSummaryClaim, model_deadline_ms: int
    ) -> int | None:
        scope = json.dumps(self._summary_scope(watch))
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time()
            row = db.execute(
                "UPDATE eval_summary_execution SET attempts=attempts+1, "
                "lease_until=?, next_retry_at=0 "
                "WHERE scope=? AND input_key=? AND generation=? AND is_current=1 "
                "AND terminal=0 AND attempts<2 AND lease_until>? AND budget_until>? "
                "AND next_retry_at<=? "
                "RETURNING attempts",
                (
                    min(claim.budget_until + 20, now + model_deadline_ms / 1000 + 25),
                    scope,
                    claim.input_key,
                    claim.generation,
                    now,
                    now + model_deadline_ms / 1000,
                    now,
                ),
            ).fetchone()
        return int(row["attempts"]) if row else None

    def defer_summary_retry(
        self, watch: dict, claim: CheckpointSummaryClaim, not_before: float
    ) -> bool:
        scope = json.dumps(self._summary_scope(watch))
        with closing(self.connect()) as db, db:
            updated = db.execute(
                "UPDATE eval_summary_execution SET next_retry_at=?, "
                "lease_until=max(lease_until,?) WHERE scope=? AND input_key=? "
                "AND generation=? AND is_current=1 AND terminal=0 AND attempts<2 "
                "AND lease_until>? AND budget_until>?",
                (
                    not_before,
                    min(not_before + 30, claim.budget_until + 20),
                    scope,
                    claim.input_key,
                    claim.generation,
                    time(),
                    not_before,
                ),
            ).rowcount
        return bool(updated)

    @classmethod
    def _reports_still_current(
        cls, db: sqlite3.Connection, watch: dict, reports: list[dict]
    ) -> bool:
        """Fence late validation failures, new checkpoints and superseding attempts."""
        scope = cls._summary_scope(watch)
        steps = {
            row["step"]
            for row in db.execute(
                "SELECT step FROM eval_watch_step WHERE owner=? AND conversation=? "
                "AND project=? AND route=? AND training_run=? AND stage=?",
                scope,
            )
        }
        expected = {r["step"]: (r["attempt_id"], "completed") for r in reports}
        if not steps <= expected.keys():
            return False
        # Completed receipts are immutable except presentation updates and
        # explicit revocation. Alias counters are independent; use row order.
        nodes = {scope[-1], *watch["config"].get("node_aliases", [])}
        latest = {
            row["step"]: (row["id"], row["status"])
            for row in db.execute(
                "SELECT id,step,node,status FROM eval_attempt WHERE owner=? "
                "AND conversation=? AND project=? AND route=? AND training_run=? "
                "AND kind='checkpoint' ORDER BY rowid",
                scope[:-1],
            )
            if row["node"] in nodes
        }
        return latest == expected

    def finish_summary(
        self, watch: dict, claim: CheckpointSummaryClaim, result: dict
    ) -> bool:
        watch_scope = self._summary_scope(watch)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            updated = db.execute(
                "UPDATE eval_summary_execution SET terminal=1 WHERE scope=? "
                "AND input_key=? AND generation=? AND is_current=1 AND terminal=0 "
                "AND lease_until>?",
                (json.dumps(watch_scope), claim.input_key, claim.generation, time()),
            ).rowcount
            if updated:
                if (
                    not result.get("error")
                    and result.get("reports")
                    and watch["config"].get("managed")
                    and not self._reports_still_current(db, watch, result["reports"])
                ):
                    return False
                self._write_summary(db, watch_scope, result)
        return bool(updated)
