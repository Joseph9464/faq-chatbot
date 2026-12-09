"""Workspace-scoped workflow state, with one-time transactional approvals."""

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


class RunLedger:
    def __init__(self, path: Path, approval_ttl: int):
        self.path = path
        self.approval_ttl = approval_ttl
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    workspace TEXT NOT NULL,
                    status TEXT NOT NULL,
                    route TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    trace TEXT NOT NULL,
                    pending_input TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS runs_workspace_created
                ON runs(workspace, created_at DESC)
            """)
            db.execute(
                "UPDATE runs SET status='failed', updated_at=? WHERE status='running'",
                (time.time(),),
            )

    @contextmanager
    def _connection(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def _expire(self, db: sqlite3.Connection) -> None:
        now = time.time()
        db.execute(
            """
            UPDATE runs SET status='expired', pending_input=NULL, updated_at=?
            WHERE status='approval_required' AND updated_at < ?
            """,
            (now, now - self.approval_ttl),
        )

    def save(self, workspace: str, result: dict, arguments: dict) -> str:
        run_id = str(uuid4())
        now = time.time()
        pending = None
        if result["status"] == "approval_required":
            pending = json.dumps({"arguments": arguments, "summary": result["approval_summary"]})
        with self._connection() as db:
            self._expire(db)
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    workspace,
                    result["status"],
                    result["route"],
                    result["mode"],
                    json.dumps(result["trace"]),
                    pending,
                    now,
                    now,
                ),
            )
        return run_id

    def claim(self, workspace: str, run_id: str, approve: bool) -> tuple[str, dict]:
        status = "running" if approve else "denied"
        with self._connection() as db:
            # The expiration update starts the write transaction before reading the decision.
            self._expire(db)
            run = db.execute(
                "SELECT * FROM runs WHERE workspace=? AND id=?", (workspace, run_id)
            ).fetchone()
            if run is None:
                return "missing", {}
            if run["status"] != "approval_required":
                return "conflict", {}
            trace = json.loads(run["trace"])
            approval_status = "approved" if approve else "denied"
            trace.append({"agent": "Human Approval", "status": approval_status, "duration_ms": 0.0})
            db.execute(
                "UPDATE runs SET status=?, pending_input=NULL, trace=?, updated_at=? WHERE id=?",
                (status, json.dumps(trace), time.time(), run_id),
            )
        return status, {
            "arguments": json.loads(run["pending_input"])["arguments"] if approve else {},
            "route": run["route"],
            "mode": run["mode"],
            "trace": trace,
        }

    def finish(self, workspace: str, run_id: str, result: dict) -> None:
        with self._connection() as db:
            db.execute(
                """
                UPDATE runs SET status=?, route=?, mode=?, trace=?, updated_at=?
                WHERE workspace=? AND id=? AND status='running'
                """,
                (
                    result["status"],
                    result["route"],
                    result["mode"],
                    json.dumps(result["trace"]),
                    time.time(),
                    workspace,
                    run_id,
                ),
            )

    def list(self, workspace: str) -> list[dict]:
        with self._connection() as db:
            self._expire(db)
            rows = db.execute(
                """
                SELECT id, status, route, mode, trace, created_at, updated_at, pending_input
                FROM runs WHERE workspace=? ORDER BY created_at DESC LIMIT 100
                """,
                (workspace,),
            ).fetchall()
        return [
            {
                "run_id": row["id"],
                "status": row["status"],
                "route": row["route"],
                "mode": row["mode"],
                "trace": json.loads(row["trace"]),
                "created_at": datetime.fromtimestamp(row["created_at"], UTC).isoformat(),
                "updated_at": datetime.fromtimestamp(row["updated_at"], UTC).isoformat(),
                "approval_summary": (
                    json.loads(row["pending_input"])["summary"] if row["pending_input"] else None
                ),
            }
            for row in rows
        ]

    def counts(self, workspace: str) -> tuple[int, int]:
        with self._connection() as db:
            self._expire(db)
            row = db.execute(
                """
                SELECT COUNT(*) AS total,
                   COALESCE(SUM(status='approval_required'), 0) AS pending
                FROM runs WHERE workspace=?
                """,
                (workspace,),
            ).fetchone()
        return row["total"], row["pending"]
