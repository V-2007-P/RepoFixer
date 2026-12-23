"""SQLite persistence for M4 execution reports and run-to-approval links."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.execution.models import FinalExecutionReport

ExecutionRecordStatus = Literal["running", "succeeded", "failed"]


class ExecutionConflictError(RuntimeError):
    """Raised when duplicate or concurrent execution is attempted for a run."""


class RunExecutionRecord(BaseModel):
    """Persistent M4 execution record bound to a patch run, commit, and patch SHA-256."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    repository_id: UUID
    commit_sha: str
    patch_sha256: str
    status: ExecutionRecordStatus = "running"
    report: FinalExecutionReport | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


class SqliteExecutionStore:
    """Thread-safe, durable SQLite store for M4 execution results and run approval links."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._db_path.parent, 0o700)
        except OSError:
            pass
        self._init_schema()
        self._enforce_permissions()

    def _enforce_permissions(self) -> None:
        try:
            if self._db_path.exists():
                os.chmod(self._db_path, 0o600)
        except OSError:
            pass

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS patch_executions (
                    run_id TEXT PRIMARY KEY,
                    repository_id TEXT NOT NULL,
                    owner_user_id TEXT,
                    commit_sha TEXT NOT NULL,
                    patch_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error_code TEXT,
                    error_message TEXT,
                    report_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            exec_cols = {row[1] for row in conn.execute("PRAGMA table_info(patch_executions)").fetchall()}
            if "owner_user_id" not in exec_cols:
                conn.execute("ALTER TABLE patch_executions ADD COLUMN owner_user_id TEXT")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_approvals (
                    run_id TEXT PRIMARY KEY,
                    approval_id TEXT NOT NULL,
                    owner_user_id TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            ra_cols = {row[1] for row in conn.execute("PRAGMA table_info(run_approvals)").fetchall()}
            if "owner_user_id" not in ra_cols:
                conn.execute("ALTER TABLE run_approvals ADD COLUMN owner_user_id TEXT")

    def claim_execution(
        self,
        *,
        run_id: UUID,
        repository_id: UUID,
        commit_sha: str,
        patch_sha256: str,
    ) -> RunExecutionRecord:
        now = _utc_now()
        now_iso = now.isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM patch_executions WHERE run_id = ?",
                    (str(run_id),),
                ).fetchone()
                if existing is not None:
                    if existing["status"] == "running":
                        raise ExecutionConflictError("execution is already running for this patch run")
                    if (
                        existing["status"] == "succeeded"
                        and existing["patch_sha256"] == patch_sha256
                        and existing["commit_sha"] == commit_sha
                    ):
                        raise ExecutionConflictError("patch has already been executed successfully for this run")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO patch_executions (
                        run_id, repository_id, commit_sha, patch_sha256,
                        status, error_code, error_message, report_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'running', NULL, NULL, NULL, ?, ?)
                    """,
                    (str(run_id), str(repository_id), commit_sha, patch_sha256, now_iso, now_iso),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._enforce_permissions()
        return RunExecutionRecord(
            run_id=run_id,
            repository_id=repository_id,
            commit_sha=commit_sha,
            patch_sha256=patch_sha256,
            status="running",
            created_at=now,
            updated_at=now,
        )

    def complete_execution(self, run_id: UUID, report: FinalExecutionReport) -> RunExecutionRecord:
        now = _utc_now()
        now_iso = now.isoformat()
        succeeded = (
            report.final_status == "success"
            and report.patch_application_status == "applied"
            and report.execution_status == "passed"
        )
        status: ExecutionRecordStatus = "succeeded" if succeeded else "failed"
        error_code = None if succeeded else (report.provisioning_error_code or report.failure_category)
        if succeeded:
            error_message = None
        elif report.provisioning_error_code and report.execution_status == "not_run":
            last_msg = (
                report.attempts[-1].failure.message
                if report.attempts and report.attempts[-1].failure is not None
                else None
            )
            error_message = last_msg or f"dependency provisioning failed ({error_code})"
        else:
            error_message = (
                f"test execution {report.execution_status}"
                if report.execution_status
                else "execution failed"
            )
        report_json = report.model_dump_json()
        final_patch_sha256: str | None = None
        if succeeded and report.final_patch is not None:
            from hashlib import sha256
            final_patch_sha256 = sha256(report.final_patch.unified_diff.encode("utf-8")).hexdigest()

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if final_patch_sha256 is not None:
                    conn.execute(
                        """
                        UPDATE patch_executions
                        SET status = ?, patch_sha256 = ?, error_code = ?, error_message = ?, report_json = ?, updated_at = ?
                        WHERE run_id = ?
                        """,
                        (status, final_patch_sha256, error_code, error_message, report_json, now_iso, str(run_id)),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE patch_executions
                        SET status = ?, error_code = ?, error_message = ?, report_json = ?, updated_at = ?
                        WHERE run_id = ?
                        """,
                        (status, error_code, error_message, report_json, now_iso, str(run_id)),
                    )
                row = conn.execute(
                    "SELECT * FROM patch_executions WHERE run_id = ?",
                    (str(run_id),),
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        if row is None:
            raise KeyError(f"execution record {run_id} not found")
        return self._row_to_record(row)

    def fail_execution(self, run_id: UUID, *, error_code: str, error_message: str) -> RunExecutionRecord:
        now = _utc_now()
        now_iso = now.isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE patch_executions
                    SET status = 'failed', error_code = ?, error_message = ?, updated_at = ?
                    WHERE run_id = ?
                    """,
                    (error_code, error_message, now_iso, str(run_id)),
                )
                row = conn.execute(
                    "SELECT * FROM patch_executions WHERE run_id = ?",
                    (str(run_id),),
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        if row is None:
            raise KeyError(f"execution record {run_id} not found")
        return self._row_to_record(row)

    def get_execution(self, run_id: UUID) -> RunExecutionRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM patch_executions WHERE run_id = ?",
                (str(run_id),),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def link_approval(self, run_id: UUID, approval_id: UUID) -> None:
        now_iso = _utc_now().isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO run_approvals (run_id, approval_id, updated_at) VALUES (?, ?, ?)",
                    (str(run_id), str(approval_id), now_iso),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_approval_id(self, run_id: UUID) -> UUID | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT approval_id FROM run_approvals WHERE run_id = ?",
                (str(run_id),),
            ).fetchone()
        return UUID(row["approval_id"]) if row is not None else None

    def reconcile_startup(self) -> int:
        now_iso = _utc_now().isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    UPDATE patch_executions
                    SET status = 'failed',
                        error_code = 'interrupted_by_restart',
                        error_message = 'Execution was interrupted by a backend restart.',
                        updated_at = ?
                    WHERE status = 'running'
                    """,
                    (now_iso,),
                )
                conn.execute("COMMIT")
                return cur.rowcount
            except Exception:
                conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> RunExecutionRecord:
        report = (
            FinalExecutionReport.model_validate_json(row["report_json"])
            if row["report_json"]
            else None
        )
        return RunExecutionRecord(
            run_id=UUID(row["run_id"]),
            repository_id=UUID(row["repository_id"]),
            commit_sha=row["commit_sha"],
            patch_sha256=row["patch_sha256"],
            status=row["status"],
            report=report,
            error_code=row["error_code"],
            error_message=row["error_message"],
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )
