"""Persistent SQLite storage for M6.3 intelligent patch-generation runs."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

from app.agents.models import IssueInput, PatchRunRecord, PatchRunStatus, WorkflowResult
from app.core.errors import PatchRunNotFoundError, QueueFullError


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _issue_hash(issue: IssueInput) -> str:
    payload = f"{issue.title}\n{issue.description}\n{','.join(issue.labels)}\n{issue.issue_url or ''}"
    return sha256(payload.encode("utf-8")).hexdigest()


class SqlitePatchRunStore:
    """Thread- and process-safe SQLite store for patch-generation runs."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._db_path.parent, 0o700)
        except OSError:
            pass
        self._lock = threading.Lock()
        self._init_schema()
        self._enforce_permissions()

    def _enforce_permissions(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            target = Path(f"{self._db_path}{suffix}")
            if target.exists():
                try:
                    os.chmod(target, 0o600)
                except OSError:
                    pass

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        for attempt in range(5):
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS patch_runs (
                        run_id TEXT PRIMARY KEY,
                        repository_id TEXT NOT NULL,
                        owner_user_id TEXT,
                        commit_sha TEXT NOT NULL,
                        issue_hash TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        issue_json TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                run_cols = {row[1] for row in conn.execute("PRAGMA table_info(patch_runs)").fetchall()}
                if "owner_user_id" not in run_cols:
                    conn.execute("ALTER TABLE patch_runs ADD COLUMN owner_user_id TEXT")
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_patch_runs_repo_status
                    ON patch_runs (repository_id, status)
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_patch_runs_created
                    ON patch_runs (created_at DESC)
                    """
                )
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_patch_runs_active_dedup
                    ON patch_runs (repository_id, commit_sha, issue_hash)
                    WHERE status IN ('queued', 'running')
                    """
                )
                conn.execute("COMMIT")
                return
            except sqlite3.OperationalError:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
            finally:
                conn.close()
                self._enforce_permissions()

    def enqueue_run(
        self,
        *,
        repository_id: UUID,
        commit_sha: str,
        issue: IssueInput,
        max_pending_runs: int,
        owner_user_id: str | None = None,
    ) -> tuple[PatchRunRecord, bool]:
        now = _utc_now()
        digest = _issue_hash(issue)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    """
                    SELECT payload_json FROM patch_runs
                    WHERE repository_id = ? AND commit_sha = ? AND issue_hash = ?
                      AND status IN ('queued', 'running')
                    """,
                    (str(repository_id), commit_sha, digest),
                ).fetchone()
                if existing is not None:
                    conn.execute("COMMIT")
                    return PatchRunRecord.model_validate_json(existing[0]), False

                pending_count = conn.execute(
                    "SELECT COUNT(*) FROM patch_runs WHERE status IN ('queued', 'running')"
                ).fetchone()[0]
                if pending_count >= max_pending_runs:
                    conn.execute("ROLLBACK")
                    raise QueueFullError("patch generation queue is full")

                record = PatchRunRecord(
                    run_id=uuid4(),
                    repository_id=repository_id,
                    commit_sha=commit_sha,
                    issue_title=issue.title,
                    issue_url=issue.issue_url,
                    status="queued",
                    created_at=now,
                    updated_at=now,
                )
                conn.execute(
                    """
                    INSERT INTO patch_runs (
                        run_id, repository_id, owner_user_id, commit_sha, issue_hash, status,
                        created_at, updated_at, issue_json, payload_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(record.run_id),
                        str(repository_id),
                        owner_user_id,
                        commit_sha,
                        digest,
                        record.status,
                        now.isoformat(),
                        now.isoformat(),
                        issue.model_dump_json(),
                        record.model_dump_json(),
                    ),
                )
                conn.execute("COMMIT")
                return record, True
            except QueueFullError:
                raise
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
                self._enforce_permissions()

    def claim_run(self, run_id: UUID) -> tuple[PatchRunRecord, IssueInput] | None:
        now = _utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT status, issue_json, payload_json FROM patch_runs WHERE run_id = ?",
                    (str(run_id),),
                ).fetchone()
                if row is None or row[0] != "queued":
                    conn.execute("COMMIT")
                    return None
                issue = IssueInput.model_validate_json(row[1])
                current = PatchRunRecord.model_validate_json(row[2])
                updated = current.model_copy(update={"status": "running", "updated_at": now})
                conn.execute(
                    """
                    UPDATE patch_runs
                    SET status = 'running', updated_at = ?, payload_json = ?
                    WHERE run_id = ? AND status = 'queued'
                    """,
                    (now.isoformat(), updated.model_dump_json(), str(run_id)),
                )
                conn.execute("COMMIT")
                return updated, issue
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
                self._enforce_permissions()

    def complete_run(self, run_id: UUID, result: WorkflowResult) -> PatchRunRecord:
        now = _utc_now()
        terminal_status: PatchRunStatus = (
            "failed" if result.status in {"failed", "retry_exhausted"} else "completed"
        )
        error_code = (result.error_code or result.status) if terminal_status == "failed" else None
        error_message = (result.failure_reason or "patch generation failed")[:500] if terminal_status == "failed" else None
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT payload_json FROM patch_runs WHERE run_id = ?",
                    (str(run_id),),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    raise PatchRunNotFoundError("patch run not found")
                current = PatchRunRecord.model_validate_json(row[0])
                if current.status in {"completed", "failed"}:
                    conn.execute("COMMIT")
                    return current
                updated = current.model_copy(
                    update={
                        "status": terminal_status,
                        "workflow_result": result,
                        "error_code": error_code,
                        "error_message": error_message,
                        "updated_at": now,
                    }
                )
                conn.execute(
                    """
                    UPDATE patch_runs
                    SET status = ?, updated_at = ?, payload_json = ?
                    WHERE run_id = ?
                    """,
                    (terminal_status, now.isoformat(), updated.model_dump_json(), str(run_id)),
                )
                conn.execute("COMMIT")
                return updated
            except PatchRunNotFoundError:
                raise
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
                self._enforce_permissions()

    def fail_run(self, run_id: UUID, *, error_code: str, error_message: str) -> PatchRunRecord:
        now = _utc_now()
        safe_message = error_message.strip()[:500] or "patch generation failed"
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT payload_json FROM patch_runs WHERE run_id = ?",
                    (str(run_id),),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    raise PatchRunNotFoundError("patch run not found")
                current = PatchRunRecord.model_validate_json(row[0])
                if current.status in {"completed", "failed"}:
                    conn.execute("COMMIT")
                    return current
                updated = current.model_copy(
                    update={
                        "status": "failed",
                        "error_code": error_code,
                        "error_message": safe_message,
                        "updated_at": now,
                    }
                )
                conn.execute(
                    """
                    UPDATE patch_runs
                    SET status = 'failed', updated_at = ?, payload_json = ?
                    WHERE run_id = ?
                    """,
                    (now.isoformat(), updated.model_dump_json(), str(run_id)),
                )
                conn.execute("COMMIT")
                return updated
            except PatchRunNotFoundError:
                raise
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
                self._enforce_permissions()

    def get_run(
        self,
        run_id: UUID,
        *,
        owner_user_id: str | None = None,
        include_legacy: bool = False,
    ) -> PatchRunRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json, owner_user_id FROM patch_runs WHERE run_id = ?",
                (str(run_id),),
            ).fetchone()
            if row is None:
                return None
            if owner_user_id is not None:
                row_owner = row[1]
                if row_owner != owner_user_id and not (include_legacy and row_owner is None):
                    return None
            return PatchRunRecord.model_validate_json(row[0])
        finally:
            conn.close()

    def list_runs(
        self,
        *,
        repository_id: UUID | None = None,
        limit: int = 50,
        owner_user_id: str | None = None,
        include_legacy: bool = False,
    ) -> tuple[PatchRunRecord, ...]:
        conn = self._connect()
        try:
            has_repos_table = (
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'repositories'"
                ).fetchone()
                is not None
            )
            clauses: list[str] = []
            params: list[object] = []
            if has_repos_table:
                clauses.append("r.status != 'deleting'")
            if repository_id is not None:
                clauses.append("p.repository_id = ?")
                params.append(str(repository_id))
            if owner_user_id is not None:
                if include_legacy:
                    clauses.append("(p.owner_user_id = ? OR p.owner_user_id IS NULL)")
                    params.append(owner_user_id)
                    if has_repos_table:
                        clauses.append("(r.owner_user_id = ? OR r.owner_user_id IS NULL)")
                        params.append(owner_user_id)
                else:
                    clauses.append("p.owner_user_id = ?")
                    params.append(owner_user_id)
                    if has_repos_table:
                        clauses.append("r.owner_user_id = ?")
                        params.append(owner_user_id)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(limit)
            from_clause = (
                "FROM patch_runs p INNER JOIN repositories r ON p.repository_id = r.repository_id"
                if has_repos_table
                else "FROM patch_runs p"
            )
            rows = conn.execute(
                f"""
                SELECT p.payload_json
                {from_clause}
                {where}
                ORDER BY p.created_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return tuple(PatchRunRecord.model_validate_json(r[0]) for r in rows)
        finally:
            conn.close()

    def reconcile_startup(self) -> tuple[list[PatchRunRecord], list[PatchRunRecord]]:
        """Mark interrupted 'running' runs failed; return (interrupted, queued) runs."""
        now = _utc_now()
        interrupted: list[PatchRunRecord] = []
        queued: list[PatchRunRecord] = []
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                running_rows = conn.execute(
                    "SELECT run_id, payload_json FROM patch_runs WHERE status = 'running'"
                ).fetchall()
                for run_id_str, payload_json in running_rows:
                    record = PatchRunRecord.model_validate_json(payload_json).model_copy(
                        update={
                            "status": "failed",
                            "error_code": "interrupted_by_restart",
                            "error_message": "Patch generation was interrupted by a process restart before completion.",
                            "updated_at": now,
                        }
                    )
                    conn.execute(
                        """
                        UPDATE patch_runs
                        SET status = 'failed', updated_at = ?, payload_json = ?
                        WHERE run_id = ?
                        """,
                        (now.isoformat(), record.model_dump_json(), run_id_str),
                    )
                    interrupted.append(record)

                queued_rows = conn.execute(
                    "SELECT payload_json FROM patch_runs WHERE status = 'queued' ORDER BY created_at ASC"
                ).fetchall()
                for (payload_json,) in queued_rows:
                    queued.append(PatchRunRecord.model_validate_json(payload_json))
                conn.execute("COMMIT")
                return interrupted, queued
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
                self._enforce_permissions()
