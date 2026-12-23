"""Persistent SQLite repository registry, indexing jobs, chunks, and instance lock."""

from __future__ import annotations

import fcntl
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.core.errors import IndexingConflictError, QueueFullError, RepositoryError, RepositoryNotFoundError
from app.rag.models import CodeChunk

RepositoryStatus = Literal["pending", "indexing", "ready", "failed", "deleting"]
IndexingJobStatus = Literal[
    "queued",
    "cloning",
    "parsing",
    "embedding",
    "indexing",
    "ready",
    "failed",
    "cancelled",
]

NON_TERMINAL_JOB_STATUSES: tuple[IndexingJobStatus, ...] = (
    "queued",
    "cloning",
    "parsing",
    "embedding",
    "indexing",
)
ACTIVE_JOB_STATUSES: tuple[IndexingJobStatus, ...] = (
    "cloning",
    "parsing",
    "embedding",
    "indexing",
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RepositoryRecord(BaseModel):
    """Persisted public GitHub repository metadata."""

    model_config = ConfigDict(frozen=True)

    repository_id: UUID
    owner_user_id: str | None = None
    full_name: str = Field(min_length=1)
    canonical_url: str = Field(min_length=1)
    default_branch: str | None = None
    current_commit_sha: str | None = None
    status: RepositoryStatus = "pending"
    created_at: datetime
    updated_at: datetime


class IndexingJobRecord(BaseModel):
    """Persisted indexing job with lease ownership and sanitized metrics."""

    model_config = ConfigDict(frozen=True)

    job_id: UUID
    repository_id: UUID
    requested_branch: str | None = None
    requested_commit: str | None = None
    status: IndexingJobStatus = "queued"
    worker_id: str | None = None
    attempt_token: str | None = None
    lease_expires_at: datetime | None = None
    resolved_commit_sha: str | None = None
    qdrant_write_started: bool = False
    files_selected: int = 0
    parse_errors_count: int = 0
    chunks_count: int = 0
    skipped_secrets_count: int = 0
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class PendingVectorCleanup(BaseModel):
    """Durable ledger entry for best-effort Qdrant cleanup after ambiguous/crashed writes."""

    model_config = ConfigDict(frozen=True)

    cleanup_id: UUID
    repository_id: UUID
    commit_sha: str = Field(min_length=1)
    cleanup_after: datetime
    attempts: int = 0


class SingleInstanceLock:
    """Exclusive non-blocking OS advisory lock preventing accidental multi-process state corruption."""

    def __init__(self, lock_path: Path) -> None:
        self._lock_path = lock_path
        self._fd: int | None = None

    def acquire(self) -> None:
        if self._fd is not None:
            return
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._lock_path.parent, 0o700)
        except OSError:
            pass
        fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise RuntimeError("Another RepoFixer backend instance is already running") from None
        except Exception:
            os.close(fd)
            raise
        self._fd = fd

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None


class SqliteRepositoryStore:
    """SQLite-backed durable store for repositories, bounded jobs, chunks, and cleanup tombstones."""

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
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        for attempt in range(5):
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS repositories (
                        repository_id TEXT PRIMARY KEY,
                        owner_user_id TEXT,
                        full_name TEXT NOT NULL,
                        canonical_url TEXT NOT NULL,
                        status TEXT NOT NULL,
                        current_commit_sha TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                repo_cols = {row[1] for row in conn.execute("PRAGMA table_info(repositories)").fetchall()}
                if "owner_user_id" not in repo_cols:
                    # Safe one-time migration: replace global UNIQUE(full_name) with per-owner uniqueness
                    conn.execute("COMMIT")
                    conn.execute("PRAGMA foreign_keys=OFF")
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        """
                        CREATE TABLE repositories_migrated (
                            repository_id TEXT PRIMARY KEY,
                            owner_user_id TEXT,
                            full_name TEXT NOT NULL,
                            canonical_url TEXT NOT NULL,
                            status TEXT NOT NULL,
                            current_commit_sha TEXT,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL,
                            payload_json TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        INSERT INTO repositories_migrated (
                            repository_id, owner_user_id, full_name, canonical_url, status,
                            current_commit_sha, created_at, updated_at, payload_json
                        )
                        SELECT repository_id, NULL, full_name, canonical_url, status,
                               current_commit_sha, created_at, updated_at, payload_json
                        FROM repositories
                        """
                    )
                    conn.execute("DROP TABLE repositories")
                    conn.execute("ALTER TABLE repositories_migrated RENAME TO repositories")
                    conn.execute("COMMIT")
                    conn.execute("PRAGMA foreign_keys=ON")
                    conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_repositories_owner_fullname
                    ON repositories (COALESCE(owner_user_id, '__legacy__'), full_name)
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS indexing_jobs (
                        job_id TEXT PRIMARY KEY,
                        repository_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        worker_id TEXT,
                        attempt_token TEXT,
                        lease_expires_at TEXT,
                        resolved_commit_sha TEXT,
                        qdrant_write_started INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        FOREIGN KEY (repository_id) REFERENCES repositories(repository_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_indexing_jobs_active
                    ON indexing_jobs (repository_id)
                    WHERE status IN ('queued', 'cloning', 'parsing', 'embedding', 'indexing')
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS indexed_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        repository_id TEXT NOT NULL,
                        commit_sha TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (repository_id) REFERENCES repositories(repository_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_indexed_chunks_repo_commit
                    ON indexed_chunks (repository_id, commit_sha)
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS pending_vector_cleanups (
                        cleanup_id TEXT PRIMARY KEY,
                        repository_id TEXT NOT NULL,
                        commit_sha TEXT NOT NULL,
                        cleanup_after TEXT NOT NULL,
                        attempts INTEGER NOT NULL DEFAULT 0,
                        payload_json TEXT NOT NULL
                    )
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
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
                self._enforce_permissions()

    def register_repository(
        self,
        *,
        full_name: str,
        canonical_url: str,
        default_branch: str | None = None,
        owner_user_id: str | None = None,
    ) -> tuple[RepositoryRecord, bool]:
        now = utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if owner_user_id is None:
                row = conn.execute(
                    "SELECT payload_json FROM repositories WHERE owner_user_id IS NULL AND full_name = ?",
                    (full_name,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT payload_json FROM repositories WHERE owner_user_id = ? AND full_name = ?",
                    (owner_user_id, full_name),
                ).fetchone()
            if row is not None:
                existing = RepositoryRecord.model_validate_json(row[0])
                conn.execute("COMMIT")
                if existing.status == "deleting":
                    raise IndexingConflictError("repository is currently being deleted")
                return existing, False

            record = RepositoryRecord(
                repository_id=uuid4(),
                owner_user_id=owner_user_id,
                full_name=full_name,
                canonical_url=canonical_url,
                default_branch=default_branch,
                status="pending",
                created_at=now,
                updated_at=now,
            )
            conn.execute(
                """
                INSERT INTO repositories (
                    repository_id, owner_user_id, full_name, canonical_url, status,
                    current_commit_sha, created_at, updated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record.repository_id),
                    record.owner_user_id,
                    record.full_name,
                    record.canonical_url,
                    record.status,
                    record.current_commit_sha,
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                    record.model_dump_json(),
                ),
            )
            conn.execute("COMMIT")
            return record, True
        except sqlite3.Error as error:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise RepositoryError("database error while registering repository") from error
        finally:
            conn.close()
            self._enforce_permissions()

    def get_repository(
        self,
        repository_id: UUID,
        *,
        owner_user_id: str | None = None,
        include_legacy: bool = False,
    ) -> RepositoryRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM repositories WHERE repository_id = ?",
                (str(repository_id),),
            ).fetchone()
            if row is None:
                return None
            rec = RepositoryRecord.model_validate_json(row[0])
            if owner_user_id is not None:
                if rec.owner_user_id != owner_user_id and not (include_legacy and rec.owner_user_id is None):
                    return None
            return rec
        finally:
            conn.close()

    def list_repositories(
        self,
        *,
        owner_user_id: str | None = None,
        include_legacy: bool = False,
    ) -> tuple[RepositoryRecord, ...]:
        conn = self._connect()
        try:
            if owner_user_id is None:
                rows = conn.execute(
                    "SELECT payload_json FROM repositories ORDER BY updated_at DESC"
                ).fetchall()
            elif include_legacy:
                rows = conn.execute(
                    "SELECT payload_json FROM repositories WHERE owner_user_id = ? OR owner_user_id IS NULL ORDER BY updated_at DESC",
                    (owner_user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM repositories WHERE owner_user_id = ? ORDER BY updated_at DESC",
                    (owner_user_id,),
                ).fetchall()
            return tuple(RepositoryRecord.model_validate_json(row[0]) for row in rows)
        finally:
            conn.close()

    def enqueue_job(
        self,
        repository_id: UUID,
        *,
        requested_branch: str | None = None,
        requested_commit: str | None = None,
        max_total_non_terminal: int = 9,
    ) -> IndexingJobRecord:
        now = utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            repo_row = conn.execute(
                "SELECT payload_json FROM repositories WHERE repository_id = ?",
                (str(repository_id),),
            ).fetchone()
            if repo_row is None:
                raise RepositoryNotFoundError("repository not found")
            repo = RepositoryRecord.model_validate_json(repo_row[0])
            if repo.status == "deleting":
                raise IndexingConflictError("repository is currently being deleted")

            active_for_repo = conn.execute(
                """
                SELECT 1 FROM indexing_jobs
                WHERE repository_id = ? AND status IN ('queued', 'cloning', 'parsing', 'embedding', 'indexing')
                """,
                (str(repository_id),),
            ).fetchone()
            if active_for_repo is not None:
                raise IndexingConflictError("indexing is already in progress for this repository")

            total_non_terminal = conn.execute(
                "SELECT COUNT(*) FROM indexing_jobs WHERE status IN ('queued', 'cloning', 'parsing', 'embedding', 'indexing')"
            ).fetchone()[0]
            if total_non_terminal >= max_total_non_terminal:
                raise QueueFullError("indexing queue capacity reached; try again shortly")

            job = IndexingJobRecord(
                job_id=uuid4(),
                repository_id=repository_id,
                requested_branch=requested_branch,
                requested_commit=requested_commit,
                status="queued",
                created_at=now,
                updated_at=now,
            )
            conn.execute(
                """
                INSERT INTO indexing_jobs (
                    job_id, repository_id, status, worker_id, attempt_token,
                    lease_expires_at, resolved_commit_sha, qdrant_write_started,
                    created_at, updated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(job.job_id),
                    str(job.repository_id),
                    job.status,
                    None,
                    None,
                    None,
                    None,
                    0,
                    job.created_at.isoformat(),
                    job.updated_at.isoformat(),
                    job.model_dump_json(),
                ),
            )
            updated_repo = repo.model_copy(update={"status": "indexing", "updated_at": now})
            conn.execute(
                "UPDATE repositories SET status = ?, updated_at = ?, payload_json = ? WHERE repository_id = ?",
                (updated_repo.status, now.isoformat(), updated_repo.model_dump_json(), str(repository_id)),
            )
            conn.execute("COMMIT")
            return job
        except (RepositoryError, sqlite3.IntegrityError) as error:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            if isinstance(error, sqlite3.IntegrityError):
                raise IndexingConflictError("indexing is already in progress for this repository") from error
            raise
        except sqlite3.Error as error:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise RepositoryError("database error while enqueueing indexing job") from error
        finally:
            conn.close()
            self._enforce_permissions()

    def get_latest_job(self, repository_id: UUID) -> IndexingJobRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT payload_json FROM indexing_jobs
                WHERE repository_id = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (str(repository_id),),
            ).fetchone()
            return IndexingJobRecord.model_validate_json(row[0]) if row is not None else None
        finally:
            conn.close()

    def get_job(self, job_id: UUID) -> IndexingJobRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM indexing_jobs WHERE job_id = ?",
                (str(job_id),),
            ).fetchone()
            return IndexingJobRecord.model_validate_json(row[0]) if row is not None else None
        finally:
            conn.close()

    def claim_queued_job(
        self,
        job_id: UUID,
        *,
        worker_id: str,
        attempt_token: str,
        lease_ttl_seconds: int,
    ) -> IndexingJobRecord | None:
        now = utc_now()
        lease_until = now + timedelta(seconds=lease_ttl_seconds)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT j.payload_json, r.status
                FROM indexing_jobs j
                JOIN repositories r ON r.repository_id = j.repository_id
                WHERE j.job_id = ? AND j.status = 'queued'
                """,
                (str(job_id),),
            ).fetchone()
            if row is None or row[1] == "deleting":
                conn.execute("ROLLBACK")
                return None

            existing = IndexingJobRecord.model_validate_json(row[0])
            claimed = existing.model_copy(
                update={
                    "status": "cloning",
                    "worker_id": worker_id,
                    "attempt_token": attempt_token,
                    "lease_expires_at": lease_until,
                    "updated_at": now,
                }
            )
            cursor = conn.execute(
                """
                UPDATE indexing_jobs
                SET status = ?, worker_id = ?, attempt_token = ?, lease_expires_at = ?,
                    updated_at = ?, payload_json = ?
                WHERE job_id = ? AND status = 'queued'
                """,
                (
                    claimed.status,
                    worker_id,
                    attempt_token,
                    lease_until.isoformat(),
                    now.isoformat(),
                    claimed.model_dump_json(),
                    str(job_id),
                ),
            )
            if cursor.rowcount != 1:
                conn.execute("ROLLBACK")
                return None
            conn.execute("COMMIT")
            return claimed
        finally:
            conn.close()
            self._enforce_permissions()

    def renew_lease(
        self,
        job_id: UUID,
        *,
        worker_id: str,
        attempt_token: str,
        lease_ttl_seconds: int,
    ) -> bool:
        now = utc_now()
        lease_until = now + timedelta(seconds=lease_ttl_seconds)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT j.payload_json
                FROM indexing_jobs j
                JOIN repositories r ON r.repository_id = j.repository_id
                WHERE j.job_id = ? AND j.worker_id = ? AND j.attempt_token = ?
                  AND j.status IN ('cloning', 'parsing', 'embedding', 'indexing')
                  AND r.status != 'deleting'
                """,
                (str(job_id), worker_id, attempt_token),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return False
            job = IndexingJobRecord.model_validate_json(row[0]).model_copy(
                update={"lease_expires_at": lease_until, "updated_at": now}
            )
            cursor = conn.execute(
                """
                UPDATE indexing_jobs
                SET lease_expires_at = ?, updated_at = ?, payload_json = ?
                WHERE job_id = ? AND worker_id = ? AND attempt_token = ?
                  AND status IN ('cloning', 'parsing', 'embedding', 'indexing')
                """,
                (
                    lease_until.isoformat(),
                    now.isoformat(),
                    job.model_dump_json(),
                    str(job_id),
                    worker_id,
                    attempt_token,
                ),
            )
            if cursor.rowcount != 1:
                conn.execute("ROLLBACK")
                return False
            conn.execute("COMMIT")
            return True
        finally:
            conn.close()
            self._enforce_permissions()

    def update_job_stage(
        self,
        job_id: UUID,
        *,
        worker_id: str,
        attempt_token: str,
        lease_ttl_seconds: int,
        new_status: IndexingJobStatus,
        resolved_commit_sha: str | None = None,
        qdrant_write_started: bool | None = None,
        files_selected: int | None = None,
        parse_errors_count: int | None = None,
        chunks_count: int | None = None,
        skipped_secrets_count: int | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> IndexingJobRecord | None:
        now = utc_now()
        lease_until = now + timedelta(seconds=lease_ttl_seconds)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT j.payload_json, r.payload_json
                FROM indexing_jobs j
                JOIN repositories r ON r.repository_id = j.repository_id
                WHERE j.job_id = ? AND j.worker_id = ? AND j.attempt_token = ?
                  AND j.status IN ('cloning', 'parsing', 'embedding', 'indexing')
                  AND r.status != 'deleting'
                """,
                (str(job_id), worker_id, attempt_token),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return None

            job = IndexingJobRecord.model_validate_json(row[0])
            repo = RepositoryRecord.model_validate_json(row[1])
            updates: dict[str, object] = {
                "status": new_status,
                "lease_expires_at": None if new_status in {"ready", "failed", "cancelled"} else lease_until,
                "updated_at": now,
            }
            if resolved_commit_sha is not None:
                updates["resolved_commit_sha"] = resolved_commit_sha
            if qdrant_write_started is not None:
                updates["qdrant_write_started"] = qdrant_write_started
            if files_selected is not None:
                updates["files_selected"] = files_selected
            if parse_errors_count is not None:
                updates["parse_errors_count"] = parse_errors_count
            if chunks_count is not None:
                updates["chunks_count"] = chunks_count
            if skipped_secrets_count is not None:
                updates["skipped_secrets_count"] = skipped_secrets_count
            if error_code is not None:
                updates["error_code"] = error_code
            if error_message is not None:
                updates["error_message"] = error_message

            updated_job = job.model_copy(update=updates)
            cursor = conn.execute(
                """
                UPDATE indexing_jobs
                SET status = ?, lease_expires_at = ?, resolved_commit_sha = ?,
                    qdrant_write_started = ?, updated_at = ?, payload_json = ?
                WHERE job_id = ? AND worker_id = ? AND attempt_token = ?
                  AND status IN ('cloning', 'parsing', 'embedding', 'indexing')
                """,
                (
                    updated_job.status,
                    updated_job.lease_expires_at.isoformat() if updated_job.lease_expires_at else None,
                    updated_job.resolved_commit_sha,
                    1 if updated_job.qdrant_write_started else 0,
                    now.isoformat(),
                    updated_job.model_dump_json(),
                    str(job_id),
                    worker_id,
                    attempt_token,
                ),
            )
            if cursor.rowcount != 1:
                conn.execute("ROLLBACK")
                return None

            if new_status == "failed" and repo.current_commit_sha is None:
                updated_repo = repo.model_copy(update={"status": "failed", "updated_at": now})
                conn.execute(
                    "UPDATE repositories SET status = ?, updated_at = ?, payload_json = ? WHERE repository_id = ?",
                    (updated_repo.status, now.isoformat(), updated_repo.model_dump_json(), str(repo.repository_id)),
                )
            elif new_status == "failed" and repo.current_commit_sha is not None:
                updated_repo = repo.model_copy(update={"status": "ready", "updated_at": now})
                conn.execute(
                    "UPDATE repositories SET status = ?, updated_at = ?, payload_json = ? WHERE repository_id = ?",
                    (updated_repo.status, now.isoformat(), updated_repo.model_dump_json(), str(repo.repository_id)),
                )

            conn.execute("COMMIT")
            return updated_job
        finally:
            conn.close()
            self._enforce_permissions()

    def publish_ready_index(
        self,
        *,
        job_id: UUID,
        worker_id: str,
        attempt_token: str,
        repository_id: UUID,
        commit_sha: str,
        chunks: tuple[CodeChunk, ...],
        files_selected: int,
        parse_errors_count: int,
        skipped_secrets_count: int,
    ) -> tuple[IndexingJobRecord, RepositoryRecord, str | None, dict[str, str]]:
        """Atomically persist indexed_chunks, mark job ready, and update repository commit."""
        now = utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT j.payload_json, r.payload_json
                FROM indexing_jobs j
                JOIN repositories r ON r.repository_id = j.repository_id
                WHERE j.job_id = ? AND j.worker_id = ? AND j.attempt_token = ?
                  AND j.status = 'indexing' AND r.status != 'deleting'
                """,
                (str(job_id), worker_id, attempt_token),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise IndexingConflictError("job ownership lost or repository is being deleted")

            job = IndexingJobRecord.model_validate_json(row[0])
            repo = RepositoryRecord.model_validate_json(row[1])
            previous_commit = repo.current_commit_sha

            conn.execute(
                "DELETE FROM indexed_chunks WHERE repository_id = ?",
                (str(repository_id),),
            )
            conn.executemany(
                """
                INSERT INTO indexed_chunks (chunk_id, repository_id, commit_sha, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunk_id,
                        str(repository_id),
                        commit_sha,
                        chunk.model_dump_json(),
                        now.isoformat(),
                    )
                    for chunk in chunks
                ],
            )

            updated_job = job.model_copy(
                update={
                    "status": "ready",
                    "lease_expires_at": None,
                    "resolved_commit_sha": commit_sha,
                    "files_selected": files_selected,
                    "parse_errors_count": parse_errors_count,
                    "chunks_count": len(chunks),
                    "skipped_secrets_count": skipped_secrets_count,
                    "updated_at": now,
                }
            )
            cursor = conn.execute(
                """
                UPDATE indexing_jobs
                SET status = 'ready', lease_expires_at = NULL, resolved_commit_sha = ?,
                    updated_at = ?, payload_json = ?
                WHERE job_id = ? AND worker_id = ? AND attempt_token = ? AND status = 'indexing'
                """,
                (
                    commit_sha,
                    now.isoformat(),
                    updated_job.model_dump_json(),
                    str(job_id),
                    worker_id,
                    attempt_token,
                ),
            )
            if cursor.rowcount != 1:
                conn.execute("ROLLBACK")
                raise IndexingConflictError("job ownership lost during publication")

            updated_repo = repo.model_copy(
                update={"status": "ready", "current_commit_sha": commit_sha, "updated_at": now}
            )
            repo_cursor = conn.execute(
                """
                UPDATE repositories
                SET status = 'ready', current_commit_sha = ?, updated_at = ?, payload_json = ?
                WHERE repository_id = ? AND status != 'deleting'
                """,
                (
                    commit_sha,
                    now.isoformat(),
                    updated_repo.model_dump_json(),
                    str(repository_id),
                ),
            )
            if repo_cursor.rowcount != 1:
                conn.execute("ROLLBACK")
                raise IndexingConflictError("repository is being deleted")

            repo_rows = conn.execute(
                "SELECT repository_id, current_commit_sha FROM repositories WHERE status = 'ready' AND current_commit_sha IS NOT NULL"
            ).fetchall()
            active_commits = {r[0]: r[1] for r in repo_rows}
            conn.execute("COMMIT")
            return updated_job, updated_repo, previous_commit if previous_commit != commit_sha else None, active_commits
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
            self._enforce_permissions()

    def load_ready_snapshot_data(self) -> tuple[dict[str, str], tuple[CodeChunk, ...]]:
        """Load active commit map and CodeChunks for all ready repositories."""
        conn = self._connect()
        try:
            repo_rows = conn.execute(
                "SELECT repository_id, current_commit_sha FROM repositories WHERE status = 'ready' AND current_commit_sha IS NOT NULL"
            ).fetchall()
            active_commits = {row[0]: row[1] for row in repo_rows}
            if not active_commits:
                return {}, ()
            chunk_rows = conn.execute(
                """
                SELECT c.payload_json
                FROM indexed_chunks c
                JOIN repositories r ON r.repository_id = c.repository_id
                WHERE r.status = 'ready' AND c.commit_sha = r.current_commit_sha
                """
            ).fetchall()
            chunks = tuple(CodeChunk.model_validate_json(row[0]) for row in chunk_rows)
            return active_commits, chunks
        finally:
            conn.close()

    def reconcile_startup(self) -> tuple[tuple[IndexingJobRecord, ...], tuple[IndexingJobRecord, ...], tuple[RepositoryRecord, ...]]:
        """Mark interrupted active jobs failed, return queued jobs, and return deleting tombstones."""
        now = utc_now()
        conn = self._connect()
        interrupted: list[IndexingJobRecord] = []
        try:
            conn.execute("BEGIN IMMEDIATE")
            active_rows = conn.execute(
                "SELECT payload_json FROM indexing_jobs WHERE status IN ('cloning', 'parsing', 'embedding', 'indexing')"
            ).fetchall()
            for (raw,) in active_rows:
                job = IndexingJobRecord.model_validate_json(raw)
                failed_job = job.model_copy(
                    update={
                        "status": "failed",
                        "lease_expires_at": None,
                        "error_code": "interrupted_by_restart",
                        "error_message": "indexing was interrupted by backend restart",
                        "updated_at": now,
                    }
                )
                conn.execute(
                    """
                    UPDATE indexing_jobs
                    SET status = 'failed', lease_expires_at = NULL, updated_at = ?, payload_json = ?
                    WHERE job_id = ?
                    """,
                    (now.isoformat(), failed_job.model_dump_json(), str(job.job_id)),
                )
                repo_row = conn.execute(
                    "SELECT payload_json FROM repositories WHERE repository_id = ?",
                    (str(job.repository_id),),
                ).fetchone()
                if repo_row is not None:
                    repo = RepositoryRecord.model_validate_json(repo_row[0])
                    if repo.status == "indexing":
                        next_status: RepositoryStatus = "ready" if repo.current_commit_sha else "failed"
                        updated_repo = repo.model_copy(update={"status": next_status, "updated_at": now})
                        conn.execute(
                            "UPDATE repositories SET status = ?, updated_at = ?, payload_json = ? WHERE repository_id = ?",
                            (updated_repo.status, now.isoformat(), updated_repo.model_dump_json(), str(repo.repository_id)),
                        )
                interrupted.append(failed_job)

            queued_rows = conn.execute(
                """
                SELECT j.payload_json FROM indexing_jobs j
                JOIN repositories r ON r.repository_id = j.repository_id
                WHERE j.status = 'queued' AND r.status != 'deleting'
                ORDER BY j.created_at ASC
                """
            ).fetchall()
            queued = tuple(IndexingJobRecord.model_validate_json(row[0]) for row in queued_rows)

            deleting_rows = conn.execute(
                "SELECT payload_json FROM repositories WHERE status = 'deleting'"
            ).fetchall()
            deleting = tuple(RepositoryRecord.model_validate_json(row[0]) for row in deleting_rows)

            conn.execute("COMMIT")
            return tuple(interrupted), queued, deleting
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
            self._enforce_permissions()

    def mark_repository_deleting(self, repository_id: UUID) -> tuple[RepositoryRecord, bool]:
        """Fence new jobs, cancel queued jobs, and revoke active attempt tokens."""
        now = utc_now()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT payload_json FROM repositories WHERE repository_id = ?",
                (str(repository_id),),
            ).fetchone()
            if row is None:
                raise RepositoryNotFoundError("repository not found")
            repo = RepositoryRecord.model_validate_json(row[0])

            queued_or_active = conn.execute(
                """
                SELECT payload_json FROM indexing_jobs
                WHERE repository_id = ? AND status IN ('queued', 'cloning', 'parsing', 'embedding', 'indexing')
                """,
                (str(repository_id),),
            ).fetchall()

            had_ambiguous_qdrant = False
            for (job_raw,) in queued_or_active:
                job = IndexingJobRecord.model_validate_json(job_raw)
                if job.qdrant_write_started:
                    had_ambiguous_qdrant = True
                cancelled = job.model_copy(
                    update={
                        "status": "cancelled",
                        "worker_id": None,
                        "attempt_token": None,
                        "lease_expires_at": None,
                        "error_code": "repository_deleting",
                        "error_message": "indexing cancelled because repository is being deleted",
                        "updated_at": now,
                    }
                )
                conn.execute(
                    """
                    UPDATE indexing_jobs
                    SET status = 'cancelled', worker_id = NULL, attempt_token = NULL,
                        lease_expires_at = NULL, updated_at = ?, payload_json = ?
                    WHERE job_id = ?
                    """,
                    (now.isoformat(), cancelled.model_dump_json(), str(job.job_id)),
                )

            updated_repo = repo.model_copy(update={"status": "deleting", "updated_at": now})
            conn.execute(
                "UPDATE repositories SET status = 'deleting', updated_at = ?, payload_json = ? WHERE repository_id = ?",
                (now.isoformat(), updated_repo.model_dump_json(), str(repository_id)),
            )
            conn.execute("DELETE FROM indexed_chunks WHERE repository_id = ?", (str(repository_id),))
            conn.execute("COMMIT")
            return updated_repo, had_ambiguous_qdrant
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
            self._enforce_permissions()

    def get_commits_for_repository(self, repository_id: UUID) -> tuple[str, ...]:
        conn = self._connect()
        try:
            commits: set[str] = set()
            for query in (
                "SELECT DISTINCT commit_sha FROM indexed_chunks WHERE repository_id = ?",
                "SELECT DISTINCT resolved_commit_sha FROM indexing_jobs WHERE repository_id = ? AND resolved_commit_sha IS NOT NULL",
                "SELECT current_commit_sha FROM repositories WHERE repository_id = ? AND current_commit_sha IS NOT NULL",
            ):
                for (sha,) in conn.execute(query, (str(repository_id),)).fetchall():
                    if sha:
                        commits.add(sha)
            return tuple(sorted(commits))
        finally:
            conn.close()

    def record_pending_vector_cleanup(
        self,
        *,
        repository_id: UUID,
        commit_sha: str,
        cleanup_after: datetime,
    ) -> PendingVectorCleanup:
        entry = PendingVectorCleanup(
            cleanup_id=uuid4(),
            repository_id=repository_id,
            commit_sha=commit_sha,
            cleanup_after=cleanup_after,
            attempts=0,
        )
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO pending_vector_cleanups (
                    cleanup_id, repository_id, commit_sha, cleanup_after, attempts, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(entry.cleanup_id),
                    str(entry.repository_id),
                    entry.commit_sha,
                    entry.cleanup_after.isoformat(),
                    0,
                    entry.model_dump_json(),
                ),
            )
            conn.execute("COMMIT")
            return entry
        finally:
            conn.close()
            self._enforce_permissions()

    def list_due_vector_cleanups(self, now: datetime | None = None) -> tuple[PendingVectorCleanup, ...]:
        current = now or utc_now()
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM pending_vector_cleanups WHERE cleanup_after <= ?",
                (current.isoformat(),),
            ).fetchall()
            return tuple(PendingVectorCleanup.model_validate_json(row[0]) for row in rows)
        finally:
            conn.close()

    def remove_vector_cleanup(self, cleanup_id: UUID) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM pending_vector_cleanups WHERE cleanup_id = ?", (str(cleanup_id),))
            conn.execute("COMMIT")
        finally:
            conn.close()

    def bump_vector_cleanup_attempt(self, entry: PendingVectorCleanup, next_after: datetime) -> None:
        updated = entry.model_copy(update={"attempts": entry.attempts + 1, "cleanup_after": next_after})
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE pending_vector_cleanups
                SET attempts = ?, cleanup_after = ?, payload_json = ?
                WHERE cleanup_id = ?
                """,
                (updated.attempts, next_after.isoformat(), updated.model_dump_json(), str(entry.cleanup_id)),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()

    def finalize_repository_deletion(self, repository_id: UUID) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM indexed_chunks WHERE repository_id = ?", (str(repository_id),))
            conn.execute("DELETE FROM indexing_jobs WHERE repository_id = ?", (str(repository_id),))
            conn.execute("DELETE FROM repositories WHERE repository_id = ?", (str(repository_id),))
            conn.execute("COMMIT")
        finally:
            conn.close()
            self._enforce_permissions()
