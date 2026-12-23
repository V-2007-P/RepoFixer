"""Persistent approval requests, decisions, history, and publication state."""

from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.errors import ApprovalError
from app.ingestion.service import validate_public_github_url

ApprovalStatus = Literal[
    "pending",
    "approved",
    "rejected",
    "changes_requested",
    "expired",
    "stale",
    "completed",
]

PublicationStep = Literal[
    "approval_verified",
    "branch_created",
    "patch_applied",
    "commit_created",
    "branch_pushed",
    "remote_verified",
    "pull_request_created",
]

ACTIVE_APPROVAL_STATUSES: frozenset[ApprovalStatus] = frozenset({"pending", "approved"})


def compute_patch_sha256(unified_diff: str) -> str:
    return sha256(unified_diff.encode("utf-8")).hexdigest()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ApprovalDecisionRecord(BaseModel):
    """Explicit human decision recorded for an approval request."""

    model_config = ConfigDict(frozen=True)

    decision: Literal["approved", "rejected", "changes_requested"]
    actor: str = Field(min_length=1, max_length=200)
    comment: str = Field(default="", max_length=2000)
    decided_at: datetime


class ApprovalRequest(BaseModel):
    """Reviewable, hash-bound, commit-bound human approval request."""

    model_config = ConfigDict(frozen=True)

    approval_id: UUID
    repository_id: str = Field(min_length=1)
    canonical_repository_url: str = Field(min_length=1)
    issue_reference: str = Field(min_length=1, max_length=200)
    base_branch: str = Field(min_length=1, max_length=200)
    base_commit_sha: str = Field(min_length=1, max_length=100)
    patch_id: str = Field(min_length=1)
    patch_sha256: str = Field(min_length=64, max_length=64)
    unified_diff: str = Field(min_length=1)
    allowed_paths: tuple[str, ...] = Field(min_length=1)
    changed_files: tuple[str, ...] = Field(min_length=1)
    patch_summary: str = Field(min_length=1, max_length=4000)
    test_execution_summary: str = Field(min_length=1, max_length=4000)
    execution_report_id: str = Field(min_length=1)
    created_at: datetime
    expires_at: datetime
    status: ApprovalStatus = "pending"
    decision: ApprovalDecisionRecord | None = None
    stale_reason: str | None = None

    @field_validator("canonical_repository_url")
    @classmethod
    def must_be_canonical_public_github_url(cls, value: str) -> str:
        return validate_public_github_url(value)

    @field_validator("base_branch", "base_commit_sha")
    @classmethod
    def no_whitespace_or_dash_prefix(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or stripped.startswith("-") or any(ch.isspace() for ch in stripped):
            raise ValueError("branch and commit values cannot start with '-' or contain whitespace")
        return stripped


class PullRequestRecord(BaseModel):
    """Metadata for a created or retrieved GitHub Pull Request."""

    model_config = ConfigDict(frozen=True)

    pr_number: int = Field(ge=1)
    pr_url: str = Field(min_length=1)
    head_branch: str = Field(min_length=1)
    base_branch: str = Field(min_length=1)
    commit_sha: str = Field(min_length=1)
    created: bool


class PublicationState(BaseModel):
    """Recoverable state machine record for post-approval GitHub publication."""

    model_config = ConfigDict(frozen=True)

    approval_id: UUID
    status: Literal["not_started", "in_progress", "completed", "failed", "blocked"] = "not_started"
    completed_steps: tuple[PublicationStep, ...] = ()
    branch_name: str | None = None
    commit_sha: str | None = None
    remote_sha: str | None = None
    pull_request: PullRequestRecord | None = None
    failure_reason: str | None = None
    updated_at: datetime


class ApprovalStore(Protocol):
    """Durable storage abstraction for approvals, history, and publication state."""

    def create_or_get_active(self, request: ApprovalRequest) -> tuple[ApprovalRequest, bool]:
        """Persist request or return existing active request for same repo/commit/patch_sha256."""

    def get_approval(self, approval_id: UUID) -> ApprovalRequest | None:
        """Retrieve an approval request by ID."""

    def save_approval(self, request: ApprovalRequest) -> None:
        """Persist updated approval request state."""

    def decide_pending(self, approval_id: UUID, updated: ApprovalRequest) -> tuple[ApprovalRequest, bool]:
        """Atomically transition a pending approval to updated; returns (record, transitioned)."""

    def list_approvals(self, repository_id: str | None = None) -> tuple[ApprovalRequest, ...]:
        """Return approval history ordered by creation time descending."""

    def get_publication(self, approval_id: UUID) -> PublicationState | None:
        """Retrieve publication state for an approval ID."""

    def save_publication(self, state: PublicationState) -> None:
        """Persist publication state."""

    def claim_publication(self, approval_id: UUID) -> tuple[PublicationState, bool]:
        """Atomically claim publication execution for approval_id; returns (state, claimed)."""

    def reconcile_publication_startup(self) -> int:
        """Reconcile any interrupted in-progress publications on startup while preserving recovery steps."""


class SqliteApprovalStore:
    """SQLite-backed durable store on internal APFS storage."""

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
                    CREATE TABLE IF NOT EXISTS approvals (
                        approval_id TEXT PRIMARY KEY,
                        repository_id TEXT NOT NULL,
                        owner_user_id TEXT,
                        base_commit_sha TEXT NOT NULL,
                        patch_sha256 TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                app_cols = {row[1] for row in conn.execute("PRAGMA table_info(approvals)").fetchall()}
                if "owner_user_id" not in app_cols:
                    conn.execute("ALTER TABLE approvals ADD COLUMN owner_user_id TEXT")
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_approvals_lookup
                    ON approvals (repository_id, base_commit_sha, patch_sha256, status)
                    """
                )
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_approvals_active_unique
                    ON approvals (repository_id, base_commit_sha, patch_sha256)
                    WHERE status IN ('pending', 'approved')
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS publications (
                        approval_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        FOREIGN KEY (approval_id) REFERENCES approvals(approval_id)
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

    def create_or_get_active(self, request: ApprovalRequest) -> tuple[ApprovalRequest, bool]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT payload_json FROM approvals
                WHERE repository_id = ? AND base_commit_sha = ? AND patch_sha256 = ?
                  AND status IN ('pending', 'approved')
                ORDER BY created_at DESC LIMIT 1
                """,
                (request.repository_id, request.base_commit_sha, request.patch_sha256),
            ).fetchone()
            if row is not None:
                conn.execute("COMMIT")
                return ApprovalRequest.model_validate_json(row[0]), False

            try:
                conn.execute(
                    """
                    INSERT INTO approvals (
                        approval_id, repository_id, base_commit_sha, patch_sha256,
                        status, created_at, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(request.approval_id),
                        request.repository_id,
                        request.base_commit_sha,
                        request.patch_sha256,
                        request.status,
                        request.created_at.isoformat(),
                        request.model_dump_json(),
                    ),
                )
                conn.execute("COMMIT")
                return request, True
            except sqlite3.IntegrityError:
                conn.execute("ROLLBACK")
                existing = conn.execute(
                    """
                    SELECT payload_json FROM approvals
                    WHERE repository_id = ? AND base_commit_sha = ? AND patch_sha256 = ?
                      AND status IN ('pending', 'approved')
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (request.repository_id, request.base_commit_sha, request.patch_sha256),
                ).fetchone()
                if existing is not None:
                    return ApprovalRequest.model_validate_json(existing[0]), False
                raise ApprovalError("failed to create active approval request")
        except sqlite3.Error as error:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise ApprovalError("database error while creating approval request") from error
        finally:
            conn.close()
            self._enforce_permissions()

    def get_approval(self, approval_id: UUID) -> ApprovalRequest | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM approvals WHERE approval_id = ?",
                (str(approval_id),),
            ).fetchone()
            return ApprovalRequest.model_validate_json(row[0]) if row is not None else None
        finally:
            conn.close()
            self._enforce_permissions()

    def save_approval(self, request: ApprovalRequest) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE approvals
                SET status = ?, payload_json = ?
                WHERE approval_id = ?
                """,
                (request.status, request.model_dump_json(), str(request.approval_id)),
            )
            conn.execute("COMMIT")
        except sqlite3.Error as error:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise ApprovalError("database error while saving approval") from error
        finally:
            conn.close()
            self._enforce_permissions()

    def decide_pending(self, approval_id: UUID, updated: ApprovalRequest) -> tuple[ApprovalRequest, bool]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                """
                UPDATE approvals
                SET status = ?, payload_json = ?
                WHERE approval_id = ? AND status = 'pending'
                """,
                (updated.status, updated.model_dump_json(), str(approval_id)),
            )
            if cursor.rowcount == 1:
                conn.execute("COMMIT")
                return updated, True
            conn.execute("ROLLBACK")
            row = conn.execute(
                "SELECT payload_json FROM approvals WHERE approval_id = ?",
                (str(approval_id),),
            ).fetchone()
            if row is None:
                raise ApprovalError("approval request not found")
            existing = ApprovalRequest.model_validate_json(row[0])
            return existing, False
        except sqlite3.Error as error:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise ApprovalError("database error while recording decision") from error
        finally:
            conn.close()
            self._enforce_permissions()

    def list_approvals(self, repository_id: str | None = None) -> tuple[ApprovalRequest, ...]:
        conn = self._connect()
        try:
            if repository_id is not None:
                rows = conn.execute(
                    "SELECT payload_json FROM approvals WHERE repository_id = ? ORDER BY created_at DESC",
                    (repository_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM approvals ORDER BY created_at DESC"
                ).fetchall()
            return tuple(ApprovalRequest.model_validate_json(row[0]) for row in rows)
        finally:
            conn.close()
            self._enforce_permissions()

    def get_publication(self, approval_id: UUID) -> PublicationState | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_json FROM publications WHERE approval_id = ?",
                (str(approval_id),),
            ).fetchone()
            return PublicationState.model_validate_json(row[0]) if row is not None else None
        finally:
            conn.close()
            self._enforce_permissions()

    def save_publication(self, state: PublicationState) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO publications (approval_id, status, updated_at, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(approval_id) DO UPDATE SET
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (
                    str(state.approval_id),
                    state.status,
                    state.updated_at.isoformat(),
                    state.model_dump_json(),
                ),
            )
            conn.execute("COMMIT")
        except sqlite3.Error as error:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise ApprovalError("database error while saving publication state") from error
        finally:
            conn.close()
            self._enforce_permissions()

    def claim_publication(self, approval_id: UUID) -> tuple[PublicationState, bool]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT payload_json FROM publications WHERE approval_id = ?",
                (str(approval_id),),
            ).fetchone()
            if row is not None:
                existing = PublicationState.model_validate_json(row[0])
                if existing.status in {"in_progress", "completed"}:
                    conn.execute("COMMIT")
                    return existing, False
                claimed_state = existing.model_copy(
                    update={
                        "status": "in_progress",
                        "failure_reason": None,
                        "updated_at": utc_now(),
                    }
                )
            else:
                claimed_state = PublicationState(
                    approval_id=approval_id,
                    status="in_progress",
                    updated_at=utc_now(),
                )
            conn.execute(
                """
                INSERT INTO publications (approval_id, status, updated_at, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(approval_id) DO UPDATE SET
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (
                    str(claimed_state.approval_id),
                    claimed_state.status,
                    claimed_state.updated_at.isoformat(),
                    claimed_state.model_dump_json(),
                ),
            )
            conn.execute("COMMIT")
            return claimed_state, True
        except sqlite3.Error as error:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise ApprovalError("database error while claiming publication state") from error
        finally:
            conn.close()
            self._enforce_permissions()

    def reconcile_publication_startup(self) -> int:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT approval_id, payload_json FROM publications WHERE status = 'in_progress'"
            ).fetchall()
            reconciled = 0
            now = utc_now()
            for approval_id_raw, payload_json in rows:
                existing = PublicationState.model_validate_json(payload_json)
                if "pull_request_created" in existing.completed_steps and existing.pull_request is not None:
                    updated = existing.model_copy(
                        update={
                            "status": "completed",
                            "failure_reason": None,
                            "updated_at": now,
                        }
                    )
                else:
                    reason = (
                        "Publication was interrupted by a backend restart; retry will resume from the last completed step."
                        if existing.completed_steps
                        else "Publication was interrupted by a backend restart before completing."
                    )
                    updated = existing.model_copy(
                        update={
                            "status": "failed",
                            "failure_reason": reason,
                            "updated_at": now,
                        }
                    )
                conn.execute(
                    """
                    UPDATE publications
                    SET status = ?,
                        updated_at = ?,
                        payload_json = ?
                    WHERE approval_id = ? AND status = 'in_progress'
                    """,
                    (
                        updated.status,
                        updated.updated_at.isoformat(),
                        updated.model_dump_json(),
                        approval_id_raw,
                    ),
                )
                reconciled += 1
            conn.execute("COMMIT")
            return reconciled
        except sqlite3.Error as error:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise ApprovalError("database error while reconciling publication startup") from error
        finally:
            conn.close()
            self._enforce_permissions()
