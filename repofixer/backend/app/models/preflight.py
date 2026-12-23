"""Persistent SQLite model and store for RepositoryPreflightProfile."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

PreflightStatus = Literal[
    "pending_scan",
    "needs_user_input",
    "provisioning",
    "baseline_failed",
    "ready",
    "failed",
]

BaselineStatus = Literal["not_run", "no_tests", "passed", "failed", "infrastructure_error"]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RepositoryPreflightProfile(BaseModel):
    """Persistent repository readiness and verified environment snapshot."""

    model_config = ConfigDict(frozen=True)

    preflight_id: UUID
    repository_id: UUID
    owner_user_id: str | None = None
    commit_sha: str = Field(min_length=1)
    detected_python_version: str | None = None
    selected_python_version: str = "3.12"
    docker_image: str
    project_root: str = "."
    candidate_project_roots: tuple[str, ...] = (".",)
    candidate_python_versions: tuple[str, ...] = ()
    manifests_found: tuple[str, ...] = ()
    dependency_fingerprint: str = ""
    resolved_wheel_snapshot: tuple[dict[str, object], ...] = ()
    selected_test_command_id: str | None = None
    candidate_test_commands: tuple[str, ...] = ()
    baseline_status: BaselineStatus = "not_run"
    baseline_passing_tests: tuple[str, ...] = ()
    baseline_failing_tests: tuple[str, ...] = ()
    baseline_acknowledged: bool = False
    baseline_acknowledged_by: str | None = None
    baseline_acknowledged_at: datetime | None = None
    baseline_stdout_excerpt: str = ""
    env_cache_key: str | None = None
    status: PreflightStatus = "pending_scan"
    pending_decisions: tuple[str, ...] = ()
    pending_action_approval_ids: tuple[str, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class SqlitePreflightStore:
    """Thread-safe SQLite store for repository preflight profiles."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS repository_preflights (
                    repository_id TEXT PRIMARY KEY,
                    owner_user_id TEXT,
                    commit_sha TEXT NOT NULL,
                    status TEXT NOT NULL,
                    env_cache_key TEXT,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_repository_preflights_owner
                ON repository_preflights (owner_user_id, repository_id)
                """
            )
        if os.name == "posix":
            try:
                os.chmod(self._db_path, 0o600)
            except OSError:
                pass

    def get_profile(
        self,
        repository_id: UUID,
        *,
        owner_user_id: str | None = None,
        include_legacy: bool = False,
    ) -> RepositoryPreflightProfile | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT owner_user_id, payload_json FROM repository_preflights WHERE repository_id = ?",
                (str(repository_id),),
            ).fetchone()
        if row is None:
            return None
        if owner_user_id is not None:
            row_owner = row["owner_user_id"]
            if row_owner != owner_user_id and not (include_legacy and row_owner is None):
                return None
        return RepositoryPreflightProfile.model_validate_json(row["payload_json"])

    def save_profile(self, profile: RepositoryPreflightProfile) -> RepositoryPreflightProfile:
        now = _utc_now()
        updated = profile.model_copy(update={"updated_at": now})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO repository_preflights (
                    repository_id, owner_user_id, commit_sha, status, env_cache_key, updated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repository_id) DO UPDATE SET
                    owner_user_id = excluded.owner_user_id,
                    commit_sha = excluded.commit_sha,
                    status = excluded.status,
                    env_cache_key = excluded.env_cache_key,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (
                    str(updated.repository_id),
                    updated.owner_user_id,
                    updated.commit_sha,
                    updated.status,
                    updated.env_cache_key,
                    updated.updated_at.isoformat(),
                    updated.model_dump_json(),
                ),
            )
        return updated
