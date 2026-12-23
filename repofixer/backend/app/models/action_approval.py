"""Centralized HITL action-approval models and append-only SQLite audit store."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.core.errors import ApprovalError

ActionApprovalType = Literal[
    "dependency_download",
    "dependency_install",
    "external_network",
    "docker_image_pull",
    "risky_command",
]

ActionApprovalStatus = Literal[
    "pending",
    "approved",
    "rejected",
    "revoked",
    "expired",
    "consumed",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ActionDependencyItem(BaseModel):
    """Auto-discovered Python dependency metadata shown in HITL approval requests."""

    model_config = ConfigDict(frozen=True)

    package_name: str = Field(min_length=1)
    normalized_name: str = Field(min_length=1)
    version_spec: str = ""
    source: str = Field(min_length=1)
    hashes: tuple[str, ...] = ()
    purpose: str = "runtime"
    resolved_version: str = ""
    wheel_filename: str = ""
    wheel_sha256: str = ""
    compatibility_tags: str = ""
    relationship: Literal["direct", "transitive", ""] = ""
    parent_or_reason: str = ""
    provenance_status: Literal["available", "unavailable", "unknown", ""] = ""


class ActionApprovalRequest(BaseModel):
    """Explicit, context-bound HITL approval record for privileged execution actions."""

    model_config = ConfigDict(frozen=True)

    action_approval_id: UUID
    repository_id: UUID
    execution_context_id: str = Field(min_length=1)
    commit_sha: str = Field(min_length=1)
    action_type: ActionApprovalType
    requested_action: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    dependencies: tuple[ActionDependencyItem, ...] = ()
    network_targets: tuple[str, ...] = ()
    docker_image: str | None = None
    command: tuple[str, ...] = ()
    binding_digest: str = Field(min_length=64, max_length=64)
    status: ActionApprovalStatus = "pending"
    actor: str | None = None
    comment: str | None = None
    created_at: datetime
    expires_at: datetime
    decided_at: datetime | None = None
    revoked_at: datetime | None = None
    consumed_at: datetime | None = None


class ActionApprovalAuditEvent(BaseModel):
    """Append-only audit trail entry for every HITL action approval transition."""

    model_config = ConfigDict(frozen=True)

    event_id: UUID
    action_approval_id: UUID
    from_status: ActionApprovalStatus | None = None
    to_status: ActionApprovalStatus
    actor: str = Field(min_length=1)
    reason: str = ""
    binding_digest: str = Field(min_length=64, max_length=64)
    occurred_at: datetime


def _serialize_dep_for_digest(d: ActionDependencyItem) -> dict[str, object]:
    entry: dict[str, object] = {
        "normalized_name": d.normalized_name,
        "version_spec": d.version_spec,
        "source": d.source,
        "hashes": sorted(d.hashes),
        "purpose": d.purpose,
    }
    if (
        d.resolved_version
        or d.wheel_filename
        or d.wheel_sha256
        or d.compatibility_tags
        or d.relationship
        or d.parent_or_reason
        or d.provenance_status
    ):
        entry.update(
            {
                "resolved_version": d.resolved_version,
                "wheel_filename": d.wheel_filename,
                "wheel_sha256": d.wheel_sha256,
                "compatibility_tags": d.compatibility_tags,
                "relationship": d.relationship,
                "parent_or_reason": d.parent_or_reason,
                "provenance_status": d.provenance_status,
            }
        )
    return entry


def compute_action_binding_digest(
    *,
    repository_id: UUID,
    execution_context_id: str,
    commit_sha: str,
    action_type: ActionApprovalType,
    dependencies: tuple[ActionDependencyItem, ...] = (),
    network_targets: tuple[str, ...] = (),
    docker_image: str | None = None,
    command: tuple[str, ...] = (),
) -> str:
    """Compute a deterministic SHA-256 digest binding an approval to its exact action scope."""
    payload = {
        "repository_id": str(repository_id),
        "execution_context_id": execution_context_id,
        "commit_sha": commit_sha,
        "action_type": action_type,
        "dependencies": [
            _serialize_dep_for_digest(d)
            for d in sorted(
                dependencies,
                key=lambda x: (
                    x.normalized_name,
                    x.resolved_version,
                    x.wheel_filename,
                    x.wheel_sha256,
                    x.version_spec,
                    x.source,
                    x.purpose,
                ),
            )
        ],
        "network_targets": sorted(network_targets),
        "docker_image": docker_image,
        "command": list(command),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SqliteActionApprovalStore:
    """SQLite persistence for centralized HITL action approvals and append-only audit logs."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._enforce_permissions()

    def _enforce_permissions(self) -> None:
        try:
            os.chmod(self._db_path.parent, 0o700)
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
                CREATE TABLE IF NOT EXISTS action_approvals (
                    action_approval_id TEXT PRIMARY KEY,
                    repository_id TEXT NOT NULL,
                    owner_user_id TEXT,
                    execution_context_id TEXT NOT NULL,
                    commit_sha TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    binding_digest TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            aa_cols = {row[1] for row in conn.execute("PRAGMA table_info(action_approvals)").fetchall()}
            if "owner_user_id" not in aa_cols:
                conn.execute("ALTER TABLE action_approvals ADD COLUMN owner_user_id TEXT")
            existing_idx = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_action_approvals_active_unique'"
            ).fetchone()
            if existing_idx is not None and existing_idx[0] and "'consumed'" in existing_idx[0]:
                conn.execute("DROP INDEX idx_action_approvals_active_unique")
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_action_approvals_active_unique
                ON action_approvals(repository_id, execution_context_id, action_type, binding_digest)
                WHERE status IN ('pending', 'approved')
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS action_approval_audit (
                    event_id TEXT PRIMARY KEY,
                    action_approval_id TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_action_approval_audit_req
                ON action_approval_audit(action_approval_id, occurred_at)
                """
            )

    def _append_audit(
        self,
        conn: sqlite3.Connection,
        *,
        action_approval_id: UUID,
        from_status: ActionApprovalStatus | None,
        to_status: ActionApprovalStatus,
        actor: str,
        reason: str,
        binding_digest: str,
        occurred_at: datetime,
    ) -> ActionApprovalAuditEvent:
        event = ActionApprovalAuditEvent(
            event_id=uuid4(),
            action_approval_id=action_approval_id,
            from_status=from_status,
            to_status=to_status,
            actor=actor,
            reason=reason,
            binding_digest=binding_digest,
            occurred_at=occurred_at,
        )
        conn.execute(
            """
            INSERT INTO action_approval_audit (event_id, action_approval_id, occurred_at, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (str(event.event_id), str(action_approval_id), occurred_at.isoformat(), event.model_dump_json()),
        )
        return event

    def create_or_get_active(
        self,
        *,
        repository_id: UUID,
        execution_context_id: str,
        commit_sha: str,
        action_type: ActionApprovalType,
        requested_action: str,
        purpose: str,
        dependencies: tuple[ActionDependencyItem, ...] = (),
        network_targets: tuple[str, ...] = (),
        docker_image: str | None = None,
        command: tuple[str, ...] = (),
        ttl_seconds: int = 3600,
    ) -> tuple[ActionApprovalRequest, bool]:
        now = utc_now()
        binding_digest = compute_action_binding_digest(
            repository_id=repository_id,
            execution_context_id=execution_context_id,
            commit_sha=commit_sha,
            action_type=action_type,
            dependencies=dependencies,
            network_targets=network_targets,
            docker_image=docker_image,
            command=command,
        )
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    """
                    SELECT payload_json FROM action_approvals
                    WHERE repository_id = ?
                      AND execution_context_id = ?
                      AND action_type = ?
                      AND binding_digest = ?
                      AND status IN ('pending', 'approved')
                    LIMIT 1
                    """,
                    (str(repository_id), execution_context_id, action_type, binding_digest),
                ).fetchone()
                if row is not None:
                    existing = ActionApprovalRequest.model_validate_json(row["payload_json"])
                    if existing.status in {"pending", "approved"} and existing.expires_at <= now:
                        expired = existing.model_copy(update={"status": "expired"})
                        conn.execute(
                            "UPDATE action_approvals SET status = 'expired', payload_json = ? WHERE action_approval_id = ?",
                            (expired.model_dump_json(), str(existing.action_approval_id)),
                        )
                        self._append_audit(
                            conn,
                            action_approval_id=existing.action_approval_id,
                            from_status=existing.status,
                            to_status="expired",
                            actor="system",
                            reason="approval TTL elapsed",
                            binding_digest=existing.binding_digest,
                            occurred_at=now,
                        )
                    else:
                        conn.execute("COMMIT")
                        return existing, False

                req = ActionApprovalRequest(
                    action_approval_id=uuid4(),
                    repository_id=repository_id,
                    execution_context_id=execution_context_id,
                    commit_sha=commit_sha,
                    action_type=action_type,
                    requested_action=requested_action,
                    purpose=purpose,
                    dependencies=dependencies,
                    network_targets=network_targets,
                    docker_image=docker_image,
                    command=command,
                    binding_digest=binding_digest,
                    status="pending",
                    created_at=now,
                    expires_at=now + timedelta(seconds=ttl_seconds),
                )
                conn.execute(
                    """
                    INSERT INTO action_approvals (
                        action_approval_id, repository_id, execution_context_id, commit_sha,
                        action_type, binding_digest, status, created_at, expires_at, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(req.action_approval_id),
                        str(req.repository_id),
                        req.execution_context_id,
                        req.commit_sha,
                        req.action_type,
                        req.binding_digest,
                        req.status,
                        req.created_at.isoformat(),
                        req.expires_at.isoformat(),
                        req.model_dump_json(),
                    ),
                )
                self._append_audit(
                    conn,
                    action_approval_id=req.action_approval_id,
                    from_status=None,
                    to_status="pending",
                    actor="system",
                    reason=f"requested {action_type}",
                    binding_digest=req.binding_digest,
                    occurred_at=now,
                )
                conn.execute("COMMIT")
                return req, True
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_request(self, action_approval_id: UUID) -> ActionApprovalRequest | None:
        now = utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM action_approvals WHERE action_approval_id = ?",
                (str(action_approval_id),),
            ).fetchone()
            if row is None:
                return None
            req = ActionApprovalRequest.model_validate_json(row["payload_json"])
            if req.status in {"pending", "approved"} and req.expires_at <= now:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    expired = req.model_copy(update={"status": "expired"})
                    conn.execute(
                        "UPDATE action_approvals SET status = 'expired', payload_json = ? WHERE action_approval_id = ? AND status IN ('pending', 'approved')",
                        (expired.model_dump_json(), str(action_approval_id)),
                    )
                    self._append_audit(
                        conn,
                        action_approval_id=req.action_approval_id,
                        from_status=req.status,
                        to_status="expired",
                        actor="system",
                        reason="approval TTL elapsed",
                        binding_digest=req.binding_digest,
                        occurred_at=now,
                    )
                    conn.execute("COMMIT")
                    return expired
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            return req

    def list_requests(
        self,
        *,
        repository_id: UUID | None = None,
        execution_context_id: str | None = None,
        status: ActionApprovalStatus | None = None,
        limit: int = 50,
    ) -> tuple[ActionApprovalRequest, ...]:
        clauses: list[str] = []
        params: list[object] = []
        if repository_id is not None:
            clauses.append("repository_id = ?")
            params.append(str(repository_id))
        if execution_context_id is not None:
            clauses.append("execution_context_id = ?")
            params.append(execution_context_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, min(limit, 200)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT action_approval_id FROM action_approvals {where} ORDER BY created_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        out: list[ActionApprovalRequest] = []
        for row in rows:
            req = self.get_request(UUID(row["action_approval_id"]))
            if req is not None:
                out.append(req)
        return tuple(out)

    def transition(
        self,
        action_approval_id: UUID,
        *,
        to_status: Literal["approved", "rejected", "revoked", "consumed"],
        actor: str,
        reason: str = "",
    ) -> ActionApprovalRequest:
        now = utc_now()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT payload_json FROM action_approvals WHERE action_approval_id = ?",
                    (str(action_approval_id),),
                ).fetchone()
                if row is None:
                    raise ApprovalError(f"action approval {action_approval_id} not found")
                req = ActionApprovalRequest.model_validate_json(row["payload_json"])

                if req.status in {"pending", "approved"} and req.expires_at <= now:
                    expired = req.model_copy(update={"status": "expired"})
                    conn.execute(
                        "UPDATE action_approvals SET status = 'expired', payload_json = ? WHERE action_approval_id = ?",
                        (expired.model_dump_json(), str(action_approval_id)),
                    )
                    self._append_audit(
                        conn,
                        action_approval_id=req.action_approval_id,
                        from_status=req.status,
                        to_status="expired",
                        actor="system",
                        reason="approval TTL elapsed",
                        binding_digest=req.binding_digest,
                        occurred_at=now,
                    )
                    conn.execute("COMMIT")
                    raise ApprovalError("action approval has expired")

                allowed_from: dict[str, set[str]] = {
                    "approved": {"pending"},
                    "rejected": {"pending"},
                    "revoked": {"pending", "approved"},
                    "consumed": {"approved"},
                }
                if req.status not in allowed_from[to_status]:
                    raise ApprovalError(
                        f"cannot transition action approval from '{req.status}' to '{to_status}'"
                    )

                updates: dict[str, object] = {"status": to_status}
                if to_status in {"approved", "rejected"}:
                    updates["actor"] = actor
                    updates["comment"] = reason
                    updates["decided_at"] = now
                elif to_status == "revoked":
                    updates["revoked_at"] = now
                elif to_status == "consumed":
                    updates["consumed_at"] = now

                updated = req.model_copy(update=updates)
                conn.execute(
                    "UPDATE action_approvals SET status = ?, payload_json = ? WHERE action_approval_id = ?",
                    (updated.status, updated.model_dump_json(), str(action_approval_id)),
                )
                self._append_audit(
                    conn,
                    action_approval_id=req.action_approval_id,
                    from_status=req.status,
                    to_status=to_status,
                    actor=actor,
                    reason=reason,
                    binding_digest=req.binding_digest,
                    occurred_at=now,
                )
                conn.execute("COMMIT")
                return updated
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def list_audit_events(self, action_approval_id: UUID) -> tuple[ActionApprovalAuditEvent, ...]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM action_approval_audit WHERE action_approval_id = ? ORDER BY occurred_at ASC",
                (str(action_approval_id),),
            ).fetchall()
        return tuple(ActionApprovalAuditEvent.model_validate_json(r["payload_json"]) for r in rows)
