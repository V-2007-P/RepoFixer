"""Multi-tenant user, session, OAuth state, and GitHub App installation persistence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.core.crypto import TokenCipher


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


ConnectionStatus = Literal["disconnected", "pending_installation", "connected", "revoked"]
InstallationStatus = Literal["active", "suspended", "removed"]


class UserAccount(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    github_user_id: int | None = None
    github_login: str
    display_name: str = ""
    avatar_url: str = ""
    created_at: datetime
    updated_at: datetime


class UserSession(BaseModel):
    model_config = ConfigDict(frozen=True)

    session_id: str
    user_id: str
    csrf_token: str
    expires_at: datetime
    revoked_at: datetime | None = None
    created_at: datetime


class OAuthStateRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    state_hash: str
    purpose: Literal["oauth_login", "app_install"]
    user_id: str | None = None
    redirect_to: str = "/"
    expires_at: datetime
    consumed_at: datetime | None = None
    created_at: datetime


class GitHubInstallation(BaseModel):
    model_config = ConfigDict(frozen=True)

    installation_id: int
    owner_user_id: str
    account_login: str
    account_type: str = "User"
    status: InstallationStatus = "active"
    permissions: dict[str, str] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class GitHubUserConnection(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    github_user_id: int
    github_login: str
    status: ConnectionStatus = "pending_installation"
    encrypted_access_token: str = ""
    encrypted_refresh_token: str = ""
    token_expires_at: datetime | None = None
    updated_at: datetime


class SqliteAuthStore:
    """SQLite store for users, sessions, one-time OAuth states, and GitHub App installations."""

    def __init__(self, db_path: Path, *, cipher: TokenCipher | None = None) -> None:
        self._db_path = db_path
        self._cipher = cipher
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_db(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    github_user_id INTEGER UNIQUE,
                    github_login TEXT NOT NULL,
                    display_name TEXT NOT NULL DEFAULT '',
                    avatar_url TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    csrf_token TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS oauth_states (
                    state_hash TEXT PRIMARY KEY,
                    purpose TEXT NOT NULL,
                    user_id TEXT,
                    redirect_to TEXT NOT NULL DEFAULT '/',
                    expires_at TEXT NOT NULL,
                    consumed_at TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS github_user_connections (
                    user_id TEXT PRIMARY KEY,
                    github_user_id INTEGER NOT NULL,
                    github_login TEXT NOT NULL,
                    status TEXT NOT NULL,
                    encrypted_access_token TEXT NOT NULL DEFAULT '',
                    encrypted_refresh_token TEXT NOT NULL DEFAULT '',
                    token_expires_at TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS github_installations (
                    installation_id INTEGER PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    account_login TEXT NOT NULL,
                    account_type TEXT NOT NULL DEFAULT 'User',
                    status TEXT NOT NULL DEFAULT 'active',
                    permissions_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS installation_token_cache (
                    installation_id INTEGER PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    encrypted_token TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
        if os.name == "posix":
            try:
                os.chmod(self._db_path, 0o600)
            except OSError:
                pass

    def upsert_github_user(
        self,
        *,
        github_user_id: int,
        github_login: str,
        display_name: str = "",
        avatar_url: str = "",
    ) -> UserAccount:
        now = _utc_now()
        now_iso = now.isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM users WHERE github_user_id = ?",
                    (github_user_id,),
                ).fetchone()
                if row is None:
                    user_id = str(uuid4())
                    conn.execute(
                        """
                        INSERT INTO users (user_id, github_user_id, github_login, display_name, avatar_url, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (user_id, github_user_id, github_login, display_name, avatar_url, now_iso, now_iso),
                    )
                    created_at = now
                else:
                    user_id = row["user_id"]
                    created_at = datetime.fromisoformat(row["created_at"])
                    conn.execute(
                        """
                        UPDATE users
                        SET github_login = ?, display_name = ?, avatar_url = ?, updated_at = ?
                        WHERE user_id = ?
                        """,
                        (github_login, display_name, avatar_url, now_iso, user_id),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return UserAccount(
            user_id=user_id,
            github_user_id=github_user_id,
            github_login=github_login,
            display_name=display_name,
            avatar_url=avatar_url,
            created_at=created_at,
            updated_at=now,
        )

    def get_user(self, user_id: str) -> UserAccount | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        if row is None:
            return None
        return UserAccount(
            user_id=row["user_id"],
            github_user_id=row["github_user_id"],
            github_login=row["github_login"],
            display_name=row["display_name"],
            avatar_url=row["avatar_url"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def create_session(self, user_id: str, *, ttl_seconds: int = 86_400) -> UserSession:
        now = _utc_now()
        expires = now + timedelta(seconds=ttl_seconds)
        session_id = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(24)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_sessions (session_id, user_id, csrf_token, expires_at, revoked_at, created_at)
                VALUES (?, ?, ?, ?, NULL, ?)
                """,
                (session_id, user_id, csrf_token, expires.isoformat(), now.isoformat()),
            )
        return UserSession(
            session_id=session_id,
            user_id=user_id,
            csrf_token=csrf_token,
            expires_at=expires,
            created_at=now,
        )

    def get_active_session(self, session_id: str) -> UserSession | None:
        if not session_id:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM user_sessions WHERE session_id = ?", (session_id,)).fetchone()
        if row is None or row["revoked_at"] is not None:
            return None
        expires_at = datetime.fromisoformat(row["expires_at"])
        if expires_at <= _utc_now():
            return None
        return UserSession(
            session_id=row["session_id"],
            user_id=row["user_id"],
            csrf_token=row["csrf_token"],
            expires_at=expires_at,
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def revoke_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE user_sessions SET revoked_at = ? WHERE session_id = ? AND revoked_at IS NULL",
                (_utc_now().isoformat(), session_id),
            )

    def create_oauth_state(
        self,
        *,
        purpose: Literal["oauth_login", "app_install"],
        user_id: str | None = None,
        redirect_to: str = "/",
        ttl_seconds: int = 600,
    ) -> str:
        raw_state = secrets.token_urlsafe(32)
        state_hash = _hash_token(raw_state)
        now = _utc_now()
        expires_at = now + timedelta(seconds=ttl_seconds)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO oauth_states (state_hash, purpose, user_id, redirect_to, expires_at, consumed_at, created_at)
                VALUES (?, ?, ?, ?, ?, NULL, ?)
                """,
                (state_hash, purpose, user_id, redirect_to, expires_at.isoformat(), now.isoformat()),
            )
        return raw_state

    def consume_oauth_state(
        self,
        raw_state: str,
        *,
        expected_purpose: Literal["oauth_login", "app_install"],
    ) -> OAuthStateRecord | None:
        if not raw_state:
            return None
        state_hash = _hash_token(raw_state)
        now = _utc_now()
        now_iso = now.isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM oauth_states WHERE state_hash = ? AND purpose = ?",
                    (state_hash, expected_purpose),
                ).fetchone()
                if row is None or row["consumed_at"] is not None:
                    conn.execute("ROLLBACK")
                    return None
                expires_at = datetime.fromisoformat(row["expires_at"])
                if expires_at <= now:
                    conn.execute("ROLLBACK")
                    return None
                updated = conn.execute(
                    "UPDATE oauth_states SET consumed_at = ? WHERE state_hash = ? AND consumed_at IS NULL",
                    (now_iso, state_hash),
                )
                if updated.rowcount != 1:
                    conn.execute("ROLLBACK")
                    return None
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return OAuthStateRecord(
            state_hash=row["state_hash"],
            purpose=row["purpose"],
            user_id=row["user_id"],
            redirect_to=row["redirect_to"],
            expires_at=expires_at,
            consumed_at=now,
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def save_user_connection(
        self,
        *,
        user_id: str,
        github_user_id: int,
        github_login: str,
        status: ConnectionStatus,
        access_token: str = "",
        refresh_token: str = "",
        token_expires_at: datetime | None = None,
    ) -> GitHubUserConnection:
        if (access_token or refresh_token) and self._cipher is None:
            raise ValueError("TokenCipher is required to persist GitHub user tokens")
        enc_access = (
            self._cipher.encrypt(access_token, associated_data=f"{user_id}:access")
            if access_token and self._cipher is not None
            else ""
        )
        enc_refresh = (
            self._cipher.encrypt(refresh_token, associated_data=f"{user_id}:refresh")
            if refresh_token and self._cipher is not None
            else ""
        )
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO github_user_connections (
                    user_id, github_user_id, github_login, status,
                    encrypted_access_token, encrypted_refresh_token, token_expires_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    github_user_id = excluded.github_user_id,
                    github_login = excluded.github_login,
                    status = excluded.status,
                    encrypted_access_token = CASE WHEN excluded.encrypted_access_token != '' THEN excluded.encrypted_access_token ELSE github_user_connections.encrypted_access_token END,
                    encrypted_refresh_token = CASE WHEN excluded.encrypted_refresh_token != '' THEN excluded.encrypted_refresh_token ELSE github_user_connections.encrypted_refresh_token END,
                    token_expires_at = COALESCE(excluded.token_expires_at, github_user_connections.token_expires_at),
                    updated_at = excluded.updated_at
                """,
                (
                    user_id,
                    github_user_id,
                    github_login,
                    status,
                    enc_access,
                    enc_refresh,
                    token_expires_at.isoformat() if token_expires_at else None,
                    now.isoformat(),
                ),
            )
        return GitHubUserConnection(
            user_id=user_id,
            github_user_id=github_user_id,
            github_login=github_login,
            status=status,
            encrypted_access_token=enc_access,
            encrypted_refresh_token=enc_refresh,
            token_expires_at=token_expires_at,
            updated_at=now,
        )

    def get_user_connection(self, user_id: str) -> GitHubUserConnection | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM github_user_connections WHERE user_id = ?", (user_id,)).fetchone()
        if row is None:
            return None
        return GitHubUserConnection(
            user_id=row["user_id"],
            github_user_id=row["github_user_id"],
            github_login=row["github_login"],
            status=row["status"],
            encrypted_access_token=row["encrypted_access_token"],
            encrypted_refresh_token=row["encrypted_refresh_token"],
            token_expires_at=datetime.fromisoformat(row["token_expires_at"]) if row["token_expires_at"] else None,
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def decrypt_user_access_token(self, user_id: str) -> str | None:
        conn_rec = self.get_user_connection(user_id)
        if conn_rec is None or not conn_rec.encrypted_access_token or self._cipher is None:
            return None
        return self._cipher.decrypt(conn_rec.encrypted_access_token, associated_data=f"{user_id}:access")

    def disconnect_user(self, user_id: str) -> None:
        now_iso = _utc_now().isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE github_user_connections
                    SET status = 'disconnected', encrypted_access_token = '', encrypted_refresh_token = '',
                        token_expires_at = NULL, updated_at = ?
                    WHERE user_id = ?
                    """,
                    (now_iso, user_id),
                )
                conn.execute("DELETE FROM installation_token_cache WHERE owner_user_id = ?", (user_id,))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def upsert_installation(
        self,
        *,
        installation_id: int,
        owner_user_id: str,
        account_login: str,
        account_type: str = "User",
        status: InstallationStatus = "active",
        permissions: dict[str, str] | None = None,
    ) -> GitHubInstallation:
        import json as _json

        now = _utc_now()
        now_iso = now.isoformat()
        perms_json = _json.dumps(permissions or {}, sort_keys=True)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT owner_user_id, created_at FROM github_installations WHERE installation_id = ?",
                    (installation_id,),
                ).fetchone()
                if existing is not None and existing["owner_user_id"] != owner_user_id:
                    # Reassign only when explicitly associating via verified user callback; keep audit timestamp
                    created_at = datetime.fromisoformat(existing["created_at"])
                elif existing is not None:
                    created_at = datetime.fromisoformat(existing["created_at"])
                else:
                    created_at = now
                conn.execute(
                    """
                    INSERT INTO github_installations (
                        installation_id, owner_user_id, account_login, account_type,
                        status, permissions_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(installation_id) DO UPDATE SET
                        owner_user_id = excluded.owner_user_id,
                        account_login = excluded.account_login,
                        account_type = excluded.account_type,
                        status = excluded.status,
                        permissions_json = excluded.permissions_json,
                        updated_at = excluded.updated_at
                    """,
                    (installation_id, owner_user_id, account_login, account_type, status, perms_json, now_iso, now_iso),
                )
                conn.execute(
                    """
                    UPDATE github_user_connections
                    SET status = ?, updated_at = ?
                    WHERE user_id = ? AND status != 'disconnected'
                    """,
                    ("connected" if status == "active" else "revoked", now_iso, owner_user_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return GitHubInstallation(
            installation_id=installation_id,
            owner_user_id=owner_user_id,
            account_login=account_login,
            account_type=account_type,
            status=status,
            permissions=permissions or {},
            created_at=created_at,
            updated_at=now,
        )

    def list_user_installations(self, owner_user_id: str, *, active_only: bool = False) -> list[GitHubInstallation]:
        import json as _json

        query = "SELECT * FROM github_installations WHERE owner_user_id = ?"
        params: list[object] = [owner_user_id]
        if active_only:
            query += " AND status = 'active'"
        query += " ORDER BY installation_id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            GitHubInstallation(
                installation_id=row["installation_id"],
                owner_user_id=row["owner_user_id"],
                account_login=row["account_login"],
                account_type=row["account_type"],
                status=row["status"],
                permissions=_json.loads(row["permissions_json"] or "{}"),
                created_at=datetime.fromisoformat(row["created_at"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )
            for row in rows
        ]

    def update_installation_status(self, installation_id: int, status: InstallationStatus) -> None:
        now_iso = _utc_now().isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT owner_user_id FROM github_installations WHERE installation_id = ?",
                    (installation_id,),
                ).fetchone()
                conn.execute(
                    "UPDATE github_installations SET status = ?, updated_at = ? WHERE installation_id = ?",
                    (status, now_iso, installation_id),
                )
                if status in {"removed", "suspended"}:
                    conn.execute("DELETE FROM installation_token_cache WHERE installation_id = ?", (installation_id,))
                    if row is not None:
                        active_left = conn.execute(
                            "SELECT 1 FROM github_installations WHERE owner_user_id = ? AND status = 'active' LIMIT 1",
                            (row["owner_user_id"],),
                        ).fetchone()
                        if active_left is None:
                            conn.execute(
                                "UPDATE github_user_connections SET status = 'revoked', updated_at = ? WHERE user_id = ? AND status != 'disconnected'",
                                (now_iso, row["owner_user_id"]),
                            )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_cached_installation_token(self, installation_id: int, owner_user_id: str) -> str | None:
        if self._cipher is None:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT encrypted_token, expires_at FROM installation_token_cache
                WHERE installation_id = ? AND owner_user_id = ?
                """,
                (installation_id, owner_user_id),
            ).fetchone()
        if row is None:
            return None
        expires_at = datetime.fromisoformat(row["expires_at"])
        # Refresh 60s before actual expiry
        if expires_at <= _utc_now() + timedelta(seconds=60):
            return None
        return self._cipher.decrypt(
            row["encrypted_token"],
            associated_data=f"{owner_user_id}:inst:{installation_id}",
        )

    def cache_installation_token(
        self,
        *,
        installation_id: int,
        owner_user_id: str,
        token: str,
        expires_at: datetime,
    ) -> None:
        if self._cipher is None:
            return
        enc = self._cipher.encrypt(token, associated_data=f"{owner_user_id}:inst:{installation_id}")
        now_iso = _utc_now().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO installation_token_cache (installation_id, owner_user_id, encrypted_token, expires_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(installation_id) DO UPDATE SET
                    owner_user_id = excluded.owner_user_id,
                    encrypted_token = excluded.encrypted_token,
                    expires_at = excluded.expires_at,
                    updated_at = excluded.updated_at
                """,
                (installation_id, owner_user_id, enc, expires_at.isoformat(), now_iso),
            )
