"""Centralized RPM, TPM, and durable UTC-day RPD rate limiter for Gemini embeddings."""

from __future__ import annotations

import math
import os
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict

from app.core.config import EmbeddingQuotaSettings


class EmbeddingQuotaError(RuntimeError):
    """Raised when application-level Gemini embedding quota is exhausted."""

    code = "embedding_quota_exhausted"


class PreSendProviderError(RuntimeError):
    """Raised when a provider fails deterministically before sending any network request."""


class EmbeddingUsageSummary(BaseModel):
    """Sanitized usage visibility summary; never exposes API keys or source text."""

    model_config = ConfigDict(frozen=True)

    requests_used_today: int
    daily_cap: int
    remaining_daily_budget: int
    requests_used_minute: int
    rpm_cap: int
    tokens_used_minute: int
    tpm_cap: int
    last_reset_at: datetime


@dataclass(frozen=True, slots=True)
class QuotaReservation:
    reservation_id: UUID
    utc_day: str
    requests: int
    estimated_tokens: int


class QuotaStore(Protocol):
    """Persistence boundary for RPM/TPM sliding window and UTC-day RPD counters."""

    def reserve(
        self,
        *,
        now: datetime,
        requests: int,
        estimated_tokens: int,
        rpm_cap: int,
        tpm_cap: int,
        rpd_cap: int,
    ) -> QuotaReservation: ...

    def release(self, reservation: QuotaReservation) -> None: ...

    def summary(
        self,
        *,
        now: datetime,
        rpm_cap: int,
        tpm_cap: int,
        rpd_cap: int,
    ) -> EmbeddingUsageSummary: ...


def _utc_day_and_midnight(now: datetime) -> tuple[str, datetime]:
    utc = now.astimezone(timezone.utc)
    midnight = datetime(utc.year, utc.month, utc.day, tzinfo=timezone.utc)
    return utc.date().isoformat(), midnight


class InMemoryQuotaStore:
    """Thread-safe in-memory quota store for standalone/unit-test usage."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._minute_events: deque[tuple[UUID, float, int, int]] = deque()
        self._daily_counts: dict[str, int] = {}

    def _prune(self, now_ts: float) -> None:
        cutoff = now_ts - 60.0
        while self._minute_events and self._minute_events[0][1] <= cutoff:
            self._minute_events.popleft()

    def reserve(
        self,
        *,
        now: datetime,
        requests: int,
        estimated_tokens: int,
        rpm_cap: int,
        tpm_cap: int,
        rpd_cap: int,
    ) -> QuotaReservation:
        utc_day, _ = _utc_day_and_midnight(now)
        now_ts = now.timestamp()
        with self._lock:
            self._prune(now_ts)
            daily_used = self._daily_counts.get(utc_day, 0)
            min_reqs = sum(item[2] for item in self._minute_events)
            min_toks = sum(item[3] for item in self._minute_events)
            if daily_used + requests > rpd_cap:
                raise EmbeddingQuotaError("embedding_quota_exhausted: daily RPD limit reached")
            if min_reqs + requests > rpm_cap:
                raise EmbeddingQuotaError("embedding_quota_exhausted: per-minute RPM limit reached")
            if min_toks + estimated_tokens > tpm_cap:
                raise EmbeddingQuotaError("embedding_quota_exhausted: per-minute TPM limit reached")

            res_id = uuid4()
            self._minute_events.append((res_id, now_ts, requests, estimated_tokens))
            self._daily_counts[utc_day] = daily_used + requests
            return QuotaReservation(
                reservation_id=res_id,
                utc_day=utc_day,
                requests=requests,
                estimated_tokens=estimated_tokens,
            )

    def release(self, reservation: QuotaReservation) -> None:
        with self._lock:
            for idx, item in enumerate(self._minute_events):
                if item[0] == reservation.reservation_id:
                    del self._minute_events[idx]
                    current = self._daily_counts.get(reservation.utc_day, 0)
                    self._daily_counts[reservation.utc_day] = max(0, current - reservation.requests)
                    break

    def summary(
        self,
        *,
        now: datetime,
        rpm_cap: int,
        tpm_cap: int,
        rpd_cap: int,
    ) -> EmbeddingUsageSummary:
        utc_day, midnight = _utc_day_and_midnight(now)
        now_ts = now.timestamp()
        with self._lock:
            self._prune(now_ts)
            daily_used = self._daily_counts.get(utc_day, 0)
            min_reqs = sum(item[2] for item in self._minute_events)
            min_toks = sum(item[3] for item in self._minute_events)
        return EmbeddingUsageSummary(
            requests_used_today=daily_used,
            daily_cap=rpd_cap,
            remaining_daily_budget=max(0, rpd_cap - daily_used),
            requests_used_minute=min_reqs,
            rpm_cap=rpm_cap,
            tokens_used_minute=min_toks,
            tpm_cap=tpm_cap,
            last_reset_at=midnight,
        )


class SqliteQuotaStore:
    """Durable SQLite quota store surviving process restarts."""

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
                    CREATE TABLE IF NOT EXISTS embedding_daily_usage (
                        utc_day TEXT PRIMARY KEY,
                        requests_used INTEGER NOT NULL DEFAULT 0,
                        last_reset_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS embedding_minute_events (
                        reservation_id TEXT PRIMARY KEY,
                        created_ts REAL NOT NULL,
                        requests INTEGER NOT NULL,
                        tokens INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_embedding_minute_ts
                    ON embedding_minute_events (created_ts)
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

    def reserve(
        self,
        *,
        now: datetime,
        requests: int,
        estimated_tokens: int,
        rpm_cap: int,
        tpm_cap: int,
        rpd_cap: int,
    ) -> QuotaReservation:
        utc_day, midnight = _utc_day_and_midnight(now)
        now_ts = now.timestamp()
        cutoff = now_ts - 60.0
        res_id = uuid4()

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM embedding_minute_events WHERE created_ts <= ?", (cutoff,))
                conn.execute(
                    """
                    INSERT OR IGNORE INTO embedding_daily_usage (utc_day, requests_used, last_reset_at)
                    VALUES (?, 0, ?)
                    """,
                    (utc_day, midnight.isoformat()),
                )
                daily_used = conn.execute(
                    "SELECT requests_used FROM embedding_daily_usage WHERE utc_day = ?",
                    (utc_day,),
                ).fetchone()[0]
                min_reqs, min_toks = conn.execute(
                    "SELECT COALESCE(SUM(requests), 0), COALESCE(SUM(tokens), 0) FROM embedding_minute_events"
                ).fetchone()

                if daily_used + requests > rpd_cap:
                    conn.execute("ROLLBACK")
                    raise EmbeddingQuotaError("embedding_quota_exhausted: daily RPD limit reached")
                if min_reqs + requests > rpm_cap:
                    conn.execute("ROLLBACK")
                    raise EmbeddingQuotaError("embedding_quota_exhausted: per-minute RPM limit reached")
                if min_toks + estimated_tokens > tpm_cap:
                    conn.execute("ROLLBACK")
                    raise EmbeddingQuotaError("embedding_quota_exhausted: per-minute TPM limit reached")

                conn.execute(
                    """
                    INSERT INTO embedding_minute_events (reservation_id, created_ts, requests, tokens)
                    VALUES (?, ?, ?, ?)
                    """,
                    (str(res_id), now_ts, requests, estimated_tokens),
                )
                conn.execute(
                    """
                    UPDATE embedding_daily_usage
                    SET requests_used = requests_used + ?
                    WHERE utc_day = ?
                    """,
                    (requests, utc_day),
                )
                conn.execute("COMMIT")
                return QuotaReservation(
                    reservation_id=res_id,
                    utc_day=utc_day,
                    requests=requests,
                    estimated_tokens=estimated_tokens,
                )
            except EmbeddingQuotaError:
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

    def release(self, reservation: QuotaReservation) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.execute(
                    "DELETE FROM embedding_minute_events WHERE reservation_id = ?",
                    (str(reservation.reservation_id),),
                )
                if cursor.rowcount == 1:
                    conn.execute(
                        """
                        UPDATE embedding_daily_usage
                        SET requests_used = MAX(0, requests_used - ?)
                        WHERE utc_day = ?
                        """,
                        (reservation.requests, reservation.utc_day),
                    )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
                self._enforce_permissions()

    def summary(
        self,
        *,
        now: datetime,
        rpm_cap: int,
        tpm_cap: int,
        rpd_cap: int,
    ) -> EmbeddingUsageSummary:
        utc_day, midnight = _utc_day_and_midnight(now)
        cutoff = now.timestamp() - 60.0
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM embedding_minute_events WHERE created_ts <= ?", (cutoff,))
                row = conn.execute(
                    "SELECT requests_used, last_reset_at FROM embedding_daily_usage WHERE utc_day = ?",
                    (utc_day,),
                ).fetchone()
                daily_used = row[0] if row is not None else 0
                reset_at = datetime.fromisoformat(row[1]) if row is not None else midnight
                min_reqs, min_toks = conn.execute(
                    "SELECT COALESCE(SUM(requests), 0), COALESCE(SUM(tokens), 0) FROM embedding_minute_events"
                ).fetchone()
                conn.execute("COMMIT")
                return EmbeddingUsageSummary(
                    requests_used_today=daily_used,
                    daily_cap=rpd_cap,
                    remaining_daily_budget=max(0, rpd_cap - daily_used),
                    requests_used_minute=min_reqs,
                    rpm_cap=rpm_cap,
                    tokens_used_minute=min_toks,
                    tpm_cap=tpm_cap,
                    last_reset_at=reset_at,
                )
            finally:
                conn.close()


class EmbeddingRateLimiter:
    """Centralized limiter enforcing RPM, TPM, and UTC-day RPD caps."""

    def __init__(
        self,
        *,
        settings: EmbeddingQuotaSettings | None = None,
        store: QuotaStore | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._settings = settings or EmbeddingQuotaSettings()
        self._store = store or InMemoryQuotaStore()
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def estimate_tokens(self, texts: list[str]) -> int:
        """Return a conservative application-level token safety estimate.

        This is intentionally more conservative than Google's exact tokenizer
        (which is not bundled locally): it uses
        ``max(len(text), ceil(len(text.encode("utf-8")) / 2))`` per text and
        sums across the full submitted batch without truncating accounting.
        """
        return sum(
            max(len(text), math.ceil(len(text.encode("utf-8")) / 2))
            for text in texts
        )

    def reserve_batch(self, texts: list[str]) -> QuotaReservation:
        estimated = self.estimate_tokens(texts)
        return self._store.reserve(
            now=self._clock(),
            requests=1,
            estimated_tokens=estimated,
            rpm_cap=self._settings.max_requests_per_minute,
            tpm_cap=self._settings.max_tokens_per_minute,
            rpd_cap=self._settings.max_requests_per_day,
        )

    def release(self, reservation: QuotaReservation) -> None:
        self._store.release(reservation)

    def summary(self) -> EmbeddingUsageSummary:
        return self._store.summary(
            now=self._clock(),
            rpm_cap=self._settings.max_requests_per_minute,
            tpm_cap=self._settings.max_tokens_per_minute,
            rpd_cap=self._settings.max_requests_per_day,
        )
