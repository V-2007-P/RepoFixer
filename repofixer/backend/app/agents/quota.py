"""Persistent RPM, TPM, and UTC-day RPD quota guardrails for Gemini patch generation."""

from __future__ import annotations

import math
import os
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Protocol
from uuid import UUID, uuid4

from app.agents.models import GenerationUsageSummary
from app.core.config import GenerationQuotaSettings
from app.core.errors import GenerationQuotaError


@dataclass(frozen=True, slots=True)
class GenerationQuotaReservation:
    reservation_id: UUID
    utc_day: str
    requests: int
    estimated_tokens: int


class GenerationQuotaStore(Protocol):
    def reserve(
        self,
        *,
        now: datetime,
        requests: int,
        estimated_tokens: int,
        rpm_cap: int,
        tpm_cap: int,
        rpd_cap: int,
    ) -> GenerationQuotaReservation: ...

    def release(self, reservation: GenerationQuotaReservation) -> None: ...

    def summary(
        self,
        *,
        now: datetime,
        rpm_cap: int,
        tpm_cap: int,
        rpd_cap: int,
    ) -> GenerationUsageSummary: ...


def _utc_day_and_midnight(now: datetime) -> tuple[str, datetime]:
    utc = now.astimezone(timezone.utc)
    midnight = datetime(utc.year, utc.month, utc.day, tzinfo=timezone.utc)
    return utc.date().isoformat(), midnight


def _seconds_until_next_utc_midnight(now: datetime) -> int:
    utc = now.astimezone(timezone.utc)
    _, midnight = _utc_day_and_midnight(utc)
    return max(1, math.ceil((midnight + timedelta(days=1) - utc).total_seconds()))


def _window_retry_after(
    events: list[tuple[float, int, int]],
    *,
    now_ts: float,
    current_total: int,
    needed: int,
    cap: int,
    use_tokens: bool,
) -> int:
    """Return seconds until enough sliding-window events expire to satisfy needed capacity."""
    if needed > cap:
        return 60
    freed = 0
    for created_ts, reqs, toks in sorted(events, key=lambda item: item[0]):
        freed += toks if use_tokens else reqs
        if (current_total - freed) + needed <= cap:
            return max(1, math.ceil(created_ts + 60.0 - now_ts))
    return 60


class InMemoryGenerationQuotaStore:
    """Thread-safe in-memory generation quota store for standalone/unit-test usage."""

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
    ) -> GenerationQuotaReservation:
        utc_day, _ = _utc_day_and_midnight(now)
        now_ts = now.timestamp()
        with self._lock:
            self._prune(now_ts)
            daily_used = self._daily_counts.get(utc_day, 0)
            min_reqs = sum(item[2] for item in self._minute_events)
            min_toks = sum(item[3] for item in self._minute_events)
            if daily_used + requests > rpd_cap:
                raise GenerationQuotaError(
                    "generation_quota_exhausted: daily RPD limit reached",
                    retry_after_seconds=_seconds_until_next_utc_midnight(now),
                )
            if min_reqs + requests > rpm_cap:
                events = [(item[1], item[2], item[3]) for item in self._minute_events]
                raise GenerationQuotaError(
                    "generation_quota_exhausted: per-minute RPM limit reached",
                    retry_after_seconds=_window_retry_after(
                        events,
                        now_ts=now_ts,
                        current_total=min_reqs,
                        needed=requests,
                        cap=rpm_cap,
                        use_tokens=False,
                    ),
                )
            if min_toks + estimated_tokens > tpm_cap:
                events = [(item[1], item[2], item[3]) for item in self._minute_events]
                raise GenerationQuotaError(
                    "generation_quota_exhausted: per-minute TPM limit reached",
                    retry_after_seconds=_window_retry_after(
                        events,
                        now_ts=now_ts,
                        current_total=min_toks,
                        needed=estimated_tokens,
                        cap=tpm_cap,
                        use_tokens=True,
                    ),
                )
            res_id = uuid4()
            self._minute_events.append((res_id, now_ts, requests, estimated_tokens))
            self._daily_counts[utc_day] = daily_used + requests
            return GenerationQuotaReservation(
                reservation_id=res_id,
                utc_day=utc_day,
                requests=requests,
                estimated_tokens=estimated_tokens,
            )

    def release(self, reservation: GenerationQuotaReservation) -> None:
        with self._lock:
            for index, item in enumerate(self._minute_events):
                if item[0] == reservation.reservation_id:
                    del self._minute_events[index]
                    current = self._daily_counts.get(reservation.utc_day, 0)
                    self._daily_counts[reservation.utc_day] = max(0, current - reservation.requests)
                    return

    def summary(
        self,
        *,
        now: datetime,
        rpm_cap: int,
        tpm_cap: int,
        rpd_cap: int,
    ) -> GenerationUsageSummary:
        utc_day, midnight = _utc_day_and_midnight(now)
        now_ts = now.timestamp()
        with self._lock:
            self._prune(now_ts)
            daily_used = self._daily_counts.get(utc_day, 0)
            min_reqs = sum(item[2] for item in self._minute_events)
            min_toks = sum(item[3] for item in self._minute_events)
        return GenerationUsageSummary(
            requests_used_today=daily_used,
            daily_cap=rpd_cap,
            remaining_daily_budget=max(0, rpd_cap - daily_used),
            requests_used_minute=min_reqs,
            rpm_cap=rpm_cap,
            tokens_used_minute=min_toks,
            tpm_cap=tpm_cap,
            last_reset_at=midnight,
        )


class SqliteGenerationQuotaStore:
    """Durable SQLite generation quota store safe across threads and processes."""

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
                    CREATE TABLE IF NOT EXISTS generation_daily_usage (
                        utc_day TEXT PRIMARY KEY,
                        requests_used INTEGER NOT NULL DEFAULT 0,
                        last_reset_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS generation_quota_events (
                        reservation_id TEXT PRIMARY KEY,
                        created_ts REAL NOT NULL,
                        requests INTEGER NOT NULL,
                        tokens INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_generation_quota_ts
                    ON generation_quota_events (created_ts)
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
    ) -> GenerationQuotaReservation:
        utc_day, midnight = _utc_day_and_midnight(now)
        now_ts = now.timestamp()
        cutoff = now_ts - 60.0
        res_id = uuid4()

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM generation_quota_events WHERE created_ts <= ?", (cutoff,))
                conn.execute(
                    """
                    INSERT OR IGNORE INTO generation_daily_usage (utc_day, requests_used, last_reset_at)
                    VALUES (?, 0, ?)
                    """,
                    (utc_day, midnight.isoformat()),
                )
                daily_used = conn.execute(
                    "SELECT requests_used FROM generation_daily_usage WHERE utc_day = ?",
                    (utc_day,),
                ).fetchone()[0]
                min_reqs, min_toks = conn.execute(
                    "SELECT COALESCE(SUM(requests), 0), COALESCE(SUM(tokens), 0) FROM generation_quota_events"
                ).fetchone()

                if daily_used + requests > rpd_cap:
                    conn.execute("ROLLBACK")
                    raise GenerationQuotaError(
                        "generation_quota_exhausted: daily RPD limit reached",
                        retry_after_seconds=_seconds_until_next_utc_midnight(now),
                    )
                if min_reqs + requests > rpm_cap:
                    events = conn.execute(
                        "SELECT created_ts, requests, tokens FROM generation_quota_events ORDER BY created_ts ASC"
                    ).fetchall()
                    conn.execute("ROLLBACK")
                    raise GenerationQuotaError(
                        "generation_quota_exhausted: per-minute RPM limit reached",
                        retry_after_seconds=_window_retry_after(
                            events,
                            now_ts=now_ts,
                            current_total=min_reqs,
                            needed=requests,
                            cap=rpm_cap,
                            use_tokens=False,
                        ),
                    )
                if min_toks + estimated_tokens > tpm_cap:
                    events = conn.execute(
                        "SELECT created_ts, requests, tokens FROM generation_quota_events ORDER BY created_ts ASC"
                    ).fetchall()
                    conn.execute("ROLLBACK")
                    raise GenerationQuotaError(
                        "generation_quota_exhausted: per-minute TPM limit reached",
                        retry_after_seconds=_window_retry_after(
                            events,
                            now_ts=now_ts,
                            current_total=min_toks,
                            needed=estimated_tokens,
                            cap=tpm_cap,
                            use_tokens=True,
                        ),
                    )

                conn.execute(
                    """
                    INSERT INTO generation_quota_events (reservation_id, created_ts, requests, tokens)
                    VALUES (?, ?, ?, ?)
                    """,
                    (str(res_id), now_ts, requests, estimated_tokens),
                )
                conn.execute(
                    """
                    UPDATE generation_daily_usage
                    SET requests_used = requests_used + ?
                    WHERE utc_day = ?
                    """,
                    (requests, utc_day),
                )
                conn.execute("COMMIT")
                return GenerationQuotaReservation(
                    reservation_id=res_id,
                    utc_day=utc_day,
                    requests=requests,
                    estimated_tokens=estimated_tokens,
                )
            except GenerationQuotaError:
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

    def release(self, reservation: GenerationQuotaReservation) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.execute(
                    "DELETE FROM generation_quota_events WHERE reservation_id = ?",
                    (str(reservation.reservation_id),),
                )
                if cursor.rowcount == 1:
                    conn.execute(
                        """
                        UPDATE generation_daily_usage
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
    ) -> GenerationUsageSummary:
        utc_day, midnight = _utc_day_and_midnight(now)
        cutoff = now.timestamp() - 60.0
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM generation_quota_events WHERE created_ts <= ?", (cutoff,))
                row = conn.execute(
                    "SELECT requests_used, last_reset_at FROM generation_daily_usage WHERE utc_day = ?",
                    (utc_day,),
                ).fetchone()
                daily_used = row[0] if row is not None else 0
                reset_at = datetime.fromisoformat(row[1]) if row is not None else midnight
                min_reqs, min_toks = conn.execute(
                    "SELECT COALESCE(SUM(requests), 0), COALESCE(SUM(tokens), 0) FROM generation_quota_events"
                ).fetchone()
                conn.execute("COMMIT")
                return GenerationUsageSummary(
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


class GenerationRateLimiter:
    """Centralized limiter enforcing generation RPM, TPM, and UTC-day RPD caps."""

    def __init__(
        self,
        *,
        settings: GenerationQuotaSettings | None = None,
        store: GenerationQuotaStore | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._settings = settings or GenerationQuotaSettings()
        self._store = store or InMemoryGenerationQuotaStore()
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def estimate_tokens(self, prompt: str) -> int:
        """Return a conservative application-level token safety estimate."""
        if not prompt:
            return 0
        return max(len(prompt), math.ceil(len(prompt.encode("utf-8")) / 2))

    def reserve_prompt(self, prompt: str) -> GenerationQuotaReservation:
        estimated = max(1, self.estimate_tokens(prompt))
        return self._store.reserve(
            now=self._clock(),
            requests=1,
            estimated_tokens=estimated,
            rpm_cap=self._settings.max_requests_per_minute,
            tpm_cap=self._settings.max_tokens_per_minute,
            rpd_cap=self._settings.max_requests_per_day,
        )

    def release(self, reservation: GenerationQuotaReservation) -> None:
        self._store.release(reservation)

    def summary(self) -> GenerationUsageSummary:
        return self._store.summary(
            now=self._clock(),
            rpm_cap=self._settings.max_requests_per_minute,
            tpm_cap=self._settings.max_tokens_per_minute,
            rpd_cap=self._settings.max_requests_per_day,
        )
