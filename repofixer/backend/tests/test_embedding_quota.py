"""Tests for Gemini embedding RPM, TPM, and durable UTC-day RPD guardrails."""

from __future__ import annotations

import math
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.core.config import EmbeddingQuotaSettings, IngestionSettings, load_backend_dotenv
from app.core.errors import PreflightError
from app.ingestion.git_client import GitCloneResult
from app.ingestion.service import RepositoryIngestionService
from app.models.repository import SingleInstanceLock, SqliteRepositoryStore
from app.rag import embeddings as embeddings_mod
from app.rag.embeddings import EmbeddingError, GeminiEmbeddingService
from app.rag.indexing import RepositoryIndexingCoordinator
from app.rag.quota import (
    EmbeddingQuotaError,
    EmbeddingRateLimiter,
    PreSendProviderError,
    SqliteQuotaStore,
)


class _FakeClock:
    def __init__(self, current: datetime | None = None) -> None:
        self.current = current or datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.current

    def advance(self, seconds: int) -> None:
        self.current = self.current + timedelta(seconds=seconds)


class _StubProvider:
    def __init__(self, *, fail_mode: str | None = None) -> None:
        self.calls = 0
        self.fail_mode = fail_mode

    def embed(self, texts: list[str], model: str, dimensions: int, task_type: str) -> list[list[float]]:
        self.calls += 1
        if self.fail_mode == "presend":
            raise PreSendProviderError("SDK missing")
        if self.fail_mode == "network":
            raise RuntimeError("ambiguous timeout")
        return [[0.5] * dimensions for _ in texts]


def test_1_to_3_default_caps_and_rpm_tpm_rpd_enforcement(tmp_path: Path) -> None:
    defaults = EmbeddingQuotaSettings()
    assert defaults.max_requests_per_minute == 80
    assert defaults.max_tokens_per_minute == 24_000
    assert defaults.max_requests_per_day == 800

    clk = _FakeClock()
    db = tmp_path / "quota.db"
    rpm_limiter = EmbeddingRateLimiter(
        settings=EmbeddingQuotaSettings(max_requests_per_minute=2, max_tokens_per_minute=10_000, max_requests_per_day=100),
        store=SqliteQuotaStore(db),
        clock=clk,
    )
    provider = _StubProvider()
    svc = GeminiEmbeddingService(provider, allow_external_code_embedding=True, rate_limiter=rpm_limiter, sleep=lambda _: None)
    svc.embed_query("alpha")
    svc.embed_query("beta")
    with pytest.raises(EmbeddingQuotaError, match="RPM"):
        svc.embed_query("gamma")
    assert provider.calls == 2

    tpm_limiter = EmbeddingRateLimiter(
        settings=EmbeddingQuotaSettings(max_requests_per_minute=80, max_tokens_per_minute=5, max_requests_per_day=800),
        store=SqliteQuotaStore(tmp_path / "tpm.db"),
        clock=clk,
    )
    svc_tpm = GeminiEmbeddingService(provider, allow_external_code_embedding=True, rate_limiter=tpm_limiter)
    with pytest.raises(EmbeddingQuotaError, match="TPM"):
        svc_tpm.embed_documents(["x" * 60])
    assert provider.calls == 2

    rpd_limiter = EmbeddingRateLimiter(
        settings=EmbeddingQuotaSettings(max_requests_per_minute=80, max_tokens_per_minute=24_000, max_requests_per_day=2),
        store=SqliteQuotaStore(tmp_path / "rpd.db"),
        clock=clk,
    )
    svc_rpd = GeminiEmbeddingService(provider, allow_external_code_embedding=True, rate_limiter=rpd_limiter)
    svc_rpd.embed_query("one")
    clk.advance(65)
    svc_rpd.embed_query("two")
    clk.advance(65)
    with pytest.raises(EmbeddingQuotaError, match="RPD"):
        svc_rpd.embed_query("three")


def test_4_and_9_utc_midnight_reset_and_restart_persistence(tmp_path: Path) -> None:
    db = tmp_path / "persist.db"
    clk = _FakeClock(datetime(2026, 12, 5, 23, 59, 50, tzinfo=timezone.utc))
    limiter1 = EmbeddingRateLimiter(
        settings=EmbeddingQuotaSettings(max_requests_per_day=3),
        store=SqliteQuotaStore(db),
        clock=clk,
    )
    svc1 = GeminiEmbeddingService(_StubProvider(), allow_external_code_embedding=True, rate_limiter=limiter1)
    svc1.embed_query("first")
    svc1.embed_query("second")

    # Simulate process restart with new SqliteQuotaStore + EmbeddingRateLimiter
    limiter2 = EmbeddingRateLimiter(
        settings=EmbeddingQuotaSettings(max_requests_per_day=3),
        store=SqliteQuotaStore(db),
        clock=clk,
    )
    summary_before = limiter2.summary()
    assert summary_before.requests_used_today == 2
    assert summary_before.remaining_daily_budget == 1

    # Advance past UTC midnight
    clk.advance(20)
    summary_after = limiter2.summary()
    assert summary_after.requests_used_today == 0
    assert summary_after.remaining_daily_budget == 3
    assert summary_after.last_reset_at == datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc)


def test_5_concurrent_quota_reservations_never_exceed_cap(tmp_path: Path) -> None:
    db = tmp_path / "concurrent.db"
    clk = _FakeClock()

    def _attempt(idx: int) -> str:
        lim = EmbeddingRateLimiter(
            settings=EmbeddingQuotaSettings(max_requests_per_minute=3, max_requests_per_day=10),
            store=SqliteQuotaStore(db),
            clock=clk,
        )
        try:
            lim.reserve_batch([f"chunk {idx}"])
            return "ok"
        except EmbeddingQuotaError:
            return "exhausted"

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(_attempt, range(6)))

    assert outcomes.count("ok") == 3
    assert outcomes.count("exhausted") == 3
    final_summary = EmbeddingRateLimiter(
        settings=EmbeddingQuotaSettings(max_requests_per_minute=3, max_requests_per_day=10),
        store=SqliteQuotaStore(db),
        clock=clk,
    ).summary()
    assert final_summary.requests_used_today == 3
    assert final_summary.requests_used_minute == 3


def test_6_7_and_10_batch_accounting_failures_and_usage_visibility(tmp_path: Path) -> None:
    clk = _FakeClock()
    limiter = EmbeddingRateLimiter(
        settings=EmbeddingQuotaSettings(max_requests_per_minute=80, max_tokens_per_minute=24_000, max_requests_per_day=800),
        store=SqliteQuotaStore(tmp_path / "batch.db"),
        clock=clk,
    )
    provider = _StubProvider()
    svc = GeminiEmbeddingService(
        provider,
        allow_external_code_embedding=True,
        batch_size=2,
        rate_limiter=limiter,
        sleep=lambda _: None,
    )
    # 5 texts with 1 duplicate -> 4 unique -> 2 batches -> 2 requests
    svc.embed_documents(["a", "b", "c", "d", "a"])
    assert provider.calls == 2
    assert svc.usage_summary().requests_used_today == 2

    # PreSendProviderError releases reservation
    svc_presend = GeminiEmbeddingService(
        _StubProvider(fail_mode="presend"),
        allow_external_code_embedding=True,
        attempts=2,
        rate_limiter=limiter,
        sleep=lambda _: None,
    )
    with pytest.raises(EmbeddingError):
        svc_presend.embed_query("presend-fail")
    assert limiter.summary().requests_used_today == 2

    # Ambiguous network error keeps reservation conservatively (2 + 2 attempts = 4)
    svc_net = GeminiEmbeddingService(
        _StubProvider(fail_mode="network"),
        allow_external_code_embedding=True,
        attempts=2,
        rate_limiter=limiter,
        sleep=lambda _: None,
    )
    with pytest.raises(EmbeddingError):
        svc_net.embed_query("ambiguous-secret-snippet")
    summary = limiter.summary()
    assert summary.requests_used_today == 4
    assert "ambiguous-secret-snippet" not in summary.model_dump_json()


def test_8_quota_exhaustion_stops_indexing_gracefully(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "mod.py").write_text("def f1():\n    return 1\n\ndef f2():\n    return 2\n", encoding="utf-8")

    class _LocalGit:
        def clone(self, repository_url: str, destination: Path, revision: str | None) -> GitCloneResult:
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "mod.py").write_text((src / "mod.py").read_text(encoding="utf-8"), encoding="utf-8")
            return GitCloneResult(resolved_commit_sha="a" * 40, branch="main")

    class _HealthyVectors:
        def initialize(self) -> None: pass
        def upsert(self, chunks, vectors) -> None: pass
        def delete(self, repository_id: str, commit_sha: str) -> None: pass
        def health_check(self) -> bool: return True

    db_path = tmp_path / "idx.db"
    store = SqliteRepositoryStore(db_path)
    limiter = EmbeddingRateLimiter(
        settings=EmbeddingQuotaSettings(max_requests_per_day=1),
        store=SqliteQuotaStore(db_path),
    )
    # Exhaust the 1 daily request beforehand
    limiter.reserve_batch(["prior"])

    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "idx.lock"),
        ingestion_service=RepositoryIngestionService(IngestionSettings(), git_client=_LocalGit()),
        vector_backend=_HealthyVectors(),
        allow_external_embedding=True,
        gemini_api_key_provider=lambda: "test-key",
        rate_limiter=limiter,
    )
    coord.startup()
    try:
        with pytest.raises(PreflightError) as exc:
            coord.connect_repository(repository_url="https://github.com/o/quota", auto_index=True)
        assert exc.value.code == "embedding_quota_exhausted"

        # Also test mid-job quota exhaustion (1 budget left, 2 batches needed)
        limiter2 = EmbeddingRateLimiter(
            settings=EmbeddingQuotaSettings(max_requests_per_day=1),
            store=SqliteQuotaStore(tmp_path / "idx2.db"),
        )
        store2 = SqliteRepositoryStore(tmp_path / "idx2.db")
        coord2 = RepositoryIndexingCoordinator(
            store=store2,
            lock=SingleInstanceLock(tmp_path / "idx2.lock"),
            ingestion_service=RepositoryIngestionService(IngestionSettings(), git_client=_LocalGit()),
            vector_backend=_HealthyVectors(),
            embedder_factory=lambda: GeminiEmbeddingService(
                _StubProvider(),
                allow_external_code_embedding=True,
                batch_size=1,
                rate_limiter=limiter2,
                sleep=lambda _: None,
            ),
            allow_external_embedding=True,
            gemini_api_key_provider=lambda: "test-key",
            rate_limiter=limiter2,
        )
        coord2.startup()
        try:
            repo, job, _ = coord2.connect_repository(repository_url="https://github.com/o/quota2", auto_index=True)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                latest = store2.get_job(job.job_id)  # type: ignore[union-attr]
                if latest and latest.status == "failed":
                    break
                time.sleep(0.02)
            final_job = store2.get_job(job.job_id)  # type: ignore[union-attr]
            assert final_job is not None and final_job.status == "failed"
            assert final_job.error_code == "embedding_quota_exhausted"
        finally:
            coord2.shutdown()
    finally:
        coord.shutdown()


def _mp_reserve_worker(
    db_path_str: str,
    now_iso: str,
    attempts: int,
    barrier: object,
    result_queue: object,
) -> None:
    store = SqliteQuotaStore(Path(db_path_str))
    now = datetime.fromisoformat(now_iso)
    barrier.wait()  # type: ignore[attr-defined]
    succeeded = 0
    for _ in range(attempts):
        try:
            store.reserve(
                now=now,
                requests=1,
                estimated_tokens=10,
                rpm_cap=5,
                tpm_cap=100,
                rpd_cap=5,
            )
            succeeded += 1
        except EmbeddingQuotaError:
            pass
    result_queue.put(succeeded)  # type: ignore[attr-defined]


def test_conservative_token_estimation_punctuation_ascii_and_cjk() -> None:
    limiter = EmbeddingRateLimiter()
    punct = "{[(a+b)*c/d]}==!=<=>>=:=~@#$%^&*"
    code = "def add(x: int, y: int) -> int:\n    return x + y\n"
    cjk = "日本語テスト函数名データ処理"

    punct_est = limiter.estimate_tokens([punct])
    code_est = limiter.estimate_tokens([code])
    cjk_est = limiter.estimate_tokens([cjk])

    assert punct_est == len(punct)
    assert code_est == max(len(code), math.ceil(len(code.encode("utf-8")) / 2))
    assert cjk_est == math.ceil(len(cjk.encode("utf-8")) / 2)
    assert cjk_est > len(cjk)
    assert limiter.estimate_tokens([punct, code, cjk]) == punct_est + code_est + cjk_est


def test_coordinator_reuses_embedder_cache_across_jobs(tmp_path: Path) -> None:
    src = tmp_path / "src_repo"
    src.mkdir()
    (src / "mod.py").write_text("def shared_fn(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=src, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=src, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=src, check=True, capture_output=True)
    subprocess.run(["git", "add", "mod.py"], cwd=src, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=src, check=True, capture_output=True)

    class _LocalGit:
        def clone(self, repository_url: str, destination: Path, revision: str | None) -> GitCloneResult:
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "mod.py").write_text((src / "mod.py").read_text(encoding="utf-8"), encoding="utf-8")
            sha = "a" * 40 if repository_url.endswith("/r1") else "b" * 40
            return GitCloneResult(resolved_commit_sha=sha, branch="main")

    class _HealthyVectors:
        def initialize(self) -> None:
            return None

        def upsert(self, chunks: object, vectors: object) -> None:
            return None

        def delete(self, repository_id: str, commit_sha: str) -> None:
            return None

        def health_check(self) -> bool:
            return True

    provider = _StubProvider()
    limiter = EmbeddingRateLimiter(store=SqliteQuotaStore(tmp_path / "cache_reuse.db"))
    factory_calls = 0

    def _build_embedder() -> GeminiEmbeddingService:
        nonlocal factory_calls
        factory_calls += 1
        return GeminiEmbeddingService(
            provider,
            allow_external_code_embedding=True,
            rate_limiter=limiter,
            sleep=lambda _: None,
        )

    store = SqliteRepositoryStore(tmp_path / "cache_reuse.db")
    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "cache_reuse.lock"),
        ingestion_service=RepositoryIngestionService(IngestionSettings(), git_client=_LocalGit()),
        vector_backend=_HealthyVectors(),
        embedder_factory=_build_embedder,
        allow_external_embedding=True,
        gemini_api_key_provider=lambda: "test-key",
        rate_limiter=limiter,
    )
    coord.startup()
    try:
        _, job1, _ = coord.connect_repository(repository_url="https://github.com/o/r1", auto_index=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            latest = store.get_job(job1.job_id)  # type: ignore[union-attr]
            if latest and latest.status in {"ready", "failed"}:
                break
            time.sleep(0.02)
        assert store.get_job(job1.job_id).status == "ready"  # type: ignore[union-attr]
        assert factory_calls == 1
        assert provider.calls == 1

        _, job2, _ = coord.connect_repository(repository_url="https://github.com/o/r2", auto_index=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            latest = store.get_job(job2.job_id)  # type: ignore[union-attr]
            if latest and latest.status in {"ready", "failed"}:
                break
            time.sleep(0.02)
        assert store.get_job(job2.job_id).status == "ready"  # type: ignore[union-attr]
        assert factory_calls == 1
        assert provider.calls == 1
        assert limiter.summary().requests_used_today == 1
    finally:
        coord.shutdown()


def test_no_public_provider_bypass_outside_rate_limiter() -> None:
    assert not hasattr(embeddings_mod, "GoogleGenAIProvider")

    clock = _FakeClock()
    exhausted_limiter = EmbeddingRateLimiter(
        settings=EmbeddingQuotaSettings(max_requests_per_day=1),
        clock=clock,
    )
    exhausted_limiter.reserve_batch(["seed"])
    service = GeminiEmbeddingService.from_api_key(
        "test-key",
        allow_external_code_embedding=True,
        rate_limiter=exhausted_limiter,
    )
    with pytest.raises(EmbeddingQuotaError):
        service.embed_documents(["def hello(): return 1"])


def test_multiprocess_spawn_shared_sqlite_quota_store(tmp_path: Path) -> None:
    db_path = tmp_path / "mp_quota.db"
    SqliteQuotaStore(db_path)
    fixed_now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(4)
    result_queue = ctx.Queue()

    procs = [
        ctx.Process(
            target=_mp_reserve_worker,
            args=(str(db_path), fixed_now.isoformat(), 3, barrier, result_queue),
        )
        for _ in range(4)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=15)
        assert proc.exitcode == 0

    results = [result_queue.get(timeout=5) for _ in range(4)]
    assert sum(results) == 5
    summary = SqliteQuotaStore(db_path).summary(now=fixed_now, rpm_cap=5, tpm_cap=100, rpd_cap=5)
    assert summary.requests_used_today == 5
    assert summary.requests_used_minute == 5
    assert summary.tokens_used_minute == 50


def test_retry_exhaustion_preserves_first_reservation_and_stops() -> None:
    clock = _FakeClock()
    limiter = EmbeddingRateLimiter(
        settings=EmbeddingQuotaSettings(max_requests_per_minute=1, max_requests_per_day=1),
        clock=clock,
    )
    provider = _StubProvider(fail_mode="network")
    service = GeminiEmbeddingService(
        provider,
        allow_external_code_embedding=True,
        attempts=3,
        sleep=lambda _: None,
        rate_limiter=limiter,
    )

    with pytest.raises(EmbeddingQuotaError):
        service.embed_documents(["def retry_me(): return 42"])

    assert provider.calls == 1
    summary = limiter.summary()
    assert summary.requests_used_today == 1
    assert summary.requests_used_minute == 1


def test_load_backend_dotenv_parses_and_preserves_existing_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "GEMINI_API_KEY='fake-local-key'\n"
        "export ALLOW_EXTERNAL_CODE_EMBEDDING=false\n"
        'REPOFIXER_TEST_QUOTED="value_123"\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ALLOW_EXTERNAL_CODE_EMBEDDING", raising=False)
    monkeypatch.setenv("REPOFIXER_TEST_QUOTED", "already_set")

    assert load_backend_dotenv(env_file) is True
    assert os.environ["GEMINI_API_KEY"] == "fake-local-key"
    assert os.environ["ALLOW_EXTERNAL_CODE_EMBEDDING"] == "false"
    assert os.environ["REPOFIXER_TEST_QUOTED"] == "already_set"
    assert load_backend_dotenv(tmp_path / "missing.env") is False
