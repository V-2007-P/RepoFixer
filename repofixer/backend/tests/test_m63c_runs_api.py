"""Focused M6.3c tests for FastAPI runs/quota endpoints, Retry-After math, and lifespan cleanup."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.agents.coordinator import PatchGenerationCoordinator
from app.agents.models import (
    CandidatePatch,
    Evidence,
    Finding,
    FixPlan,
    InvestigationReport,
    IssueAnalysis,
    IssueInput,
    PlannedChange,
)
from app.agents.quota import GenerationRateLimiter, SqliteGenerationQuotaStore
from app.api.app import create_app
from app.core.config import (
    AgentGenerationSettings,
    ApiSettings,
    ApprovalSettings,
    GenerationQuotaSettings,
    IngestionSettings,
)
from app.core.errors import GenerationQuotaError
from app.ingestion.service import RepositoryIngestionService
from app.models.approval import SqliteApprovalStore
from app.models.patch_run import SqlitePatchRunStore
from app.models.repository import SingleInstanceLock, SqliteRepositoryStore
from app.rag.indexing import RepositoryIndexingCoordinator
from app.rag.models import CodeChunk


class _FakeClock:
    def __init__(self, current: datetime) -> None:
        self.current = current

    def __call__(self) -> datetime:
        return self.current

    def advance(self, seconds: int) -> None:
        self.current = self.current + timedelta(seconds=seconds)


class _HealthyVectors:
    def initialize(self) -> None:
        return None

    def upsert(self, chunks: tuple[CodeChunk, ...], vectors: tuple[list[float], ...]) -> None:
        return None

    def delete(self, repository_id: str, commit_sha: str) -> None:
        return None

    def health_check(self) -> bool:
        return True


class _FakeQueryEmbedder:
    def embed_query(self, query: str) -> list[float]:
        return [0.1] * 768


class _FakeModel:
    def analyze_issue(self, issue: IssueInput) -> IssueAnalysis:
        return IssueAnalysis(
            outcome="actionable",
            summary="fix cache",
            category="bug",
            observed_behavior="stale cache",
            keywords=("repair_cache",),
        )

    def analyze_context(self, issue: IssueAnalysis, evidence: tuple[Evidence, ...]) -> InvestigationReport:
        item = evidence[0]
        return InvestigationReport(
            affected_components=(item.path,),
            findings=(
                Finding(
                    summary="cache bug",
                    evidence=((item.path, item.symbol_name, item.line_start, item.line_end),),
                    confidence=0.95,
                ),
            ),
        )

    def plan_fix(
        self,
        issue: IssueAnalysis,
        investigation: InvestigationReport,
        evidence: tuple[Evidence, ...],
    ) -> FixPlan:
        item = evidence[0]
        return FixPlan(
            proposed_change="update return value",
            changes=(PlannedChange(path=item.path, symbol_name=item.symbol_name, reason="stale"),),
        )

    def generate_patch(
        self,
        issue: IssueAnalysis,
        plan: FixPlan,
        evidence: tuple[Evidence, ...],
        feedback: tuple[str, ...],
    ) -> CandidatePatch:
        path = plan.changes[0].path
        return CandidatePatch(
            unified_diff=f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,2 +1,2 @@\n def repair_cache():\n-    return 1\n+    return 2\n",
            rationale="fixed",
        )


def _setup_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    allow_generation: bool = True,
    quota_settings: GenerationQuotaSettings | None = None,
    gen_clock: _FakeClock | None = None,
):
    db_path = tmp_path / "repofixer.db"
    repo_store = SqliteRepositoryStore(db_path)
    run_store = SqlitePatchRunStore(db_path)
    approval_store = SqliteApprovalStore(db_path)

    repo, _ = repo_store.register_repository(
        full_name="owner/demo",
        canonical_url="https://github.com/owner/demo",
        default_branch="main",
    )
    sha = "a" * 40
    chunk = CodeChunk.build(
        repository_id=str(repo.repository_id),
        commit_sha=sha,
        path="src/cache.py",
        symbol_name="repair_cache",
        symbol_type="function",
        parent_symbol=None,
        module_name="src.cache",
        line_start=1,
        line_end=2,
        content="def repair_cache():\n    return 1\n",
    )
    job = repo_store.enqueue_job(repo.repository_id, requested_branch="main", requested_commit=sha)
    repo_store.claim_queued_job(job.job_id, worker_id="w1", attempt_token="tok1", lease_ttl_seconds=60)
    repo_store.update_job_stage(
        job.job_id,
        worker_id="w1",
        attempt_token="tok1",
        lease_ttl_seconds=60,
        new_status="indexing",
    )
    repo_store.publish_ready_index(
        job_id=job.job_id,
        worker_id="w1",
        attempt_token="tok1",
        repository_id=repo.repository_id,
        commit_sha=sha,
        chunks=(chunk,),
        files_selected=1,
        parse_errors_count=0,
        skipped_secrets_count=0,
    )

    indexing = RepositoryIndexingCoordinator(
        store=repo_store,
        lock=SingleInstanceLock(tmp_path / "idx.lock"),
        ingestion_service=RepositoryIngestionService(IngestionSettings()),
        vector_backend=_HealthyVectors(),
    )
    monkeypatch.setattr(indexing._qdrant_adapter, "search", lambda *args, **kwargs: ())

    limiter = GenerationRateLimiter(
        settings=quota_settings or GenerationQuotaSettings(),
        store=SqliteGenerationQuotaStore(db_path),
        clock=gen_clock,
    )
    patch_coord = PatchGenerationCoordinator(
        store=run_store,
        repository_store=repo_store,
        indexing_coordinator=indexing,
        rate_limiter=limiter,
        model_factory=_FakeModel,
        query_embedder_factory=_FakeQueryEmbedder,
        allow_external_generation=allow_generation,
        gemini_api_key_provider=lambda: "test-key",
    )
    app = create_app(
        api_settings=ApiSettings(),
        approval_settings=ApprovalSettings.model_construct(db_path=db_path),
        coordinator=indexing,
        store=repo_store,
        patch_coordinator=patch_coord,
        patch_run_store=run_store,
        lock_path=tmp_path / "idx.lock",
        api_token="secret-token",
        load_env=False,
    )
    return app, repo, run_store, approval_store, indexing, patch_coord, limiter


def test_1_cumulative_tpm_rpm_and_utc_midnight_retry_after(tmp_path: Path) -> None:
    # Multi-event TPM test: event 1 (40 toks) at t=0s, event 2 (50 toks) at t=20s, cap=100.
    # At t=30s, requesting 60 tokens needs 50+ freed -> event 1 alone is not enough (50+60 > 100),
    # so Retry-After must wait for event 2 (20 + 60 - 30 = 50s).
    clk = _FakeClock(datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc))
    store = SqliteGenerationQuotaStore(tmp_path / "tpm_retry.db")
    store.reserve(now=clk(), requests=1, estimated_tokens=40, rpm_cap=10, tpm_cap=100, rpd_cap=100)
    clk.advance(20)
    store.reserve(now=clk(), requests=1, estimated_tokens=50, rpm_cap=10, tpm_cap=100, rpd_cap=100)
    clk.advance(10)  # t = 30s
    with pytest.raises(GenerationQuotaError, match="TPM") as exc_tpm:
        store.reserve(now=clk(), requests=1, estimated_tokens=60, rpm_cap=10, tpm_cap=100, rpd_cap=100)
    assert exc_tpm.value.retry_after_seconds == 50

    # RPM test: event 1 at t=0s, event 2 at t=15s, rpm_cap=2. At t=25s, Retry-After = 60 - 25 = 35s.
    clk_rpm = _FakeClock(datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc))
    rpm_store = SqliteGenerationQuotaStore(tmp_path / "rpm_retry.db")
    rpm_store.reserve(now=clk_rpm(), requests=1, estimated_tokens=10, rpm_cap=2, tpm_cap=10_000, rpd_cap=100)
    clk_rpm.advance(15)
    rpm_store.reserve(now=clk_rpm(), requests=1, estimated_tokens=10, rpm_cap=2, tpm_cap=10_000, rpd_cap=100)
    clk_rpm.advance(10)  # t = 25s
    with pytest.raises(GenerationQuotaError, match="RPM") as exc_rpm:
        rpm_store.reserve(now=clk_rpm(), requests=1, estimated_tokens=10, rpm_cap=2, tpm_cap=10_000, rpd_cap=100)
    assert exc_rpm.value.retry_after_seconds == 35

    # UTC-midnight daily RPD test: 23:55:00Z -> 300s until 00:00:00Z next day
    clk_rpd = _FakeClock(datetime(2026, 12, 5, 23, 55, 0, tzinfo=timezone.utc))
    rpd_store = SqliteGenerationQuotaStore(tmp_path / "rpd_retry.db")
    rpd_store.reserve(now=clk_rpd(), requests=1, estimated_tokens=10, rpm_cap=10, tpm_cap=10_000, rpd_cap=1)
    with pytest.raises(GenerationQuotaError, match="RPD") as exc_rpd:
        rpd_store.reserve(now=clk_rpd(), requests=1, estimated_tokens=10, rpm_cap=10, tpm_cap=10_000, rpd_cap=1)
    assert exc_rpd.value.retry_after_seconds == 300


def test_2_partial_startup_failure_and_lifespan_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, repo, run_store, _, indexing, patch_coord, _ = _setup_app(tmp_path, monkeypatch)

    # Queue a run before startup so patch_coord.startup() tries to submit it
    run_store.enqueue_run(
        repository_id=repo.repository_id,
        commit_sha="a" * 40,
        issue=IssueInput(title="Queued", description="repair_cache"),
        max_pending_runs=8,
    )

    # Force ThreadPoolExecutor.submit to fail during patch_coord.startup()
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(
        ThreadPoolExecutor,
        "submit",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("submit boom")),
    )

    with pytest.raises(RuntimeError, match="submit boom"):
        with TestClient(app):
            pass

    # Verify patch_coord cleaned up its executor and indexing released SingleInstanceLock
    assert patch_coord._executor is None
    assert patch_coord._shutting_down.is_set() is True

    # SingleInstanceLock must be acquirable again without contention
    relock = SingleInstanceLock(tmp_path / "idx.lock")
    relock.acquire()
    relock.release()


def test_3_endpoints_auth_validation_size_limit_and_m5_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, repo, _, approval_store, _, _, _ = _setup_app(tmp_path, monkeypatch)
    headers = {"Authorization": "Bearer secret-token"}

    with TestClient(app) as client:
        # Auth required across all 4 endpoints
        assert client.post(f"/api/v1/repositories/{repo.repository_id}/runs", json={"title": "T", "description": "D"}).status_code == 401
        assert client.get("/api/v1/runs").status_code == 401
        assert client.get("/api/v1/runs/quota").status_code == 401
        assert client.get(f"/api/v1/runs/{uuid4()}").status_code == 401
        assert client.get("/api/v1/runs", headers={"Authorization": "Bearer wrong"}).status_code == 401

        # Request validation & 16 KiB raw body limit (including multi-byte UTF-8)
        assert client.post(
            f"/api/v1/repositories/{repo.repository_id}/runs",
            json={"title": "", "description": "D"},
            headers=headers,
        ).status_code == 422
        assert client.post(
            f"/api/v1/repositories/{repo.repository_id}/runs",
            json={"title": "T", "description": "D", "issue_url": "http://insecure.example/1"},
            headers=headers,
        ).status_code == 422
        # 6,000 3-byte UTF-8 chars = 18,000+ bytes > 16,384 bytes -> 413
        assert client.post(
            f"/api/v1/repositories/{repo.repository_id}/runs",
            json={"title": "UTF8", "description": "日" * 6_000},
            headers=headers,
        ).status_code == 413

        # Valid 202 creation, list, detail preview, and quota endpoint
        resp = client.post(
            f"/api/v1/repositories/{repo.repository_id}/runs",
            json={"title": "Fix cache", "description": "repair_cache returns 1", "labels": ["bug"]},
            headers=headers,
        )
        assert resp.status_code == 202
        run_id = resp.json()["run_id"]

        deadline = time.monotonic() + 5.0
        detail = {}
        while time.monotonic() < deadline:
            d_resp = client.get(f"/api/v1/runs/{run_id}", headers=headers)
            assert d_resp.status_code == 200
            detail = d_resp.json()
            if detail["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)

        assert detail["status"] == "completed"
        assert detail["workflow_status"] == "success"
        assert detail["review_only"] is True
        assert detail["patch"] is not None and "return 2" in detail["patch"]["unified_diff"]
        assert detail["plan"] is not None
        assert len(detail["evidence"]) == 1

        list_resp = client.get(f"/api/v1/runs?repository_id={repo.repository_id}", headers=headers)
        assert list_resp.status_code == 200
        assert len(list_resp.json()["items"]) == 1

        quota_resp = client.get("/api/v1/runs/quota", headers=headers)
        assert quota_resp.status_code == 200
        assert quota_resp.json()["daily_cap"] == 250

        # Unknown run -> 404; unknown repo -> 404
        assert client.get(f"/api/v1/runs/{uuid4()}", headers=headers).status_code == 404
        assert client.post(
            f"/api/v1/repositories/{uuid4()}/runs",
            json={"title": "Missing", "description": "D"},
            headers=headers,
        ).status_code == 404

        # M5 approval boundary untouched
        assert approval_store.list_approvals() == ()


def test_4_error_mapping_disabled_not_ready_and_quota_retry_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = {"Authorization": "Bearer secret-token"}

    # Disabled generation -> 503
    app_disabled, repo_d, _, _, _, _, _ = _setup_app(tmp_path / "d", monkeypatch, allow_generation=False)
    with TestClient(app_disabled) as client:
        r503 = client.post(
            f"/api/v1/repositories/{repo_d.repository_id}/runs",
            json={"title": "Disabled", "description": "D"},
            headers=headers,
        )
        assert r503.status_code == 503
        assert r503.json()["code"] == "generation_disabled"

    # Not-ready repo -> 409; exhausted daily quota -> 429 with dynamic Retry-After > 60
    clk = _FakeClock(datetime(2026, 12, 5, 23, 50, 0, tzinfo=timezone.utc))
    import app.agents.coordinator as coordinator_mod

    class _FakeCoordinatorDatetime(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            current = clk()
            return current if tz is None else current.astimezone(tz)

    monkeypatch.setattr(coordinator_mod, "datetime", _FakeCoordinatorDatetime)
    app_q, repo_q, _, _, _, _, limiter = _setup_app(
        tmp_path / "q",
        monkeypatch,
        quota_settings=GenerationQuotaSettings(max_requests_per_day=1),
        gen_clock=clk,
    )
    not_ready, _ = app_q.state.repository_store.register_repository(
        full_name="owner/pending",
        canonical_url="https://github.com/owner/pending",
        default_branch="main",
    )
    with TestClient(app_q) as client:
        r409 = client.post(
            f"/api/v1/repositories/{not_ready.repository_id}/runs",
            json={"title": "Not ready", "description": "D"},
            headers=headers,
        )
        assert r409.status_code == 409
        assert r409.json()["code"] == "repository_not_ready"

        limiter.reserve_prompt("exhaust daily")
        r429 = client.post(
            f"/api/v1/repositories/{repo_q.repository_id}/runs",
            json={"title": "Quota", "description": "D"},
            headers=headers,
        )
        assert r429.status_code == 429
        assert r429.json()["code"] == "generation_quota_exhausted"
        assert int(r429.headers["Retry-After"]) == 600
