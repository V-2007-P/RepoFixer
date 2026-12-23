"""Focused M6.3b tests for SqlitePatchRunStore and PatchGenerationCoordinator."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4

import pytest

from app.agents.coordinator import PatchGenerationCoordinator
from app.agents.workflow import AgentPrivacyError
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
from app.core.config import AgentGenerationSettings, GenerationQuotaSettings, IngestionSettings
from app.core.errors import (
    GenerationQuotaError,
    PatchGenerationDisabledError,
    PatchRunNotFoundError,
    QueueFullError,
    RepositoryNotFoundError,
    RepositoryNotReadyError,
)
from app.ingestion.service import RepositoryIngestionService
from app.models.approval import SqliteApprovalStore
from app.models.patch_run import SqlitePatchRunStore
from app.models.repository import SingleInstanceLock, SqliteRepositoryStore
from app.rag.indexing import RepositoryIndexingCoordinator, RetrievalSnapshot
from app.rag.lexical import BM25Index
from app.rag.models import CodeChunk
from app.rag.qdrant import QdrantHttpAdapter


class _FakeVectors:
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
    def __init__(self, *, fail_patch: bool = False, delay: float = 0.0) -> None:
        self.fail_patch = fail_patch
        self.delay = delay
        self.calls = 0

    def analyze_issue(self, issue: IssueInput) -> IssueAnalysis:
        if self.delay:
            time.sleep(self.delay)
        self.calls += 1
        return IssueAnalysis(
            outcome="actionable",
            summary="fix cache",
            category="bug",
            observed_behavior="stale cache",
            keywords=("repair_cache", "cache"),
        )

    def analyze_context(self, issue: IssueAnalysis, evidence: tuple[Evidence, ...]) -> InvestigationReport:
        item = evidence[0]
        return InvestigationReport(
            affected_components=(item.path,),
            findings=(
                Finding(
                    summary="cache bug",
                    evidence=((item.path, item.symbol_name, item.line_start, item.line_end),),
                    confidence=0.9,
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
        if self.fail_patch:
            return CandidatePatch(unified_diff="invalid diff", rationale="bad")
        path = plan.changes[0].path
        return CandidatePatch(
            unified_diff=f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,2 +1,2 @@\n def repair_cache():\n-    return 1\n+    return 2\n",
            rationale="fixed",
        )


def _setup_ready_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    claimed = repo_store.claim_queued_job(job.job_id, worker_id="w1", attempt_token="tok1", lease_ttl_seconds=60)
    assert claimed is not None and claimed.job_id == job.job_id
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
        vector_backend=_FakeVectors(),
    )
    monkeypatch.setattr(indexing._qdrant_adapter, "search", lambda *args, **kwargs: ())
    indexing.startup()
    return db_path, repo_store, run_store, approval_store, indexing, repo, sha


def test_1_to_3_store_crud_persistence_and_concurrent_claim(tmp_path: Path) -> None:
    db_path = tmp_path / "runs.db"
    store = SqlitePatchRunStore(db_path)
    repo_id = uuid4()
    issue = IssueInput(title="Fix bug", description="Cache returns stale value")

    rec, created = store.enqueue_run(
        repository_id=repo_id,
        commit_sha="a" * 40,
        issue=issue,
        max_pending_runs=4,
    )
    assert created is True
    assert rec.status == "queued"

    # Reinitialize store and verify persistence
    reopened = SqlitePatchRunStore(db_path)
    loaded = reopened.get_run(rec.run_id)
    assert loaded is not None and loaded.run_id == rec.run_id
    assert len(reopened.list_runs(repository_id=repo_id)) == 1

    # Concurrent claim_run: exactly one worker succeeds
    with ThreadPoolExecutor(max_workers=4) as pool:
        claims = list(pool.map(lambda _: reopened.claim_run(rec.run_id), range(4)))
    assert sum(1 for c in claims if c is not None) == 1


def test_4_snapshot_pinned_retrieval_rejects_snapshot_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path, repo_store, run_store, _, indexing, repo, sha = _setup_ready_repo(tmp_path, monkeypatch)
    try:
        started = threading.Event()
        release = threading.Event()

        class _SlowModel(_FakeModel):
            def analyze_issue(self, issue: IssueInput) -> IssueAnalysis:
                started.set()
                release.wait(timeout=5.0)
                return super().analyze_issue(issue)

        coord = PatchGenerationCoordinator(
            store=run_store,
            repository_store=repo_store,
            indexing_coordinator=indexing,
            model_factory=_SlowModel,
            query_embedder_factory=_FakeQueryEmbedder,
            allow_external_generation=True,
            gemini_api_key_provider=lambda: "test-key",
        )
        coord.startup()
        try:
            rec, created = coord.enqueue_run(
                repository_id=repo.repository_id,
                issue=IssueInput(title="Bug", description="repair_cache fails"),
            )
            assert created is True
            assert started.wait(timeout=3.0)

            # Mutate indexing snapshot to a newer commit while run is in flight
            prev_gen = indexing.snapshot.generation
            with indexing._snapshot_lock:
                indexing._snapshot = RetrievalSnapshot(
                    generation=prev_gen + 1,
                    active_commits=MappingProxyType({str(repo.repository_id): "b" * 40}),
                    bm25=BM25Index(),
                )
            release.set()

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                latest = coord.get_run(rec.run_id)
                if latest.status in {"completed", "failed"}:
                    break
                time.sleep(0.02)
            final = coord.get_run(rec.run_id)
            assert final.status == "failed"
            assert final.workflow_result is not None
            assert final.workflow_result.failure_reason == "repository retrieval failed"
        finally:
            coord.shutdown()
    finally:
        indexing.shutdown()


def test_5_to_7_not_ready_queue_limit_and_duplicate_submission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path, repo_store, run_store, _, indexing, repo, _ = _setup_ready_repo(tmp_path, monkeypatch)
    try:
        gate = threading.Event()

        class _BlockedModel(_FakeModel):
            def analyze_issue(self, issue: IssueInput) -> IssueAnalysis:
                gate.wait(timeout=5.0)
                return super().analyze_issue(issue)

        coord = PatchGenerationCoordinator(
            store=run_store,
            repository_store=repo_store,
            indexing_coordinator=indexing,
            settings=AgentGenerationSettings(max_active_runs=1, max_pending_runs=2),
            model_factory=_BlockedModel,
            query_embedder_factory=_FakeQueryEmbedder,
            allow_external_generation=True,
            gemini_api_key_provider=lambda: "test-key",
        )
        # Missing repo & not-ready repo checks
        with pytest.raises(RepositoryNotFoundError):
            coord.enqueue_run(repository_id=uuid4(), issue=IssueInput(title="A", description="B"))

        pending_repo, _ = repo_store.register_repository(
            full_name="owner/notready",
            canonical_url="https://github.com/owner/notready",
            default_branch="main",
        )
        with pytest.raises(RepositoryNotReadyError):
            coord.enqueue_run(repository_id=pending_repo.repository_id, issue=IssueInput(title="A", description="B"))

        coord.startup()
        try:
            issue1 = IssueInput(title="Issue 1", description="Desc 1")
            r1, c1 = coord.enqueue_run(repository_id=repo.repository_id, issue=issue1)
            r1_dup, c1_dup = coord.enqueue_run(repository_id=repo.repository_id, issue=issue1)
            assert c1 is True and c1_dup is False and r1_dup.run_id == r1.run_id

            r2, c2 = coord.enqueue_run(repository_id=repo.repository_id, issue=IssueInput(title="Issue 2", description="Desc 2"))
            assert c2 is True and r2.run_id != r1.run_id

            with pytest.raises(QueueFullError):
                coord.enqueue_run(repository_id=repo.repository_id, issue=IssueInput(title="Issue 3", description="Desc 3"))
        finally:
            gate.set()
            coord.shutdown()
    finally:
        indexing.shutdown()


def test_8_to_10_quota_enforcement_success_and_sanitized_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path, repo_store, run_store, approval_store, indexing, repo, _ = _setup_ready_repo(tmp_path, monkeypatch)
    try:
        # Disabled by default
        disabled_coord = PatchGenerationCoordinator(
            store=run_store,
            repository_store=repo_store,
            indexing_coordinator=indexing,
            gemini_api_key_provider=lambda: "test-key",
        )
        with pytest.raises(PatchGenerationDisabledError):
            disabled_coord.enqueue_run(repository_id=repo.repository_id, issue=IssueInput(title="A", description="B"))

        # Successful run
        coord = PatchGenerationCoordinator(
            store=run_store,
            repository_store=repo_store,
            indexing_coordinator=indexing,
            model_factory=_FakeModel,
            query_embedder_factory=_FakeQueryEmbedder,
            allow_external_generation=True,
            gemini_api_key_provider=lambda: "test-key",
        )
        coord.startup()
        try:
            rec, created = coord.enqueue_run(
                repository_id=repo.repository_id,
                issue=IssueInput(title="Cache bug", description="repair_cache is wrong"),
            )
            assert created is True
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                latest = coord.get_run(rec.run_id)
                if latest.status in {"completed", "failed"}:
                    break
                time.sleep(0.02)
            done = coord.get_run(rec.run_id)
            assert done.status == "completed"
            assert done.workflow_result is not None
            assert done.workflow_result.status == "success"
            assert done.workflow_result.patch is not None
            assert "return 2" in done.workflow_result.patch.unified_diff

            # M5 approval boundary untouched
            assert approval_store.list_approvals() == ()

            # Failed workflow (retry_exhausted)
            coord_fail = PatchGenerationCoordinator(
                store=run_store,
                repository_store=repo_store,
                indexing_coordinator=indexing,
                model_factory=lambda: _FakeModel(fail_patch=True),
                query_embedder_factory=_FakeQueryEmbedder,
                allow_external_generation=True,
                gemini_api_key_provider=lambda: "test-key",
            )
            coord_fail.startup()
            try:
                rec2, _ = coord_fail.enqueue_run(
                    repository_id=repo.repository_id,
                    issue=IssueInput(title="Bad patch", description="repair_cache"),
                )
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    latest = coord_fail.get_run(rec2.run_id)
                    if latest.status in {"completed", "failed"}:
                        break
                    time.sleep(0.02)
                failed = coord_fail.get_run(rec2.run_id)
                assert failed.status == "failed"
                assert failed.error_code == "retry_exhausted"
            finally:
                coord_fail.shutdown()

            # Exhausted generation quota rejects at preflight
            exhausted_limiter = GenerationRateLimiter(
                settings=GenerationQuotaSettings(max_requests_per_day=1),
                store=SqliteGenerationQuotaStore(db_path),
            )
            exhausted_limiter.reserve_prompt("used")
            coord_quota = PatchGenerationCoordinator(
                store=run_store,
                repository_store=repo_store,
                indexing_coordinator=indexing,
                rate_limiter=exhausted_limiter,
                model_factory=_FakeModel,
                query_embedder_factory=_FakeQueryEmbedder,
                allow_external_generation=True,
                gemini_api_key_provider=lambda: "test-key",
            )
            with pytest.raises(GenerationQuotaError):
                coord_quota.enqueue_run(
                    repository_id=repo.repository_id,
                    issue=IssueInput(title="Quota", description="repair_cache"),
                )
        finally:
            coord.shutdown()
    finally:
        indexing.shutdown()


def test_11_and_12_crash_recovery_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path, repo_store, run_store, _, indexing, repo, sha = _setup_ready_repo(tmp_path, monkeypatch)
    try:
        # Insert 1 queued run and 1 interrupted running run before coordinator startup
        q_rec, _ = run_store.enqueue_run(
            repository_id=repo.repository_id,
            commit_sha=sha,
            issue=IssueInput(title="Queued", description="repair_cache queued"),
            max_pending_runs=8,
        )
        r_rec, _ = run_store.enqueue_run(
            repository_id=repo.repository_id,
            commit_sha=sha,
            issue=IssueInput(title="Interrupted", description="repair_cache running"),
            max_pending_runs=8,
        )
        assert run_store.claim_run(r_rec.run_id) is not None

        model = _FakeModel()
        coord = PatchGenerationCoordinator(
            store=run_store,
            repository_store=repo_store,
            indexing_coordinator=indexing,
            model_factory=lambda: model,
            query_embedder_factory=_FakeQueryEmbedder,
            allow_external_generation=True,
            gemini_api_key_provider=lambda: "test-key",
        )
        coord.startup()
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                q_latest = coord.get_run(q_rec.run_id)
                if q_latest.status in {"completed", "failed"}:
                    break
                time.sleep(0.02)

            assert coord.get_run(q_rec.run_id).status == "completed"
            interrupted = coord.get_run(r_rec.run_id)
            assert interrupted.status == "failed"
            assert interrupted.error_code == "interrupted_by_restart"
            calls_after_first_startup = model.calls
            assert calls_after_first_startup == 1
        finally:
            coord.shutdown()

        # Second startup must be idempotent and never re-run completed or interrupted runs
        coord2 = PatchGenerationCoordinator(
            store=run_store,
            repository_store=repo_store,
            indexing_coordinator=indexing,
            model_factory=lambda: model,
            query_embedder_factory=_FakeQueryEmbedder,
            allow_external_generation=True,
            gemini_api_key_provider=lambda: "test-key",
        )
        coord2.startup()
        try:
            time.sleep(0.1)
            assert model.calls == 1
            assert coord2.get_run(q_rec.run_id).status == "completed"
            assert coord2.get_run(r_rec.run_id).status == "failed"
        finally:
            coord2.shutdown()

        with pytest.raises(PatchRunNotFoundError):
            coord2.get_run(uuid4())
    finally:
        indexing.shutdown()


def test_13_max_active_runs_serialization_peak_concurrency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, repo_store, run_store, _, indexing, repo, _ = _setup_ready_repo(tmp_path, monkeypatch)
    try:
        lock = threading.Lock()
        active = 0
        peak = 0

        class _CountingModel(_FakeModel):
            def analyze_issue(self, issue: IssueInput) -> IssueAnalysis:
                nonlocal active, peak
                with lock:
                    active += 1
                    peak = max(peak, active)
                try:
                    time.sleep(0.05)
                    return super().analyze_issue(issue)
                finally:
                    with lock:
                        active -= 1

        coord = PatchGenerationCoordinator(
            store=run_store,
            repository_store=repo_store,
            indexing_coordinator=indexing,
            settings=AgentGenerationSettings(max_active_runs=1, max_pending_runs=8),
            model_factory=_CountingModel,
            query_embedder_factory=_FakeQueryEmbedder,
            allow_external_generation=True,
            gemini_api_key_provider=lambda: "test-key",
        )
        coord.startup()
        try:
            runs = [
                coord.enqueue_run(
                    repository_id=repo.repository_id,
                    issue=IssueInput(title=f"Issue {i}", description=f"repair_cache {i}"),
                )[0]
                for i in range(3)
            ]
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if all(coord.get_run(r.run_id).status in {"completed", "failed"} for r in runs):
                    break
                time.sleep(0.02)
            assert all(coord.get_run(r.run_id).status == "completed" for r in runs)
            assert peak == 1
        finally:
            coord.shutdown()
    finally:
        indexing.shutdown()


def test_14_mid_workflow_quota_and_privacy_errors_preserve_error_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, repo_store, run_store, _, indexing, repo, _ = _setup_ready_repo(tmp_path, monkeypatch)
    try:
        class _QuotaInPatchModel(_FakeModel):
            def generate_patch(self, issue, plan, evidence, feedback):
                raise GenerationQuotaError("generation_quota_exhausted: mid-run TPM limit")

        class _PrivacyInPatchModel(_FakeModel):
            def generate_patch(self, issue, plan, evidence, feedback):
                raise AgentPrivacyError("suspected secret blocked from external code generation")

        for factory, expected_code, title in (
            (_QuotaInPatchModel, "generation_quota_exhausted", "Mid quota"),
            (_PrivacyInPatchModel, "generation_disabled", "Mid privacy"),
        ):
            coord = PatchGenerationCoordinator(
                store=run_store,
                repository_store=repo_store,
                indexing_coordinator=indexing,
                model_factory=factory,
                query_embedder_factory=_FakeQueryEmbedder,
                allow_external_generation=True,
                gemini_api_key_provider=lambda: "test-key",
            )
            coord.startup()
            try:
                rec, _ = coord.enqueue_run(
                    repository_id=repo.repository_id,
                    issue=IssueInput(title=title, description="repair_cache"),
                )
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    latest = coord.get_run(rec.run_id)
                    if latest.status in {"completed", "failed"}:
                        break
                    time.sleep(0.02)
                failed = coord.get_run(rec.run_id)
                assert failed.status == "failed"
                assert failed.error_code == expected_code
            finally:
                coord.shutdown()
    finally:
        indexing.shutdown()


def test_15_executor_unavailable_and_shutdown_race_prevent_orphaned_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, repo_store, run_store, _, indexing, repo, _ = _setup_ready_repo(tmp_path, monkeypatch)
    try:
        coord = PatchGenerationCoordinator(
            store=run_store,
            repository_store=repo_store,
            indexing_coordinator=indexing,
            model_factory=_FakeModel,
            query_embedder_factory=_FakeQueryEmbedder,
            allow_external_generation=True,
            gemini_api_key_provider=lambda: "test-key",
        )
        # Before startup()
        with pytest.raises(PatchGenerationDisabledError, match="not accepting runs"):
            coord.enqueue_run(repository_id=repo.repository_id, issue=IssueInput(title="Pre", description="B"))
        assert coord.list_runs() == ()

        coord.startup()
        # Simulate executor submission failure without leaving an orphaned queued record
        assert coord._executor is not None
        monkeypatch.setattr(coord._executor, "submit", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("pool closed")))
        with pytest.raises(RuntimeError, match="pool closed"):
            coord.enqueue_run(repository_id=repo.repository_id, issue=IssueInput(title="Submit fail", description="B"))
        runs = coord.list_runs()
        assert len(runs) == 1
        assert runs[0].status == "failed"
        assert runs[0].error_code == "submission_failed"

        coord.shutdown()
        # After shutdown()
        with pytest.raises(PatchGenerationDisabledError, match="not accepting runs"):
            coord.enqueue_run(repository_id=repo.repository_id, issue=IssueInput(title="Post", description="B"))
        assert len(coord.list_runs()) == 1
    finally:
        indexing.shutdown()


def test_16_complete_issue_payload_secret_screening_and_summarize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, repo_store, run_store, _, indexing, repo, _ = _setup_ready_repo(tmp_path, monkeypatch)
    try:
        coord = PatchGenerationCoordinator(
            store=run_store,
            repository_store=repo_store,
            indexing_coordinator=indexing,
            model_factory=_FakeModel,
            query_embedder_factory=_FakeQueryEmbedder,
            allow_external_generation=True,
            gemini_api_key_provider=lambda: "test-key",
        )
        coord.startup()
        try:
            with pytest.raises(PatchGenerationDisabledError, match="Suspected secret"):
                coord.enqueue_run(
                    repository_id=repo.repository_id,
                    issue=IssueInput(
                        title="Label leak",
                        description="Normal description",
                        labels=("ghp_1234567890123456789012345",),
                    ),
                )
            with pytest.raises(PatchGenerationDisabledError, match="Suspected secret"):
                coord.enqueue_run(
                    repository_id=repo.repository_id,
                    issue=IssueInput(
                        title="URL leak",
                        description="Normal description",
                        issue_url="https://github.com/o/r/issues/1?k=AIzaSyDummyKey12345678901234567",
                    ),
                )
            assert coord.list_runs() == ()

            rec, _ = coord.enqueue_run(
                repository_id=repo.repository_id,
                issue=IssueInput(title="Summary test", description="repair_cache"),
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                latest = coord.get_run(rec.run_id)
                if latest.status in {"completed", "failed"}:
                    break
                time.sleep(0.02)
            done = coord.get_run(rec.run_id)
            summary = coord.summarize(done)
            assert summary.run_id == done.run_id
            assert summary.repository_id == repo.repository_id
            assert summary.status == "completed"
            assert summary.workflow_status == "success"
            assert summary.attempts == 1
            assert summary.changed_paths == ("src/cache.py",)
        finally:
            coord.shutdown()
    finally:
        indexing.shutdown()
