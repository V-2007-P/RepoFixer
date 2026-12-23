"""Bounded repository indexing coordinator and generation-checked RetrievalSnapshot."""

from __future__ import annotations

import os
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping, Protocol
from uuid import UUID, uuid4

from app.core.config import EmbeddingQuotaSettings, FileSelectionSettings, IndexingSettings, IngestionSettings
from app.core.errors import (
    IndexingConflictError,
    PreflightError,
    RepositoryError,
    RepositoryNotFoundError,
)
from app.ingestion.compatibility import (
    RepositoryCompatibilityCache,
    RepositoryCompatibilityDetector,
    RepositoryCompatibilityResult,
    build_compatibility_result,
)
from app.ingestion.models import RepositoryRequest
from app.ingestion.selection import PythonFileSelector
from app.ingestion.service import RepositoryIngestionService, validate_public_github_url
from app.models.repository import (
    IndexingJobRecord,
    RepositoryRecord,
    SingleInstanceLock,
    SqliteRepositoryStore,
    utc_now,
)
from app.parsing.python_ast import PythonAstParser
from app.rag.chunking import PythonChunker
from app.rag.embeddings import (
    EmbeddingError,
    EmbeddingPrivacyError,
    GeminiEmbeddingService,
    select_embeddable_documents,
)
from app.rag.lexical import BM25Index
from app.rag.markdown import MarkdownChunker
from app.rag.models import CodeChunk
from app.rag.qdrant import QdrantError, QdrantHttpAdapter
from app.rag.quota import EmbeddingQuotaError, EmbeddingRateLimiter, EmbeddingUsageSummary, SqliteQuotaStore
from app.rag.retrieval import HybridRetrievalService, QueryEmbedder, RetrievalResponse


class VectorIndexBackend(Protocol):
    """Narrow Qdrant boundary used by indexing and deletion."""

    def initialize(self) -> None: ...
    def upsert(self, chunks: tuple[CodeChunk, ...], vectors: tuple[list[float], ...]) -> None: ...
    def delete(self, repository_id: str, commit_sha: str) -> None: ...
    def health_check(self) -> bool: ...


class QdrantVectorBackend:
    """Wraps QdrantHttpAdapter with an explicit health check."""

    def __init__(self, adapter: QdrantHttpAdapter, base_url: str, timeout: float = 2.0) -> None:
        self._adapter = adapter
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def initialize(self) -> None:
        self._adapter.initialize()

    def upsert(self, chunks: tuple[CodeChunk, ...], vectors: tuple[list[float], ...]) -> None:
        self._adapter.upsert(chunks, vectors)

    def delete(self, repository_id: str, commit_sha: str) -> None:
        self._adapter.delete(repository_id, commit_sha)

    def health_check(self) -> bool:
        req = urllib.request.Request(f"{self._base_url}/collections", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                return 200 <= getattr(resp, "status", 200) < 300
        except Exception:
            return False


class DocumentEmbedder(Protocol):
    """Narrow embedding boundary for indexing documents."""

    def embed_documents(self, texts: list[str]) -> tuple[list[float], ...]: ...


@dataclass(frozen=True, slots=True)
class RetrievalSnapshot:
    """Immutable, generation-stamped snapshot pairing active commits with BM25."""

    generation: int
    active_commits: Mapping[str, str]
    bm25: BM25Index


def _build_bm25(chunks: tuple[CodeChunk, ...]) -> BM25Index:
    index = BM25Index()
    index.rebuild(chunks)
    return index


class RepositoryIndexingCoordinator:
    """Coordinates M1 ingestion + M2 RAG indexing with bounded queue, leases, and snapshots."""

    def __init__(
        self,
        *,
        store: SqliteRepositoryStore,
        lock: SingleInstanceLock,
        settings: IndexingSettings | None = None,
        ingestion_service: RepositoryIngestionService | None = None,
        file_selector: PythonFileSelector | None = None,
        parser: PythonAstParser | None = None,
        chunker: PythonChunker | None = None,
        vector_backend: VectorIndexBackend | None = None,
        embedder_factory: Callable[[], DocumentEmbedder] | None = None,
        allow_external_embedding: bool | None = None,
        gemini_api_key_provider: Callable[[], str] | None = None,
        rate_limiter: EmbeddingRateLimiter | None = None,
        quota_settings: EmbeddingQuotaSettings | None = None,
        compatibility_detector: RepositoryCompatibilityDetector | None = None,
        compatibility_cache: RepositoryCompatibilityCache | None = None,
    ) -> None:
        self._store = store
        self._lock = lock
        self._settings = settings or IndexingSettings()
        self._ingestion = ingestion_service or RepositoryIngestionService(IngestionSettings())
        self._selector = file_selector or PythonFileSelector(FileSelectionSettings())
        self._doc_selector = PythonFileSelector(
            self._selector._settings if hasattr(self._selector, "_settings") else FileSelectionSettings(),
            suffixes=(".md", ".markdown"),
        )
        self._parser = parser or PythonAstParser()
        self._chunker = chunker or PythonChunker()
        self._markdown_chunker = MarkdownChunker()
        self._qdrant_adapter = QdrantHttpAdapter(
            self._settings.qdrant_url,
            collection=self._settings.qdrant_collection,
            timeout=self._settings.qdrant_timeout_seconds,
        )
        self._vectors: VectorIndexBackend = vector_backend or QdrantVectorBackend(
            self._qdrant_adapter,
            self._settings.qdrant_url,
        )
        self._embedder_factory = embedder_factory
        self._allow_external = allow_external_embedding
        self._gemini_key_provider = gemini_api_key_provider or (
            lambda: os.getenv("GEMINI_API_KEY", "").strip()
        )
        self._rate_limiter = rate_limiter or EmbeddingRateLimiter(
            settings=quota_settings or EmbeddingQuotaSettings(),
            store=SqliteQuotaStore(self._store._db_path),
        )
        self._compat_detector = compatibility_detector or RepositoryCompatibilityDetector()
        self._compat_cache = compatibility_cache or RepositoryCompatibilityCache(
            self._store._db_path.parent / "compatibility"
        )

        self._index_publish_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._snapshot = RetrievalSnapshot(
            generation=0,
            active_commits=MappingProxyType({}),
            bm25=BM25Index(),
        )

        self._active_workers_lock = threading.Lock()
        self._active_repo_events: dict[UUID, threading.Event] = {}
        self._compat_locks_guard = threading.Lock()
        self._compat_repo_locks: dict[UUID, threading.Lock] = {}
        self._executor: ThreadPoolExecutor | None = None
        self._shutting_down = threading.Event()
        self._embedder_lock = threading.Lock()
        self._shared_embedder: DocumentEmbedder | None = None

    @property
    def snapshot(self) -> RetrievalSnapshot:
        with self._snapshot_lock:
            return self._snapshot

    def embedding_usage(self) -> EmbeddingUsageSummary:
        return self._rate_limiter.summary()

    def startup(self) -> None:
        """Acquire single-instance lock, reconcile state, rebuild snapshot, and start worker."""
        self._lock.acquire()
        try:
            self._shutting_down.clear()
            interrupted, queued, deleting = self._store.reconcile_startup()

            for job in interrupted:
                if job.resolved_commit_sha:
                    repo = self._store.get_repository(job.repository_id)
                    if repo is None or repo.current_commit_sha != job.resolved_commit_sha:
                        try:
                            self._vectors.delete(str(job.repository_id), job.resolved_commit_sha)
                        except Exception:
                            pass

            for repo in deleting:
                try:
                    self._complete_tombstone_cleanup(repo.repository_id, had_ambiguous_qdrant=True)
                except QdrantError:
                    # Preserve tombstone and ensure pending cleanup entries exist for retry.
                    for sha in self._store.get_commits_for_repository(repo.repository_id):
                        self._store.record_pending_vector_cleanup(
                            repository_id=repo.repository_id,
                            commit_sha=sha,
                            cleanup_after=utc_now() + timedelta(seconds=10),
                        )

            self.run_due_vector_cleanups()
            self._rebuild_snapshot_from_store()

            self._executor = ThreadPoolExecutor(max_workers=self._settings.max_active_jobs)
            for job in queued:
                self._executor.submit(self._run_job, job.job_id)
        except Exception:
            self._lock.release()
            raise

    def shutdown(self) -> None:
        self._shutting_down.set()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self._lock.release()

    def preflight(self) -> None:
        """Verify embedding consent, Gemini API key, and Qdrant reachability before cloning."""
        allowed = (
            self._allow_external
            if self._allow_external is not None
            else os.getenv("ALLOW_EXTERNAL_CODE_EMBEDDING", "").lower() in {"1", "true", "yes"}
        )
        if not allowed:
            raise PreflightError(
                "embedding_disabled",
                "External code embedding is disabled (ALLOW_EXTERNAL_CODE_EMBEDDING=false).",
            )
        if not self._gemini_key_provider():
            raise PreflightError(
                "missing_gemini_api_key",
                "GEMINI_API_KEY is not configured for external embeddings.",
            )
        if not self._vectors.health_check():
            raise PreflightError(
                "qdrant_unavailable",
                "Qdrant vector store is unavailable at the configured endpoint.",
            )
        if self._rate_limiter.summary().remaining_daily_budget <= 0:
            raise PreflightError(
                "embedding_quota_exhausted",
                "Daily Gemini embedding quota is exhausted.",
            )

    def connect_repository(
        self,
        *,
        repository_url: str,
        branch: str | None = None,
        auto_index: bool = True,
        owner_user_id: str | None = None,
    ) -> tuple[RepositoryRecord, IndexingJobRecord | None, bool]:
        canonical_url = validate_public_github_url(repository_url)
        full_name = canonical_url.removeprefix("https://github.com/").removesuffix(".git")
        if auto_index:
            self.preflight()

        repo, created = self._store.register_repository(
            full_name=full_name,
            canonical_url=canonical_url,
            default_branch=branch,
            owner_user_id=owner_user_id,
        )
        if not auto_index:
            return repo, self._store.get_latest_job(repo.repository_id), created

        job = self.enqueue_indexing(repo.repository_id, branch=branch)
        refreshed = self._store.get_repository(repo.repository_id) or repo
        return refreshed, job, created

    def enqueue_indexing(
        self,
        repository_id: UUID,
        *,
        branch: str | None = None,
        commit: str | None = None,
    ) -> IndexingJobRecord:
        self.preflight()
        max_total = self._settings.max_active_jobs + self._settings.max_pending_jobs
        job = self._store.enqueue_job(
            repository_id,
            requested_branch=branch,
            requested_commit=commit,
            max_total_non_terminal=max_total,
        )
        if self._executor is not None and not self._shutting_down.is_set():
            self._executor.submit(self._run_job, job.job_id)
        return job

    def delete_repository(self, repository_id: UUID) -> None:
        with self._index_publish_lock:
            self._compat_cache.delete(repository_id)
            with self._compat_locks_guard:
                self._compat_repo_locks.pop(repository_id, None)
            _, had_ambiguous_qdrant = self._store.mark_repository_deleting(repository_id)
            with self._snapshot_lock:
                commits = dict(self._snapshot.active_commits)
                commits.pop(str(repository_id), None)
                _, chunks = self._store.load_ready_snapshot_data()
                self._snapshot = RetrievalSnapshot(
                    generation=self._snapshot.generation + 1,
                    active_commits=MappingProxyType(commits),
                    bm25=_build_bm25(chunks),
                )

        with self._active_workers_lock:
            done_event = self._active_repo_events.get(repository_id)
        if done_event is not None:
            done_event.wait(timeout=30.0)

        self._complete_tombstone_cleanup(repository_id, had_ambiguous_qdrant=had_ambiguous_qdrant)

    def retrieve(
        self,
        *,
        repository_id: UUID,
        query: str,
        query_embedder: QueryEmbedder,
        top_k: int = 5,
    ) -> RetrievalResponse:
        with self._snapshot_lock:
            snap = self._snapshot
        repo_key = str(repository_id)
        commit_sha = snap.active_commits.get(repo_key)
        if commit_sha is None:
            raise RepositoryNotFoundError("repository is not ready or has been deleted")

        service = HybridRetrievalService(query_embedder, self._qdrant_adapter, snap.bm25)
        response = service.retrieve(query, repo_key, commit_sha, top_k=top_k)

        with self._snapshot_lock:
            current = self._snapshot
        if current.active_commits.get(repo_key) != commit_sha:
            raise IndexingConflictError("repository state changed during retrieval")
        return response

    def run_due_vector_cleanups(self) -> None:
        for entry in self._store.list_due_vector_cleanups():
            try:
                self._vectors.delete(str(entry.repository_id), entry.commit_sha)
                self._store.remove_vector_cleanup(entry.cleanup_id)
            except Exception:
                delay_seconds = min(300, 10 * (2 ** min(entry.attempts, 5)))
                next_after = utc_now() + timedelta(seconds=delay_seconds)
                self._store.bump_vector_cleanup_attempt(entry, next_after)

    def _complete_tombstone_cleanup(self, repository_id: UUID, *, had_ambiguous_qdrant: bool) -> None:
        commits = self._store.get_commits_for_repository(repository_id)
        for sha in commits:
            self._vectors.delete(str(repository_id), sha)
            if had_ambiguous_qdrant:
                self._store.record_pending_vector_cleanup(
                    repository_id=repository_id,
                    commit_sha=sha,
                    cleanup_after=utc_now() + timedelta(seconds=self._settings.qdrant_timeout_seconds),
                )
        self._store.finalize_repository_deletion(repository_id)

    def _rebuild_snapshot_from_store(self) -> None:
        with self._index_publish_lock:
            active_commits, chunks = self._store.load_ready_snapshot_data()
            bm25 = _build_bm25(chunks)
            with self._snapshot_lock:
                self._snapshot = RetrievalSnapshot(
                    generation=self._snapshot.generation + 1,
                    active_commits=MappingProxyType(active_commits),
                    bm25=bm25,
                )

    def _run_job(self, job_id: UUID) -> None:
        worker_id = f"worker-{uuid4().hex[:8]}"
        attempt_token = uuid4().hex
        claimed = self._store.claim_queued_job(
            job_id,
            worker_id=worker_id,
            attempt_token=attempt_token,
            lease_ttl_seconds=self._settings.lease_ttl_seconds,
        )
        if claimed is None:
            return

        done_event = threading.Event()
        with self._active_workers_lock:
            self._active_repo_events[claimed.repository_id] = done_event

        stop_heartbeat = threading.Event()
        lost_ownership = threading.Event()

        def _heartbeat() -> None:
            while not stop_heartbeat.wait(self._settings.heartbeat_interval_seconds):
                ok = self._store.renew_lease(
                    job_id,
                    worker_id=worker_id,
                    attempt_token=attempt_token,
                    lease_ttl_seconds=self._settings.lease_ttl_seconds,
                )
                if not ok:
                    lost_ownership.set()
                    return

        hb_thread = threading.Thread(target=_heartbeat, daemon=True)
        hb_thread.start()

        ingestion_record = None
        try:
            repo = self._store.get_repository(claimed.repository_id)
            if repo is None or repo.status == "deleting":
                return

            if isinstance(self._ingestion, RepositoryIngestionService):
                ingestion_record = self._ingestion.ingest(
                    RepositoryRequest(
                        repository_url=repo.canonical_url,
                        branch=claimed.requested_branch,
                        commit=claimed.requested_commit,
                    ),
                    owner_user_id=repo.owner_user_id,
                )
            else:
                ingestion_record = self._ingestion.ingest(
                    RepositoryRequest(
                        repository_url=repo.canonical_url,
                        branch=claimed.requested_branch,
                        commit=claimed.requested_commit,
                    )
                )
            commit_sha = ingestion_record.resolved_commit_sha
            self._analyze_compatibility_safely(
                claimed.repository_id,
                commit_sha,
                ingestion_record.workspace_path,
            )

            if lost_ownership.is_set() or self._store.update_job_stage(
                job_id,
                worker_id=worker_id,
                attempt_token=attempt_token,
                lease_ttl_seconds=self._settings.lease_ttl_seconds,
                new_status="parsing",
                resolved_commit_sha=commit_sha,
            ) is None:
                return

            selection = self._selector.select(ingestion_record.workspace_path)
            file_pairs = [
                (ingestion_record.workspace_path / item.relative_path, item.relative_path)
                for item in selection.files
            ]
            parsed = self._parser.parse_files(file_pairs)
            parse_errors = sum(1 for mod in parsed if mod.error is not None)

            all_chunks: list[CodeChunk] = []
            for mod in parsed:
                all_chunks.extend(self._chunker.chunk(mod, str(repo.repository_id), commit_sha))

            doc_files_selected = 0
            if selection.files:
                doc_selection = self._doc_selector.select(ingestion_record.workspace_path)
                doc_files_selected = len(doc_selection.files)
                for item in doc_selection.files:
                    all_chunks.extend(
                        self._markdown_chunker.chunk_file(
                            ingestion_record.workspace_path / item.relative_path,
                            item.relative_path,
                            repository_id=str(repo.repository_id),
                            commit_sha=commit_sha,
                        )
                    )

            total_files_selected = len(selection.files) + doc_files_selected
            screened = select_embeddable_documents(tuple(all_chunks))
            is_empty_repo = len(selection.files) == 0 and parse_errors == 0 and len(screened.skipped) == 0
            if not screened.eligible and not is_empty_repo:
                self._store.update_job_stage(
                    job_id,
                    worker_id=worker_id,
                    attempt_token=attempt_token,
                    lease_ttl_seconds=self._settings.lease_ttl_seconds,
                    new_status="failed",
                    files_selected=total_files_selected,
                    parse_errors_count=parse_errors,
                    skipped_secrets_count=len(screened.skipped),
                    error_code="no_indexable_python_chunks",
                    error_message="No eligible Python symbol chunks were found for indexing.",
                )
                return

            if screened.eligible:
                if lost_ownership.is_set() or self._store.update_job_stage(
                    job_id,
                    worker_id=worker_id,
                    attempt_token=attempt_token,
                    lease_ttl_seconds=self._settings.lease_ttl_seconds,
                    new_status="embedding",
                    files_selected=total_files_selected,
                    parse_errors_count=parse_errors,
                    chunks_count=len(screened.eligible),
                    skipped_secrets_count=len(screened.skipped),
                ) is None:
                    return

                embedder = self._make_embedder()
                vectors = embedder.embed_documents([chunk.content for chunk in screened.eligible])

                if lost_ownership.is_set() or self._store.update_job_stage(
                    job_id,
                    worker_id=worker_id,
                    attempt_token=attempt_token,
                    lease_ttl_seconds=self._settings.lease_ttl_seconds,
                    new_status="indexing",
                    qdrant_write_started=True,
                ) is None:
                    return

                self._vectors.initialize()
                self._vectors.upsert(screened.eligible, vectors)
            else:
                if lost_ownership.is_set() or self._store.update_job_stage(
                    job_id,
                    worker_id=worker_id,
                    attempt_token=attempt_token,
                    lease_ttl_seconds=self._settings.lease_ttl_seconds,
                    new_status="indexing",
                    files_selected=0,
                    parse_errors_count=0,
                    chunks_count=0,
                    skipped_secrets_count=0,
                ) is None:
                    return

            with self._snapshot_lock:
                staged_gen = self._snapshot.generation
            _, base_chunks = self._store.load_ready_snapshot_data()
            merged_chunks = tuple(
                c for c in base_chunks if c.repository_id != str(repo.repository_id)
            ) + screened.eligible
            staged_bm25 = _build_bm25(merged_chunks)

            previous_commit: str | None = None
            with self._index_publish_lock:
                with self._snapshot_lock:
                    current_gen = self._snapshot.generation
                if current_gen != staged_gen:
                    _, latest_chunks = self._store.load_ready_snapshot_data()
                    rebuilt_chunks = tuple(
                        c for c in latest_chunks if c.repository_id != str(repo.repository_id)
                    ) + screened.eligible
                    staged_bm25 = _build_bm25(rebuilt_chunks)

                _, _, previous_commit, active_commits = self._store.publish_ready_index(
                    job_id=job_id,
                    worker_id=worker_id,
                    attempt_token=attempt_token,
                    repository_id=repo.repository_id,
                    commit_sha=commit_sha,
                    chunks=screened.eligible,
                    files_selected=total_files_selected,
                    parse_errors_count=parse_errors,
                    skipped_secrets_count=len(screened.skipped),
                )
                with self._snapshot_lock:
                    self._snapshot = RetrievalSnapshot(
                        generation=current_gen + 1,
                        active_commits=MappingProxyType(active_commits),
                        bm25=staged_bm25,
                    )

            if previous_commit is not None:
                try:
                    self._vectors.delete(str(repo.repository_id), previous_commit)
                except Exception:
                    pass

        except EmbeddingQuotaError as error:
            self._fail_safely(job_id, worker_id, attempt_token, "embedding_quota_exhausted", str(error))
        except (EmbeddingPrivacyError, EmbeddingError) as error:
            self._fail_safely(job_id, worker_id, attempt_token, "embedding_failed", str(error))
        except QdrantError:
            self._fail_safely(job_id, worker_id, attempt_token, "qdrant_error", "Vector store write failed.")
        except IndexingConflictError:
            pass
        except Exception:
            self._fail_safely(job_id, worker_id, attempt_token, "indexing_failed", "Repository indexing failed.")
        finally:
            stop_heartbeat.set()
            hb_thread.join(timeout=1.0)
            if ingestion_record is not None:
                try:
                    self._ingestion.cleanup(ingestion_record)
                except Exception:
                    pass
            with self._active_workers_lock:
                if self._active_repo_events.get(claimed.repository_id) is done_event:
                    self._active_repo_events.pop(claimed.repository_id, None)
            done_event.set()

    def _fail_safely(
        self,
        job_id: UUID,
        worker_id: str,
        attempt_token: str,
        code: str,
        message: str,
    ) -> None:
        self._store.update_job_stage(
            job_id,
            worker_id=worker_id,
            attempt_token=attempt_token,
            lease_ttl_seconds=self._settings.lease_ttl_seconds,
            new_status="failed",
            error_code=code,
            error_message=message,
        )

    def get_cached_compatibility(
        self,
        repository_id: UUID,
        *,
        expected_commit_sha: str | None = None,
    ) -> RepositoryCompatibilityResult | None:
        return self._compat_cache.get(repository_id, expected_commit_sha=expected_commit_sha)

    def _get_compat_lock(self, repository_id: UUID) -> threading.Lock:
        with self._compat_locks_guard:
            lock = self._compat_repo_locks.get(repository_id)
            if lock is None:
                lock = threading.Lock()
                self._compat_repo_locks[repository_id] = lock
            return lock

    def get_compatibility(
        self,
        repository_id: UUID,
        *,
        refresh: bool = False,
    ) -> RepositoryCompatibilityResult:
        repo = self._store.get_repository(repository_id)
        if repo is None or repo.status == "deleting":
            raise RepositoryNotFoundError("repository not found")

        if not refresh:
            cached = self._compat_cache.get(
                repository_id,
                expected_commit_sha=repo.current_commit_sha,
            )
            if cached is not None:
                return cached

        with self._get_compat_lock(repository_id):
            repo = self._store.get_repository(repository_id)
            if repo is None or repo.status == "deleting":
                raise RepositoryNotFoundError("repository not found")

            if not refresh:
                cached = self._compat_cache.get(
                    repository_id,
                    expected_commit_sha=repo.current_commit_sha,
                )
                if cached is not None:
                    return cached

            ingestion_record = None
            try:
                if isinstance(self._ingestion, RepositoryIngestionService):
                    ingestion_record = self._ingestion.ingest(
                        RepositoryRequest(
                            repository_url=repo.canonical_url,
                            branch=None if repo.current_commit_sha else repo.default_branch,
                            commit=repo.current_commit_sha,
                        ),
                        owner_user_id=repo.owner_user_id,
                    )
                else:
                    ingestion_record = self._ingestion.ingest(
                        RepositoryRequest(
                            repository_url=repo.canonical_url,
                            branch=None if repo.current_commit_sha else repo.default_branch,
                            commit=repo.current_commit_sha,
                        )
                    )
                result = build_compatibility_result(
                    repository_id=repository_id,
                    commit_sha=ingestion_record.resolved_commit_sha,
                    workspace_path=ingestion_record.workspace_path,
                    detector=self._compat_detector,
                )
                self._compat_cache.save(result)
                return result
            finally:
                if ingestion_record is not None:
                    try:
                        self._ingestion.cleanup(ingestion_record)
                    except Exception:
                        pass

    def _analyze_compatibility_safely(
        self,
        repository_id: UUID,
        commit_sha: str,
        workspace_path: Path,
    ) -> None:
        try:
            result = build_compatibility_result(
                repository_id=repository_id,
                commit_sha=commit_sha,
                workspace_path=workspace_path,
                detector=self._compat_detector,
            )
            self._compat_cache.save(result)
        except Exception:
            pass

    def _make_embedder(self) -> DocumentEmbedder:
        with self._embedder_lock:
            if self._shared_embedder is not None:
                return self._shared_embedder
            if self._embedder_factory is not None:
                self._shared_embedder = self._embedder_factory()
                return self._shared_embedder
            api_key = self._gemini_key_provider()
            if not api_key:
                raise EmbeddingPrivacyError("GEMINI_API_KEY is required")
            self._shared_embedder = GeminiEmbeddingService.from_api_key(
                api_key,
                allow_external_code_embedding=self._allow_external,
                rate_limiter=self._rate_limiter,
            )
            return self._shared_embedder
