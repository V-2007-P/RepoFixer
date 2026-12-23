"""Bounded, snapshot-pinned coordinator for M6.3 intelligent patch generation."""

from __future__ import annotations

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Callable
from uuid import UUID

from app.agents.models import (
    GenerationUsageSummary,
    IssueInput,
    PatchRunRecord,
    PatchRunSummary,
)
from app.agents.quota import GenerationRateLimiter, SqliteGenerationQuotaStore
from app.agents.source_window import GitSourceWindowProvider, SourceWindowProvider
from app.agents.workflow import AgentModel, AgentPrivacyError, GeminiAgentModel, IssueToPatchWorkflow
from app.core.config import AgentGenerationSettings, GenerationQuotaSettings
from app.core.errors import (
    GenerationQuotaError,
    IndexingConflictError,
    PatchGenerationDisabledError,
    PatchRunNotFoundError,
    RepositoryNotFoundError,
    RepositoryNotReadyError,
)
from app.models.patch_run import SqlitePatchRunStore
from app.models.repository import RepositoryRecord, SqliteRepositoryStore
from app.rag.embeddings import contains_suspected_secret
from app.rag.indexing import RepositoryIndexingCoordinator
from app.rag.retrieval import QueryEmbedder, RetrievalResponse


class _SnapshotPinnedRetriever:
    """Pins all retrieval calls in a patch-generation run to one committed snapshot."""

    def __init__(
        self,
        indexing: RepositoryIndexingCoordinator,
        repository_id: UUID,
        expected_commit_sha: str,
        query_embedder: QueryEmbedder,
    ) -> None:
        self._indexing = indexing
        self._repository_id = repository_id
        self._expected_commit_sha = expected_commit_sha
        self._query_embedder = query_embedder

    def retrieve(
        self,
        query: str,
        repository_id: str,
        commit_sha: str,
        top_k: int = 5,
    ) -> RetrievalResponse:
        repo_key = str(self._repository_id)
        if repository_id != repo_key or commit_sha != self._expected_commit_sha:
            raise IndexingConflictError("retrieval target does not match pinned run snapshot")

        if self._indexing.snapshot.active_commits.get(repo_key) != self._expected_commit_sha:
            raise IndexingConflictError("repository snapshot changed before retrieval")

        response = self._indexing.retrieve(
            repository_id=self._repository_id,
            query=query,
            query_embedder=self._query_embedder,
            top_k=top_k,
        )

        if self._indexing.snapshot.active_commits.get(repo_key) != self._expected_commit_sha:
            raise IndexingConflictError("repository snapshot changed during retrieval")
        if any(
            hit.chunk.repository_id != repo_key or hit.chunk.commit_sha != self._expected_commit_sha
            for hit in response.hits
        ):
            raise IndexingConflictError("retrieval returned hits outside pinned commit")
        return response


class PatchGenerationCoordinator:
    """Orchestrates bounded, recoverable IssueToPatchWorkflow runs without Git/PR writes."""

    def __init__(
        self,
        *,
        store: SqlitePatchRunStore,
        repository_store: SqliteRepositoryStore,
        indexing_coordinator: RepositoryIndexingCoordinator,
        settings: AgentGenerationSettings | None = None,
        quota_settings: GenerationQuotaSettings | None = None,
        rate_limiter: GenerationRateLimiter | None = None,
        model_factory: Callable[[], AgentModel] | None = None,
        query_embedder_factory: Callable[[], QueryEmbedder] | None = None,
        allow_external_generation: bool | None = None,
        gemini_api_key_provider: Callable[[], str] | None = None,
        source_window_provider_factory: Callable[[PatchRunRecord, RepositoryRecord], SourceWindowProvider | None] | None = None,
    ) -> None:
        self._store = store
        self._repository_store = repository_store
        self._indexing = indexing_coordinator
        self._settings = settings or AgentGenerationSettings()
        self._quota_settings = quota_settings or GenerationQuotaSettings()
        self._rate_limiter = rate_limiter or GenerationRateLimiter(
            settings=self._quota_settings,
            store=SqliteGenerationQuotaStore(self._store._db_path),
        )
        self._model_factory = model_factory
        self._query_embedder_factory = query_embedder_factory
        self._allow_external = allow_external_generation
        self._gemini_key_provider = gemini_api_key_provider or (
            lambda: os.getenv("GEMINI_API_KEY", "").strip()
        )
        self._source_window_provider_factory = source_window_provider_factory
        self._executor: ThreadPoolExecutor | None = None
        self._shutting_down = threading.Event()
        self._lifecycle_lock = threading.Lock()

    def _is_generation_enabled(self) -> bool:
        if self._allow_external is not None:
            return self._allow_external
        env_val = os.getenv("ALLOW_EXTERNAL_CODE_GENERATION", "").strip().lower()
        if env_val:
            return env_val in {"1", "true", "yes"}
        return self._settings.allow_external_code_generation

    def generation_usage(self) -> GenerationUsageSummary:
        return self._rate_limiter.summary()

    def startup(self) -> None:
        """Reconcile interrupted runs idempotently and resume safely queued runs."""
        with self._lifecycle_lock:
            self._shutting_down.clear()
            _, queued = self._store.reconcile_startup()
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=self._settings.max_active_runs)
            try:
                for run in queued:
                    self._executor.submit(self._run_job, run.run_id)
            except Exception:
                self._shutting_down.set()
                if self._executor is not None:
                    self._executor.shutdown(wait=True)
                    self._executor = None
                raise

    def shutdown(self) -> None:
        with self._lifecycle_lock:
            self._shutting_down.set()
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

    def preflight(self) -> None:
        """Verify consent, API key, and remaining daily generation quota before queuing."""
        if not self._is_generation_enabled():
            raise PatchGenerationDisabledError(
                "External code generation is disabled (ALLOW_EXTERNAL_CODE_GENERATION=false)."
            )
        if self._model_factory is None and not self._gemini_key_provider():
            raise PatchGenerationDisabledError(
                "GEMINI_API_KEY is not configured for external code generation."
            )
        summary = self._rate_limiter.summary()
        if summary.remaining_daily_budget <= 0:
            now = datetime.now(timezone.utc)
            retry_after = max(1, math.ceil((summary.last_reset_at + timedelta(days=1) - now).total_seconds()))
            raise GenerationQuotaError(
                "generation_quota_exhausted: daily RPD limit reached",
                retry_after_seconds=retry_after,
            )

    def enqueue_run(
        self,
        *,
        repository_id: UUID,
        issue: IssueInput,
        owner_user_id: str | None = None,
        include_legacy: bool = False,
    ) -> tuple[PatchRunRecord, bool]:
        self.preflight()
        if contains_suspected_secret(issue.model_dump_json()):
            raise PatchGenerationDisabledError(
                "Suspected secret blocked from external code generation."
            )

        repo = self._repository_store.get_repository(
            repository_id,
            owner_user_id=owner_user_id,
            include_legacy=include_legacy,
        )
        if repo is None or repo.status == "deleting":
            raise RepositoryNotFoundError("repository not found")
        if repo.status != "ready" or not repo.current_commit_sha:
            raise RepositoryNotReadyError("repository is not ready for patch generation")

        active_commit = self._indexing.snapshot.active_commits.get(str(repository_id))
        if active_commit != repo.current_commit_sha:
            raise RepositoryNotReadyError("repository retrieval snapshot is not active")

        with self._lifecycle_lock:
            if self._executor is None or self._shutting_down.is_set():
                raise PatchGenerationDisabledError(
                    "Patch generation coordinator is not accepting runs."
                )
            record, created = self._store.enqueue_run(
                repository_id=repository_id,
                commit_sha=repo.current_commit_sha,
                issue=issue,
                max_pending_runs=self._settings.max_pending_runs,
                owner_user_id=owner_user_id if owner_user_id is not None else repo.owner_user_id,
            )
            if created:
                try:
                    self._executor.submit(self._run_job, record.run_id)
                except Exception:
                    self._store.fail_run(
                        record.run_id,
                        error_code="submission_failed",
                        error_message="Patch generation task could not be scheduled.",
                    )
                    raise
        return record, created

    def get_run(
        self,
        run_id: UUID,
        *,
        owner_user_id: str | None = None,
        include_legacy: bool = False,
    ) -> PatchRunRecord:
        record = self._store.get_run(
            run_id,
            owner_user_id=owner_user_id,
            include_legacy=include_legacy,
        )
        if record is None:
            raise PatchRunNotFoundError("patch run not found")
        return record

    def list_runs(
        self,
        *,
        repository_id: UUID | None = None,
        limit: int = 50,
        owner_user_id: str | None = None,
        include_legacy: bool = False,
    ) -> tuple[PatchRunRecord, ...]:
        return self._store.list_runs(
            repository_id=repository_id,
            limit=limit,
            owner_user_id=owner_user_id,
            include_legacy=include_legacy,
        )

    @staticmethod
    def summarize(record: PatchRunRecord) -> PatchRunSummary:
        wf = record.workflow_result
        changed_paths = wf.validation.changed_paths if (wf and wf.validation) else ()
        return PatchRunSummary(
            run_id=record.run_id,
            repository_id=record.repository_id,
            commit_sha=record.commit_sha,
            issue_title=record.issue_title,
            status=record.status,
            workflow_status=wf.status if wf else None,
            attempts=wf.attempts if wf else 0,
            changed_paths=changed_paths,
            error_code=record.error_code,
            error_message=record.error_message,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )

    def _make_model(self) -> AgentModel:
        if self._model_factory is not None:
            return self._model_factory()
        api_key = self._gemini_key_provider()
        if not api_key:
            raise PatchGenerationDisabledError("GEMINI_API_KEY is required")
        return GeminiAgentModel(
            api_key,
            allow_external_code_generation=self._is_generation_enabled(),
            settings=self._settings,
            rate_limiter=self._rate_limiter,
        )

    def _make_query_embedder(self) -> QueryEmbedder:
        if self._query_embedder_factory is not None:
            return self._query_embedder_factory()
        return self._indexing._make_embedder()

    def _run_job(self, run_id: UUID) -> None:
        if self._shutting_down.is_set():
            return
        claimed = self._store.claim_run(run_id)
        if claimed is None:
            return
        record, issue = claimed
        try:
            if not self._is_generation_enabled():
                raise PatchGenerationDisabledError("External code generation is disabled.")
            active_commit = self._indexing.snapshot.active_commits.get(str(record.repository_id))
            if active_commit != record.commit_sha:
                raise IndexingConflictError("repository snapshot is no longer active")

            model = self._make_model()
            retriever = _SnapshotPinnedRetriever(
                self._indexing,
                record.repository_id,
                record.commit_sha,
                self._make_query_embedder(),
            )
            source_provider: SourceWindowProvider | None = None
            if self._source_window_provider_factory is not None:
                repo_record = self._repository_store.get_repository(record.repository_id)
                source_provider = self._source_window_provider_factory(record, repo_record)
            elif self._model_factory is None:
                repo_record = self._repository_store.get_repository(record.repository_id)
                source_provider = GitSourceWindowProvider(
                    repository_id=str(record.repository_id),
                    commit_sha=record.commit_sha,
                    canonical_url=repo_record.canonical_url,
                    ingestion_service=self._indexing._ingestion,
                )
            try:
                workflow = IssueToPatchWorkflow(
                    model,
                    retriever,
                    settings=self._settings,
                    source_window_provider=source_provider,
                )
                latest_job = self._repository_store.get_latest_job(record.repository_id)
                allow_empty = bool(latest_job is not None and latest_job.chunks_count == 0)
                result = workflow.run(
                    issue,
                    str(record.repository_id),
                    record.commit_sha,
                    allow_empty_repository=allow_empty,
                )
            finally:
                close_fn = getattr(source_provider, "close", None)
                if callable(close_fn):
                    close_fn()
            self._store.complete_run(run_id, result)
        except GenerationQuotaError as error:
            self._store.fail_run(
                run_id,
                error_code="generation_quota_exhausted",
                error_message=str(error),
            )
        except (AgentPrivacyError, PatchGenerationDisabledError) as error:
            self._store.fail_run(
                run_id,
                error_code="generation_disabled",
                error_message=str(error),
            )
        except IndexingConflictError as error:
            self._store.fail_run(
                run_id,
                error_code="snapshot_conflict",
                error_message=str(error),
            )
        except Exception:
            self._store.fail_run(
                run_id,
                error_code="patch_generation_failed",
                error_message="Patch generation failed.",
            )
