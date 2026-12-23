"""M6.4 coordinator integrating persisted patch runs with M4 execution and M5 approval/publication."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Callable, Literal, Protocol
from uuid import UUID

logger = logging.getLogger(__name__)

from app.agents.models import PatchRunRecord
from app.agents.publication_workflow import PublicationResult, PublicationWorkflow
from app.agents.quota import GenerationQuotaSettings, GenerationRateLimiter, SqliteGenerationQuotaStore
from app.agents.workflow import AgentModel, GeminiAgentModel
from app.api.approval import (
    ApprovalDecisionPayload,
    ApprovalService,
    CreateApprovalRequestPayload,
)
from app.core.config import (
    AgentGenerationSettings,
    DependencyProvisioningSettings,
    ExecutionSettings,
    GitHubSettings,
)
from app.core.errors import ApprovalError, PatchRunNotFoundError, RepositoryNotFoundError
from app.execution.docker_runner import sanitize_output
from app.execution.hybrid_provisioner import HybridDependencyProvisioner
from app.execution.workflow import PatchExecutionWorkflow
from app.ingestion.compatibility import CompatibilityReport, RepositoryCompatibilityResult
from app.ingestion.models import RepositoryRequest
from app.ingestion.service import RepositoryIngestionService
from app.integrations.github import validate_branch_name
from app.integrations.github_app import GitHubCredentialProvider
from app.models.preflight import RepositoryPreflightProfile
from app.models.approval import (
    ApprovalRequest,
    PublicationState,
    SqliteApprovalStore,
    compute_patch_sha256,
    utc_now,
)
from app.models.execution import (
    ExecutionConflictError,
    RunExecutionRecord,
    SqliteExecutionStore,
)
from app.models.patch_run import SqlitePatchRunStore
from app.models.repository import RepositoryRecord, SqliteRepositoryStore


if TYPE_CHECKING:
    from app.api.action_approvals import ActionApprovalService


class ExecutionNotFoundError(LookupError):
    """Raised when no M4 execution exists yet for a patch run."""


class ReviewStateError(RuntimeError):
    """Raised when an execution, approval, or publication transition is invalid."""

    def __init__(self, code: str, message: str, *, status_code: int = 409) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class CompatibilityProvider(Protocol):
    """Protocol for looking up cached repository compatibility reports."""

    def __call__(
        self,
        repository_id: UUID,
        *,
        expected_commit_sha: str | None = None,
    ) -> RepositoryCompatibilityResult | None: ...


class ReviewExecutionCoordinator:
    """Coordinates M4 execution, M5 human approval, and M5 GitHub publication for persisted runs."""

    def __init__(
        self,
        *,
        patch_run_store: SqlitePatchRunStore,
        repository_store: SqliteRepositoryStore,
        execution_store: SqliteExecutionStore,
        approval_service: ApprovalService,
        approval_store: SqliteApprovalStore,
        ingestion_service: RepositoryIngestionService,
        execution_settings: ExecutionSettings | None = None,
        github_settings: GitHubSettings | None = None,
        agent_settings: AgentGenerationSettings | None = None,
        rate_limiter: GenerationRateLimiter | None = None,
        model_factory: Callable[[], AgentModel] | None = None,
        allow_external_generation: bool | None = None,
        gemini_api_key_provider: Callable[[], str] | None = None,
        execution_workflow_factory: Callable[[], PatchExecutionWorkflow] | None = None,
        publication_workflow_factory: Callable[[], PublicationWorkflow] | None = None,
        compatibility_provider: CompatibilityProvider | None = None,
        action_approval_service: "ActionApprovalService | None" = None,
        provisioning_settings: DependencyProvisioningSettings | None = None,
        credential_provider: GitHubCredentialProvider | None = None,
        preflight_provider: Callable[[UUID], RepositoryPreflightProfile | None] | None = None,
    ) -> None:
        self._patch_runs = patch_run_store
        self._repositories = repository_store
        self._executions = execution_store
        self._approval_service = approval_service
        self._approval_store = approval_store
        self._ingestion = ingestion_service
        self._execution_settings = execution_settings or ExecutionSettings()
        self._github_settings = github_settings or GitHubSettings()
        self._agent_settings = agent_settings or AgentGenerationSettings()
        self._rate_limiter = rate_limiter or GenerationRateLimiter(
            settings=GenerationQuotaSettings(),
            store=SqliteGenerationQuotaStore(self._executions._db_path),
        )
        self._model_factory = model_factory
        self._allow_external = allow_external_generation
        self._gemini_key_provider = gemini_api_key_provider or (
            lambda: os.getenv("GEMINI_API_KEY", "").strip()
        )
        self._execution_workflow_factory = execution_workflow_factory
        self._publication_workflow_factory = publication_workflow_factory
        self._compatibility_provider = compatibility_provider
        self._action_approval_service = action_approval_service
        self._provisioning_settings = provisioning_settings
        self._credential_provider = credential_provider
        self._preflight_provider = preflight_provider

    def startup(self) -> int:
        return self._executions.reconcile_startup() + self._approval_store.reconcile_publication_startup()

    def _load_run_and_repo(self, run_id: UUID) -> tuple[PatchRunRecord, RepositoryRecord]:
        run = self._patch_runs.get_run(run_id)
        if run is None:
            raise PatchRunNotFoundError(f"patch run {run_id} was not found")
        repo = self._repositories.get_repository(run.repository_id)
        if repo is None:
            raise RepositoryNotFoundError(f"repository {run.repository_id} was not found")
        return run, repo

    @staticmethod
    def _require_eligible_patch(run: PatchRunRecord, repo: RepositoryRecord) -> str:
        wf = run.workflow_result
        if (
            run.status != "completed"
            or wf is None
            or wf.status != "success"
            or wf.patch is None
            or wf.plan is None
            or wf.issue_analysis is None
            or wf.validation is None
            or not wf.validation.valid
        ):
            raise ReviewStateError(
                "run_not_eligible",
                "Only completed runs with a validated candidate patch are eligible for execution or review.",
            )
        if repo.current_commit_sha != run.commit_sha:
            raise ReviewStateError(
                "base_commit_mismatch",
                "Repository pinned commit has changed since this patch run was generated.",
            )
        return wf.patch.unified_diff

    def _is_reflection_generation_enabled(self) -> bool:
        if self._allow_external is not None:
            return self._allow_external
        env_val = os.getenv("ALLOW_EXTERNAL_CODE_GENERATION", "").strip().lower()
        if env_val:
            return env_val in {"1", "true", "yes"}
        return self._agent_settings.allow_external_code_generation

    def _resolve_reflection_model(self) -> AgentModel | None:
        if not self._is_reflection_generation_enabled():
            return None
        if self._model_factory is not None:
            return self._model_factory()
        api_key = self._gemini_key_provider()
        if not api_key:
            return None
        if self._rate_limiter.summary().remaining_daily_budget <= 0:
            return None
        return GeminiAgentModel(
            api_key=api_key,
            model=self._agent_settings.model_name,
            allow_external_code_generation=True,
            settings=self._agent_settings,
            rate_limiter=self._rate_limiter,
        )

    def _make_execution_workflow(self) -> PatchExecutionWorkflow:
        if self._execution_workflow_factory is not None:
            return self._execution_workflow_factory()
        prov_settings = self._provisioning_settings or DependencyProvisioningSettings()
        hybrid_provisioner = (
            HybridDependencyProvisioner(
                settings=prov_settings,
                action_approval_service=self._action_approval_service,
            )
            if self._action_approval_service is not None
            else None
        )
        return PatchExecutionWorkflow(
            model=self._resolve_reflection_model(),
            settings=self._execution_settings,
            provisioning_settings=prov_settings,
            hybrid_provisioner=hybrid_provisioner,
        )

    def _make_publication_workflow(self) -> PublicationWorkflow:
        if self._publication_workflow_factory is not None:
            return self._publication_workflow_factory()
        return PublicationWorkflow(
            approval_service=self._approval_service,
            store=self._approval_store,
            github_settings=self._github_settings,
            credential_provider=self._credential_provider,
        )

    def execute_run(self, run_id: UUID) -> RunExecutionRecord:
        run, repo = self._load_run_and_repo(run_id)
        unified_diff = self._require_eligible_patch(run, repo)
        patch_sha256 = compute_patch_sha256(unified_diff)
        wf_result = run.workflow_result
        assert wf_result is not None and wf_result.patch is not None
        assert wf_result.plan is not None and wf_result.issue_analysis is not None

        try:
            self._executions.claim_execution(
                run_id=run_id,
                repository_id=run.repository_id,
                commit_sha=run.commit_sha,
                patch_sha256=patch_sha256,
            )
        except ExecutionConflictError as error:
            raise ReviewStateError("execution_conflict", str(error)) from error

        ingested = None
        try:
            if hasattr(self._ingestion, "_credential_provider"):
                ingested = self._ingestion.ingest(
                    RepositoryRequest(repository_url=repo.canonical_url, commit=run.commit_sha),
                    owner_user_id=repo.owner_user_id,
                )
            else:
                ingested = self._ingestion.ingest(
                    RepositoryRequest(repository_url=repo.canonical_url, commit=run.commit_sha)
                )
            if ingested.resolved_commit_sha != run.commit_sha:
                raise ReviewStateError(
                    "base_commit_mismatch",
                    "Cloned commit SHA does not match the pinned run commit.",
                )
            compat_res = (
                self._compatibility_provider(
                    repo.repository_id,
                    expected_commit_sha=repo.current_commit_sha,
                )
                if self._compatibility_provider is not None
                else None
            )
            compat_report: CompatibilityReport | None = compat_res.report if compat_res is not None else None
            wf = self._make_execution_workflow()
            run_kwargs: dict[str, object] = {}
            if isinstance(wf, PatchExecutionWorkflow):
                if compat_report is not None:
                    run_kwargs["compatibility"] = compat_report
                if wf._model is not None and compat_report is not None and not compat_report.m4_ready:
                    run_kwargs["auto_generate_regression_tests"] = True
                if self._preflight_provider is not None:
                    preflight = self._preflight_provider(repo.repository_id)
                    if (
                        preflight is not None
                        and preflight.status == "ready"
                        and preflight.commit_sha == run.commit_sha
                        and preflight.baseline_failing_tests
                    ):
                        run_kwargs["baseline_failing_tests"] = preflight.baseline_failing_tests
            report = wf.run(
                repository_id=str(run.repository_id),
                expected_commit_sha=run.commit_sha,
                source_workspace=ingested.workspace_path,
                patch=wf_result.patch,
                plan=wf_result.plan,
                issue_analysis=wf_result.issue_analysis,
                evidence=wf_result.evidence,
                patch_id=patch_sha256[:12],
                **run_kwargs,  # type: ignore[arg-type]
            )
            return self._executions.complete_execution(run_id, report)
        except ReviewStateError as error:
            self._executions.fail_execution(run_id, error_code=error.code, error_message=str(error))
            raise
        except Exception as error:
            logger.exception("m4_execution_unexpected_error run_id=%s", run_id)
            raw_detail = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
            safe_detail, _ = sanitize_output(raw_detail, 300)
            self._executions.fail_execution(
                run_id,
                error_code="execution_failed",
                error_message=safe_detail,
            )
            raise ReviewStateError(
                "execution_failed",
                safe_detail,
                status_code=500,
            ) from error
        finally:
            if ingested is not None:
                try:
                    self._ingestion.cleanup(ingested)
                except Exception:
                    pass

    @staticmethod
    def _effective_patch_diff(
        default_diff: str,
        exec_rec: RunExecutionRecord | None,
    ) -> str:
        if (
            exec_rec is not None
            and exec_rec.status == "succeeded"
            and exec_rec.report is not None
            and exec_rec.report.final_patch is not None
        ):
            return exec_rec.report.final_patch.unified_diff
        return default_diff

    @staticmethod
    def _normalized_execution_record(exec_rec: RunExecutionRecord | None) -> RunExecutionRecord | None:
        if (
            exec_rec is not None
            and exec_rec.status == "succeeded"
            and exec_rec.report is not None
            and exec_rec.report.final_patch is not None
        ):
            final_sha = compute_patch_sha256(exec_rec.report.final_patch.unified_diff)
            if exec_rec.patch_sha256 != final_sha:
                return exec_rec.model_copy(update={"patch_sha256": final_sha})
        return exec_rec

    def get_execution(self, run_id: UUID) -> RunExecutionRecord:
        self._load_run_and_repo(run_id)
        record = self._executions.get_execution(run_id)
        if record is None:
            raise ExecutionNotFoundError(f"no execution record found for run {run_id}")
        normalized = self._normalized_execution_record(record)
        assert normalized is not None
        return normalized

    def get_review_state(
        self,
        run_id: UUID,
    ) -> tuple[PatchRunRecord, str | None, RunExecutionRecord | None, ApprovalRequest | None, PublicationState | None]:
        run, _ = self._load_run_and_repo(run_id)
        exec_rec = self._normalized_execution_record(self._executions.get_execution(run_id))
        patch_sha256: str | None = None
        if run.workflow_result is not None and run.workflow_result.patch is not None:
            effective_diff = self._effective_patch_diff(run.workflow_result.patch.unified_diff, exec_rec)
            patch_sha256 = compute_patch_sha256(effective_diff)
        approval_id = self._executions.get_approval_id(run_id)
        approval_req: ApprovalRequest | None = None
        pub_state: PublicationState | None = None
        if approval_id is not None:
            try:
                approval_req = self._approval_service.get_request(approval_id)
            except ApprovalError:
                approval_req = None
            pub_state = self._approval_store.get_publication(approval_id)
        return run, patch_sha256, exec_rec, approval_req, pub_state

    def decide_approval(
        self,
        run_id: UUID,
        *,
        actor: str,
        decision: Literal["approved", "rejected"],
        comment: str = "",
        base_branch: str | None = None,
        expected_patch_sha256: str | None = None,
        expected_base_commit_sha: str | None = None,
    ) -> ApprovalRequest:
        run, repo = self._load_run_and_repo(run_id)
        default_diff = self._require_eligible_patch(run, repo)
        exec_rec = self._normalized_execution_record(self._executions.get_execution(run_id))
        if exec_rec is None or exec_rec.status != "succeeded" or exec_rec.report is None:
            raise ReviewStateError(
                "execution_required",
                "A passing M4 isolated test execution is required before approval.",
            )
        unified_diff = self._effective_patch_diff(default_diff, exec_rec)
        actual_patch_sha256 = compute_patch_sha256(unified_diff)
        if exec_rec.patch_sha256 != actual_patch_sha256:
            raise ReviewStateError(
                "patch_hash_mismatch",
                "Candidate patch hash does not match the executed patch.",
            )
        if expected_patch_sha256 is not None and expected_patch_sha256 != actual_patch_sha256:
            raise ReviewStateError(
                "patch_hash_mismatch",
                "Expected patch_sha256 does not match the persisted candidate patch.",
            )
        if expected_base_commit_sha is not None and expected_base_commit_sha != run.commit_sha:
            raise ReviewStateError(
                "base_commit_mismatch",
                "Expected base_commit_sha does not match the pinned run commit.",
            )

        existing_id = self._executions.get_approval_id(run_id)
        target_approval_id: UUID | None = None
        if existing_id is not None:
            try:
                existing = self._approval_service.get_request(existing_id)
            except ApprovalError:
                existing = None
            if existing is not None:
                if existing.status in {"approved", "rejected", "changes_requested", "completed"}:
                    raise ReviewStateError(
                        "duplicate_approval",
                        f"Run already has a finalized approval decision ('{existing.status}').",
                    )
                if (
                    existing.status == "pending"
                    and existing.patch_sha256 == actual_patch_sha256
                    and existing.base_commit_sha == run.commit_sha
                ):
                    target_approval_id = existing.approval_id

        if target_approval_id is None:
            try:
                resolved_branch = validate_branch_name(base_branch or repo.default_branch or "main")
            except Exception as error:
                raise ReviewStateError("invalid_base_branch", str(error), status_code=422) from error
            wf_result = run.workflow_result
            assert wf_result is not None and wf_result.patch is not None
            allowed_paths = tuple(wf_result.validation.changed_paths) if wf_result.validation else ()
            if not allowed_paths and wf_result.plan is not None:
                allowed_paths = tuple(change.path for change in wf_result.plan.changes)
            patch_summary = wf_result.patch.rationale.strip() or run.issue_title
            try:
                created, _ = self._approval_service.create_request(
                    CreateApprovalRequestPayload(
                        canonical_repository_url=repo.canonical_url,
                        issue_reference=f"run-{str(run.run_id)[:8]}",
                        base_branch=resolved_branch,
                        allowed_paths=allowed_paths,
                        patch_summary=patch_summary[:4000],
                        execution_report_id=str(run.run_id),
                        execution_report=exec_rec.report,
                    )
                )
            except ApprovalError as error:
                raise ReviewStateError("approval_invalid", str(error)) from error
            self._executions.link_approval(run_id, created.approval_id)
            target_approval_id = created.approval_id

        try:
            return self._approval_service.submit_decision(
                target_approval_id,
                actor,
                ApprovalDecisionPayload(decision=decision, comment=comment),
            )
        except ApprovalError as error:
            raise ReviewStateError("approval_invalid", str(error)) from error

    def publish_run(
        self,
        run_id: UUID,
        *,
        expected_approval_id: UUID | None = None,
        expected_patch_sha256: str | None = None,
        expected_base_commit_sha: str | None = None,
    ) -> PublicationResult:
        run, repo = self._load_run_and_repo(run_id)
        default_diff = self._require_eligible_patch(run, repo)
        exec_rec = self._normalized_execution_record(self._executions.get_execution(run_id))
        if exec_rec is None or exec_rec.status != "succeeded" or exec_rec.report is None:
            raise ReviewStateError(
                "execution_required",
                "A passing M4 execution is required before publication.",
            )
        unified_diff = self._effective_patch_diff(default_diff, exec_rec)
        actual_patch_sha256 = compute_patch_sha256(unified_diff)

        if expected_patch_sha256 is not None and expected_patch_sha256 != actual_patch_sha256:
            raise ReviewStateError(
                "patch_hash_mismatch",
                "Expected patch_sha256 does not match the persisted candidate patch.",
            )
        if expected_base_commit_sha is not None and expected_base_commit_sha != run.commit_sha:
            raise ReviewStateError(
                "base_commit_mismatch",
                "Expected base_commit_sha does not match the pinned run commit.",
            )
        if exec_rec.patch_sha256 != actual_patch_sha256:
            raise ReviewStateError(
                "patch_hash_mismatch",
                "Candidate patch hash does not match the executed patch.",
            )

        approval_id = self._executions.get_approval_id(run_id)
        if approval_id is None:
            raise ReviewStateError(
                "approval_required",
                "Explicit human approval is required before GitHub publication.",
            )
        if expected_approval_id is not None and expected_approval_id != approval_id:
            raise ReviewStateError(
                "approval_id_mismatch",
                "Expected approval_id does not match the active approval for this run.",
            )

        try:
            approval_req = self._approval_service.get_request(approval_id)
        except ApprovalError as error:
            raise ReviewStateError("approval_required", str(error)) from error

        if approval_req.status == "completed":
            existing_pub = self._approval_store.get_publication(approval_id)
            if existing_pub is not None and existing_pub.pull_request is not None:
                return PublicationResult(
                    status="published",
                    approval=approval_req,
                    publication=existing_pub,
                    pull_request=existing_pub.pull_request,
                )

        if approval_req.status != "approved":
            raise ReviewStateError(
                "approval_required",
                f"Cannot publish run while approval status is '{approval_req.status}'.",
            )
        if approval_req.patch_sha256 != actual_patch_sha256:
            self._approval_service.mark_stale(approval_id, "candidate patch hash changed after approval")
            raise ReviewStateError(
                "patch_hash_mismatch",
                "Candidate patch hash changed after approval; re-approval required.",
            )
        if approval_req.base_commit_sha != run.commit_sha:
            self._approval_service.mark_stale(approval_id, "base commit changed after approval")
            raise ReviewStateError(
                "base_commit_mismatch",
                "Base commit changed after approval; re-approval required.",
            )

        claimed_pub, claimed = self._approval_store.claim_publication(approval_id)
        if not claimed:
            if claimed_pub.status == "completed" and claimed_pub.pull_request is not None:
                return PublicationResult(
                    status="published",
                    approval=approval_req,
                    publication=claimed_pub,
                    pull_request=claimed_pub.pull_request,
                )
            raise ReviewStateError(
                "publication_in_progress",
                "GitHub publication is already in progress for this run.",
            )

        ingested = None
        try:
            if hasattr(self._ingestion, "_credential_provider"):
                ingested = self._ingestion.ingest(
                    RepositoryRequest(repository_url=repo.canonical_url, commit=run.commit_sha),
                    owner_user_id=repo.owner_user_id,
                )
            else:
                ingested = self._ingestion.ingest(
                    RepositoryRequest(repository_url=repo.canonical_url, commit=run.commit_sha)
                )
            if ingested.resolved_commit_sha != run.commit_sha:
                raise ReviewStateError(
                    "base_commit_mismatch",
                    "Cloned commit SHA does not match the pinned run commit.",
                )
            return self._make_publication_workflow().run(
                source_workspace=ingested.workspace_path,
                execution_report=exec_rec.report,
                repository_id=str(run.repository_id),
                current_unified_diff=unified_diff,
                approval_id=approval_id,
                owner_user_id=repo.owner_user_id,
            )
        except Exception as error:
            current_pub = self._approval_store.get_publication(approval_id)
            if current_pub is not None and current_pub.status == "in_progress":
                self._approval_store.save_publication(
                    current_pub.model_copy(
                        update={
                            "status": "failed",
                            "failure_reason": str(error),
                            "updated_at": utc_now(),
                        }
                    )
                )
            raise
        finally:
            if ingested is not None:
                try:
                    self._ingestion.cleanup(ingested)
                except Exception:
                    pass
