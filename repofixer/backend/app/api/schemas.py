"""Sanitized Pydantic API request and response schemas for M6.2."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.agents.models import (
    CandidatePatch,
    FixPlan,
    InvestigationReport,
    IssueAnalysis,
    PatchRunRecord,
    PatchRunStatus,
    PatchRunSummary,
    PatchValidation,
    WorkflowStatus,
)
from app.agents.publication_workflow import PublicationOutcomeStatus, PublicationResult
from app.execution.docker_runner import sanitize_output
from app.execution.models import DifferentialCheckResult, ValidationStrategy
from app.ingestion.compatibility import (
    CompatibilityReport,
    RepositoryCompatibilityResult,
    RepositoryProfile,
)
from app.models.approval import ApprovalRequest, ApprovalStatus, PublicationState
from app.models.execution import ExecutionRecordStatus, RunExecutionRecord
from app.models.repository import IndexingJobRecord, IndexingJobStatus, RepositoryRecord, RepositoryStatus


def _validate_git_selector(value: str | None) -> str | None:
    if value is not None and (not value or value.startswith("-") or any(c.isspace() for c in value)):
        raise ValueError("selector cannot be empty, start with '-', or contain whitespace")
    return value


class ErrorResponse(BaseModel):
    """Sanitized API error payload; never leaks paths, tokens, or stack traces."""

    model_config = ConfigDict(frozen=True)

    code: str
    message: str


class ConnectRepositoryRequest(BaseModel):
    """Request payload to register and optionally index a public GitHub repository."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    repository_url: str = Field(min_length=1, max_length=500)
    branch: str | None = Field(default=None, max_length=200)
    auto_index: bool = True

    @field_validator("branch")
    @classmethod
    def valid_branch(cls, value: str | None) -> str | None:
        return _validate_git_selector(value)


class IndexRepositoryRequest(BaseModel):
    """Optional selector overrides when requesting indexing or re-indexing."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    branch: str | None = Field(default=None, max_length=200)
    commit: str | None = Field(default=None, max_length=100)

    @field_validator("branch", "commit")
    @classmethod
    def valid_selectors(cls, value: str | None) -> str | None:
        return _validate_git_selector(value)

    @model_validator(mode="after")
    def at_most_one_selector(self) -> "IndexRepositoryRequest":
        if self.branch and self.commit:
            raise ValueError("select either branch or commit, not both")
        return self


class IndexingStatusResponse(BaseModel):
    """Sanitized status view for a repository's latest indexing job."""

    model_config = ConfigDict(frozen=True)

    job_id: UUID
    repository_id: UUID
    status: IndexingJobStatus
    resolved_commit_sha: str | None = None
    files_selected: int = 0
    parse_errors_count: int = 0
    chunks_count: int = 0
    skipped_secrets_count: int = 0
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(cls, job: IndexingJobRecord) -> "IndexingStatusResponse":
        return cls(
            job_id=job.job_id,
            repository_id=job.repository_id,
            status=job.status,
            resolved_commit_sha=job.resolved_commit_sha,
            files_selected=job.files_selected,
            parse_errors_count=job.parse_errors_count,
            chunks_count=job.chunks_count,
            skipped_secrets_count=job.skipped_secrets_count,
            error_code=job.error_code,
            error_message=job.error_message,
            created_at=job.created_at,
            updated_at=job.updated_at,
        )


class RepositoryCompatibilityResponse(BaseModel):
    """Sanitized repository profile and capability compatibility report."""

    model_config = ConfigDict(frozen=True)

    repository_id: UUID
    commit_sha: str | None = None
    profile: RepositoryProfile
    report: CompatibilityReport
    analyzed_at: datetime

    @classmethod
    def from_result(cls, result: RepositoryCompatibilityResult) -> "RepositoryCompatibilityResponse":
        return cls(
            repository_id=result.repository_id,
            commit_sha=result.commit_sha,
            profile=result.profile,
            report=result.report,
            analyzed_at=result.analyzed_at,
        )


class RepositorySummary(BaseModel):
    """Sanitized repository summary; excludes all local filesystem paths."""

    model_config = ConfigDict(frozen=True)

    repository_id: UUID
    full_name: str
    canonical_url: str
    default_branch: str | None = None
    current_commit_sha: str | None = None
    status: RepositoryStatus
    latest_job: IndexingStatusResponse | None = None
    compatibility: RepositoryCompatibilityResponse | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(
        cls,
        repo: RepositoryRecord,
        job: IndexingJobRecord | None = None,
        compatibility: RepositoryCompatibilityResult | None = None,
    ) -> "RepositorySummary":
        return cls(
            repository_id=repo.repository_id,
            full_name=repo.full_name,
            canonical_url=repo.canonical_url,
            default_branch=repo.default_branch,
            current_commit_sha=repo.current_commit_sha,
            status=repo.status,
            latest_job=IndexingStatusResponse.from_record(job) if job is not None else None,
            compatibility=(
                RepositoryCompatibilityResponse.from_result(compatibility)
                if compatibility is not None
                else None
            ),
            created_at=repo.created_at,
            updated_at=repo.updated_at,
        )


class RepositoryListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    items: tuple[RepositorySummary, ...]


class DeleteRepositoryResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    deleted: bool
    repository_id: UUID


class CreatePatchRunRequest(BaseModel):
    """Request payload to start an intelligent patch-generation run."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=300)
    description: str = Field(min_length=1, max_length=12_000)
    labels: tuple[Annotated[str, Field(min_length=1, max_length=50)], ...] = Field(
        default=(), max_length=20
    )
    issue_url: str | None = Field(default=None, max_length=500)

    @field_validator("issue_url")
    @classmethod
    def valid_issue_url(cls, value: str | None) -> str | None:
        if value is not None and (
            not value.startswith("https://github.com/") or any(c.isspace() for c in value)
        ):
            raise ValueError("issue_url must be a valid https://github.com/ URL without whitespace")
        return value


class EvidenceSummary(BaseModel):
    """Sanitized retrieved-evidence reference for inspection without full prompt leakage."""

    model_config = ConfigDict(frozen=True)

    path: str
    symbol_name: str
    line_start: int
    line_end: int
    score: float
    rank: int


class PatchRunListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    items: tuple[PatchRunSummary, ...]


class PatchRunDetailResponse(BaseModel):
    """Full read-only preview of a patch-generation run; never auto-approves or publishes."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    repository_id: UUID
    commit_sha: str
    issue_title: str
    issue_url: str | None = None
    status: PatchRunStatus
    workflow_status: WorkflowStatus | None = None
    attempts: int = 0
    error_code: str | None = None
    error_message: str | None = None
    failure_reason: str | None = None
    issue_analysis: IssueAnalysis | None = None
    evidence: tuple[EvidenceSummary, ...] = ()
    investigation: InvestigationReport | None = None
    plan: FixPlan | None = None
    patch: CandidatePatch | None = None
    validation: PatchValidation | None = None
    review_only: bool = True
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(cls, record: PatchRunRecord) -> "PatchRunDetailResponse":
        wf = record.workflow_result
        evidence = (
            tuple(
                EvidenceSummary(
                    path=item.path,
                    symbol_name=item.symbol_name,
                    line_start=item.line_start,
                    line_end=item.line_end,
                    score=item.score,
                    rank=item.rank,
                )
                for item in wf.evidence
            )
            if wf is not None
            else ()
        )
        return cls(
            run_id=record.run_id,
            repository_id=record.repository_id,
            commit_sha=record.commit_sha,
            issue_title=record.issue_title,
            issue_url=record.issue_url,
            status=record.status,
            workflow_status=wf.status if wf is not None else None,
            attempts=wf.attempts if wf is not None else 0,
            error_code=record.error_code,
            error_message=record.error_message,
            failure_reason=wf.failure_reason if wf is not None else None,
            issue_analysis=wf.issue_analysis if wf is not None else None,
            evidence=evidence,
            investigation=wf.investigation if wf is not None else None,
            plan=wf.plan if wf is not None else None,
            patch=wf.patch if wf is not None else None,
            validation=wf.validation if wf is not None else None,
            review_only=True,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class ApproveRunRequest(BaseModel):
    """Explicit human approval/rejection request; actor identity is always derived server-side."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    decision: Literal["approved", "rejected"] = "approved"
    comment: str = Field(default="", max_length=2000)
    base_branch: str | None = Field(default=None, max_length=200)
    expected_patch_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    expected_base_commit_sha: str | None = Field(default=None, min_length=7, max_length=64)

    @field_validator("base_branch", "expected_base_commit_sha")
    @classmethod
    def valid_selector(cls, value: str | None) -> str | None:
        return _validate_git_selector(value)


class PublishRunRequest(BaseModel):
    """Optimistic-concurrency identity binding for GitHub PR publication."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    expected_approval_id: UUID | None = None
    expected_patch_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    expected_base_commit_sha: str | None = Field(default=None, min_length=7, max_length=64)

    @field_validator("expected_base_commit_sha")
    @classmethod
    def valid_commit_selector(cls, value: str | None) -> str | None:
        return _validate_git_selector(value)


class RunExecutionResponse(BaseModel):
    """Sanitized M4 isolated test-execution status and summary."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    repository_id: UUID
    commit_sha: str
    patch_sha256: str
    status: ExecutionRecordStatus
    patch_application_status: str | None = None
    test_command_id: str | None = None
    test_command: tuple[str, ...] = ()
    test_exit_code: int | None = None
    execution_status: str | None = None
    duration_seconds: float | None = None
    failure_category: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    cleanup_status: str | None = None
    stdout_excerpt: str = ""
    stderr_excerpt: str = ""
    validation_strategy: ValidationStrategy | None = None
    differential_check: DifferentialCheckResult | None = None
    tests_already_existed: bool | None = None
    generated_tests_created: bool = False
    generated_test_paths: tuple[str, ...] = ()
    selected_test_framework: str | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(cls, record: RunExecutionRecord) -> "RunExecutionResponse":
        rep = record.report
        cmd: tuple[str, ...] = ()
        stdout_excerpt = ""
        stderr_excerpt = ""
        if rep is not None:
            if rep.attempts:
                last = rep.attempts[-1]
                if last.command_selection is not None:
                    cmd = last.command_selection.command
            stdout_excerpt, _ = sanitize_output(rep.stdout, 4096)
            stderr_excerpt, _ = sanitize_output(rep.stderr, 4096)
        vs = rep.validation_strategy if rep is not None else None
        dc = rep.differential_check if rep is not None else None
        gen_paths = dc.generated_test_paths if dc is not None else ()
        return cls(
            run_id=record.run_id,
            repository_id=record.repository_id,
            commit_sha=record.commit_sha,
            patch_sha256=record.patch_sha256,
            status=record.status,
            patch_application_status=rep.patch_application_status if rep is not None else None,
            test_command_id=rep.test_command_id if rep is not None else None,
            test_command=cmd,
            test_exit_code=rep.test_exit_code if rep is not None else None,
            execution_status=rep.execution_status if rep is not None else None,
            duration_seconds=rep.duration_seconds if rep is not None else None,
            failure_category=rep.failure_category if rep is not None else None,
            error_code=record.error_code,
            error_message=record.error_message,
            cleanup_status=rep.cleanup_status if rep is not None else None,
            stdout_excerpt=stdout_excerpt,
            stderr_excerpt=stderr_excerpt,
            validation_strategy=vs,
            differential_check=dc,
            tests_already_existed=vs.run_existing_tests if vs is not None else None,
            generated_tests_created=bool(gen_paths),
            generated_test_paths=gen_paths,
            selected_test_framework=vs.preferred_test_runner if vs is not None else None,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class RunApprovalResponse(BaseModel):
    """Sanitized M5 human-approval status bound to patch_sha256 and base_commit_sha."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    approval_id: UUID
    repository_id: str
    base_branch: str
    base_commit_sha: str
    patch_sha256: str
    changed_files: tuple[str, ...] = ()
    status: ApprovalStatus
    decision: str | None = None
    actor: str | None = None
    comment: str | None = None
    decided_at: datetime | None = None
    expires_at: datetime
    stale_reason: str | None = None

    @classmethod
    def from_request(cls, run_id: UUID, req: ApprovalRequest) -> "RunApprovalResponse":
        return cls(
            run_id=run_id,
            approval_id=req.approval_id,
            repository_id=req.repository_id,
            base_branch=req.base_branch,
            base_commit_sha=req.base_commit_sha,
            patch_sha256=req.patch_sha256,
            changed_files=req.changed_files,
            status=req.status,
            decision=req.decision.decision if req.decision is not None else None,
            actor=req.decision.actor if req.decision is not None else None,
            comment=req.decision.comment if req.decision is not None else None,
            decided_at=req.decision.decided_at if req.decision is not None else None,
            expires_at=req.expires_at,
            stale_reason=req.stale_reason,
        )


class RunPublicationResponse(BaseModel):
    """Sanitized M5 GitHub publication status and PR reference."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    approval_id: UUID
    status: PublicationOutcomeStatus | str
    branch_name: str | None = None
    base_branch: str | None = None
    commit_sha: str | None = None
    pull_request_number: int | None = None
    pull_request_url: str | None = None
    failure_reason: str | None = None

    @classmethod
    def from_result(cls, run_id: UUID, result: PublicationResult) -> "RunPublicationResponse":
        pub = result.publication
        pr = result.pull_request or (pub.pull_request if pub is not None else None)
        return cls(
            run_id=run_id,
            approval_id=result.approval.approval_id,
            status=result.status,
            branch_name=pub.branch_name if pub is not None else None,
            base_branch=result.approval.base_branch,
            commit_sha=pub.commit_sha if pub is not None else result.approval.base_commit_sha,
            pull_request_number=pr.pr_number if pr is not None else None,
            pull_request_url=pr.pr_url if pr is not None else None,
            failure_reason=result.failure_reason,
        )

    @classmethod
    def from_state(
        cls,
        run_id: UUID,
        approval: ApprovalRequest,
        pub: PublicationState,
    ) -> "RunPublicationResponse":
        pr = pub.pull_request
        return cls(
            run_id=run_id,
            approval_id=approval.approval_id,
            status=pub.status,
            branch_name=pub.branch_name,
            base_branch=approval.base_branch,
            commit_sha=pub.commit_sha,
            pull_request_number=pr.pr_number if pr is not None else None,
            pull_request_url=pr.pr_url if pr is not None else None,
            failure_reason=pub.failure_reason,
        )


class RunReviewResponse(BaseModel):
    """Combined sanitized M6.4 review state for a patch run."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    repository_id: UUID
    commit_sha: str
    run_status: PatchRunStatus
    patch_sha256: str | None = None
    execution: RunExecutionResponse | None = None
    approval: RunApprovalResponse | None = None
    publication: RunPublicationResponse | None = None
