"""Validated inputs, evidence, plans, and outputs for the agent workflow."""
from __future__ import annotations

from datetime import datetime
from pathlib import PurePosixPath
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Outcome = Literal["actionable", "insufficient_information", "unsupported_task", "no_fix_needed"]
WorkflowStatus = Literal["running", "success", "insufficient_information", "unsupported_task", "no_fix_needed", "insufficient_evidence", "failed", "retry_exhausted"]

class IssueInput(BaseModel):
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=300)
    description: str = Field(min_length=1, max_length=20_000)
    labels: tuple[str, ...] = ()
    issue_url: str | None = None
    repository_id: str | None = None

class IssueAnalysis(BaseModel):
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)
    outcome: Outcome
    summary: str = Field(min_length=1, max_length=2_000)
    category: str = Field(min_length=1, max_length=100)
    expected_behavior: str = ""
    observed_behavior: str = ""
    acceptance_criteria: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    ambiguities: tuple[str, ...] = ()

class Evidence(BaseModel):
    model_config = ConfigDict(frozen=True)
    repository_id: str = Field(min_length=1)
    commit_sha: str = Field(min_length=1)
    path: str = Field(min_length=1)
    symbol_name: str = Field(min_length=1)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    content: str
    score: float
    rank: int = Field(ge=1)

    @model_validator(mode="after")
    def valid_range(self) -> "Evidence":
        if self.line_end < self.line_start:
            raise ValueError("evidence line range is invalid")
        return self

class Finding(BaseModel):
    model_config = ConfigDict(frozen=True)
    summary: str = Field(min_length=1)
    evidence: tuple[tuple[str, str, int, int], ...] = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)

class InvestigationReport(BaseModel):
    model_config = ConfigDict(frozen=True)
    affected_components: tuple[str, ...]
    findings: tuple[Finding, ...] = ()
    unresolved_questions: tuple[str, ...] = ()

ChangeType = Literal["modify", "create_file", "create_test"]
PatchRunStatus = Literal["queued", "running", "completed", "failed"]


class PlannedChange(BaseModel):
    model_config = ConfigDict(frozen=True)
    path: str = Field(min_length=1)
    symbol_name: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    change_type: ChangeType = "modify"

class FixPlan(BaseModel):
    model_config = ConfigDict(frozen=True)
    proposed_change: str = Field(min_length=1)
    changes: tuple[PlannedChange, ...] = Field(min_length=1)
    regressions: tuple[str, ...] = ()
    validation_considerations: tuple[str, ...] = ()

class CandidatePatch(BaseModel):
    model_config = ConfigDict(frozen=True)
    unified_diff: str
    rationale: str = ""


class AddDefinitionEdit(BaseModel):
    """Bounded structured edit for inserting a module-level Python definition after an anchor symbol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation: Literal["add_definition"]
    path: str = Field(min_length=1)
    scope: Literal["module"] = "module"
    position: Literal["after"] = "after"
    anchor_symbol: str = Field(min_length=1)
    code: str = Field(min_length=1)

    @field_validator("path")
    @classmethod
    def validate_safe_path(cls, value: str) -> str:
        if not value or value != value.strip() or "\\" in value or "\x00" in value:
            raise ValueError("unsafe edit path")
        pure = PurePosixPath(value)
        if pure.is_absolute() or ".." in pure.parts:
            raise ValueError("unsafe edit path")
        norm = pure.as_posix()
        norm_pure = PurePosixPath(norm)
        lower_parts = {part.lower() for part in norm_pure.parts}
        lower_name = norm_pure.name.lower()
        if (
            ".git" in lower_parts
            or lower_name in {".env", ".env.local", "id_rsa", "credentials.json"}
            or lower_name.startswith(".env.")
            or norm_pure.suffix.lower() in {".pem", ".key", ".p12"}
        ):
            raise ValueError("sensitive or forbidden edit path")
        return norm

    @field_validator("anchor_symbol")
    @classmethod
    def validate_anchor_symbol(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or any(ch.isspace() for ch in stripped):
            raise ValueError("anchor_symbol must be a non-empty symbol name without whitespace")
        return stripped

    @field_validator("code")
    @classmethod
    def validate_non_empty_code(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("code must be non-empty")
        return value


class CandidateEdits(BaseModel):
    """Structured-edit response emitted by Gemini when PATCH_STRATEGY=edits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    edits: tuple[AddDefinitionEdit, ...] = Field(min_length=1, max_length=5)
    rationale: str = ""

class PatchValidation(BaseModel):
    model_config = ConfigDict(frozen=True)
    valid: bool
    errors: tuple[str, ...] = ()
    changed_paths: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()

class WorkflowResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    status: WorkflowStatus
    issue_analysis: IssueAnalysis | None = None
    evidence: tuple[Evidence, ...] = ()
    investigation: InvestigationReport | None = None
    plan: FixPlan | None = None
    patch: CandidatePatch | None = None
    validation: PatchValidation | None = None
    attempts: int = Field(ge=0, le=3)
    error_code: str | None = None
    failure_reason: str | None = None


class WorkflowStateModel(BaseModel):
    """Validated graph-state boundary; graph nodes exchange its typed fields."""

    model_config = ConfigDict(frozen=True)

    issue: IssueInput
    repository_id: str = Field(min_length=1)
    commit_sha: str = Field(min_length=1)
    attempts: int = Field(default=0, ge=0, le=3)
    status: WorkflowStatus = "running"
    feedback: tuple[str, ...] = ()

    @model_validator(mode="after")
    def repository_matches_issue(self) -> "WorkflowStateModel":
        if self.issue.repository_id is not None and self.issue.repository_id != self.repository_id:
            raise ValueError("issue repository_id does not match workflow repository_id")
        return self


class GenerationUsageSummary(BaseModel):
    """Sanitized generation usage summary; never exposes API keys or prompt text."""

    model_config = ConfigDict(frozen=True)

    requests_used_today: int
    daily_cap: int
    remaining_daily_budget: int
    requests_used_minute: int
    rpm_cap: int
    tokens_used_minute: int
    tpm_cap: int
    last_reset_at: datetime


class PatchRunRecord(BaseModel):
    """Persistent record of an intelligent patch-generation run."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    repository_id: UUID
    commit_sha: str = Field(min_length=1)
    issue_title: str = Field(min_length=1, max_length=300)
    issue_url: str | None = None
    status: PatchRunStatus = "queued"
    workflow_result: WorkflowResult | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class PatchRunSummary(BaseModel):
    """Sanitized summary of a patch-generation run."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    repository_id: UUID
    commit_sha: str = Field(min_length=1)
    issue_title: str = Field(min_length=1, max_length=300)
    status: PatchRunStatus
    workflow_status: WorkflowStatus | None = None
    attempts: int = Field(default=0, ge=0, le=3)
    changed_paths: tuple[str, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
