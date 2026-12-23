"""Typed Pydantic models for isolated patch execution and reflection."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agents.models import CandidatePatch
from app.core.config import DEFAULT_PINNED_PYTHON_IMAGE, validate_trusted_docker_image

FailureCategory = Literal[
    "none",
    "patch_validation_failed",
    "patch_application_failed",
    "workspace_error",
    "docker_unavailable",
    "unsupported_repository",
    "dependency_unavailable",
    "test_failure",
    "timeout",
    "resource_limit_exceeded",
    "infrastructure_failure",
]

ExecutionStatus = Literal[
    "success",
    "failed",
    "unsupported",
    "blocked",
    "retry_exhausted",
]

PERMANENT_FAILURE_CATEGORIES: frozenset[FailureCategory] = frozenset(
    {
        "patch_validation_failed",
        "patch_application_failed",
        "workspace_error",
        "docker_unavailable",
        "unsupported_repository",
        "dependency_unavailable",
        "infrastructure_failure",
    }
)


class DockerExecutionConfig(BaseModel):
    """Hardened Docker sandbox configuration; rejects insecure settings."""

    model_config = ConfigDict(frozen=True)

    image: str = Field(default=DEFAULT_PINNED_PYTHON_IMAGE, min_length=1)
    network_mode: Literal["none"] = "none"
    privileged: Literal[False] = False
    read_only_root: bool = True
    cap_drop: tuple[str, ...] = ("ALL",)
    no_new_privileges: Literal[True] = True
    user: str = Field(default="65534:65534", min_length=1)
    cpus: float = Field(default=1.0, gt=0.0, le=4.0)
    memory_mb: int = Field(default=512, ge=128, le=2048)
    pids_limit: int = Field(default=64, ge=16, le=256)
    timeout_seconds: int = Field(default=120, ge=5, le=600)
    tmpfs_size_mb: int = Field(default=64, ge=16, le=512)
    max_output_bytes: int = Field(default=65_536, ge=1024, le=1_048_576)
    trusted_wheelhouse_path: Path | None = None
    provisioned_env_path: Path | None = None
    repo_metadata_path: Path | None = None
    include_src_pythonpath: bool = False

    @field_validator("image")
    @classmethod
    def image_must_be_trusted_and_pinned(cls, value: str) -> str:
        return validate_trusted_docker_image(value)

    @field_validator("user")
    @classmethod
    def user_must_be_non_root(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or stripped in {"0", "0:0", "root"} or stripped.startswith("root:"):
            raise ValueError("container user must be non-root")
        return stripped

    @field_validator("cap_drop")
    @classmethod
    def must_drop_all_capabilities(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if "ALL" not in value:
            raise ValueError("cap_drop must include ALL")
        return value

    @field_validator("trusted_wheelhouse_path", "provisioned_env_path", "repo_metadata_path")
    @classmethod
    def safe_readonly_host_directory(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        if not value.is_absolute() or ".." in value.parts:
            raise ValueError("mounted directory path must be an absolute path without traversal")
        if value.is_symlink() or not value.exists() or not value.is_dir():
            raise ValueError("mounted directory path must be an existing non-symlink directory")
        resolved = value.resolve()
        forbidden = (
            Path("/"),
            Path.home().resolve(),
            Path("/Volumes"),
            Path("/var/run"),
            Path("/private/var/run"),
            Path("/etc"),
            Path("/private/etc"),
        )
        for blocked in forbidden:
            if resolved == blocked or (blocked != Path("/") and resolved.is_relative_to(blocked)):
                raise ValueError("mounted directory path cannot reference sensitive host directories")
        return resolved


class ExecutionRequest(BaseModel):
    """Input contract for executing a validated candidate patch."""

    model_config = ConfigDict(frozen=True)

    repository_id: str = Field(min_length=1)
    expected_commit_sha: str = Field(min_length=1)
    source_workspace: Path
    patch: CandidatePatch
    allowed_paths: tuple[str, ...] = Field(min_length=1)
    patch_id: str = Field(min_length=1)
    attempt: int = Field(default=1, ge=1, le=3)

    @field_validator("expected_commit_sha")
    @classmethod
    def valid_commit_selector(cls, value: str) -> str:
        if value.startswith("-") or any(ch.isspace() for ch in value):
            raise ValueError("expected_commit_sha cannot start with '-' or contain whitespace")
        return value


class ExecutionWorkspace(BaseModel):
    """Registered isolated execution workspace owned by ExecutionWorkspaceManager."""

    model_config = ConfigDict(frozen=True)

    operation_id: UUID
    workspace_path: Path
    repository_id: str = Field(min_length=1)
    expected_commit_sha: str = Field(min_length=1)
    resolved_commit_sha: str = Field(min_length=1)
    attempt: int = Field(ge=1, le=3)


class PatchApplicationResult(BaseModel):
    """Outcome of validating and applying a candidate patch inside an isolated copy."""

    model_config = ConfigDict(frozen=True)

    applied: bool
    changed_paths: tuple[str, ...] = ()
    error: str | None = None


class FrameworkDetectionResult(BaseModel):
    """Static test framework detection result prior to dependency provisioning."""

    __test__ = False
    model_config = ConfigDict(frozen=True)

    supported: bool
    framework: Literal["pytest", "unittest", "none"] = "none"
    command_id: str | None = None
    reason: str | None = None
    failure_category: Literal["none", "unsupported_repository"] = "none"
    requires_pytest: bool = False


class TestCommandSelection(BaseModel):
    """Deterministic Python test command selection from an explicit allowlist."""

    __test__ = False
    model_config = ConfigDict(frozen=True)

    supported: bool
    command_id: str | None = None
    command: tuple[str, ...] = ()
    reason: str | None = None
    failure_category: Literal["none", "unsupported_repository", "dependency_unavailable"] = "none"


class TestExecutionResult(BaseModel):
    """Structured result from running approved tests inside Docker."""

    __test__ = False
    model_config = ConfigDict(frozen=True)

    status: Literal[
        "passed",
        "failed",
        "timeout",
        "resource_limit_exceeded",
        "docker_unavailable",
        "infrastructure_failure",
    ]
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False
    duration_seconds: float = Field(ge=0.0)
    container_cleaned: bool = False
    failure_category: FailureCategory = "none"


class ExecutionFailure(BaseModel):
    """Classified failure with retryability metadata."""

    model_config = ConfigDict(frozen=True)

    category: FailureCategory
    message: str = Field(min_length=1)
    retryable: bool
    error_code: str | None = None


class ReflectionFeedback(BaseModel):
    """Bounded, secret-screened feedback passed to patch regeneration."""

    model_config = ConfigDict(frozen=True)

    attempt: int = Field(ge=1, le=3)
    summary: str = Field(min_length=1)
    failure_category: FailureCategory
    test_output_excerpt: str = ""
    affected_paths: tuple[str, ...] = ()


class AttemptRecord(BaseModel):
    """Preserved record of one execution attempt."""

    model_config = ConfigDict(frozen=True)

    attempt: int = Field(ge=1, le=3)
    patch_id: str
    patch: CandidatePatch
    patch_application: PatchApplicationResult | None = None
    command_selection: TestCommandSelection | None = None
    test_result: TestExecutionResult | None = None
    failure: ExecutionFailure | None = None
    cleanup_succeeded: bool = True
    cleanup_error: str | None = None


ValidationStrategyType = Literal[
    "existing_tests",
    "differential_regression",
    "doc_static_validation",
    "python_compile_smoke",
]


class ValidationStrategy(BaseModel):
    """Adaptive validation strategy selected from issue, plan, patch, and repo metadata."""

    model_config = ConfigDict(frozen=True)

    strategy: ValidationStrategyType
    run_existing_tests: bool = False
    requires_targeted_test_generation: bool = False
    require_base_failure: bool = False
    missing_test_dependencies: tuple[str, ...] = ()
    preferred_test_runner: Literal["pytest", "unittest", "none"] = "none"
    rationale: str = ""


DifferentialOutcomeStatus = Literal["passed", "failed", "not_run", "error"]


class DifferentialCheckResult(BaseModel):
    """Base-vs-patched differential execution outcomes for generated regression tests."""

    model_config = ConfigDict(frozen=True)

    base_status: DifferentialOutcomeStatus = "not_run"
    base_exit_code: int | None = None
    patched_status: DifferentialOutcomeStatus = "not_run"
    patched_exit_code: int | None = None
    reproduced_on_base: bool = False
    passed_on_patched: bool = False
    production_patch_sha256: str = ""
    test_patch_sha256: str = ""
    base_commit_sha: str = ""
    expected_failure_classification: Literal[
        "reproduced",
        "not_reproduced",
        "invalid_base_failure",
        "infrastructure_error",
        "not_applicable",
    ] = "not_applicable"
    base_stdout_excerpt: str = ""
    base_stderr_excerpt: str = ""
    patched_stdout_excerpt: str = ""
    patched_stderr_excerpt: str = ""
    generated_test_paths: tuple[str, ...] = ()
    summary: str = ""


class FinalExecutionReport(BaseModel):
    """Structured final report returned by the Milestone 4 execution workflow."""

    model_config = ConfigDict(frozen=True)

    repository_id: str
    expected_commit_sha: str
    patch_id: str
    attempt: int = Field(ge=0, le=3)
    patch_application_status: Literal["applied", "failed", "not_attempted"]
    test_command_id: str | None = None
    test_exit_code: int | None = None
    execution_status: Literal["passed", "failed", "timeout", "not_run"]
    stdout: str = ""
    stderr: str = ""
    duration_seconds: float = Field(ge=0.0)
    resource_limits: DockerExecutionConfig
    cleanup_status: Literal["cleaned", "failed", "not_needed"]
    failure_category: FailureCategory = "none"
    final_status: ExecutionStatus
    attempts: tuple[AttemptRecord, ...] = ()
    final_patch: CandidatePatch | None = None
    provisioning_status: str | None = None
    provisioning_error_code: str | None = None
    dependency_resolution_record: dict[str, object] | None = None
    validation_strategy: ValidationStrategy | None = None
    differential_check: DifferentialCheckResult | None = None
