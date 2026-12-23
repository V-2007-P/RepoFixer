"""Safe, domain-specific errors for repository ingestion."""

from __future__ import annotations


class RepoFixerError(Exception):
    """Base error whose message is safe to present to callers."""


class InvalidRepositoryUrlError(RepoFixerError):
    """The repository reference is not a supported public GitHub URL."""


class RepositoryAcquisitionError(RepoFixerError):
    """Git could not acquire the requested repository safely."""


class WorkspaceSafetyError(RepoFixerError):
    """A workspace path was not owned by the configured workspace root."""


class ExecutionError(RepoFixerError):
    """Base error for isolated patch execution."""


class ExecutionWorkspaceError(ExecutionError):
    """An isolated execution workspace could not be prepared safely."""


class PatchApplicationError(ExecutionError):
    """A validated candidate patch could not be applied safely."""


class ApprovalError(RepoFixerError):
    """Base error for human approval state and validation."""


class ApprovalAuthError(ApprovalError):
    """Authentication or authorization failed for an approval endpoint."""


class PublicationError(RepoFixerError):
    """Base error for post-approval branch, commit, push, or PR publication."""


class GitHubIntegrationError(PublicationError):
    """GitHub API or remote Git operation failed safely without exposing credentials."""


class RepositoryError(RepoFixerError):
    """Base error for repository registry and indexing operations."""


class RepositoryNotFoundError(RepositoryError):
    """Requested repository_id does not exist."""


class IndexingConflictError(RepositoryError):
    """Repository state or active job prevents the requested operation."""


class QueueFullError(RepositoryError):
    """Bounded indexing queue capacity is exhausted."""


class PreflightError(RepositoryError):
    """Required embedding consent, credentials, or Qdrant service is unavailable."""
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class PatchRunNotFoundError(RepoFixerError):
    """Requested patch run does not exist."""


class PatchGenerationDisabledError(RepoFixerError):
    """External code generation is disabled or credentials are unavailable."""


class RepositoryNotReadyError(RepoFixerError):
    """Target repository is not ready for patch generation."""


class GenerationQuotaError(RepoFixerError):
    """Application-level generation quota cap has been reached."""

    code = "generation_quota_exhausted"

    def __init__(self, message: str, *, retry_after_seconds: int | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
