"""Safe public-GitHub repository acquisition and workspace cleanup."""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from uuid import UUID, uuid4

from app.core.config import IngestionSettings
from app.core.errors import InvalidRepositoryUrlError, RepositoryAcquisitionError, WorkspaceSafetyError
from app.ingestion.git_client import GitClient, SubprocessGitClient
from app.ingestion.models import IngestionRecord, RepositoryRequest
from app.integrations.github_app import GitHubCredentialError, GitHubCredentialProvider

_GITHUB_PATH = re.compile(r"^/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?$")


def validate_public_github_url(raw_url: str) -> str:
    """Normalize a supported HTTPS GitHub repository URL without credentials."""
    parsed = urlparse(raw_url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "github.com"
        or parsed.port is not None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or not _GITHUB_PATH.fullmatch(parsed.path)
        or any(component in {".", ".."} for component in parsed.path.split("/")[1:])
    ):
        raise InvalidRepositoryUrlError("repository URL must be a public HTTPS github.com owner/repository URL")
    return f"https://github.com{parsed.path.removesuffix('.git')}.git"


class RepositoryIngestionService:
    """Acquires each public repository in a unique workspace owned by this service."""

    def __init__(
        self,
        settings: IngestionSettings,
        git_client: GitClient | None = None,
        credential_provider: GitHubCredentialProvider | None = None,
    ) -> None:
        self._settings = settings
        self._git_client = git_client or SubprocessGitClient(mirror_root=settings.mirror_root)
        self._credential_provider = credential_provider
        self._owned_workspaces: dict[UUID, Path] = {}
        self._cleaned_operations: set[UUID] = set()

    def ingest(
        self,
        request: RepositoryRequest,
        *,
        owner_user_id: str | None = None,
        token: str | None = None,
    ) -> IngestionRecord:
        repository_url = validate_public_github_url(request.repository_url)
        resolved_token = token
        if resolved_token is None and self._credential_provider is not None:
            resolved_token = self._credential_provider.get_token_for_repository(
                owner_user_id,
                repository_url,
                required=False,
            )
        workspace_root = self._settings.workspace_root
        workspace_root.mkdir(parents=True, exist_ok=True)
        workspace = Path(tempfile.mkdtemp(prefix="repo-", dir=workspace_root)).resolve()
        operation_id = uuid4()
        self._owned_workspaces[operation_id] = workspace
        try:
            clone_kws: dict[str, object] = {}
            if resolved_token is not None:
                clone_kws["token"] = resolved_token
            if isinstance(self._git_client, SubprocessGitClient):
                clone_kws["owner_user_id"] = owner_user_id
            clone_result = self._git_client.clone(
                repository_url,
                workspace,
                request.branch or request.commit,
                **clone_kws,  # type: ignore[arg-type]
            )
        except GitHubCredentialError:
            self._cleanup_operation(operation_id, workspace)
            raise
        except Exception as error:
            cleanup_error = self._cleanup_operation(operation_id, workspace)
            safe_error = error if isinstance(error, RepositoryAcquisitionError) else RepositoryAcquisitionError("repository acquisition failed")
            if cleanup_error is not None:
                safe_error.add_note("temporary workspace cleanup failed; manual intervention may be required")
            if isinstance(error, RepositoryAcquisitionError):
                raise safe_error from error.__cause__
            raise safe_error from error
        return IngestionRecord(
            repository_url=repository_url,
            resolved_commit_sha=clone_result.resolved_commit_sha,
            branch=request.branch if request.branch else (None if request.commit else clone_result.branch),
            workspace_path=workspace,
            operation_id=operation_id,
        )

    def cleanup(self, record: IngestionRecord) -> None:
        """Delete only a workspace verified to be a direct child of our root."""
        expected_workspace = self._owned_workspaces.get(record.operation_id)
        if expected_workspace is None:
            if record.operation_id in self._cleaned_operations:
                return
            raise WorkspaceSafetyError("refusing to clean an unowned workspace")
        if record.workspace_path != expected_workspace:
            raise WorkspaceSafetyError("workspace record does not match its issued operation")
        cleanup_error = self._cleanup_operation(record.operation_id, expected_workspace)
        if cleanup_error is not None:
            raise cleanup_error

    def _cleanup_operation(self, operation_id: UUID, workspace: Path) -> WorkspaceSafetyError | OSError | None:
        """Remove exactly one registered workspace; retain diagnostics on failure."""
        try:
            self._remove_owned_workspace(workspace)
        except (WorkspaceSafetyError, OSError) as error:
            return error
        self._owned_workspaces.pop(operation_id, None)
        self._cleaned_operations.add(operation_id)
        return None

    def _remove_owned_workspace(self, workspace: Path) -> None:
        root = self._settings.workspace_root.resolve()
        candidate = workspace.absolute()
        try:
            relative = candidate.relative_to(root.absolute())
        except ValueError as error:
            raise WorkspaceSafetyError("refusing to clean a workspace outside the configured root") from error
        if len(relative.parts) != 1 or not relative.name.startswith("repo-"):
            raise WorkspaceSafetyError("refusing to clean an unowned workspace path")
        if candidate.is_symlink():
            candidate.unlink()
            return
        if not candidate.exists():
            return
        shutil.rmtree(candidate, ignore_errors=False)
