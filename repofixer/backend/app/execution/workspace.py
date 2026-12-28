"""Isolated internal-storage execution workspace manager."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid4

from app.core.config import ExecutionSettings
from app.core.errors import ExecutionWorkspaceError, WorkspaceSafetyError
from app.execution.models import ExecutionWorkspace


class ExecutionGitClient(Protocol):
    """Narrow Git boundary for preparing isolated execution copies."""

    def rev_parse_head(self, repository_path: Path) -> str:
        """Return the resolved HEAD commit SHA for repository_path."""

    def clone_commit(self, source_path: Path, destination: Path, commit_sha: str) -> str:
        """Clone source_path into destination at commit_sha and return resolved HEAD."""


class SubprocessExecutionGit:
    """Git CLI adapter with hooks, prompts, and global/system config disabled."""

    _safe_environment = {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "GIT_CONFIG_COUNT": "0",
    }

    def rev_parse_head(self, repository_path: Path) -> str:
        env = self._build_environment(repository_path.parent, allow_file=False)
        return self._run(
            ["git", "-C", str(repository_path), "rev-parse", "HEAD"],
            env,
        ).strip()

    def clone_commit(self, source_path: Path, destination: Path, commit_sha: str) -> str:
        env = self._build_environment(destination.parent, allow_file=True)
        self._run(
            [
                "git",
                "clone",
                "--no-checkout",
                "--no-hardlinks",
                "--no-tags",
                "--config",
                "core.hooksPath=/dev/null",
                source_path.resolve().as_uri(),
                str(destination),
            ],
            env,
        )
        self._run(
            ["git", "-C", str(destination), "checkout", "--detach", commit_sha],
            env,
        )
        return self._run(
            ["git", "-C", str(destination), "rev-parse", "HEAD"],
            env,
        ).strip()

    @classmethod
    def _build_environment(cls, workspace_parent: Path, *, allow_file: bool) -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", os.defpath),
            "HOME": "/var/empty",
            "TMPDIR": str(workspace_parent),
            "GIT_ALLOW_PROTOCOL": "file" if allow_file else "",
            **cls._safe_environment,
        }

    @staticmethod
    def _run(command: list[str], environment: dict[str, str]) -> str:
        try:
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
                env=environment,
            )
        except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            raise ExecutionWorkspaceError("failed to prepare isolated git workspace") from error
        return completed.stdout


class ExecutionWorkspaceManager:
    """Creates and tracks per-attempt isolated workspaces under internal APFS storage."""

    def __init__(
        self,
        settings: ExecutionSettings | None = None,
        git_client: ExecutionGitClient | None = None,
    ) -> None:
        self._settings = settings or ExecutionSettings()
        self._git = git_client or SubprocessExecutionGit()
        self._owned_workspaces: dict[UUID, Path] = {}
        self._cleaned_operations: set[UUID] = set()

    def prepare(
        self,
        *,
        source_workspace: Path,
        repository_id: str,
        expected_commit_sha: str,
        attempt: int,
    ) -> ExecutionWorkspace:
        if not repository_id.strip():
            raise ExecutionWorkspaceError("repository_id is required")
        if expected_commit_sha.startswith("-") or any(ch.isspace() for ch in expected_commit_sha):
            raise ExecutionWorkspaceError("invalid expected_commit_sha")
        if not source_workspace.exists() or not source_workspace.is_dir():
            raise ExecutionWorkspaceError("source workspace does not exist")
        if source_workspace.is_symlink():
            raise ExecutionWorkspaceError("source workspace must not be a symlink")

        resolved_source = source_workspace.resolve()
        source_head = self._git.rev_parse_head(resolved_source)
        if source_head != expected_commit_sha:
            raise ExecutionWorkspaceError("source workspace commit does not match expected_commit_sha")

        workspace_root = self._settings.workspace_root
        workspace_root.mkdir(parents=True, exist_ok=True)
        isolated_dir = Path(tempfile.mkdtemp(prefix="exec-", dir=workspace_root)).resolve()
        # Ensure non-root container UID 65534:65534 can traverse and read /workspace on Linux bind mounts.
        os.chmod(isolated_dir, 0o755)
        operation_id = uuid4()
        self._owned_workspaces[operation_id] = isolated_dir

        try:
            resolved_head = self._git.clone_commit(resolved_source, isolated_dir, expected_commit_sha)
            if resolved_head != expected_commit_sha:
                raise ExecutionWorkspaceError("isolated workspace commit mismatch")
        except Exception as error:
            cleanup_err = self._cleanup_operation(operation_id, isolated_dir)
            safe_err = (
                error
                if isinstance(error, ExecutionWorkspaceError)
                else ExecutionWorkspaceError("isolated workspace preparation failed")
            )
            if cleanup_err is not None:
                safe_err.add_note(f"workspace cleanup failed: {cleanup_err}")
            raise safe_err from error

        return ExecutionWorkspace(
            operation_id=operation_id,
            workspace_path=isolated_dir,
            repository_id=repository_id,
            expected_commit_sha=expected_commit_sha,
            resolved_commit_sha=resolved_head,
            attempt=attempt,
        )

    def cleanup(self, workspace: ExecutionWorkspace) -> None:
        """Delete only an execution workspace registered to this manager."""
        expected_path = self._owned_workspaces.get(workspace.operation_id)
        if expected_path is None:
            if workspace.operation_id in self._cleaned_operations:
                return
            raise WorkspaceSafetyError("refusing to clean an unowned execution workspace")
        if workspace.workspace_path != expected_path:
            raise WorkspaceSafetyError("execution workspace record does not match its issued operation")
        cleanup_err = self._cleanup_operation(workspace.operation_id, expected_path)
        if cleanup_err is not None:
            raise cleanup_err

    def cleanup_safely(self, workspace: ExecutionWorkspace | None) -> tuple[bool, str | None]:
        """Best-effort cleanup for finally blocks; never masks the original execution error."""
        if workspace is None:
            return True, None
        try:
            self.cleanup(workspace)
        except (WorkspaceSafetyError, OSError) as error:
            return False, str(error)
        return True, None

    def _cleanup_operation(self, operation_id: UUID, workspace: Path) -> WorkspaceSafetyError | OSError | None:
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
            raise WorkspaceSafetyError("refusing to clean a workspace outside the configured execution root") from error
        if len(relative.parts) != 1 or not relative.name.startswith("exec-"):
            raise WorkspaceSafetyError("refusing to clean an unowned execution workspace path")
        if candidate.is_symlink():
            candidate.unlink()
            return
        if not candidate.exists():
            return
        shutil.rmtree(candidate, ignore_errors=False)
