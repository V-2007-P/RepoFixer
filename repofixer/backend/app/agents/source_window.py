"""Read-only, commit-pinned source-window provider for grounded patch generation."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path, PurePosixPath
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from app.ingestion.models import IngestionRecord, RepositoryRequest
from app.ingestion.service import RepositoryIngestionService

_SENSITIVE_NAMES = frozenset({".env", ".env.local", "id_rsa", "credentials.json"})
_SENSITIVE_SUFFIXES = frozenset({".pem", ".key", ".p12"})


class SourceWindowError(RuntimeError):
    """Raised when a pinned source window cannot be safely retrieved."""


class SourceWindow(BaseModel):
    """Contiguous, commit-pinned source lines read from a tracked repository file."""

    model_config = ConfigDict(frozen=True)

    repository_id: str = Field(min_length=1)
    commit_sha: str = Field(min_length=1)
    path: str = Field(min_length=1)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    total_lines: int = Field(ge=1)
    content: str


class SourceWindowProvider(Protocol):
    """Narrow read-only boundary for retrieving contiguous commit-pinned source lines."""

    def read_window(
        self,
        repository_id: str,
        commit_sha: str,
        path: str,
        line_start: int,
        line_end: int,
    ) -> SourceWindow | None:
        """Return contiguous source lines [line_start, line_end] or None if unavailable."""

    def read_file(
        self,
        repository_id: str,
        commit_sha: str,
        path: str,
    ) -> str | None:
        """Return full tracked UTF-8 source text for path at commit_sha, or None."""

    def file_exists(
        self,
        repository_id: str,
        commit_sha: str,
        path: str,
    ) -> bool:
        """Return True iff path exists in the exact pinned commit tree; raise SourceWindowError if unavailable."""


def _validate_safe_relative_path(raw_path: str) -> str:
    if not raw_path or "\\" in raw_path or "\x00" in raw_path:
        raise SourceWindowError("unsafe source path")
    pure = PurePosixPath(raw_path)
    if pure.is_absolute() or ".." in pure.parts:
        raise SourceWindowError("path traversal is not allowed")
    norm = pure.as_posix()
    norm_pure = PurePosixPath(norm)
    lower_parts = {part.lower() for part in norm_pure.parts}
    lower_name = norm_pure.name.lower()
    if ".git" in lower_parts:
        raise SourceWindowError("access to .git metadata is not allowed")
    if (
        lower_name in _SENSITIVE_NAMES
        or lower_name.startswith(".env.")
        or norm_pure.suffix.lower() in _SENSITIVE_SUFFIXES
    ):
        raise SourceWindowError("access to sensitive files is not allowed")
    return norm


class GitSourceWindowProvider:
    """Reads bounded, tracked source-file windows from a commit-pinned Git checkout."""

    _safe_git_env = {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "GIT_CONFIG_COUNT": "0",
        "GIT_ALLOW_PROTOCOL": "",
    }

    def __init__(
        self,
        *,
        repository_id: str,
        commit_sha: str,
        canonical_url: str | None = None,
        workspace_path: Path | None = None,
        ingestion_service: RepositoryIngestionService | None = None,
        max_file_bytes: int = 512_000,
        max_window_lines: int = 200,
    ) -> None:
        if not repository_id or not commit_sha:
            raise ValueError("repository_id and commit_sha are required")
        self._repository_id = repository_id
        self._commit_sha = commit_sha
        self._canonical_url = canonical_url
        self._workspace_path = workspace_path
        self._ingestion = ingestion_service
        self._max_file_bytes = max_file_bytes
        self._max_window_lines = max_window_lines
        self._owned_record: IngestionRecord | None = None
        self._resolved_root: Path | None = None

    def read_file(
        self,
        repository_id: str,
        commit_sha: str,
        path: str,
    ) -> str | None:
        loaded = self._read_tracked_text(repository_id, commit_sha, path)
        if loaded is None:
            return None
        _, text = loaded
        return text

    def file_exists(
        self,
        repository_id: str,
        commit_sha: str,
        path: str,
    ) -> bool:
        if repository_id != self._repository_id or commit_sha != self._commit_sha:
            raise SourceWindowError("source window request does not match pinned repository or commit")
        norm_path = _validate_safe_relative_path(path)
        root = self._ensure_checkout()
        if root is None:
            raise SourceWindowError("source checkout unavailable to verify file existence")
        if not self._head_matches(root):
            raise SourceWindowError("source checkout HEAD does not match pinned commit")

        current = root
        for part in PurePosixPath(norm_path).parts:
            current = current / part
            if current.is_symlink():
                raise SourceWindowError("symlinks are not allowed in source paths")
        if current.exists():
            resolved = current.resolve()
            if not resolved.is_relative_to(root):
                raise SourceWindowError("target source path escapes repository root")

        proc = subprocess.run(
            ["git", "-C", str(root), "ls-tree", "--name-only", self._commit_sha, "--", norm_path],
            capture_output=True,
            text=True,
            timeout=15,
            env=self._git_env(root),
        )
        if proc.returncode != 0:
            raise SourceWindowError("unable to verify file existence at pinned commit")
        return norm_path in proc.stdout.splitlines()

    def read_window(
        self,
        repository_id: str,
        commit_sha: str,
        path: str,
        line_start: int,
        line_end: int,
    ) -> SourceWindow | None:
        if line_start < 1 or line_end < line_start:
            raise SourceWindowError("invalid line window bounds")
        loaded = self._read_tracked_text(repository_id, commit_sha, path)
        if loaded is None:
            return None
        norm_path, text = loaded

        lines = text.splitlines(keepends=True)
        total_lines = len(lines)
        if total_lines == 0:
            return None
        clamped_start = max(1, min(line_start, total_lines))
        clamped_end = max(clamped_start, min(line_end, total_lines))
        if (clamped_end - clamped_start + 1) > self._max_window_lines:
            clamped_end = clamped_start + self._max_window_lines - 1

        return SourceWindow(
            repository_id=repository_id,
            commit_sha=commit_sha,
            path=norm_path,
            line_start=clamped_start,
            line_end=clamped_end,
            total_lines=total_lines,
            content="".join(lines[clamped_start - 1 : clamped_end]),
        )

    def _read_tracked_text(
        self,
        repository_id: str,
        commit_sha: str,
        path: str,
    ) -> tuple[str, str] | None:
        if repository_id != self._repository_id or commit_sha != self._commit_sha:
            raise SourceWindowError("source window request does not match pinned repository or commit")
        norm_path = _validate_safe_relative_path(path)
        root = self._ensure_checkout()
        if root is None:
            return None

        target = self._resolve_tracked_file(root, norm_path)
        if target.stat().st_size > self._max_file_bytes:
            raise SourceWindowError("target source file exceeds size limit")

        raw = target.read_bytes()
        if b"\x00" in raw:
            raise SourceWindowError("binary files are not supported")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise SourceWindowError("target source file is not valid UTF-8") from error
        return norm_path, text

    def close(self) -> None:
        if self._owned_record is not None and self._ingestion is not None:
            try:
                self._ingestion.cleanup(self._owned_record)
            finally:
                self._owned_record = None
                self._resolved_root = None

    def _ensure_checkout(self) -> Path | None:
        if self._resolved_root is not None:
            return self._resolved_root

        candidate = self._find_reusable_checkout()
        if candidate is not None:
            self._resolved_root = candidate
            return candidate

        if self._ingestion is not None and self._canonical_url:
            record = self._ingestion.ingest(
                RepositoryRequest(repository_url=self._canonical_url, commit=self._commit_sha)
            )
            self._owned_record = record
            if record.resolved_commit_sha != self._commit_sha:
                self.close()
                raise SourceWindowError("cloned commit SHA does not match pinned commit")
            self._resolved_root = record.workspace_path.resolve()
            return self._resolved_root
        return None

    def _find_reusable_checkout(self) -> Path | None:
        candidates: list[Path] = []
        if self._workspace_path is not None:
            candidates.append(self._workspace_path)
        elif self._ingestion is not None and self._canonical_url:
            repo_name = self._canonical_url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
            if repo_name and "/" not in repo_name and "\\" not in repo_name and repo_name not in {".", ".."}:
                candidates.append(self._ingestion._settings.workspace_root / repo_name)

        for candidate in candidates:
            if not candidate.exists() or candidate.is_symlink() or not candidate.is_dir():
                continue
            resolved = candidate.resolve()
            if self._head_matches(resolved):
                return resolved
        return None

    def _git_env(self, root: Path) -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", os.defpath),
            "HOME": "/var/empty",
            "TMPDIR": str(root.parent),
            **self._safe_git_env,
        }

    def _head_matches(self, root: Path) -> bool:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            env=self._git_env(root),
        )
        return proc.returncode == 0 and proc.stdout.strip() == self._commit_sha

    def _resolve_tracked_file(self, root: Path, norm_path: str) -> Path:
        if not self._head_matches(root):
            raise SourceWindowError("source checkout HEAD does not match pinned commit")

        current = root
        for part in PurePosixPath(norm_path).parts:
            current = current / part
            if current.is_symlink():
                raise SourceWindowError("symlinks are not allowed in source paths")
        if not current.exists() or not current.is_file():
            raise SourceWindowError("target source file does not exist")
        resolved = current.resolve()
        if not resolved.is_relative_to(root):
            raise SourceWindowError("target source path escapes repository root")

        tracked = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", norm_path],
            capture_output=True,
            text=True,
            timeout=15,
            env=self._git_env(root),
        )
        if tracked.returncode != 0:
            raise SourceWindowError("target source file is not tracked by git")
        return resolved
