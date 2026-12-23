"""Safe subprocess Git client with tenant-isolated bare mirror cache and ephemeral askpass."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse
from uuid import uuid4

from app.core.config import AuthSessionSettings, GitHubSettings
from app.core.errors import RepositoryAcquisitionError

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_TOKEN_REDACT_RE = re.compile(r"(gh[pousr]_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{12,}|x-access-token:[^@\s]+)")


def _sanitize_git_error(raw: str) -> str:
    cleaned = _TOKEN_REDACT_RE.sub("[REDACTED]", raw or "")
    return cleaned.strip()[:400]


@dataclass(frozen=True, slots=True)
class GitCloneResult:
    resolved_commit_sha: str
    branch: str | None


class GitClient(Protocol):
    """Interface used by ingestion without coupling it to subprocesses."""

    def clone(
        self,
        repository_url: str,
        destination: Path,
        revision: str | None,
        *,
        token: str | None = None,
        owner_user_id: str | None = None,
    ) -> GitCloneResult:
        """Clone (or fetch from tenant mirror) and select a revision into destination."""


class SubprocessGitClient:
    """Git CLI adapter with tenant-isolated bare mirrors, retries, and ephemeral askpass."""

    _safe_environment = {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "GIT_CONFIG_COUNT": "0",
        "GIT_ALLOW_PROTOCOL": "https",
    }
    _mirror_locks_guard = threading.Lock()
    _mirror_locks: dict[Path, threading.Lock] = {}

    def __init__(self, *, mirror_root: Path | None = None) -> None:
        self._mirror_root = mirror_root

    @classmethod
    def _get_mirror_lock(cls, mirror_path: Path) -> threading.Lock:
        resolved = mirror_path.resolve()
        with cls._mirror_locks_guard:
            lock = cls._mirror_locks.get(resolved)
            if lock is None:
                lock = threading.Lock()
                cls._mirror_locks[resolved] = lock
            return lock

    @staticmethod
    def mirror_path_for(mirror_root: Path, owner_user_id: str | None, repository_url: str) -> Path:
        tenant_scope = owner_user_id.strip() if owner_user_id and owner_user_id.strip() else "__legacy__"
        tenant_hash = sha256(tenant_scope.encode("utf-8")).hexdigest()[:24]
        repo_hash = sha256(repository_url.strip().lower().encode("utf-8")).hexdigest()[:24]
        return mirror_root / tenant_hash / f"{repo_hash}.git"

    def clone(
        self,
        repository_url: str,
        destination: Path,
        revision: str | None,
        *,
        token: str | None = None,
        owner_user_id: str | None = None,
    ) -> GitCloneResult:
        resolved_token = (token or "").strip()
        if not resolved_token:
            auth_cfg = AuthSessionSettings()
            if not auth_cfg.is_production and os.getenv("ALLOW_GLOBAL_GITHUB_TOKEN_FALLBACK", "").strip().lower() != "false":
                resolved_token = os.environ.get(GitHubSettings().token_env_var, "").strip()

        if self._mirror_root is not None:
            return self._clone_via_mirror(
                repository_url=repository_url,
                destination=destination,
                revision=revision,
                token=resolved_token,
                owner_user_id=owner_user_id,
            )
        return self._direct_clone(
            repository_url=repository_url,
            destination=destination,
            revision=revision,
            token=resolved_token,
        )

    def _prepare_auth_env(
        self,
        *,
        work_parent: Path,
        repository_url: str,
        token: str,
        allow_file_protocol: bool = False,
    ) -> tuple[dict[str, str], Path | None]:
        environment = self._build_environment(work_parent)
        if allow_file_protocol:
            environment["GIT_ALLOW_PROTOCOL"] = "file"
        askpass_path: Path | None = None
        parsed_url = urlparse(repository_url)
        if not allow_file_protocol and token and parsed_url.scheme == "https" and (parsed_url.hostname or "").lower() == "github.com":
            askpass_path = work_parent / f".repofixer-askpass-{uuid4().hex[:12]}.sh"
            with open(askpass_path, "w", encoding="utf-8") as handle:
                handle.write("#!/bin/sh\n")
                handle.write('case "$1" in\n')
                handle.write('  *Username*) printf "%s\\n" "x-access-token" ;;\n')
                handle.write('  *) printf "%s\\n" "$REPOFIXER_GIT_TOKEN" ;;\n')
                handle.write("esac\n")
            os.chmod(askpass_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
            environment["GIT_ASKPASS"] = str(askpass_path)
            environment["REPOFIXER_GIT_TOKEN"] = token
        return environment, askpass_path

    def _direct_clone(
        self,
        *,
        repository_url: str,
        destination: Path,
        revision: str | None,
        token: str,
    ) -> GitCloneResult:
        environment, askpass_path = self._prepare_auth_env(
            work_parent=destination.parent,
            repository_url=repository_url,
            token=token,
        )
        try:
            self._run(
                [
                    "git",
                    "clone",
                    "--no-checkout",
                    "--no-tags",
                    "--config",
                    "core.hooksPath=/dev/null",
                    repository_url,
                    str(destination),
                ],
                environment,
            )
            initial_branch = self._run_optional(
                ["git", "-C", str(destination), "symbolic-ref", "--quiet", "--short", "HEAD"],
                environment,
            )
            if revision:
                self._run(["git", "-C", str(destination), "checkout", "--detach", revision], environment)
            else:
                self._run(["git", "-C", str(destination), "checkout", "--detach", "HEAD"], environment)
            resolved_commit_sha = self._run(
                ["git", "-C", str(destination), "rev-parse", "HEAD"],
                environment,
            ).strip()
            return GitCloneResult(
                resolved_commit_sha=resolved_commit_sha,
                branch=initial_branch.strip() if initial_branch else None,
            )
        finally:
            if askpass_path is not None and askpass_path.exists():
                askpass_path.unlink()

    def _clone_via_mirror(
        self,
        *,
        repository_url: str,
        destination: Path,
        revision: str | None,
        token: str,
        owner_user_id: str | None,
    ) -> GitCloneResult:
        assert self._mirror_root is not None
        mirror_path = self.mirror_path_for(self._mirror_root, owner_user_id, repository_url)
        mirror_path.parent.mkdir(parents=True, exist_ok=True)
        lock = self._get_mirror_lock(mirror_path)
        with lock:
            self._ensure_mirror_updated(
                mirror_path=mirror_path,
                repository_url=repository_url,
                revision=revision,
                token=token,
            )
            local_env, _ = self._prepare_auth_env(
                work_parent=destination.parent,
                repository_url=repository_url,
                token="",
                allow_file_protocol=True,
            )
            self._run(
                [
                    "git",
                    "clone",
                    "--no-checkout",
                    "--no-tags",
                    "--config",
                    "core.hooksPath=/dev/null",
                    str(mirror_path),
                    str(destination),
                ],
                local_env,
            )
            initial_branch = self._run_optional(
                ["git", "-C", str(mirror_path), "symbolic-ref", "--quiet", "--short", "HEAD"],
                local_env,
            )
            target_rev = revision.strip() if revision else "HEAD"
            self._run(["git", "-C", str(destination), "checkout", "--detach", target_rev], local_env)
            resolved_commit_sha = self._run(
                ["git", "-C", str(destination), "rev-parse", "HEAD"],
                local_env,
            ).strip()
            return GitCloneResult(
                resolved_commit_sha=resolved_commit_sha,
                branch=initial_branch.strip() if initial_branch else None,
            )

    def _ensure_mirror_updated(
        self,
        *,
        mirror_path: Path,
        repository_url: str,
        revision: str | None,
        token: str,
    ) -> None:
        is_pinned_sha = bool(revision and _COMMIT_SHA_RE.fullmatch(revision.strip().lower()))
        if mirror_path.exists() and (mirror_path / "HEAD").exists():
            if is_pinned_sha:
                local_env = self._build_environment(mirror_path.parent)
                has_obj = self._run_optional(
                    ["git", "-C", str(mirror_path), "cat-file", "-e", f"{revision.strip().lower()}^{{commit}}"],  # type: ignore[union-attr]
                    local_env,
                )
                if has_obj is not None:
                    return

            # Incremental fetch for new commits/branches
            env, askpass = self._prepare_auth_env(
                work_parent=mirror_path.parent,
                repository_url=repository_url,
                token=token,
            )
            try:
                self._run_with_retry(
                    [
                        "git",
                        "-C",
                        str(mirror_path),
                        "fetch",
                        "--prune",
                        "--no-tags",
                        "origin",
                        "+refs/heads/*:refs/heads/*",
                    ],
                    env,
                )
                return
            except RepositoryAcquisitionError:
                # If mirror is corrupted, fall through to clean bare re-clone
                shutil.rmtree(mirror_path, ignore_errors=True)
            finally:
                if askpass is not None and askpass.exists():
                    askpass.unlink()

        if mirror_path.exists():
            shutil.rmtree(mirror_path, ignore_errors=True)

        tmp_mirror = Path(tempfile.mkdtemp(prefix=".mirror-tmp-", dir=mirror_path.parent))
        shutil.rmtree(tmp_mirror, ignore_errors=True)
        env, askpass = self._prepare_auth_env(
            work_parent=mirror_path.parent,
            repository_url=repository_url,
            token=token,
        )
        try:
            self._run_with_retry(
                [
                    "git",
                    "clone",
                    "--bare",
                    "--no-tags",
                    "--config",
                    "core.hooksPath=/dev/null",
                    repository_url,
                    str(tmp_mirror),
                ],
                env,
            )
            os.replace(tmp_mirror, mirror_path)
        except Exception:
            shutil.rmtree(tmp_mirror, ignore_errors=True)
            raise
        finally:
            if askpass is not None and askpass.exists():
                askpass.unlink()

    @classmethod
    def _run_with_retry(cls, command: list[str], environment: dict[str, str], *, attempts: int = 2) -> str:
        last_error: RepositoryAcquisitionError | None = None
        for idx in range(attempts):
            try:
                return cls._run(command, environment)
            except RepositoryAcquisitionError as err:
                last_error = err
                if idx + 1 < attempts:
                    time.sleep(1.0 * (idx + 1))
        assert last_error is not None
        raise last_error

    @classmethod
    def _build_environment(cls, workspace_parent: Path) -> dict[str, str]:
        """Build an allowlisted environment rather than inheriting host Git state."""
        environment = {
            "PATH": os.environ.get("PATH", os.defpath),
            "HOME": "/var/empty",
            "TMPDIR": str(workspace_parent),
            **cls._safe_environment,
        }
        for name in ("LANG", "LC_ALL", "LC_CTYPE", "SSL_CERT_FILE", "SSL_CERT_DIR"):
            value = os.environ.get(name)
            if value:
                environment[name] = value
        return environment

    @staticmethod
    def _run(command: list[str], environment: dict[str, str]) -> str:
        try:
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=300,
                env=environment,
            )
        except subprocess.TimeoutExpired as error:
            raise RepositoryAcquisitionError("git operation timed out after 300s") from error
        except subprocess.CalledProcessError as error:
            detail = _sanitize_git_error(error.stderr or error.stdout or "")
            msg = f"git command failed (exit {error.returncode}): {detail}" if detail else f"git command failed (exit {error.returncode})"
            raise RepositoryAcquisitionError(msg) from error
        except OSError as error:
            raise RepositoryAcquisitionError(f"git execution failed: {type(error).__name__}") from error
        return completed.stdout

    @staticmethod
    def _run_optional(command: list[str], environment: dict[str, str]) -> str | None:
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=30, env=environment)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RepositoryAcquisitionError(f"git inspection failed: {type(error).__name__}") from error
        return completed.stdout if completed.returncode == 0 else None
