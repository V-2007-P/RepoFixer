"""Least-privilege GitHub API integration and safe Git publication operations."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from app.agents.patch_validator import is_approved_new_source_path, is_approved_new_test_path, normalize_patch_path, validate_patch
from app.core.config import GitHubSettings
from app.core.errors import GitHubIntegrationError, PublicationError
from app.ingestion.service import validate_public_github_url
from app.models.approval import PullRequestRecord

_BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")
_SECRET_TOKEN_RE = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9_]{10,}|github_pat_[A-Za-z0-9_]{10,}|x-access-token:[^@\s]+|Bearer\s+[A-Za-z0-9._-]+)"
)


def _format_git_subprocess_error(
    exc: OSError | subprocess.TimeoutExpired | subprocess.CalledProcessError,
) -> str:
    if isinstance(exc, subprocess.TimeoutExpired):
        return "Git publication operation failed: Git command timed out"
    raw_stderr = ""
    if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
        if isinstance(exc.stderr, bytes):
            raw_stderr = exc.stderr.decode("utf-8", errors="replace")
        else:
            raw_stderr = str(exc.stderr)
    cleaned = _SECRET_TOKEN_RE.sub("[REDACTED]", raw_stderr).strip()
    lower = cleaned.lower()
    if "403" in lower or "write access" in lower or "permission" in lower:
        return (
            "Git publication operation failed: GitHub rejected write access (HTTP 403). "
            "Verify the RepoFixer GitHub App has 'Contents: Read and write' permission "
            "and the installation has approved the permission update."
        )
    if cleaned:
        first_line = cleaned.splitlines()[-1].strip()[:240]
        return f"Git publication operation failed: {first_line}"
    return "Git publication operation failed"


def parse_github_owner_repo(canonical_url: str) -> tuple[str, str]:
    """Validate and extract (owner, repo) from a public HTTPS GitHub URL."""
    normalized = validate_public_github_url(canonical_url)
    path = urllib.parse.urlparse(normalized).path.strip("/")
    owner, repo_git = path.split("/", 1)
    return owner, repo_git.removesuffix(".git")


def validate_branch_name(branch: str) -> str:
    """Validate a Git branch name against injection and ref-traversal patterns."""
    stripped = branch.strip()
    if (
        not _BRANCH_RE.fullmatch(stripped)
        or ".." in stripped
        or "@{" in stripped
        or "//" in stripped
        or stripped.endswith(".lock")
        or stripped.endswith("/")
    ):
        raise PublicationError("invalid Git branch name")
    return stripped


class GitHubClient(Protocol):
    """Narrow boundary for GitHub REST API operations."""

    def get_branch_head(self, owner: str, repo: str, branch: str, token: str) -> str | None:
        """Return the current commit SHA of branch, or None if branch does not exist."""

    def find_open_pull_request(
        self,
        owner: str,
        repo: str,
        head_branch: str,
        base_branch: str,
        token: str,
        *,
        expected_commit_sha: str | None = None,
    ) -> PullRequestRecord | None:
        """Return an existing open PR for (head_branch, base_branch), or None."""

    def create_pull_request(
        self,
        owner: str,
        repo: str,
        *,
        title: str,
        body: str,
        head_branch: str,
        base_branch: str,
        commit_sha: str,
        token: str,
    ) -> PullRequestRecord:
        """Create a Pull Request and return its PullRequestRecord."""


class GitHubHttpClient:
    """Standard-library HTTPS GitHub REST API client; never logs tokens or headers."""

    def __init__(self, settings: GitHubSettings | None = None) -> None:
        self._settings = settings or GitHubSettings()

    def get_branch_head(self, owner: str, repo: str, branch: str, token: str) -> str | None:
        validate_branch_name(branch)
        encoded_branch = urllib.parse.quote(branch, safe="")
        try:
            data = self._request_json(
                "GET",
                f"/repos/{owner}/{repo}/branches/{encoded_branch}",
                token=token,
            )
        except GitHubIntegrationError as error:
            if "404" in str(error):
                return None
            raise
        commit = data.get("commit") if isinstance(data, dict) else None
        sha = commit.get("sha") if isinstance(commit, dict) else None
        if not isinstance(sha, str) or not sha:
            raise GitHubIntegrationError("GitHub branch response missing commit SHA")
        return sha

    def find_open_pull_request(
        self,
        owner: str,
        repo: str,
        head_branch: str,
        base_branch: str,
        token: str,
        *,
        expected_commit_sha: str | None = None,
    ) -> PullRequestRecord | None:
        validate_branch_name(head_branch)
        validate_branch_name(base_branch)
        query = urllib.parse.urlencode(
            {"state": "open", "head": f"{owner}:{head_branch}", "base": base_branch}
        )
        data = self._request_json("GET", f"/repos/{owner}/{repo}/pulls?{query}", token=token)
        if not isinstance(data, list):
            raise GitHubIntegrationError("GitHub pull request lookup returned malformed response")
        if not data:
            return None
        matches: list[PullRequestRecord] = []
        for entry in data:
            if not isinstance(entry, dict) or "number" not in entry or "html_url" not in entry:
                raise GitHubIntegrationError("GitHub pull request entry is missing required fields")
            head_info = entry.get("head")
            if not isinstance(head_info, dict) or not isinstance(head_info.get("sha"), str) or not head_info["sha"]:
                raise GitHubIntegrationError("GitHub pull request entry is missing head commit SHA")
            pr_sha = head_info["sha"]
            if expected_commit_sha is not None and pr_sha != expected_commit_sha:
                continue
            matches.append(
                PullRequestRecord(
                    pr_number=int(entry["number"]),
                    pr_url=str(entry["html_url"]),
                    head_branch=head_branch,
                    base_branch=base_branch,
                    commit_sha=pr_sha,
                    created=False,
                )
            )
        if not matches:
            if expected_commit_sha is not None:
                raise GitHubIntegrationError(
                    "existing open pull request points to a different commit SHA"
                )
            return None
        if len(matches) > 1:
            raise GitHubIntegrationError(
                "multiple matching open pull requests found for the same branch and commit"
            )
        return matches[0]

    def create_pull_request(
        self,
        owner: str,
        repo: str,
        *,
        title: str,
        body: str,
        head_branch: str,
        base_branch: str,
        commit_sha: str,
        token: str,
    ) -> PullRequestRecord:
        payload = {
            "title": title,
            "body": body,
            "head": head_branch,
            "base": base_branch,
        }
        data = self._request_json(
            "POST",
            f"/repos/{owner}/{repo}/pulls",
            token=token,
            payload=payload,
        )
        return PullRequestRecord(
            pr_number=int(data["number"]),
            pr_url=str(data["html_url"]),
            head_branch=head_branch,
            base_branch=base_branch,
            commit_sha=commit_sha,
            created=True,
        )

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        token: str,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        if not token or not token.strip():
            raise GitHubIntegrationError("GitHub token is required")
        base = self._settings.api_base_url.rstrip("/")
        url = f"{base}{path}"
        body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Authorization": f"Bearer {token.strip()}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "RepoFixer-Agent",
        }
        if body_bytes is not None:
            headers["Content-Type"] = "application/json"

        max_attempts = 2 if method == "GET" else 1
        raw_bytes = b""
        status_code = 200
        for attempt in range(1, max_attempts + 1):
            req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self._settings.timeout_seconds) as resp:
                    raw_bytes = resp.read()
                    status_code = getattr(resp, "status", 200)
                break
            except urllib.error.HTTPError as error:
                headers_map = getattr(error, "headers", None)
                remaining = headers_map.get("X-RateLimit-Remaining") if headers_map else None
                retry_after = headers_map.get("Retry-After") if headers_map else None
                is_rate_limit = error.code == 429 or (error.code == 403 and remaining == "0")
                if is_rate_limit:
                    retry_seconds: int | None = None
                    if retry_after is not None and retry_after.strip().isdigit():
                        retry_seconds = int(retry_after.strip())
                    if (
                        method == "GET"
                        and attempt < max_attempts
                        and retry_seconds is not None
                        and 0 <= retry_seconds <= 2
                    ):
                        time.sleep(retry_seconds)
                        continue
                    suffix = f"; retry after {retry_after}s" if retry_after else ""
                    raise GitHubIntegrationError(
                        f"GitHub API rate limit exceeded (HTTP {error.code}){suffix}"
                    ) from None
                if error.code in {401, 403}:
                    raise GitHubIntegrationError(
                        f"GitHub authorization failed (HTTP {error.code}); check token permissions"
                    ) from None
                raise GitHubIntegrationError(f"GitHub API request failed (HTTP {error.code})") from None
            except (urllib.error.URLError, TimeoutError):
                raise GitHubIntegrationError("GitHub API network or timeout error") from None

        try:
            return json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise GitHubIntegrationError(
                f"GitHub API returned malformed JSON response (HTTP {status_code})"
            ) from None


class PublicationGitClient(Protocol):
    """Protocol for isolated branch, commit, and push operations."""

    def prepare_workspace(
        self,
        source_workspace: Path,
        publication_root: Path,
        base_commit_sha: str,
    ) -> Path: ...

    def create_branch(
        self,
        workspace: Path,
        branch_name: str,
        base_branch: str,
        base_commit_sha: str,
    ) -> None: ...

    def apply_and_commit(
        self,
        workspace: Path,
        unified_diff: str,
        allowed_paths: tuple[str, ...],
        commit_message: str,
    ) -> str: ...

    def push_branch(
        self,
        workspace: Path,
        canonical_remote_url: str,
        branch_name: str,
        base_branch: str,
        token: str,
    ) -> None: ...

    def cleanup_workspace(self, workspace: Path, publication_root: Path) -> None: ...


class SubprocessPublicationGit:
    """Safe subprocess Git client; never modifies origin, never force-pushes, never puts tokens in URLs."""

    _safe_env = {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "GIT_CONFIG_COUNT": "0",
    }

    def prepare_workspace(
        self,
        source_workspace: Path,
        publication_root: Path,
        base_commit_sha: str,
    ) -> Path:
        if not source_workspace.exists() or not source_workspace.is_dir() or source_workspace.is_symlink():
            raise PublicationError("source workspace is invalid")
        publication_root.mkdir(parents=True, exist_ok=True)
        dest = Path(tempfile.mkdtemp(prefix="pub-", dir=publication_root)).resolve()
        env = self._build_env(publication_root, allow_protocols="file")
        try:
            self._run(
                [
                    "git",
                    "clone",
                    "--no-checkout",
                    "--no-hardlinks",
                    "--no-tags",
                    "--config",
                    "core.hooksPath=/dev/null",
                    source_workspace.resolve().as_uri(),
                    str(dest),
                ],
                env,
            )
            self._run(["git", "-C", str(dest), "checkout", "--detach", base_commit_sha], env)
            head = self._run(["git", "-C", str(dest), "rev-parse", "HEAD"], env).strip()
            if head != base_commit_sha:
                raise PublicationError("publication workspace commit mismatch")
        except Exception:
            self.cleanup_workspace(dest, publication_root)
            raise
        return dest

    def create_branch(
        self,
        workspace: Path,
        branch_name: str,
        base_branch: str,
        base_commit_sha: str,
    ) -> None:
        validate_branch_name(branch_name)
        validate_branch_name(base_branch)
        if branch_name == base_branch:
            raise PublicationError("refusing to create or target the base branch")
        env = self._build_env(workspace.parent, allow_protocols="")
        exists = subprocess.run(
            ["git", "-C", str(workspace), "show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"],
            capture_output=True,
            env=env,
            timeout=15,
        )
        if exists.returncode == 0:
            raise PublicationError("feature branch already exists locally")
        self._run(["git", "-C", str(workspace), "checkout", "-b", branch_name, base_commit_sha], env)

    def apply_and_commit(
        self,
        workspace: Path,
        unified_diff: str,
        allowed_paths: tuple[str, ...],
        commit_message: str,
    ) -> str:
        allowed_set = set(allowed_paths)
        norm_allowed = {normalize_patch_path(p) for p in allowed_set}
        validation = validate_patch(
            unified_diff,
            allowed_set,
            allowed_new_test_paths={p for p in norm_allowed if is_approved_new_test_path(p)},
            allowed_new_source_paths={p for p in norm_allowed if is_approved_new_source_path(p)},
        )
        if not validation.valid:
            raise PublicationError(f"patch validation failed before commit: {'; '.join(validation.errors)}")
        root = workspace.resolve()
        for rel_path in validation.changed_paths:
            if not self._is_safe_target_path(root, rel_path):
                raise PublicationError(f"symlink or path escape detected for {rel_path}")
        env = self._build_env(workspace.parent, allow_protocols="")
        env["GIT_AUTHOR_NAME"] = "RepoFixer"
        env["GIT_AUTHOR_EMAIL"] = "repofixer@users.noreply.github.com"
        env["GIT_COMMITTER_NAME"] = "RepoFixer"
        env["GIT_COMMITTER_EMAIL"] = "repofixer@users.noreply.github.com"

        apply_bytes = unified_diff.encode("utf-8")
        crlf_paths: tuple[str, ...] = ()
        try:
            self._run(
                ["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", "apply", "--check", "--whitespace=nowarn", "-"],
                env,
                stdin_bytes=apply_bytes,
            )
        except GitHubIntegrationError:
            from app.execution.patch_applier import GitPatchApplier

            adapted_bytes, crlf_paths = GitPatchApplier._adapt_line_endings_for_workspace(
                root,
                unified_diff,
            )
            rechecked = False
            if adapted_bytes is not None:
                try:
                    self._run(
                        ["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", "apply", "--check", "--whitespace=nowarn", "-"],
                        env,
                        stdin_bytes=adapted_bytes,
                    )
                    apply_bytes = adapted_bytes
                    rechecked = True
                except GitHubIntegrationError:
                    rechecked = False

            if not rechecked:
                realigned_bytes, realigned_crlf = GitPatchApplier._realign_hunk_headers_for_workspace(
                    root,
                    unified_diff,
                )
                if realigned_bytes is None:
                    raise
                self._run(
                    ["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", "apply", "--check", "--whitespace=nowarn", "-"],
                    env,
                    stdin_bytes=realigned_bytes,
                )
                apply_bytes = realigned_bytes
                crlf_paths = realigned_crlf

        self._run(
            ["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", "apply", "--whitespace=nowarn", "-"],
            env,
            stdin_bytes=apply_bytes,
        )
        if crlf_paths:
            self._run(
                [
                    "git",
                    "-C",
                    str(root),
                    "-c",
                    "core.hooksPath=/dev/null",
                    "-c",
                    "core.whitespace=cr-at-eol,-blank-at-eol",
                    "diff",
                    "--check",
                    "--",
                    *crlf_paths,
                ],
                env,
            )

        status_raw = self._run_bytes(
            ["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", "status", "--porcelain", "-uall", "-z"],
            env,
        )
        changed = self._parse_porcelain_z(status_raw)
        if not changed or any(path not in allowed_set for path in changed):
            raise PublicationError("unapproved file modifications detected in publication workspace")

        self._run(["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", "add", "--", *changed], env)
        self._run(["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", "commit", "-m", commit_message], env)
        return self._run(["git", "-C", str(root), "rev-parse", "HEAD"], env).strip()

    @staticmethod
    def _is_safe_target_path(workspace_root: Path, rel_path: str) -> bool:
        pure = PurePosixPath(rel_path)
        current = workspace_root
        for part in pure.parts:
            current = current / part
            if current.is_symlink():
                return False
            if current.exists():
                try:
                    current.resolve().relative_to(workspace_root)
                except ValueError:
                    return False
        return True

    @staticmethod
    def _parse_porcelain_z(raw: bytes) -> list[str]:
        entries = raw.split(b"\x00")
        paths: list[str] = []
        index = 0
        while index < len(entries):
            item = entries[index]
            if not item:
                index += 1
                continue
            decoded = item.decode("utf-8", errors="surrogateescape")
            if len(decoded) < 4:
                raise PublicationError("malformed git status output")
            status_code = decoded[:2]
            rel_path = decoded[3:]
            paths.append(rel_path)
            if "R" in status_code or "C" in status_code:
                index += 2
                continue
            index += 1
        return paths

    @staticmethod
    def _run_bytes(command: list[str], env: dict[str, str]) -> bytes:
        try:
            proc = subprocess.run(
                command,
                check=True,
                capture_output=True,
                timeout=60,
                env=env,
            )
        except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            raise GitHubIntegrationError(_format_git_subprocess_error(exc)) from None
        return proc.stdout

    def push_branch(
        self,
        workspace: Path,
        canonical_remote_url: str,
        branch_name: str,
        base_branch: str,
        token: str,
    ) -> None:
        validate_branch_name(branch_name)
        validate_branch_name(base_branch)
        if branch_name == base_branch:
            raise PublicationError("refusing to push directly to the base branch")
        if not token or not token.strip():
            raise GitHubIntegrationError("GitHub token is required for push")
        safe_url = validate_public_github_url(canonical_remote_url)

        askpass_fd, askpass_raw = tempfile.mkstemp(prefix="askpass-", dir=workspace.parent)
        askpass_path = Path(askpass_raw)
        try:
            with os.fdopen(askpass_fd, "w", encoding="utf-8") as handle:
                handle.write("#!/bin/sh\n")
                handle.write('case "$1" in\n')
                handle.write('  *Username*) printf "%s\\n" "x-access-token" ;;\n')
                handle.write('  *) printf "%s\\n" "$REPOFIXER_GIT_TOKEN" ;;\n')
                handle.write("esac\n")
            os.chmod(askpass_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)

            env = self._build_env(workspace.parent, allow_protocols="https")
            env["GIT_TERMINAL_PROMPT"] = "0"
            env["GIT_ASKPASS"] = str(askpass_path)
            env["REPOFIXER_GIT_TOKEN"] = token.strip()
            self._run(
                ["git", "-C", str(workspace), "push", safe_url, f"HEAD:refs/heads/{branch_name}"],
                env,
            )
        finally:
            if askpass_path.exists():
                askpass_path.unlink()

    def cleanup_workspace(self, workspace: Path, publication_root: Path) -> None:
        root = publication_root.resolve()
        candidate = workspace.absolute()
        try:
            rel = candidate.relative_to(root.absolute())
        except ValueError as error:
            raise PublicationError("refusing to clean publication workspace outside configured root") from error
        if len(rel.parts) != 1 or not rel.name.startswith("pub-"):
            raise PublicationError("refusing to clean unowned publication workspace")
        if candidate.exists():
            shutil.rmtree(candidate, ignore_errors=False)

    @classmethod
    def _build_env(cls, parent: Path, *, allow_protocols: str) -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", os.defpath),
            "HOME": "/var/empty",
            "TMPDIR": str(parent),
            "GIT_ALLOW_PROTOCOL": allow_protocols,
            **cls._safe_env,
        }

    @staticmethod
    def _run(
        command: list[str],
        env: dict[str, str],
        *,
        stdin_text: str | None = None,
        stdin_bytes: bytes | None = None,
    ) -> str:
        try:
            if stdin_bytes is not None:
                proc_b = subprocess.run(
                    command,
                    input=stdin_bytes,
                    check=True,
                    capture_output=True,
                    text=False,
                    timeout=60,
                    env=env,
                )
                return proc_b.stdout.decode("utf-8", errors="replace")
            proc = subprocess.run(
                command,
                input=stdin_text,
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
            )
        except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            raise GitHubIntegrationError(_format_git_subprocess_error(exc)) from None
        return proc.stdout
