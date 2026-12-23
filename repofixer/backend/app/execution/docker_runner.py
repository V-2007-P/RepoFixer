"""Hardened Docker test runner with strict isolation and no host fallback."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from app.core.config import validate_trusted_docker_image
from app.execution.command_selector import ALLOWED_TEST_COMMANDS, is_allowed_test_command
from app.execution.models import DockerExecutionConfig, TestCommandSelection, TestExecutionResult
from app.rag.embeddings import contains_suspected_secret

_ALLOWED_COMMAND_SET = frozenset(ALLOWED_TEST_COMMANDS.values())
_REDACT_PATTERNS = (
    re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*([:=])\s*(['\"])[^'\"]+\3"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\b(?:ghp|github_pat|glpat)_[0-9A-Za-z_-]{20,}\b", re.I),
)


def is_missing_docker_image_error(stderr: str) -> bool:
    """Return True when Docker CLI reports an image is missing locally under --pull=never."""
    lowered = (stderr or "").lower()
    return (
        "unable to find image" in lowered
        or "no such image" in lowered
        or "pull access denied" in lowered
    )


def format_missing_image_error(image: str) -> str:
    """Return an explicit actionable error when a pinned Docker image is absent locally."""
    return (
        f"Trusted Docker image '{image}' is not available locally (--pull=never is enforced). "
        "Pre-pull the pinned image explicitly before running RepoFixer."
    )


def sanitize_output(text: str, max_bytes: int) -> tuple[str, bool]:
    """Bound output size and redact suspected secret values."""
    redacted = text
    for pattern in _REDACT_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    if contains_suspected_secret(redacted):
        redacted = "[OUTPUT REDACTED: SUSPECTED SECRET]"
    encoded = redacted.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return redacted, False
    truncated = encoded[:max_bytes].decode("utf-8", errors="ignore") + "\n...[output truncated]"
    return truncated, True


class TestRunner(Protocol):
    """Protocol for running an allowlisted test command in an isolated container."""

    def run(
        self,
        workspace_path: Path,
        selection: TestCommandSelection,
        config: DockerExecutionConfig,
    ) -> TestExecutionResult:
        """Execute selection inside Docker and return a structured result."""


class DockerTestRunner:
    """Runs allowlisted Python test commands inside an isolated, non-root Docker container."""

    def build_docker_args(
        self,
        *,
        container_name: str,
        workspace_path: Path,
        selection: TestCommandSelection,
        config: DockerExecutionConfig,
    ) -> list[str]:
        if not selection.supported or not is_allowed_test_command(selection.command):
            raise ValueError("refusing to run unapproved or unsupported test command")
        validate_trusted_docker_image(config.image)

        if workspace_path.is_symlink():
            raise ValueError("workspace_path must not be a symlink")
        resolved_workspace = workspace_path.resolve()
        for blocked in (Path("/"), Path.home().resolve(), Path("/Volumes"), Path("/var/run"), Path("/private/var/run")):
            if resolved_workspace == blocked or (blocked != Path("/") and resolved_workspace.is_relative_to(blocked)):
                raise ValueError("workspace_path cannot reference sensitive host directories or external volumes")
        args = [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--name",
            container_name,
            "--network",
            config.network_mode,
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--user",
            config.user,
            "--cpus",
            str(config.cpus),
            "--memory",
            f"{config.memory_mb}m",
            "--memory-swap",
            f"{config.memory_mb}m",
            "--pids-limit",
            str(config.pids_limit),
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,size={config.tmpfs_size_mb}m",
            "--workdir",
            "/workspace",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONPYCACHEPREFIX=/tmp/pycache",
            "-e",
            "HOME=/tmp",
            "-e",
            "TMPDIR=/tmp",
            "-v",
            f"{resolved_workspace}:/workspace:rw",
        ]
        if config.read_only_root:
            args.append("--read-only")
        if config.trusted_wheelhouse_path is not None:
            wheelhouse = config.trusted_wheelhouse_path
            if wheelhouse.is_symlink() or not wheelhouse.is_dir():
                raise ValueError("trusted_wheelhouse_path must be a non-symlink directory")
            args.extend(["-v", f"{wheelhouse.resolve()}:/wheelhouse:ro"])
        pythonpath_entries: list[str] = []
        if config.provisioned_env_path is not None:
            deps_dir = config.provisioned_env_path
            if deps_dir.is_symlink() or not deps_dir.is_dir():
                raise ValueError("provisioned_env_path must be a non-symlink directory")
            resolved_deps = deps_dir.resolve()
            for blocked in (Path("/"), Path.home().resolve(), Path("/Volumes"), Path("/var/run"), Path("/private/var/run")):
                if resolved_deps == blocked or (blocked != Path("/") and resolved_deps.is_relative_to(blocked)):
                    raise ValueError("provisioned_env_path cannot reference sensitive host directories or external volumes")
            args.extend(["-v", f"{resolved_deps}:/opt/repofixer-deps:ro"])
            pythonpath_entries.append("/opt/repofixer-deps")
        if config.repo_metadata_path is not None:
            meta_dir = config.repo_metadata_path
            if meta_dir.is_symlink() or not meta_dir.is_dir():
                raise ValueError("repo_metadata_path must be a non-symlink directory")
            resolved_meta = meta_dir.resolve()
            for blocked in (Path("/"), Path.home().resolve(), Path("/Volumes"), Path("/var/run"), Path("/private/var/run")):
                if resolved_meta == blocked or (blocked != Path("/") and resolved_meta.is_relative_to(blocked)):
                    raise ValueError("repo_metadata_path cannot reference sensitive host directories or external volumes")
            args.extend(["-v", f"{resolved_meta}:/opt/repofixer-repo-meta:ro"])
            pythonpath_entries.append("/opt/repofixer-repo-meta")
        if config.include_src_pythonpath:
            pythonpath_entries.append("/workspace/src")
        if pythonpath_entries:
            args.extend(["-e", f"PYTHONPATH={':'.join(pythonpath_entries)}"])
        args.append(config.image)
        args.extend(selection.command)
        return args

    def run(
        self,
        workspace_path: Path,
        selection: TestCommandSelection,
        config: DockerExecutionConfig,
    ) -> TestExecutionResult:
        if not selection.supported or not is_allowed_test_command(selection.command):
            return TestExecutionResult(
                status="infrastructure_failure",
                stderr="command is not in the approved allowlist",
                duration_seconds=0.0,
                container_cleaned=True,
                failure_category="unsupported_repository",
            )

        if not self._is_docker_available():
            return TestExecutionResult(
                status="docker_unavailable",
                stderr="Docker daemon is unavailable; host execution fallback is forbidden",
                duration_seconds=0.0,
                container_cleaned=True,
                failure_category="docker_unavailable",
            )

        container_name = f"repofixer-exec-{uuid4().hex[:12]}"
        cmd = self.build_docker_args(
            container_name=container_name,
            workspace_path=workspace_path,
            selection=selection,
            config=config,
        )

        started = time.monotonic()
        cleaned = False
        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=config.timeout_seconds,
                env=self._minimal_host_env(),
            )
            duration = round(time.monotonic() - started, 4)
            stdout, out_trunc = sanitize_output(completed.stdout or "", config.max_output_bytes)
            stderr, err_trunc = sanitize_output(completed.stderr or "", config.max_output_bytes)
            truncated = out_trunc or err_trunc

            if completed.returncode == 0:
                return TestExecutionResult(
                    status="passed",
                    exit_code=0,
                    stdout=stdout,
                    stderr=stderr,
                    truncated=truncated,
                    duration_seconds=duration,
                    container_cleaned=True,
                    failure_category="none",
                )
            if completed.returncode == 137:
                return TestExecutionResult(
                    status="resource_limit_exceeded",
                    exit_code=137,
                    stdout=stdout,
                    stderr=stderr,
                    truncated=truncated,
                    duration_seconds=duration,
                    container_cleaned=True,
                    failure_category="resource_limit_exceeded",
                )
            if completed.returncode in {125, 126, 127}:
                err_msg = (
                    format_missing_image_error(config.image)
                    if is_missing_docker_image_error(stderr)
                    else stderr
                )
                return TestExecutionResult(
                    status="infrastructure_failure",
                    exit_code=completed.returncode,
                    stdout=stdout,
                    stderr=err_msg,
                    truncated=truncated,
                    duration_seconds=duration,
                    container_cleaned=True,
                    failure_category="infrastructure_failure",
                )
            return TestExecutionResult(
                status="failed",
                exit_code=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                truncated=truncated,
                duration_seconds=duration,
                container_cleaned=True,
                failure_category="test_failure",
            )
        except subprocess.TimeoutExpired as error:
            duration = round(time.monotonic() - started, 4)
            cleaned = self._force_remove_container(container_name)
            raw_out = error.stdout.decode("utf-8", errors="replace") if isinstance(error.stdout, bytes) else (error.stdout or "")
            raw_err = error.stderr.decode("utf-8", errors="replace") if isinstance(error.stderr, bytes) else (error.stderr or "")
            stdout, out_trunc = sanitize_output(raw_out, config.max_output_bytes)
            stderr, err_trunc = sanitize_output(raw_err, config.max_output_bytes)
            return TestExecutionResult(
                status="timeout",
                exit_code=None,
                stdout=stdout,
                stderr=stderr or "container execution timed out",
                truncated=out_trunc or err_trunc,
                duration_seconds=duration,
                container_cleaned=cleaned,
                failure_category="timeout",
            )
        except OSError:
            duration = round(time.monotonic() - started, 4)
            return TestExecutionResult(
                status="docker_unavailable",
                stderr="Docker execution failed to start",
                duration_seconds=duration,
                container_cleaned=True,
                failure_category="docker_unavailable",
            )
        finally:
            if not cleaned:
                self._force_remove_container(container_name)

    def _is_docker_available(self) -> bool:
        try:
            proc = subprocess.run(
                ["docker", "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=10,
                env=self._minimal_host_env(),
            )
            return proc.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def _force_remove_container(self, container_name: str) -> bool:
        try:
            proc = subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=15,
                env=self._minimal_host_env(),
            )
            return proc.returncode == 0 or "No such container" in (proc.stderr or "")
        except (OSError, subprocess.TimeoutExpired):
            return False

    @staticmethod
    def _minimal_host_env() -> dict[str, str]:
        env = {"PATH": os.environ.get("PATH", os.defpath)}
        for key in ("HOME", "DOCKER_HOST", "DOCKER_CONTEXT"):
            value = os.environ.get(key)
            if value:
                env[key] = value
        return env
