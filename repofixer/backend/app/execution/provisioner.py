"""Isolated Docker-based Python dependency provisioning and internal APFS environment cache."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import DependencyProvisioningSettings, validate_trusted_docker_image
from app.execution.dependencies import ManifestDiagnostic, ParsedDependencyManifest, canonicalize_requirements
from app.execution.docker_runner import (
    format_missing_image_error,
    is_missing_docker_image_error,
    sanitize_output,
)

ProvisioningStatus = Literal[
    "provisioned",
    "cache_hit",
    "dependency_unavailable",
    "dependency_conflict",
    "invalid_manifest",
    "provisioning_timeout",
    "provisioning_failed",
    "unsupported_dependency",
]

ProvisioningErrorCode = Literal[
    "none",
    "network_provisioning_disabled",
    "invalid_manifest",
    "dependency_conflict",
    "unsupported_dependency",
    "dependency_unavailable",
    "no_compatible_wheel",
    "provisioning_timeout",
    "provisioning_failed",
    "wheel_hash_mismatch",
    "wheel_metadata_invalid",
    "wheel_incompatible",
    "wheel_archive_unsafe",
    "wheel_size_limit_exceeded",
    "wheel_verification_failed",
    "offline_install_failed",
]

_ALLOWED_INDEX_HOSTS = frozenset({"pypi.org"})
_PROBE_SCRIPT = (
    "import json, os, pip, platform, sys; "
    "print(json.dumps({"
    "'python_abi': f'cp{sys.version_info.major}{sys.version_info.minor}-cp{sys.version_info.major}{sys.version_info.minor}', "
    "'pip_version': pip.__version__, "
    "'cpu_arch': platform.machine(), "
    "'sys_platform': sys.platform, "
    "'os_name': os.name, "
    "'python_version': f'{sys.version_info.major}.{sys.version_info.minor}'"
    "}))"
)


class BuilderEnvironmentProfile(BaseModel):
    """Probed runtime identity of a pinned Docker builder image."""

    model_config = ConfigDict(frozen=True)

    python_abi: str
    pip_version: str
    cpu_arch: str
    sys_platform: str = "linux"
    os_name: str = "posix"
    python_version: str = "3.12"


class ProvisioningCacheMetadata(BaseModel):
    """Multi-factor cache metadata stored alongside each provisioned site-packages directory."""

    model_config = ConfigDict(frozen=True)

    cache_key: str
    builder_image_digest: str
    python_abi: str
    cpu_arch: str
    os_platform: str
    pip_version: str
    provisioning_mode: Literal["offline_wheelhouse", "network_binary_only"]
    package_source_identity: str
    normalized_specs: tuple[str, ...]
    lockfile_hashes: dict[str, str] = Field(default_factory=dict)
    total_bytes: int = Field(ge=0)
    created_at: datetime
    last_used_at: datetime


class ProvisioningResult(BaseModel):
    """Structured result of preparing an isolated Python dependency environment."""

    model_config = ConfigDict(frozen=True)

    status: ProvisioningStatus
    error_code: ProvisioningErrorCode = "none"
    cache_key: str | None = None
    site_packages_path: Path | None = None
    requirements_used: tuple[str, ...] = ()
    diagnostics: tuple[ManifestDiagnostic, ...] = ()
    message: str | None = None
    duration_seconds: float = 0.0


class ProvisioningRunner(Protocol):
    """Boundary for probing builder images and executing isolated dependency installation."""

    def probe_environment(self, settings: DependencyProvisioningSettings) -> BuilderEnvironmentProfile:
        """Probe Python ABI, pip version, and CPU architecture inside the pinned builder image."""

    def run(
        self,
        *,
        manifest_dir: Path,
        staging_deps_dir: Path,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        """Run pip install in container; returns (exit_code, stdout, stderr, timed_out)."""


def _validate_safe_host_dir(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.exists() or not path.is_dir():
        raise ValueError(f"{label} must be an existing non-symlink directory")
    resolved = path.resolve()
    for blocked in (Path("/"), Path.home().resolve(), Path("/Volumes"), Path("/var/run"), Path("/private/var/run")):
        if resolved == blocked or (blocked != Path("/") and resolved.is_relative_to(blocked)):
            raise ValueError(f"{label} cannot reference sensitive host directories or external volumes")
    return resolved


def _validate_allowed_index_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "https" or parsed.hostname not in _ALLOWED_INDEX_HOSTS:
        raise ValueError("allowed_index_url must use https://pypi.org")
    return url.strip()


def compute_wheelhouse_identity(wheelhouse_path: Path) -> str:
    """Compute a deterministic identity hash from wheelhouse filenames and SHA-256 contents."""
    safe_dir = _validate_safe_host_dir(wheelhouse_path, "trusted_wheelhouse_path")
    entries: list[tuple[str, str]] = []
    for item in sorted(safe_dir.iterdir(), key=lambda p: p.name):
        if item.is_symlink() or not item.is_file():
            continue
        if item.suffix.lower() not in {".whl", ".tar.gz", ".zip"}:
            continue
        digest = hashlib.sha256(item.read_bytes()).hexdigest()
        entries.append((item.name, digest))
    canonical = json.dumps(entries, separators=(",", ":"))
    return f"wheelhouse:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


class DockerProvisioningRunner:
    """Runs builder probes and pip --only-binary=:all: inside hardened non-root containers."""

    def build_probe_args(
        self,
        *,
        container_name: str,
        settings: DependencyProvisioningSettings,
    ) -> list[str]:
        validate_trusted_docker_image(settings.builder_image)
        return [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--user",
            "65534:65534",
            "--cpus",
            "0.5",
            "--memory",
            "256m",
            "--memory-swap",
            "256m",
            "--pids-limit",
            "32",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=16m",
            "-e",
            "HOME=/tmp",
            "-e",
            "TMPDIR=/tmp",
            settings.builder_image,
            "python3",
            "-c",
            _PROBE_SCRIPT,
        ]

    def probe_environment(self, settings: DependencyProvisioningSettings) -> BuilderEnvironmentProfile:
        container_name = f"repofixer-probe-{uuid4().hex[:12]}"
        cmd = self.build_probe_args(container_name=container_name, settings=settings)
        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/local/bin")},
            )
        except subprocess.TimeoutExpired:
            self._force_remove_container(container_name)
            raise RuntimeError("builder image probe timed out") from None
        except OSError as error:
            raise RuntimeError(f"builder image probe failed to start: {error}") from None

        if completed.returncode != 0:
            err_msg, _ = sanitize_output(completed.stderr or completed.stdout or "", 512)
            if is_missing_docker_image_error(err_msg):
                raise RuntimeError(format_missing_image_error(settings.builder_image))
            raise RuntimeError(f"builder image probe failed (exit {completed.returncode}): {err_msg}")

        try:
            return BuilderEnvironmentProfile.model_validate_json((completed.stdout or "").strip())
        except Exception as error:
            raise RuntimeError(f"builder image probe returned invalid metadata: {error}") from None

    def build_provisioning_args(
        self,
        *,
        container_name: str,
        manifest_dir: Path,
        staging_deps_dir: Path,
        settings: DependencyProvisioningSettings,
    ) -> list[str]:
        validate_trusted_docker_image(settings.builder_image)
        safe_manifest = _validate_safe_host_dir(manifest_dir, "manifest_dir")
        safe_deps = _validate_safe_host_dir(staging_deps_dir, "staging_deps_dir")

        if settings.allow_network_provisioning:
            network_mode = "bridge"
            index_url = _validate_allowed_index_url(settings.allowed_index_url)
            pip_args = [
                "python3",
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "--no-compile",
                "--only-binary=:all:",
                "--index-url",
                index_url,
                "--target",
                "/deps",
                "-r",
                "/manifests/resolved-requirements.txt",
            ]
        else:
            if settings.trusted_wheelhouse_path is None:
                raise ValueError("offline provisioning requires trusted_wheelhouse_path")
            safe_wheelhouse = _validate_safe_host_dir(settings.trusted_wheelhouse_path, "trusted_wheelhouse_path")
            network_mode = "none"
            pip_args = [
                "python3",
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "--no-compile",
                "--only-binary=:all:",
                "--no-index",
                "--find-links=/wheelhouse",
                "--target",
                "/deps",
                "-r",
                "/manifests/resolved-requirements.txt",
            ]

        args = [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--name",
            container_name,
            "--network",
            network_mode,
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--user",
            "65534:65534",
            "--cpus",
            str(settings.cpus),
            "--memory",
            f"{settings.memory_mb}m",
            "--memory-swap",
            f"{settings.memory_mb}m",
            "--pids-limit",
            str(settings.pids_limit),
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,size={settings.tmpfs_size_mb}m",
            "-e",
            "HOME=/tmp",
            "-e",
            "TMPDIR=/tmp",
            "-e",
            "PIP_NO_CACHE_DIR=1",
            "-e",
            "PIP_DISABLE_PIP_VERSION_CHECK=1",
            "-v",
            f"{safe_manifest}:/manifests:ro",
            "-v",
            f"{safe_deps}:/deps:rw",
        ]
        if not settings.allow_network_provisioning:
            args.extend(["-v", f"{safe_wheelhouse}:/wheelhouse:ro"])
        args.append(settings.builder_image)
        args.extend(pip_args)
        return args

    def run(
        self,
        *,
        manifest_dir: Path,
        staging_deps_dir: Path,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        container_name = f"repofixer-prov-{uuid4().hex[:12]}"
        cmd = self.build_provisioning_args(
            container_name=container_name,
            manifest_dir=manifest_dir,
            staging_deps_dir=staging_deps_dir,
            settings=settings,
        )
        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=settings.timeout_seconds,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/local/bin")},
            )
            stdout, _ = sanitize_output(completed.stdout or "", 65_536)
            stderr, _ = sanitize_output(completed.stderr or "", 65_536)
            return completed.returncode, stdout, stderr, False
        except subprocess.TimeoutExpired as error:
            self._force_remove_container(container_name)
            raw_out = error.stdout.decode("utf-8", errors="replace") if isinstance(error.stdout, bytes) else (error.stdout or "")
            raw_err = error.stderr.decode("utf-8", errors="replace") if isinstance(error.stderr, bytes) else (error.stderr or "")
            stdout, _ = sanitize_output(raw_out, 65_536)
            stderr, _ = sanitize_output(raw_err, 65_536)
            return 124, stdout, stderr or "dependency provisioning timed out", True
        except OSError as error:
            return 125, "", str(error) or "docker provisioning failed to start", False

    @staticmethod
    def _force_remove_container(container_name: str) -> None:
        try:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                timeout=15,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/local/bin")},
            )
        except Exception:
            pass


class PythonEnvironmentProvisioner:
    """Manages multi-factor cached, atomic, lease-protected Python dependency provisioning."""

    def __init__(
        self,
        *,
        settings: DependencyProvisioningSettings | None = None,
        runner: ProvisioningRunner | None = None,
    ) -> None:
        self._settings = settings or DependencyProvisioningSettings()
        self._runner: ProvisioningRunner = runner or DockerProvisioningRunner()
        self._locks_guard = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._cache_state_lock = threading.Lock()
        self._active_leases: dict[str, int] = {}
        self._probe_lock = threading.Lock()
        self._probed_by_digest: dict[str, BuilderEnvironmentProfile] = {}

    def _get_key_lock(self, cache_key: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._key_locks.get(cache_key)
            if lock is None:
                lock = threading.Lock()
                self._key_locks[cache_key] = lock
            return lock

    def acquire_lease(self, cache_key: str) -> None:
        """Pin cache_key so concurrent eviction cannot delete it while in use."""
        with self._cache_state_lock:
            self._active_leases[cache_key] = self._active_leases.get(cache_key, 0) + 1

    def release_lease(self, cache_key: str) -> None:
        """Release an active-use lease on cache_key."""
        with self._cache_state_lock:
            count = self._active_leases.get(cache_key, 0)
            if count <= 1:
                self._active_leases.pop(cache_key, None)
            else:
                self._active_leases[cache_key] = count - 1

    @contextmanager
    def lease(self, cache_key: str | None) -> Iterator[None]:
        """Context manager holding an active-use lease on cache_key until exit."""
        if not cache_key:
            yield
            return
        self.acquire_lease(cache_key)
        try:
            yield
        finally:
            self.release_lease(cache_key)

    def active_lease_count(self, cache_key: str) -> int:
        with self._cache_state_lock:
            return self._active_leases.get(cache_key, 0)

    def _get_builder_profile(self) -> BuilderEnvironmentProfile:
        digest = self._settings.builder_image
        with self._probe_lock:
            cached = self._probed_by_digest.get(digest)
            if cached is not None:
                return cached
            probed = self._runner.probe_environment(self._settings)
            self._probed_by_digest[digest] = probed
            return probed

    def _provisioning_mode(self) -> Literal["offline_wheelhouse", "network_binary_only"]:
        return "network_binary_only" if self._settings.allow_network_provisioning else "offline_wheelhouse"

    def _package_source_identity(self) -> str:
        if self._settings.allow_network_provisioning:
            return _validate_allowed_index_url(self._settings.allowed_index_url)
        if self._settings.trusted_wheelhouse_path is None:
            return "none"
        return compute_wheelhouse_identity(self._settings.trusted_wheelhouse_path)

    def compute_cache_key(
        self,
        requirements: tuple[str, ...],
        lockfile_hashes: dict[str, str],
        *,
        builder_profile: BuilderEnvironmentProfile | None = None,
        source_identity: str | None = None,
    ) -> str:
        profile = builder_profile or self._get_builder_profile()
        src_id = source_identity if source_identity is not None else self._package_source_identity()
        canonical = canonicalize_requirements(requirements)
        payload = {
            "builder_image_digest": self._settings.builder_image,
            "python_abi": profile.python_abi,
            "cpu_arch": profile.cpu_arch,
            "os_platform": f"{profile.sys_platform}-{profile.os_name}",
            "pip_version": profile.pip_version,
            "provisioning_mode": self._provisioning_mode(),
            "package_source_identity": src_id,
            "normalized_specs": list(canonical),
            "lockfile_hashes": dict(sorted(lockfile_hashes.items())),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def provision(
        self,
        parsed: ParsedDependencyManifest,
        *,
        extra_requirements: tuple[str, ...] = (),
        pin_lease: bool = False,
    ) -> ProvisioningResult:
        started = time.monotonic()

        if parsed.conflicts:
            return ProvisioningResult(
                status="dependency_conflict",
                error_code="dependency_conflict",
                diagnostics=parsed.conflicts,
                message=parsed.conflicts[0].message,
            )
        if parsed.unsupported_diagnostics:
            is_malformed = any(d.code == "malformed_manifest" for d in parsed.unsupported_diagnostics)
            return ProvisioningResult(
                status="invalid_manifest" if is_malformed else "unsupported_dependency",
                error_code="invalid_manifest" if is_malformed else "unsupported_dependency",
                diagnostics=parsed.unsupported_diagnostics,
                message=parsed.unsupported_diagnostics[0].message,
            )
        if not parsed.is_provisionable:
            return ProvisioningResult(
                status="invalid_manifest",
                error_code="invalid_manifest",
                message="Dependency manifest is invalid or not provisionable.",
            )

        merged_reqs = canonicalize_requirements(
            tuple([*parsed.resolved_requirements, *(r.strip() for r in extra_requirements if r.strip())])
        )
        if not merged_reqs:
            return ProvisioningResult(
                status="cache_hit",
                error_code="none",
                requirements_used=(),
                message="No external dependencies required.",
            )

        if not self._settings.allow_network_provisioning and self._settings.trusted_wheelhouse_path is None:
            return ProvisioningResult(
                status="dependency_unavailable",
                error_code="network_provisioning_disabled",
                requirements_used=merged_reqs,
                message=(
                    "External dependencies declared, but offline wheelhouse is not configured and "
                    "network provisioning is disabled."
                ),
            )

        try:
            builder_profile = self._get_builder_profile()
            source_identity = self._package_source_identity()
        except Exception as error:
            return ProvisioningResult(
                status="provisioning_failed",
                error_code="provisioning_failed",
                requirements_used=merged_reqs,
                message=f"Builder environment probe failed: {error}",
                duration_seconds=round(time.monotonic() - started, 4),
            )

        cache_key = self.compute_cache_key(
            merged_reqs,
            parsed.lockfile_hashes,
            builder_profile=builder_profile,
            source_identity=source_identity,
        )
        cache_root = self._settings.cache_root
        cache_root.mkdir(parents=True, exist_ok=True)
        entry_dir = cache_root / cache_key

        hit = self._try_cache_hit(
            entry_dir,
            cache_key,
            merged_reqs,
            parsed.lockfile_hashes,
            builder_profile=builder_profile,
            source_identity=source_identity,
            pin_lease=pin_lease,
        )
        if hit is not None:
            return hit

        with self._get_key_lock(cache_key):
            hit = self._try_cache_hit(
                entry_dir,
                cache_key,
                merged_reqs,
                parsed.lockfile_hashes,
                builder_profile=builder_profile,
                source_identity=source_identity,
                pin_lease=pin_lease,
            )
            if hit is not None:
                return hit

            manifest_dir = Path(tempfile.mkdtemp(prefix=f".manifest-{cache_key}-", dir=cache_root))
            staging_dir = Path(tempfile.mkdtemp(prefix=f".tmp-{cache_key}-", dir=cache_root))
            staging_site = staging_dir / "site-packages"
            staging_site.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(staging_dir, 0o755)
                os.chmod(staging_site, 0o755)
                req_file = manifest_dir / "resolved-requirements.txt"
                req_file.write_text("\n".join(merged_reqs) + "\n", encoding="utf-8")

                rc, stdout, stderr, timed_out = self._runner.run(
                    manifest_dir=manifest_dir,
                    staging_deps_dir=staging_site,
                    settings=self._settings,
                )
                duration = round(time.monotonic() - started, 4)

                if timed_out:
                    return ProvisioningResult(
                        status="provisioning_timeout",
                        error_code="provisioning_timeout",
                        cache_key=cache_key,
                        requirements_used=merged_reqs,
                        message=stderr or "Dependency provisioning timed out.",
                        duration_seconds=duration,
                    )

                if rc != 0:
                    combined = f"{stderr}\n{stdout}".lower()
                    if "no matching distribution" in combined or "could not find a version" in combined:
                        status_out: ProvisioningStatus = "dependency_unavailable"
                        err_out: ProvisioningErrorCode = "dependency_unavailable"
                    else:
                        status_out = "provisioning_failed"
                        err_out = "provisioning_failed"
                    return ProvisioningResult(
                        status=status_out,
                        error_code=err_out,
                        cache_key=cache_key,
                        requirements_used=merged_reqs,
                        message=(stderr or stdout or f"pip exited with code {rc}")[:500],
                        duration_seconds=duration,
                    )

                now = datetime.now(timezone.utc)
                total_bytes = _dir_size_bytes(staging_site)
                meta = ProvisioningCacheMetadata(
                    cache_key=cache_key,
                    builder_image_digest=self._settings.builder_image,
                    python_abi=builder_profile.python_abi,
                    cpu_arch=builder_profile.cpu_arch,
                    os_platform=f"{builder_profile.sys_platform}-{builder_profile.os_name}",
                    pip_version=builder_profile.pip_version,
                    provisioning_mode=self._provisioning_mode(),
                    package_source_identity=source_identity,
                    normalized_specs=tuple(sorted(merged_reqs)),
                    lockfile_hashes=parsed.lockfile_hashes,
                    total_bytes=total_bytes,
                    created_at=now,
                    last_used_at=now,
                )
                (staging_dir / "metadata.json").write_text(meta.model_dump_json(), encoding="utf-8")

                with self._cache_state_lock:
                    if entry_dir.exists():
                        shutil.rmtree(entry_dir, ignore_errors=True)
                    os.replace(staging_dir, entry_dir)
                    if pin_lease:
                        self._active_leases[cache_key] = self._active_leases.get(cache_key, 0) + 1
                    self._evict_if_needed_locked(cache_root, exclude_key=cache_key)

                return ProvisioningResult(
                    status="provisioned",
                    cache_key=cache_key,
                    site_packages_path=entry_dir / "site-packages",
                    requirements_used=merged_reqs,
                    duration_seconds=duration,
                )
            finally:
                shutil.rmtree(manifest_dir, ignore_errors=True)
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)

    def _try_cache_hit(
        self,
        entry_dir: Path,
        cache_key: str,
        requirements: tuple[str, ...],
        lockfile_hashes: dict[str, str],
        *,
        builder_profile: BuilderEnvironmentProfile,
        source_identity: str,
        pin_lease: bool,
    ) -> ProvisioningResult | None:
        with self._cache_state_lock:
            if not entry_dir.exists() or entry_dir.is_symlink() or not entry_dir.is_dir():
                return None
            meta_path = entry_dir / "metadata.json"
            site_dir = entry_dir / "site-packages"
            if (
                not meta_path.exists()
                or meta_path.is_symlink()
                or not site_dir.exists()
                or site_dir.is_symlink()
                or not site_dir.is_dir()
            ):
                if self._active_leases.get(cache_key, 0) == 0:
                    shutil.rmtree(entry_dir, ignore_errors=True)
                return None
            try:
                meta = ProvisioningCacheMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
            except Exception:
                if self._active_leases.get(cache_key, 0) == 0:
                    shutil.rmtree(entry_dir, ignore_errors=True)
                return None

            expected_os = f"{builder_profile.sys_platform}-{builder_profile.os_name}"
            if (
                meta.cache_key != cache_key
                or meta.builder_image_digest != self._settings.builder_image
                or meta.python_abi != builder_profile.python_abi
                or meta.cpu_arch != builder_profile.cpu_arch
                or meta.os_platform != expected_os
                or meta.pip_version != builder_profile.pip_version
                or meta.provisioning_mode != self._provisioning_mode()
                or meta.package_source_identity != source_identity
                or meta.normalized_specs != tuple(sorted(requirements))
                or meta.lockfile_hashes != lockfile_hashes
                or _has_escaping_symlink(site_dir, entry_dir)
            ):
                if self._active_leases.get(cache_key, 0) == 0:
                    shutil.rmtree(entry_dir, ignore_errors=True)
                return None

            updated = meta.model_copy(update={"last_used_at": datetime.now(timezone.utc)})
            _atomic_write_text(meta_path, updated.model_dump_json())
            if pin_lease:
                self._active_leases[cache_key] = self._active_leases.get(cache_key, 0) + 1
            return ProvisioningResult(
                status="cache_hit",
                cache_key=cache_key,
                site_packages_path=site_dir,
                requirements_used=requirements,
            )

    def _evict_if_needed_locked(self, cache_root: Path, *, exclude_key: str) -> None:
        entries: list[tuple[datetime, int, Path]] = []
        total_bytes = 0
        for child in cache_root.iterdir():
            if child.name.startswith(".") or not child.is_dir() or child.is_symlink():
                continue
            meta_path = child / "metadata.json"
            try:
                meta = ProvisioningCacheMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
                size = meta.total_bytes
                last_used = meta.last_used_at
            except Exception:
                if self._active_leases.get(child.name, 0) == 0:
                    shutil.rmtree(child, ignore_errors=True)
                continue
            total_bytes += size
            entries.append((last_used, size, child))

        entries.sort(key=lambda item: item[0])  # oldest first
        count = len(entries)
        for _, size, child in entries:
            if count <= self._settings.max_cache_entries and total_bytes <= self._settings.max_cache_bytes:
                break
            if child.name == exclude_key or self._active_leases.get(child.name, 0) > 0:
                continue
            shutil.rmtree(child, ignore_errors=True)
            total_bytes -= size
            count -= 1


def _has_escaping_symlink(site_dir: Path, entry_dir: Path) -> bool:
    entry_resolved = entry_dir.resolve()
    for root, dirs, files in os.walk(site_dir, followlinks=False):
        root_path = Path(root)
        for name in dirs + files:
            candidate = root_path / name
            if candidate.is_symlink():
                try:
                    target = candidate.resolve()
                    target.relative_to(entry_resolved)
                except (OSError, ValueError):
                    return True
    return False


def _atomic_write_text(path: Path, content: str) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path, followlinks=False):
        for fn in files:
            p = Path(root) / fn
            try:
                if not p.is_symlink():
                    total += p.lstat().st_size
            except OSError:
                pass
    return total
