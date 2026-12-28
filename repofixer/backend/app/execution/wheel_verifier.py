"""M3: Independent wheel verification, hash-pinned requirements, and verified offline installation."""

from __future__ import annotations

import email.parser
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import DependencyProvisioningSettings, validate_trusted_docker_image
from app.execution.dependencies import (
    TargetPlatformProfile,
    evaluate_pep508_marker,
    normalize_package_name,
)
from app.execution.docker_runner import (
    format_missing_image_error,
    is_missing_docker_image_error,
    sanitize_output,
)
from app.execution.provisioner import (
    BuilderEnvironmentProfile,
    DockerProvisioningRunner,
    ProvisioningCacheMetadata,
    ProvisioningErrorCode,
    ProvisioningResult,
    _atomic_write_text,
    _dir_size_bytes,
    _has_escaping_symlink,
    _validate_safe_host_dir,
)

VERIFICATION_POLICY_VERSION = "m3-wheel-verifier-v1"
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9_.-]*)")


class WheelVerificationPolicy(BaseModel):
    """Configurable security and compatibility policy for independent wheel verification."""

    model_config = ConfigDict(frozen=True)

    policy_version: str = VERIFICATION_POLICY_VERSION
    max_wheel_bytes: int = Field(default=50_000_000, ge=1024)
    max_total_bytes: int = Field(default=200_000_000, ge=1024)
    max_expanded_bytes: int = Field(default=300_000_000, ge=1024)
    max_archive_entries: int = Field(default=10_000, ge=1)
    allow_pth_files: bool = False

    def policy_digest(self) -> str:
        canonical = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


class VerifiedWheelArtifact(BaseModel):
    """Deterministic verified metadata record for one wheel archive."""

    model_config = ConfigDict(frozen=True)

    package_name: str
    version: str
    filename: str
    sha256: str
    python_tags: tuple[str, ...]
    abi_tags: tuple[str, ...]
    platform_tags: tuple[str, ...]
    size_bytes: int = Field(ge=0)
    expanded_bytes: int = Field(ge=0)
    entry_count: int = Field(ge=0)
    requires_dist: tuple[str, ...] = ()
    verified: bool = True


class WheelVerificationResult(BaseModel):
    """Outcome of independent wheel verification and hash-pinned manifest generation."""

    model_config = ConfigDict(frozen=True)

    status: Literal["verified", "failed"]
    error_code: ProvisioningErrorCode = "none"
    artifacts: tuple[VerifiedWheelArtifact, ...] = ()
    pinned_requirements: tuple[str, ...] = ()
    policy_digest: str
    message: str | None = None


def _parse_wheel_filename(filename: str) -> tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None:
    if not filename.endswith(".whl"):
        return None
    stem = filename[:-4]
    parts = stem.split("-")
    if len(parts) == 5:
        dist, ver, py_tag, abi_tag, plat_tag = parts
    elif len(parts) == 6:
        dist, ver, _build, py_tag, abi_tag, plat_tag = parts
    else:
        return None
    if not dist or not ver or not py_tag or not abi_tag or not plat_tag:
        return None
    return (
        normalize_package_name(dist),
        ver,
        tuple(py_tag.split(".")),
        tuple(abi_tag.split(".")),
        tuple(plat_tag.split(".")),
    )


def _is_tag_compatible(
    py_tags: tuple[str, ...],
    abi_tags: tuple[str, ...],
    plat_tags: tuple[str, ...],
    profile: BuilderEnvironmentProfile,
) -> bool:
    major_minor = profile.python_version.replace(".", "")  # e.g. "312"
    major = major_minor[:1]
    allowed_py = {f"py{major}", f"py{major_minor}", f"cp{major_minor}", "py2.py3"}
    if not any(tag in allowed_py for tag in py_tags):
        return False

    container_cp_abi = profile.python_abi.split("-", 1)[0]  # e.g. "cp312"
    allowed_abi = {"none", "abi3", container_cp_abi}
    if not any(tag in allowed_abi for tag in abi_tags):
        return False

    arch = profile.cpu_arch.lower()
    os_prefix = "linux" if profile.sys_platform.startswith("linux") else profile.sys_platform.lower()
    if "any" in plat_tags:
        return True
    for ptag in plat_tags:
        low = ptag.lower()
        if os_prefix == "linux":
            if arch in {"x86_64", "amd64"} and ("x86_64" in low) and ("linux" in low or "manylinux" in low or "musllinux" in low):
                return True
            if arch in {"aarch64", "arm64"} and ("aarch64" in low or "arm64" in low) and ("linux" in low or "manylinux" in low or "musllinux" in low):
                return True
        elif os_prefix in low and arch in low:
            return True
    return False


def _is_unsafe_zip_entry(info: zipfile.ZipInfo) -> str | None:
    name = info.filename
    if not name or "\\" in name or "\x00" in name:
        return f"unsafe archive path '{name}'"
    if name.startswith("/") or (len(name) >= 2 and name[1] == ":" and name[0].isalpha()):
        return f"absolute archive path '{name}'"
    parts = [p for p in name.split("/") if p]
    if ".." in parts:
        return f"path traversal in archive entry '{name}'"
    mode = (info.external_attr >> 16) & 0o170000
    if mode == stat.S_IFLNK:
        return f"symlink entry forbidden in wheel archive: '{name}'"
    return None


def _to_target_platform(profile: BuilderEnvironmentProfile) -> TargetPlatformProfile:
    return TargetPlatformProfile(
        python_version=profile.python_version,
        python_full_version=f"{profile.python_version}.0",
        sys_platform=profile.sys_platform,
        os_name=profile.os_name,
        platform_system="Linux" if profile.sys_platform.startswith("linux") else profile.sys_platform,
        platform_machine=profile.cpu_arch,
    )


def _normalize_sha256_values(raw: str | tuple[str, ...] | set[str] | list[str]) -> tuple[str, ...]:
    items = (raw,) if isinstance(raw, str) else tuple(raw)
    out: list[str] = []
    for item in items:
        text = str(item).strip().lower()
        if text.startswith("sha256:"):
            text = text[len("sha256:") :].strip()
        if re.fullmatch(r"[0-9a-f]{64}", text):
            out.append(text)
    return tuple(dict.fromkeys(out))


class IndependentWheelVerifier:
    """Independently verifies downloaded wheels before offline installation."""

    def __init__(self, policy: WheelVerificationPolicy | None = None) -> None:
        self._policy = policy or WheelVerificationPolicy()

    @property
    def policy(self) -> WheelVerificationPolicy:
        return self._policy

    def verify(
        self,
        wheel_paths: tuple[Path, ...],
        *,
        target_profile: BuilderEnvironmentProfile,
        required_packages: tuple[str, ...] = (),
        expected_hashes: dict[str, str] | None = None,
        expected_package_hashes: dict[str, tuple[str, ...] | set[str] | list[str] | str] | None = None,
    ) -> WheelVerificationResult:
        policy_digest = self._policy.policy_digest()
        if not wheel_paths:
            return WheelVerificationResult(
                status="failed",
                error_code="wheel_verification_failed",
                policy_digest=policy_digest,
                message="No wheel artifacts provided for verification.",
            )

        normalized_pkg_hashes: dict[str, set[str]] = {}
        if expected_package_hashes:
            for pkg_key, raw_vals in expected_package_hashes.items():
                digests = _normalize_sha256_values(raw_vals)
                if digests:
                    norm_key = normalize_package_name(pkg_key)
                    normalized_pkg_hashes.setdefault(norm_key, set()).update(digests)

        total_bytes = 0
        total_expanded_bytes = 0
        artifacts: list[VerifiedWheelArtifact] = []
        seen_packages: dict[str, VerifiedWheelArtifact] = {}
        platform_profile = _to_target_platform(target_profile)

        for wheel_path in sorted(wheel_paths, key=lambda p: p.name):
            if wheel_path.is_symlink() or not wheel_path.exists() or not wheel_path.is_file():
                return WheelVerificationResult(
                    status="failed",
                    error_code="wheel_verification_failed",
                    policy_digest=policy_digest,
                    message=f"Wheel path is missing, not a regular file, or is a symlink: {wheel_path.name}",
                )

            parsed_name = _parse_wheel_filename(wheel_path.name)
            if parsed_name is None:
                return WheelVerificationResult(
                    status="failed",
                    error_code="wheel_metadata_invalid",
                    policy_digest=policy_digest,
                    message=f"Invalid PEP 427 wheel filename: {wheel_path.name}",
                )
            fn_pkg, fn_ver, py_tags, abi_tags, plat_tags = parsed_name

            raw_bytes = wheel_path.read_bytes()
            size_bytes = len(raw_bytes)
            total_bytes += size_bytes
            if size_bytes > self._policy.max_wheel_bytes or total_bytes > self._policy.max_total_bytes:
                return WheelVerificationResult(
                    status="failed",
                    error_code="wheel_size_limit_exceeded",
                    policy_digest=policy_digest,
                    message=f"Wheel '{wheel_path.name}' exceeds configured size limits.",
                )

            actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            if expected_hashes is not None and wheel_path.name in expected_hashes:
                exp_digests = _normalize_sha256_values(expected_hashes[wheel_path.name])
                if not exp_digests or actual_sha256 not in exp_digests:
                    return WheelVerificationResult(
                        status="failed",
                        error_code="wheel_hash_mismatch",
                        policy_digest=policy_digest,
                        message=f"SHA-256 mismatch for wheel '{wheel_path.name}'.",
                    )
            if fn_pkg in normalized_pkg_hashes:
                if actual_sha256 not in normalized_pkg_hashes[fn_pkg]:
                    return WheelVerificationResult(
                        status="failed",
                        error_code="wheel_hash_mismatch",
                        policy_digest=policy_digest,
                        message=f"SHA-256 mismatch for wheel '{wheel_path.name}' (package '{fn_pkg}').",
                    )

            try:
                with zipfile.ZipFile(wheel_path, "r") as zf:
                    infos = zf.infolist()
                    if len(infos) > self._policy.max_archive_entries:
                        return WheelVerificationResult(
                            status="failed",
                            error_code="wheel_size_limit_exceeded",
                            policy_digest=policy_digest,
                            message=f"Wheel '{wheel_path.name}' exceeds max archive entry count.",
                        )

                    seen_entries: set[str] = set()
                    wheel_expanded = 0
                    metadata_bytes: bytes | None = None
                    wheel_meta_bytes: bytes | None = None

                    for info in infos:
                        unsafe_reason = _is_unsafe_zip_entry(info)
                        if unsafe_reason is not None:
                            return WheelVerificationResult(
                                status="failed",
                                error_code="wheel_archive_unsafe",
                                policy_digest=policy_digest,
                                message=f"Unsafe entry in '{wheel_path.name}': {unsafe_reason}",
                            )
                        if info.filename in seen_entries:
                            return WheelVerificationResult(
                                status="failed",
                                error_code="wheel_archive_unsafe",
                                policy_digest=policy_digest,
                                message=f"Duplicate archive entry '{info.filename}' in '{wheel_path.name}'.",
                            )
                        seen_entries.add(info.filename)

                        if not self._policy.allow_pth_files and info.filename.lower().endswith(".pth"):
                            return WheelVerificationResult(
                                status="failed",
                                error_code="wheel_archive_unsafe",
                                policy_digest=policy_digest,
                                message=f"Disallowed .pth file '{info.filename}' in '{wheel_path.name}'.",
                            )

                        if info.file_size < 0:
                            return WheelVerificationResult(
                                status="failed",
                                error_code="wheel_archive_unsafe",
                                policy_digest=policy_digest,
                                message=f"Invalid entry size in '{wheel_path.name}'.",
                            )
                        wheel_expanded += info.file_size
                        total_expanded_bytes += info.file_size
                        if (
                            wheel_expanded > self._policy.max_expanded_bytes
                            or total_expanded_bytes > self._policy.max_expanded_bytes
                        ):
                            return WheelVerificationResult(
                                status="failed",
                                error_code="wheel_size_limit_exceeded",
                                policy_digest=policy_digest,
                                message=f"Expanded size of '{wheel_path.name}' exceeds configured limit.",
                            )

                        parts = info.filename.split("/")
                        if len(parts) == 2 and parts[0].endswith(".dist-info"):
                            if parts[1] == "METADATA":
                                metadata_bytes = zf.read(info.filename)
                            elif parts[1] == "WHEEL":
                                wheel_meta_bytes = zf.read(info.filename)
            except zipfile.BadZipFile as error:
                return WheelVerificationResult(
                    status="failed",
                    error_code="wheel_archive_unsafe",
                    policy_digest=policy_digest,
                    message=f"Malformed wheel ZIP '{wheel_path.name}': {error}",
                )

            if metadata_bytes is None or wheel_meta_bytes is None:
                return WheelVerificationResult(
                    status="failed",
                    error_code="wheel_metadata_invalid",
                    policy_digest=policy_digest,
                    message=f"Wheel '{wheel_path.name}' is missing .dist-info/METADATA or WHEEL.",
                )

            msg = email.parser.BytesParser().parsebytes(metadata_bytes)
            meta_name = (msg.get("Name") or "").strip()
            meta_version = (msg.get("Version") or "").strip()
            if not meta_name or not meta_version:
                return WheelVerificationResult(
                    status="failed",
                    error_code="wheel_metadata_invalid",
                    policy_digest=policy_digest,
                    message=f"Wheel '{wheel_path.name}' METADATA is missing Name or Version.",
                )
            if normalize_package_name(meta_name) != fn_pkg or meta_version != fn_ver:
                return WheelVerificationResult(
                    status="failed",
                    error_code="wheel_metadata_invalid",
                    policy_digest=policy_digest,
                    message=(
                        f"Wheel '{wheel_path.name}' filename/METADATA mismatch: "
                        f"{fn_pkg}=={fn_ver} vs {normalize_package_name(meta_name)}=={meta_version}."
                    ),
                )

            wheel_msg = email.parser.BytesParser().parsebytes(wheel_meta_bytes)
            wheel_tags = [t.strip() for t in wheel_msg.get_all("Tag", []) if t.strip()]
            tag_tuples: list[tuple[str, str, str]] = []
            for wt in wheel_tags:
                tparts = wt.split("-")
                if len(tparts) != 3:
                    return WheelVerificationResult(
                        status="failed",
                        error_code="wheel_metadata_invalid",
                        policy_digest=policy_digest,
                        message=f"Malformed Tag '{wt}' in '{wheel_path.name}' WHEEL metadata.",
                    )
                tag_tuples.append((tparts[0], tparts[1], tparts[2]))

            if not tag_tuples:
                tag_tuples = [(py_tags[0], abi_tags[0], plat_tags[0])]

            filename_compat = _is_tag_compatible(py_tags, abi_tags, plat_tags, target_profile)
            wheel_compat = any(
                _is_tag_compatible((t[0],), (t[1],), (t[2],), target_profile)
                for t in tag_tuples
            )
            if not (filename_compat and wheel_compat):
                return WheelVerificationResult(
                    status="failed",
                    error_code="wheel_incompatible",
                    policy_digest=policy_digest,
                    message=(
                        f"Wheel '{wheel_path.name}' is incompatible with target "
                        f"{target_profile.python_abi}/{target_profile.cpu_arch}/{target_profile.sys_platform}."
                    ),
                )

            if fn_pkg in seen_packages:
                return WheelVerificationResult(
                    status="failed",
                    error_code="wheel_verification_failed",
                    policy_digest=policy_digest,
                    message=f"Duplicate/ambiguous wheel for package '{fn_pkg}'.",
                )

            requires_dist = tuple(r.strip() for r in msg.get_all("Requires-Dist", []) if r.strip())
            artifact = VerifiedWheelArtifact(
                package_name=fn_pkg,
                version=meta_version,
                filename=wheel_path.name,
                sha256=actual_sha256,
                python_tags=py_tags,
                abi_tags=abi_tags,
                platform_tags=plat_tags,
                size_bytes=size_bytes,
                expanded_bytes=wheel_expanded,
                entry_count=len(seen_entries),
                requires_dist=requires_dist,
            )
            seen_packages[fn_pkg] = artifact
            artifacts.append(artifact)

        # Verify required direct packages and active transitive Requires-Dist are present
        for req in required_packages:
            m = _REQ_NAME_RE.match(req)
            if m and normalize_package_name(m.group(1)) not in seen_packages:
                return WheelVerificationResult(
                    status="failed",
                    error_code="wheel_verification_failed",
                    policy_digest=policy_digest,
                    message=f"Required package '{m.group(1)}' is missing from verified wheels.",
                )

        for art in artifacts:
            for req_dist in art.requires_dist:
                if ";" in req_dist:
                    req_part, marker_part = req_dist.split(";", 1)
                    if "extra ==" in marker_part or "extra==" in marker_part:
                        continue
                    try:
                        if not evaluate_pep508_marker(marker_part.strip(), platform_profile):
                            continue
                    except ValueError:
                        return WheelVerificationResult(
                            status="failed",
                            error_code="wheel_verification_failed",
                            policy_digest=policy_digest,
                            message=f"Unsupported marker in Requires-Dist '{req_dist}' of '{art.filename}'.",
                        )
                else:
                    req_part = req_dist
                m = _REQ_NAME_RE.match(req_part)
                if m:
                    dep_name = normalize_package_name(m.group(1))
                    if dep_name not in seen_packages:
                        return WheelVerificationResult(
                            status="failed",
                            error_code="wheel_verification_failed",
                            policy_digest=policy_digest,
                            message=(
                                f"Missing transitive wheel '{dep_name}' required by '{art.package_name}'."
                            ),
                        )

        pinned = tuple(
            f"{art.package_name}=={art.version} --hash=sha256:{art.sha256}"
            for art in sorted(artifacts, key=lambda a: a.package_name)
        )
        return WheelVerificationResult(
            status="verified",
            error_code="none",
            artifacts=tuple(artifacts),
            pinned_requirements=pinned,
            policy_digest=policy_digest,
        )


class VerifiedOfflineInstallRunner(Protocol):
    """Boundary for probing builder images and installing hash-pinned wheels offline."""

    def probe_environment(self, settings: DependencyProvisioningSettings) -> BuilderEnvironmentProfile:
        """Probe Python ABI, pip version, and CPU architecture inside the pinned builder image."""

    def install_verified(
        self,
        *,
        manifest_dir: Path,
        verified_wheels_dir: Path,
        staging_deps_dir: Path,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        """Run offline hash-verified pip install in container; returns (rc, stdout, stderr, timed_out)."""


class DockerVerifiedOfflineInstaller:
    """Runs `pip install --no-index --require-hashes --no-deps` inside a `--network none` container."""

    def __init__(self) -> None:
        self._probe_runner = DockerProvisioningRunner()

    def probe_environment(self, settings: DependencyProvisioningSettings) -> BuilderEnvironmentProfile:
        return self._probe_runner.probe_environment(settings)

    def build_install_args(
        self,
        *,
        container_name: str,
        manifest_dir: Path,
        verified_wheels_dir: Path,
        staging_deps_dir: Path,
        settings: DependencyProvisioningSettings,
    ) -> list[str]:
        validate_trusted_docker_image(settings.builder_image)
        safe_manifest = _validate_safe_host_dir(manifest_dir, "manifest_dir")
        safe_wheels = _validate_safe_host_dir(verified_wheels_dir, "verified_wheels_dir")
        safe_deps = _validate_safe_host_dir(staging_deps_dir, "staging_deps_dir")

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
            "HOME=/deps/.pip-tmp",
            "-e",
            "TMPDIR=/deps/.pip-tmp",
            "-e",
            "PIP_NO_CACHE_DIR=1",
            "-e",
            "PIP_DISABLE_PIP_VERSION_CHECK=1",
            "-v",
            f"{safe_manifest}:/manifests:ro",
            "-v",
            f"{safe_wheels}:/verified-wheels:ro",
            "-v",
            f"{safe_deps}:/deps:rw",
            settings.builder_image,
            "python3",
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--no-compile",
            "--only-binary=:all:",
            "--no-index",
            "--find-links=/verified-wheels",
            "--require-hashes",
            "--no-deps",
            "--target",
            "/deps",
            "-r",
            "/manifests/verified-requirements.txt",
        ]

    def install_verified(
        self,
        *,
        manifest_dir: Path,
        verified_wheels_dir: Path,
        staging_deps_dir: Path,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        container_name = f"repofixer-inst-{uuid4().hex[:12]}"
        pip_tmp_dir = staging_deps_dir / ".pip-tmp"
        pip_tmp_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(staging_deps_dir, 0o777)
        os.chmod(pip_tmp_dir, 0o777)
        cmd = self.build_install_args(
            container_name=container_name,
            manifest_dir=manifest_dir,
            verified_wheels_dir=verified_wheels_dir,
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
            if completed.returncode != 0 and is_missing_docker_image_error(stderr):
                stderr = format_missing_image_error(settings.builder_image)
            return completed.returncode, stdout, stderr, False
        except subprocess.TimeoutExpired as error:
            DockerProvisioningRunner._force_remove_container(container_name)
            raw_out = error.stdout.decode("utf-8", errors="replace") if isinstance(error.stdout, bytes) else (error.stdout or "")
            raw_err = error.stderr.decode("utf-8", errors="replace") if isinstance(error.stderr, bytes) else (error.stderr or "")
            stdout, _ = sanitize_output(raw_out, 65_536)
            stderr, _ = sanitize_output(raw_err, 65_536)
            return 124, stdout, stderr or "verified offline installation timed out", True
        except OSError as error:
            return 125, "", str(error) or "docker verified offline installer failed to start", False
        finally:
            DockerProvisioningRunner._force_remove_container(container_name)
            shutil.rmtree(pip_tmp_dir, ignore_errors=True)
            if staging_deps_dir.exists():
                os.chmod(staging_deps_dir, 0o755)


class VerifiedOfflineProvisioner:
    """Verifies wheels independently and installs them offline with `--require-hashes` and lease-protected caching."""

    def __init__(
        self,
        *,
        settings: DependencyProvisioningSettings | None = None,
        verifier: IndependentWheelVerifier | None = None,
        installer: VerifiedOfflineInstallRunner | None = None,
    ) -> None:
        self._settings = settings or DependencyProvisioningSettings()
        self._verifier = verifier or IndependentWheelVerifier()
        self._installer: VerifiedOfflineInstallRunner = installer or DockerVerifiedOfflineInstaller()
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
        with self._cache_state_lock:
            self._active_leases[cache_key] = self._active_leases.get(cache_key, 0) + 1

    def release_lease(self, cache_key: str) -> None:
        with self._cache_state_lock:
            count = self._active_leases.get(cache_key, 0)
            if count <= 1:
                self._active_leases.pop(cache_key, None)
            else:
                self._active_leases[cache_key] = count - 1

    def active_lease_count(self, cache_key: str) -> int:
        with self._cache_state_lock:
            return self._active_leases.get(cache_key, 0)

    @contextmanager
    def lease(self, cache_key: str | None) -> Iterator[None]:
        if not cache_key:
            yield
            return
        self.acquire_lease(cache_key)
        try:
            yield
        finally:
            self.release_lease(cache_key)

    def _get_builder_profile(self) -> BuilderEnvironmentProfile:
        digest = self._settings.builder_image
        with self._probe_lock:
            cached = self._probed_by_digest.get(digest)
            if cached is not None:
                return cached
            probed = self._installer.probe_environment(self._settings)
            self._probed_by_digest[digest] = probed
            return probed

    def compute_cache_key(
        self,
        pinned_requirements: tuple[str, ...],
        *,
        builder_profile: BuilderEnvironmentProfile,
        policy_digest: str,
        lockfile_hashes: dict[str, str] | None = None,
    ) -> str:
        payload = {
            "builder_image_digest": self._settings.builder_image,
            "python_abi": builder_profile.python_abi,
            "cpu_arch": builder_profile.cpu_arch,
            "os_platform": f"{builder_profile.sys_platform}-{builder_profile.os_name}",
            "pip_version": builder_profile.pip_version,
            "provisioning_mode": "verified_offline_install",
            "policy_digest": policy_digest,
            "pinned_requirements": list(pinned_requirements),
            "lockfile_hashes": dict(sorted((lockfile_hashes or {}).items())),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def provision_verified_wheels(
        self,
        wheel_paths: tuple[Path, ...],
        *,
        required_packages: tuple[str, ...] = (),
        expected_hashes: dict[str, str] | None = None,
        expected_package_hashes: dict[str, tuple[str, ...] | set[str] | list[str] | str] | None = None,
        lockfile_hashes: dict[str, str] | None = None,
        pin_lease: bool = False,
    ) -> ProvisioningResult:
        started = time.monotonic()
        try:
            builder_profile = self._get_builder_profile()
        except Exception as error:
            return ProvisioningResult(
                status="provisioning_failed",
                error_code="provisioning_failed",
                message=f"Builder environment probe failed: {error}",
                duration_seconds=round(time.monotonic() - started, 4),
            )

        verification = self._verifier.verify(
            wheel_paths,
            target_profile=builder_profile,
            required_packages=required_packages,
            expected_hashes=expected_hashes,
            expected_package_hashes=expected_package_hashes,
        )
        if verification.status != "verified":
            return ProvisioningResult(
                status="provisioning_failed",
                error_code=verification.error_code,
                message=verification.message,
                duration_seconds=round(time.monotonic() - started, 4),
            )

        pinned = verification.pinned_requirements
        source_id = f"verified:{verification.policy_digest}"
        cache_key = self.compute_cache_key(
            pinned,
            builder_profile=builder_profile,
            policy_digest=verification.policy_digest,
            lockfile_hashes=lockfile_hashes,
        )
        cache_root = self._settings.cache_root
        cache_root.mkdir(parents=True, exist_ok=True)
        entry_dir = cache_root / cache_key

        hit = self._try_cache_hit(
            entry_dir,
            cache_key,
            pinned,
            lockfile_hashes or {},
            builder_profile=builder_profile,
            source_identity=source_id,
            pin_lease=pin_lease,
        )
        if hit is not None:
            return hit

        with self._get_key_lock(cache_key):
            hit = self._try_cache_hit(
                entry_dir,
                cache_key,
                pinned,
                lockfile_hashes or {},
                builder_profile=builder_profile,
                source_identity=source_id,
                pin_lease=pin_lease,
            )
            if hit is not None:
                return hit

            manifest_dir = Path(tempfile.mkdtemp(prefix=f".vinst-manifest-{cache_key}-", dir=cache_root))
            wheels_dir = Path(tempfile.mkdtemp(prefix=f".vinst-wheels-{cache_key}-", dir=cache_root))
            staging_dir = Path(tempfile.mkdtemp(prefix=f".vinst-tmp-{cache_key}-", dir=cache_root))
            staging_site = staging_dir / "site-packages"
            staging_site.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(manifest_dir, 0o755)
                os.chmod(wheels_dir, 0o755)
                os.chmod(staging_dir, 0o755)
                os.chmod(staging_site, 0o755)

                (manifest_dir / "verified-requirements.txt").write_text(
                    "\n".join(pinned) + "\n",
                    encoding="utf-8",
                )
                for wp in wheel_paths:
                    shutil.copy2(wp, wheels_dir / wp.name)

                rc, stdout, stderr, timed_out = self._installer.install_verified(
                    manifest_dir=manifest_dir,
                    verified_wheels_dir=wheels_dir,
                    staging_deps_dir=staging_site,
                    settings=self._settings,
                )
                duration = round(time.monotonic() - started, 4)

                if timed_out:
                    return ProvisioningResult(
                        status="provisioning_timeout",
                        error_code="provisioning_timeout",
                        cache_key=cache_key,
                        requirements_used=pinned,
                        message=stderr or "Verified offline installation timed out.",
                        duration_seconds=duration,
                    )
                if rc != 0:
                    return ProvisioningResult(
                        status="provisioning_failed",
                        error_code="offline_install_failed",
                        cache_key=cache_key,
                        requirements_used=pinned,
                        message=(stderr or stdout or f"pip install exited with code {rc}")[:500],
                        duration_seconds=duration,
                    )

                now = datetime.now(timezone.utc)
                meta = ProvisioningCacheMetadata(
                    cache_key=cache_key,
                    builder_image_digest=self._settings.builder_image,
                    python_abi=builder_profile.python_abi,
                    cpu_arch=builder_profile.cpu_arch,
                    os_platform=f"{builder_profile.sys_platform}-{builder_profile.os_name}",
                    pip_version=builder_profile.pip_version,
                    provisioning_mode="offline_wheelhouse",
                    package_source_identity=source_id,
                    normalized_specs=tuple(sorted(pinned)),
                    lockfile_hashes=lockfile_hashes or {},
                    total_bytes=_dir_size_bytes(staging_site),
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

                return ProvisioningResult(
                    status="provisioned",
                    error_code="none",
                    cache_key=cache_key,
                    site_packages_path=entry_dir / "site-packages",
                    requirements_used=pinned,
                    duration_seconds=duration,
                )
            finally:
                shutil.rmtree(manifest_dir, ignore_errors=True)
                shutil.rmtree(wheels_dir, ignore_errors=True)
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)

    def _try_cache_hit(
        self,
        entry_dir: Path,
        cache_key: str,
        pinned: tuple[str, ...],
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
                or meta.package_source_identity != source_identity
                or meta.normalized_specs != tuple(sorted(pinned))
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
                error_code="none",
                cache_key=cache_key,
                site_packages_path=site_dir,
                requirements_used=pinned,
            )
