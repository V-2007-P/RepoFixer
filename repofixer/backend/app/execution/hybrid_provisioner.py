"""M4 hybrid dependency provisioning orchestrator combining cache, offline wheelhouse, M2 downloader, and M3 verifier/installer."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import threading
import time
from typing import TYPE_CHECKING, Iterator, Literal
from uuid import NAMESPACE_DNS, UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import DependencyProvisioningSettings
from app.execution.dependencies import ParsedDependencyManifest, canonicalize_requirements
from app.execution.provisioner import (
    BuilderEnvironmentProfile,
    DockerProvisioningRunner,
    ProvisioningCacheMetadata,
    ProvisioningErrorCode,
    ProvisioningResult,
    ProvisioningStatus,
    PythonEnvironmentProvisioner,
    _atomic_write_text,
    _has_escaping_symlink,
    compute_wheelhouse_identity,
)
from app.execution.pypi_resolver import PyPIWheelClosureResolver, WheelClosureResolver
from app.execution.wheel_downloader import DockerWheelDownloader, IsolatedWheelDownloader
from app.execution.wheel_verifier import (
    IndependentWheelVerifier,
    VerifiedOfflineProvisioner,
    WheelVerificationPolicy,
)

if TYPE_CHECKING:
    from app.api.action_approvals import ActionApprovalService
    from app.models.action_approval import ActionDependencyItem


def _coerce_repo_uuid(repository_id: str) -> UUID:
    try:
        return UUID(repository_id)
    except ValueError:
        return uuid5(NAMESPACE_DNS, repository_id)


def _discover_action_dependencies(parsed: ParsedDependencyManifest) -> tuple["ActionDependencyItem", ...]:
    from app.models.action_approval import ActionDependencyItem

    items: list[ActionDependencyItem] = []
    for spec in (*parsed.runtime_deps, *parsed.test_deps, *parsed.dev_deps):
        source = (
            "ast-inference -> pypi.org"
            if spec.provenance == "ast_inference"
            else (spec.source_manifest or "pypi")
        )
        version_spec = spec.specifier or (
            "inferred-unpinned" if spec.provenance == "ast_inference" else ""
        )
        purpose = (
            f"{spec.group} (AST: {', '.join(spec.import_evidence[:5])})"
            if spec.import_evidence
            else spec.group
        )
        items.append(
            ActionDependencyItem(
                package_name=spec.name,
                normalized_name=spec.normalized_name,
                version_spec=version_spec,
                source=source,
                hashes=spec.hashes,
                purpose=purpose,
            )
        )
    return tuple(items)
RESOLUTION_RECORD_VERSION = "m4-resolution-record-v1"
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9_.-]*)")


def _normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def extract_expected_package_hashes(parsed: ParsedDependencyManifest) -> dict[str, tuple[str, ...]]:
    """Extract per-package SHA-256 wheel hashes from DependencySpec.hashes (never lockfile file hashes)."""
    by_pkg: dict[str, list[str]] = {}
    for spec in (*parsed.runtime_deps, *parsed.test_deps, *parsed.dev_deps):
        if not spec.hashes:
            continue
        bucket = by_pkg.setdefault(spec.normalized_name, [])
        for raw_hash in spec.hashes:
            text = str(raw_hash).strip().lower()
            if text.startswith("sha256:"):
                text = text[len("sha256:") :].strip()
            if re.fullmatch(r"[0-9a-f]{64}", text) and text not in bucket:
                bucket.append(text)
    return {pkg: tuple(vals) for pkg, vals in by_pkg.items() if vals}


def _extract_required_package_names(canonical_reqs: tuple[str, ...]) -> tuple[str, ...]:
    names: list[str] = []
    for req in canonical_reqs:
        match = _REQ_NAME_RE.match(req)
        if match:
            names.append(_normalize_pkg_name(match.group(1)))
    return tuple(dict.fromkeys(names))


class ResolvedPackageRecord(BaseModel):
    """Exact resolved wheel artifact recorded in a DependencyResolutionRecord."""

    model_config = ConfigDict(frozen=True)

    package_name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    wheel_filename: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)


class DependencyResolutionRecord(BaseModel):
    """Deterministic, secret-free record of a dependency resolution and verification outcome."""

    model_config = ConfigDict(frozen=True)

    record_version: str = RESOLUTION_RECORD_VERSION
    repository_id: str = Field(min_length=1)
    commit_sha: str = Field(min_length=1)
    canonical_requirements: tuple[str, ...] = ()
    resolved_packages: tuple[ResolvedPackageRecord, ...] = ()
    python_version: str = Field(min_length=1)
    python_abi: str = Field(min_length=1)
    cpu_arch: str = Field(min_length=1)
    os_platform: str = Field(min_length=1)
    pip_version: str = Field(min_length=1)
    downloader_index_url: str = Field(min_length=1)
    allow_network_provisioning: bool
    verification_policy_version: str = Field(min_length=1)
    verification_policy_digest: str = Field(min_length=1)
    cache_key: str | None = None
    provisioning_mode: Literal["offline_wheelhouse", "hybrid_verified_download", "cache_hit", "none"]
    outcome: ProvisioningStatus
    error_code: ProvisioningErrorCode = "none"
    resolved_at: datetime
    record_digest: str = ""

    def compute_digest(self) -> str:
        payload = self.model_dump(mode="json", exclude={"record_digest"})
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def with_computed_digest(self) -> "DependencyResolutionRecord":
        return self.model_copy(update={"record_digest": self.compute_digest()})

    def verify_digest(self) -> bool:
        if not self.record_digest:
            return False
        return self.record_digest == self.compute_digest()


class HybridProvisioningOutcome(BaseModel):
    """Combined provisioning outcome and validated resolution record."""

    model_config = ConfigDict(frozen=True)

    provisioning_result: ProvisioningResult
    resolution_record: DependencyResolutionRecord | None = None
    record_path: Path | None = None


class HybridDependencyProvisioner:
    """Coordinates cache lookup, offline wheelhouse, M2 download, M3 verification, and M3 offline install."""

    def __init__(
        self,
        *,
        settings: DependencyProvisioningSettings | None = None,
        offline_provisioner: PythonEnvironmentProvisioner | None = None,
        wheel_downloader: IsolatedWheelDownloader | None = None,
        verified_provisioner: VerifiedOfflineProvisioner | None = None,
        verifier: IndependentWheelVerifier | None = None,
        policy: WheelVerificationPolicy | None = None,
        resolution_record_dir: Path | None = None,
        action_approval_service: "ActionApprovalService | None" = None,
        closure_resolver: WheelClosureResolver | None = None,
    ) -> None:
        self._settings = settings or DependencyProvisioningSettings()
        self._policy = policy or (getattr(verifier, "_policy", None) if verifier is not None else None) or WheelVerificationPolicy()
        self._verifier = verifier or IndependentWheelVerifier(self._policy)
        offline_settings = self._settings.model_copy(update={"allow_network_provisioning": False})
        self._offline_provisioner = offline_provisioner or PythonEnvironmentProvisioner(settings=offline_settings)
        self._wheel_downloader = wheel_downloader or IsolatedWheelDownloader(settings=self._settings)
        self._verified_provisioner = verified_provisioner or VerifiedOfflineProvisioner(
            settings=self._settings,
            verifier=self._verifier,
        )
        self._record_dir = resolution_record_dir or (self._settings.cache_root / "resolution-records")
        self._locks_guard = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._lease_owners_lock = threading.Lock()
        self._lease_owners: dict[str, Literal["offline", "verified"]] = {}
        self._action_approval_service = action_approval_service
        self._closure_resolver: WheelClosureResolver | None = (
            closure_resolver
            if closure_resolver is not None
            else (
                PyPIWheelClosureResolver()
                if (
                    type(self._wheel_downloader) is IsolatedWheelDownloader
                    and isinstance(getattr(self._wheel_downloader, "_runner", None), DockerWheelDownloader)
                )
                else None
            )
        )

    def _get_lock(self, key: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._key_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._key_locks[key] = lock
            return lock

    def acquire_lease(self, cache_key: str) -> None:
        with self._lease_owners_lock:
            owner = self._lease_owners.get(cache_key)
        if owner == "verified":
            self._verified_provisioner.acquire_lease(cache_key)
        elif owner == "offline":
            self._offline_provisioner.acquire_lease(cache_key)
        else:
            self._verified_provisioner.acquire_lease(cache_key)
            self._offline_provisioner.acquire_lease(cache_key)

    def release_lease(self, cache_key: str) -> None:
        with self._lease_owners_lock:
            owner = self._lease_owners.get(cache_key)
        if owner == "verified":
            self._verified_provisioner.release_lease(cache_key)
        elif owner == "offline":
            self._offline_provisioner.release_lease(cache_key)
        else:
            self._verified_provisioner.release_lease(cache_key)
            self._offline_provisioner.release_lease(cache_key)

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

    def active_lease_count(self, cache_key: str) -> int:
        return max(
            self._offline_provisioner.active_lease_count(cache_key),
            self._verified_provisioner.active_lease_count(cache_key),
        )

    def _probe_profile(self) -> BuilderEnvironmentProfile:
        # Prefer the offline provisioner's probed profile when available (covers fake runners in tests).
        try:
            return self._offline_provisioner._get_builder_profile()
        except Exception:
            try:
                return self._verified_provisioner._get_builder_profile()
            except Exception:
                return DockerProvisioningRunner().probe_environment(self._settings)

    def _compute_resolution_key(
        self,
        *,
        repository_id: str,
        commit_sha: str,
        canonical_reqs: tuple[str, ...],
        profile: BuilderEnvironmentProfile,
        lockfile_hashes: dict[str, str],
    ) -> str:
        policy_digest = self._policy.policy_digest()
        wheelhouse_id = (
            compute_wheelhouse_identity(self._settings.trusted_wheelhouse_path)
            if self._settings.trusted_wheelhouse_path is not None
            else "none"
        )
        payload = {
            "record_version": RESOLUTION_RECORD_VERSION,
            "repository_id": repository_id,
            "commit_sha": commit_sha,
            "canonical_requirements": list(canonical_reqs),
            "lockfile_hashes": dict(sorted(lockfile_hashes.items())),
            "builder_image": self._settings.builder_image,
            "python_abi": profile.python_abi,
            "cpu_arch": profile.cpu_arch,
            "os_platform": f"{profile.sys_platform}-{profile.os_name}",
            "pip_version": profile.pip_version,
            "downloader_index_url": self._settings.allowed_index_url,
            "verification_policy_version": self._policy.policy_version,
            "verification_policy_digest": policy_digest,
            "wheelhouse_identity": wheelhouse_id,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def _validate_site_packages(self, site_packages: Path | None) -> bool:
        if site_packages is None:
            return False
        if site_packages.is_symlink() or not site_packages.exists() or not site_packages.is_dir():
            return False
        if _has_escaping_symlink(site_packages, site_packages):
            return False
        return True

    def _try_validated_cache_hit(
        self,
        *,
        record_path: Path,
        repository_id: str,
        commit_sha: str,
        canonical_reqs: tuple[str, ...],
        profile: BuilderEnvironmentProfile,
        pin_lease: bool,
        started: float,
    ) -> HybridProvisioningOutcome | None:
        if not record_path.exists() or record_path.is_symlink() or not record_path.is_file():
            return None

        try:
            record = DependencyResolutionRecord.model_validate_json(
                record_path.read_text(encoding="utf-8")
            )
        except Exception:
            record_path.unlink(missing_ok=True)
            return None

        policy_digest = self._policy.policy_digest()
        if (
            not record.verify_digest()
            or record.record_version != RESOLUTION_RECORD_VERSION
            or record.repository_id != repository_id
            or record.commit_sha != commit_sha
            or record.canonical_requirements != canonical_reqs
            or record.verification_policy_digest != policy_digest
            or record.verification_policy_version != self._policy.policy_version
            or record.python_abi != profile.python_abi
            or record.cpu_arch != profile.cpu_arch
            or record.os_platform != f"{profile.sys_platform}-{profile.os_name}"
            or record.outcome not in {"provisioned", "cache_hit"}
            or not record.cache_key
        ):
            record_path.unlink(missing_ok=True)
            return None

        entry_dir = self._settings.cache_root / record.cache_key
        site_packages = entry_dir / "site-packages"
        meta_path = entry_dir / "metadata.json"
        if (
            not entry_dir.exists()
            or entry_dir.is_symlink()
            or not entry_dir.is_dir()
            or not self._validate_site_packages(site_packages)
            or not meta_path.is_file()
            or meta_path.is_symlink()
        ):
            record_path.unlink(missing_ok=True)
            if entry_dir.exists() and not entry_dir.is_symlink() and self.active_lease_count(record.cache_key) == 0:
                shutil.rmtree(entry_dir, ignore_errors=True)
            return None

        try:
            meta = ProvisioningCacheMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        except Exception:
            record_path.unlink(missing_ok=True)
            if self.active_lease_count(record.cache_key) == 0:
                shutil.rmtree(entry_dir, ignore_errors=True)
            return None

        if meta.cache_key != record.cache_key or meta.python_abi != profile.python_abi:
            record_path.unlink(missing_ok=True)
            return None

        owner: Literal["offline", "verified"] = (
            "verified" if record.provisioning_mode == "hybrid_verified_download" else "offline"
        )
        with self._lease_owners_lock:
            self._lease_owners[record.cache_key] = owner
        if pin_lease:
            self.acquire_lease(record.cache_key)

        prov_res = ProvisioningResult(
            status="cache_hit",
            error_code="none",
            cache_key=record.cache_key,
            site_packages_path=site_packages,
            requirements_used=meta.normalized_specs or canonical_reqs,
            duration_seconds=round(time.monotonic() - started, 4),
        )
        return HybridProvisioningOutcome(
            provisioning_result=prov_res,
            resolution_record=record,
            record_path=record_path,
        )

    def _persist_record(
        self,
        *,
        record_path: Path,
        repository_id: str,
        commit_sha: str,
        canonical_reqs: tuple[str, ...],
        resolved_packages: tuple[ResolvedPackageRecord, ...],
        profile: BuilderEnvironmentProfile,
        cache_key: str | None,
        provisioning_mode: Literal["offline_wheelhouse", "hybrid_verified_download", "cache_hit", "none"],
        outcome: ProvisioningStatus,
        error_code: ProvisioningErrorCode,
    ) -> tuple[DependencyResolutionRecord, Path]:
        record = DependencyResolutionRecord(
            repository_id=repository_id,
            commit_sha=commit_sha,
            canonical_requirements=canonical_reqs,
            resolved_packages=resolved_packages,
            python_version=profile.python_version,
            python_abi=profile.python_abi,
            cpu_arch=profile.cpu_arch,
            os_platform=f"{profile.sys_platform}-{profile.os_name}",
            pip_version=profile.pip_version,
            downloader_index_url=self._settings.allowed_index_url,
            allow_network_provisioning=self._settings.allow_network_provisioning,
            verification_policy_version=self._policy.policy_version,
            verification_policy_digest=self._policy.policy_digest(),
            cache_key=cache_key,
            provisioning_mode=provisioning_mode,
            outcome=outcome,
            error_code=error_code,
            resolved_at=datetime.now(timezone.utc),
        ).with_computed_digest()
        record_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(record_path, record.model_dump_json(indent=2))
        return record, record_path

    def _enforce_hitl_gate(
        self,
        *,
        hitl: "ActionApprovalService",
        repository_id: str,
        execution_context_id: str,
        commit_sha: str,
        action_type: Literal["dependency_download", "dependency_install", "external_network"],
        requested_action: str,
        purpose: str,
        dependencies: tuple["ActionDependencyItem", ...] = (),
        network_targets: tuple[str, ...] = (),
        explicit_approval_id: UUID | None = None,
    ) -> tuple[UUID | None, str | None]:
        repo_uuid = _coerce_repo_uuid(repository_id)
        if explicit_approval_id is not None:
            approval_id = explicit_approval_id
        else:
            req, _ = hitl.request_action(
                repository_id=repo_uuid,
                execution_context_id=execution_context_id,
                commit_sha=commit_sha,
                action_type=action_type,
                requested_action=requested_action,
                purpose=purpose,
                dependencies=dependencies,
                network_targets=network_targets,
            )
            approval_id = req.action_approval_id
        try:
            hitl.verify_for_execution(
                approval_id,
                repository_id=repo_uuid,
                execution_context_id=execution_context_id,
                commit_sha=commit_sha,
                action_type=action_type,
                dependencies=dependencies,
                network_targets=network_targets,
            )
            return approval_id, None
        except Exception as error:
            return approval_id, str(error)

    def provision(
        self,
        parsed: ParsedDependencyManifest,
        *,
        repository_id: str,
        commit_sha: str,
        extra_requirements: tuple[str, ...] = (),
        pin_lease: bool = True,
        execution_context_id: str | None = None,
        action_approval_service: "ActionApprovalService | None" = None,
        download_approval_id: UUID | None = None,
        network_approval_id: UUID | None = None,
        install_approval_id: UUID | None = None,
    ) -> HybridProvisioningOutcome:
        started = time.monotonic()

        # Pre-check manifest validity before any cache or network activity.
        if parsed.conflicts:
            return HybridProvisioningOutcome(
                provisioning_result=ProvisioningResult(
                    status="dependency_conflict",
                    error_code="dependency_conflict",
                    diagnostics=parsed.conflicts,
                    message=parsed.conflicts[0].message,
                    duration_seconds=round(time.monotonic() - started, 4),
                )
            )
        if parsed.unsupported_diagnostics:
            is_malformed = any(d.code == "malformed_manifest" for d in parsed.unsupported_diagnostics)
            err_code: ProvisioningErrorCode = "invalid_manifest" if is_malformed else "unsupported_dependency"
            status: ProvisioningStatus = "invalid_manifest" if is_malformed else "unsupported_dependency"
            return HybridProvisioningOutcome(
                provisioning_result=ProvisioningResult(
                    status=status,
                    error_code=err_code,
                    diagnostics=parsed.unsupported_diagnostics,
                    message=parsed.unsupported_diagnostics[0].message,
                    duration_seconds=round(time.monotonic() - started, 4),
                )
            )
        if not parsed.is_provisionable:
            return HybridProvisioningOutcome(
                provisioning_result=ProvisioningResult(
                    status="invalid_manifest",
                    error_code="invalid_manifest",
                    message="Dependency manifest is invalid or not provisionable.",
                    duration_seconds=round(time.monotonic() - started, 4),
                )
            )

        canonical_reqs = canonicalize_requirements(
            tuple([*parsed.resolved_requirements, *(r.strip() for r in extra_requirements if r.strip())])
        )
        if not canonical_reqs:
            return HybridProvisioningOutcome(
                provisioning_result=ProvisioningResult(
                    status="provisioned",
                    error_code="none",
                    requirements_used=(),
                    message="No external dependencies required.",
                    duration_seconds=round(time.monotonic() - started, 4),
                )
            )

        if (
            self._settings.trusted_wheelhouse_path is None
            and not self._settings.allow_network_provisioning
            and not self._record_dir.exists()
        ):
            return HybridProvisioningOutcome(
                provisioning_result=ProvisioningResult(
                    status="dependency_unavailable",
                    error_code="network_provisioning_disabled",
                    requirements_used=canonical_reqs,
                    message="Required dependencies are unavailable offline and network provisioning is disabled.",
                    duration_seconds=round(time.monotonic() - started, 4),
                )
            )

        hitl = action_approval_service or self._action_approval_service
        if (
            hitl is not None
            and execution_context_id is not None
            and self._settings.trusted_wheelhouse_path is None
            and self._settings.allow_network_provisioning
            and not self._record_dir.exists()
        ):
            net_aid, net_err = self._enforce_hitl_gate(
                hitl=hitl,
                repository_id=repository_id,
                execution_context_id=execution_context_id,
                commit_sha=commit_sha,
                action_type="external_network",
                requested_action="Allow outbound HTTPS access to PyPI (pypi.org:443, files.pythonhosted.org:443)",
                purpose="Download binary Python wheels for test execution",
                network_targets=("pypi.org:443", "files.pythonhosted.org:443"),
                explicit_approval_id=network_approval_id,
            )
            if net_err is not None:
                return HybridProvisioningOutcome(
                    provisioning_result=ProvisioningResult(
                        status="dependency_unavailable",
                        error_code="network_provisioning_disabled",
                        requirements_used=canonical_reqs,
                        message=f"HITL approval required for external network access (approval_id={net_aid}): {net_err}",
                        duration_seconds=round(time.monotonic() - started, 4),
                    )
                )

        try:
            profile = self._probe_profile()
        except Exception as error:
            return HybridProvisioningOutcome(
                provisioning_result=ProvisioningResult(
                    status="provisioning_failed",
                    error_code="provisioning_failed",
                    requirements_used=canonical_reqs,
                    message=f"Builder environment probe failed: {error}",
                    duration_seconds=round(time.monotonic() - started, 4),
                )
            )

        resolution_key = self._compute_resolution_key(
            repository_id=repository_id,
            commit_sha=commit_sha,
            canonical_reqs=canonical_reqs,
            profile=profile,
            lockfile_hashes=parsed.lockfile_hashes,
        )
        record_path = self._record_dir / f"{resolution_key}.json"

        with self._get_lock(resolution_key):
            # Step 1: Validated cache hit check.
            cached = self._try_validated_cache_hit(
                record_path=record_path,
                repository_id=repository_id,
                commit_sha=commit_sha,
                canonical_reqs=canonical_reqs,
                profile=profile,
                pin_lease=pin_lease,
                started=started,
            )
            if cached is not None:
                return cached

            # Step 2: Existing offline provisioning from local wheelhouse (when configured).
            if self._settings.trusted_wheelhouse_path is not None:
                offline_res = self._offline_provisioner.provision(
                    parsed,
                    extra_requirements=extra_requirements,
                    pin_lease=pin_lease,
                )
                if offline_res.status in {"provisioned", "cache_hit"}:
                    if not self._validate_site_packages(offline_res.site_packages_path):
                        if pin_lease and offline_res.cache_key:
                            self._offline_provisioner.release_lease(offline_res.cache_key)
                        return HybridProvisioningOutcome(
                            provisioning_result=ProvisioningResult(
                                status="provisioning_failed",
                                error_code="provisioning_failed",
                                cache_key=offline_res.cache_key,
                                requirements_used=canonical_reqs,
                                message="Offline provisioned environment failed integrity validation.",
                                duration_seconds=round(time.monotonic() - started, 4),
                            )
                        )
                    if offline_res.cache_key:
                        with self._lease_owners_lock:
                            self._lease_owners[offline_res.cache_key] = "offline"
                    mode: Literal["offline_wheelhouse", "cache_hit"] = (
                        "cache_hit" if offline_res.status == "cache_hit" else "offline_wheelhouse"
                    )
                    record, persisted_path = self._persist_record(
                        record_path=record_path,
                        repository_id=repository_id,
                        commit_sha=commit_sha,
                        canonical_reqs=canonical_reqs,
                        resolved_packages=(),
                        profile=profile,
                        cache_key=offline_res.cache_key,
                        provisioning_mode=mode,
                        outcome=offline_res.status,
                        error_code="none",
                    )
                    return HybridProvisioningOutcome(
                        provisioning_result=offline_res,
                        resolution_record=record,
                        record_path=persisted_path,
                    )

                if offline_res.status in {
                    "dependency_conflict",
                    "invalid_manifest",
                    "unsupported_dependency",
                    "provisioning_timeout",
                }:
                    return HybridProvisioningOutcome(provisioning_result=offline_res)

            # Step 3: M2 restricted downloader, only when network provisioning is explicitly enabled.
            if not self._settings.allow_network_provisioning:
                return HybridProvisioningOutcome(
                    provisioning_result=ProvisioningResult(
                        status="dependency_unavailable",
                        error_code="network_provisioning_disabled",
                        requirements_used=canonical_reqs,
                        message="Required dependencies are unavailable offline and network provisioning is disabled.",
                        duration_seconds=round(time.monotonic() - started, 4),
                    )
                )

            hitl = action_approval_service or self._action_approval_service
            ctx_id = execution_context_id or resolution_key
            discovered_deps: tuple["ActionDependencyItem", ...] = ()
            download_parsed = parsed
            dl_aid: UUID | None = None
            net_aid: UUID | None = None
            inst_aid: UUID | None = None
            if hitl is not None:
                net_aid, net_err = self._enforce_hitl_gate(
                    hitl=hitl,
                    repository_id=repository_id,
                    execution_context_id=ctx_id,
                    commit_sha=commit_sha,
                    action_type="external_network",
                    requested_action="Allow outbound HTTPS access to PyPI (pypi.org:443, files.pythonhosted.org:443)",
                    purpose="Download binary Python wheels for test execution",
                    network_targets=("pypi.org:443", "files.pythonhosted.org:443"),
                    explicit_approval_id=network_approval_id,
                )
                if net_err is not None:
                    return HybridProvisioningOutcome(
                        provisioning_result=ProvisioningResult(
                            status="dependency_unavailable",
                            error_code="network_provisioning_disabled",
                            requirements_used=canonical_reqs,
                            message=f"HITL approval required for external network access (approval_id={net_aid}): {net_err}",
                            duration_seconds=round(time.monotonic() - started, 4),
                        )
                    )
                if self._closure_resolver is not None:
                    try:
                        discovered_deps = self._closure_resolver.resolve_closure(parsed, profile=profile)
                    except Exception as error:
                        return HybridProvisioningOutcome(
                            provisioning_result=ProvisioningResult(
                                status="dependency_unavailable",
                                error_code="no_compatible_wheel",
                                requirements_used=canonical_reqs,
                                message=f"Failed to resolve complete binary wheel closure: {error}",
                                duration_seconds=round(time.monotonic() - started, 4),
                            )
                        )
                    pinned_reqs = tuple(
                        f"{d.normalized_name}=={d.resolved_version}"
                        for d in discovered_deps
                        if d.resolved_version
                    )
                    if pinned_reqs:
                        download_parsed = parsed.model_copy(
                            update={"resolved_requirements": canonicalize_requirements(pinned_reqs)}
                        )
                else:
                    discovered_deps = _discover_action_dependencies(parsed)

                dl_aid, dl_err = self._enforce_hitl_gate(
                    hitl=hitl,
                    repository_id=repository_id,
                    execution_context_id=ctx_id,
                    commit_sha=commit_sha,
                    action_type="dependency_download",
                    requested_action=f"Download {len(discovered_deps)} pinned Python wheel(s)",
                    purpose="Provision complete resolved Python dependency closure",
                    dependencies=discovered_deps,
                    network_targets=("pypi.org:443", "files.pythonhosted.org:443"),
                    explicit_approval_id=download_approval_id,
                )
                if dl_err is not None:
                    return HybridProvisioningOutcome(
                        provisioning_result=ProvisioningResult(
                            status="dependency_unavailable",
                            error_code="network_provisioning_disabled",
                            requirements_used=canonical_reqs,
                            message=f"HITL approval required for dependency download (approval_id={dl_aid}): {dl_err}",
                            duration_seconds=round(time.monotonic() - started, 4),
                        )
                    )
                inst_aid, inst_err = self._enforce_hitl_gate(
                    hitl=hitl,
                    repository_id=repository_id,
                    execution_context_id=ctx_id,
                    commit_sha=commit_sha,
                    action_type="dependency_install",
                    requested_action=f"Install {len(discovered_deps)} verified Python wheel(s) offline",
                    purpose="Install verified Python wheels into isolated cache",
                    dependencies=discovered_deps,
                    explicit_approval_id=install_approval_id,
                )
                if inst_err is not None:
                    return HybridProvisioningOutcome(
                        provisioning_result=ProvisioningResult(
                            status="dependency_unavailable",
                            error_code="network_provisioning_disabled",
                            requirements_used=canonical_reqs,
                            message=f"HITL approval required for dependency installation (approval_id={inst_aid}): {inst_err}",
                            duration_seconds=round(time.monotonic() - started, 4),
                        )
                    )

            dl_result = self._wheel_downloader.download(download_parsed, extra_requirements=extra_requirements)
            try:
                if dl_result.status != "downloaded":
                    mapped_status: ProvisioningStatus = "provisioning_failed"
                    if dl_result.error_code in {
                        "network_provisioning_disabled",
                        "no_compatible_wheel",
                        "dependency_unavailable",
                    }:
                        mapped_status = "dependency_unavailable"
                    elif dl_result.error_code == "provisioning_timeout":
                        mapped_status = "provisioning_timeout"
                    elif dl_result.error_code == "dependency_conflict":
                        mapped_status = "dependency_conflict"
                    elif dl_result.error_code == "invalid_manifest":
                        mapped_status = "invalid_manifest"
                    elif dl_result.error_code == "unsupported_dependency":
                        mapped_status = "unsupported_dependency"
                    return HybridProvisioningOutcome(
                        provisioning_result=ProvisioningResult(
                            status=mapped_status,
                            error_code=dl_result.error_code,
                            requirements_used=dl_result.requirements_used or canonical_reqs,
                            diagnostics=dl_result.diagnostics,
                            message=dl_result.message or "Isolated wheel download failed.",
                            duration_seconds=round(time.monotonic() - started, 4),
                        )
                    )

                # Step 4: Snapshot allowlist + independent M3 verification.
                approved_by_filename = {
                    d.wheel_filename: d.wheel_sha256.lower()
                    for d in discovered_deps
                    if d.wheel_filename and d.wheel_sha256
                }
                if approved_by_filename:
                    downloaded_names = {whl_path.name for whl_path in dl_result.wheel_paths}
                    unexpected = sorted(downloaded_names - set(approved_by_filename))
                    if unexpected:
                        return HybridProvisioningOutcome(
                            provisioning_result=ProvisioningResult(
                                status="provisioning_failed",
                                error_code="wheel_hash_mismatch",
                                requirements_used=canonical_reqs,
                                message=(
                                    "Downloaded wheel(s) not included in approved dependency snapshot: "
                                    + ", ".join(unexpected)
                                ),
                                duration_seconds=round(time.monotonic() - started, 4),
                            )
                        )
                    missing_approved = sorted(set(approved_by_filename) - downloaded_names)
                    if missing_approved:
                        return HybridProvisioningOutcome(
                            provisioning_result=ProvisioningResult(
                                status="provisioning_failed",
                                error_code="wheel_hash_mismatch",
                                requirements_used=canonical_reqs,
                                message=(
                                    "Approved wheel(s) missing from download output: "
                                    + ", ".join(missing_approved)
                                ),
                                duration_seconds=round(time.monotonic() - started, 4),
                            )
                        )
                    for whl_path in dl_result.wheel_paths:
                        actual_sha = hashlib.sha256(whl_path.read_bytes()).hexdigest().lower()
                        expected_sha = approved_by_filename[whl_path.name]
                        if actual_sha != expected_sha:
                            return HybridProvisioningOutcome(
                                provisioning_result=ProvisioningResult(
                                    status="provisioning_failed",
                                    error_code="wheel_hash_mismatch",
                                    requirements_used=canonical_reqs,
                                    message=(
                                        f"Wheel '{whl_path.name}' SHA-256 '{actual_sha}' does not match "
                                        f"approved snapshot SHA-256 '{expected_sha}'."
                                    ),
                                    duration_seconds=round(time.monotonic() - started, 4),
                                )
                            )

                required_names = _extract_required_package_names(download_parsed.resolved_requirements or canonical_reqs)
                expected_pkg_hashes = extract_expected_package_hashes(parsed)
                for dep_item in discovered_deps:
                    if dep_item.wheel_sha256:
                        bucket = list(expected_pkg_hashes.get(dep_item.normalized_name, ()))
                        sha_low = dep_item.wheel_sha256.lower()
                        if sha_low not in bucket:
                            bucket.append(sha_low)
                        expected_pkg_hashes[dep_item.normalized_name] = tuple(bucket)
                verification = self._verifier.verify(
                    dl_result.wheel_paths,
                    target_profile=profile,
                    required_packages=required_names,
                    expected_package_hashes=expected_pkg_hashes or None,
                )
                if verification.status != "verified":
                    return HybridProvisioningOutcome(
                        provisioning_result=ProvisioningResult(
                            status="provisioning_failed",
                            error_code=verification.error_code,
                            requirements_used=canonical_reqs,
                            message=verification.message or "Wheel verification failed.",
                            duration_seconds=round(time.monotonic() - started, 4),
                        )
                    )

                # Step 6: M3 offline installation into isolated cache.
                install_res = self._verified_provisioner.provision_verified_wheels(
                    dl_result.wheel_paths,
                    required_packages=required_names,
                    expected_package_hashes=expected_pkg_hashes or None,
                    lockfile_hashes=parsed.lockfile_hashes,
                    pin_lease=pin_lease,
                )
                if install_res.status not in {"provisioned", "cache_hit"}:
                    return HybridProvisioningOutcome(provisioning_result=install_res)
                if hitl is not None:
                    if net_aid is not None:
                        hitl.mark_consumed(net_aid, reason="external network access completed")
                    if dl_aid is not None:
                        hitl.mark_consumed(dl_aid, reason="dependency download completed")
                    if inst_aid is not None:
                        hitl.mark_consumed(inst_aid, reason="dependency install completed")

                # Step 7: Validate resulting environment.
                if not self._validate_site_packages(install_res.site_packages_path):
                    if pin_lease and install_res.cache_key:
                        self._verified_provisioner.release_lease(install_res.cache_key)
                    return HybridProvisioningOutcome(
                        provisioning_result=ProvisioningResult(
                            status="provisioning_failed",
                            error_code="provisioning_failed",
                            cache_key=install_res.cache_key,
                            requirements_used=install_res.requirements_used,
                            message="Installed dependency environment failed integrity validation.",
                            duration_seconds=round(time.monotonic() - started, 4),
                        )
                    )

                if install_res.cache_key:
                    with self._lease_owners_lock:
                        self._lease_owners[install_res.cache_key] = "verified"

                # Step 5: Persist verified, hash-pinned dependency-resolution record.
                resolved_pkgs = tuple(
                    ResolvedPackageRecord(
                        package_name=art.package_name,
                        version=art.version,
                        wheel_filename=art.filename,
                        sha256=art.sha256,
                    )
                    for art in verification.artifacts
                )
                record, persisted_path = self._persist_record(
                    record_path=record_path,
                    repository_id=repository_id,
                    commit_sha=commit_sha,
                    canonical_reqs=canonical_reqs,
                    resolved_packages=resolved_pkgs,
                    profile=profile,
                    cache_key=install_res.cache_key,
                    provisioning_mode="hybrid_verified_download",
                    outcome=install_res.status,
                    error_code="none",
                )
                return HybridProvisioningOutcome(
                    provisioning_result=install_res,
                    resolution_record=record,
                    record_path=persisted_path,
                )
            finally:
                if dl_result.staging_dir is not None and dl_result.staging_dir.exists():
                    shutil.rmtree(dl_result.staging_dir, ignore_errors=True)
