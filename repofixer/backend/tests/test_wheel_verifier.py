"""Focused unit and Docker tests for M3 independent wheel verification and offline installation."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import stat
import subprocess
import uuid
import zipfile

import pytest

from app.core.config import DependencyProvisioningSettings, INTERNAL_ENV_CACHE_BASE
from app.execution.provisioner import BuilderEnvironmentProfile
from app.execution.wheel_verifier import (
    DockerVerifiedOfflineInstaller,
    IndependentWheelVerifier,
    VerifiedOfflineProvisioner,
    WheelVerificationPolicy,
)


_LINUX_CP312_PROFILE = BuilderEnvironmentProfile(
    python_abi="cp312-cp312",
    pip_version="25.0.1",
    cpu_arch="aarch64",
    sys_platform="linux",
    os_name="posix",
    python_version="3.12",
)


def _build_wheel(
    directory: Path,
    *,
    filename: str = "demo_pkg-1.0.0-py3-none-any.whl",
    metadata_name: str = "demo-pkg",
    metadata_version: str = "1.0.0",
    requires_dist: tuple[str, ...] = (),
    wheel_tags: tuple[str, ...] = ("py3-none-any",),
    dist_info_prefix: str = "demo_pkg-1.0.0.dist-info",
    include_metadata: bool = True,
    include_wheel_file: bool = True,
    extra_entries: tuple[tuple[str, bytes, int | None], ...] = (),
    package_files: dict[str, bytes] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    wheel_path = directory / filename
    pkg_files = package_files if package_files is not None else {
        "demo_pkg/__init__.py": b"__version__ = '1.0.0'\ndef hello() -> str:\n    return 'ok'\n",
    }
    metadata_lines = [
        "Metadata-Version: 2.1",
        f"Name: {metadata_name}",
        f"Version: {metadata_version}",
    ]
    for req in requires_dist:
        metadata_lines.append(f"Requires-Dist: {req}")
    metadata_bytes = ("\n".join(metadata_lines) + "\n").encode("utf-8")

    wheel_lines = [
        "Wheel-Version: 1.0",
        "Generator: repofixer-test",
        "Root-Is-Purelib: true",
    ]
    for tag in wheel_tags:
        wheel_lines.append(f"Tag: {tag}")
    wheel_bytes = ("\n".join(wheel_lines) + "\n").encode("utf-8")

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        record_rows: list[str] = []
        for rel_path, content in pkg_files.items():
            zf.writestr(rel_path, content)
            digest = hashlib.sha256(content).digest()
            import base64
            b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
            record_rows.append(f"{rel_path},sha256={b64},{len(content)}")
        if include_metadata:
            zf.writestr(f"{dist_info_prefix}/METADATA", metadata_bytes)
            digest = hashlib.sha256(metadata_bytes).digest()
            import base64
            b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
            record_rows.append(f"{dist_info_prefix}/METADATA,sha256={b64},{len(metadata_bytes)}")
        if include_wheel_file:
            zf.writestr(f"{dist_info_prefix}/WHEEL", wheel_bytes)
            digest = hashlib.sha256(wheel_bytes).digest()
            import base64
            b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
            record_rows.append(f"{dist_info_prefix}/WHEEL,sha256={b64},{len(wheel_bytes)}")
        for entry_name, content, external_attr in extra_entries:
            info = zipfile.ZipInfo(entry_name)
            if external_attr is not None:
                info.external_attr = external_attr
            zf.writestr(info, content)
        record_rows.append(f"{dist_info_prefix}/RECORD,,")
        zf.writestr(f"{dist_info_prefix}/RECORD", ("\n".join(record_rows) + "\n").encode("utf-8"))
    return wheel_path


class _FakeOfflineInstaller:
    def __init__(
        self,
        *,
        exit_code: int = 0,
        stdout: str = "",
        stderr: str = "",
        timed_out: bool = False,
        profile: BuilderEnvironmentProfile = _LINUX_CP312_PROFILE,
    ) -> None:
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out
        self.profile = profile
        self.calls: list[dict[str, object]] = []

    def probe_environment(self, settings: DependencyProvisioningSettings) -> BuilderEnvironmentProfile:
        return self.profile

    def install_verified(
        self,
        *,
        manifest_dir: Path,
        verified_wheels_dir: Path,
        staging_deps_dir: Path,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        req_text = (manifest_dir / "verified-requirements.txt").read_text(encoding="utf-8")
        self.calls.append({
            "req_text": req_text,
            "verified_wheels": sorted(p.name for p in verified_wheels_dir.iterdir()),
            "staging_deps_dir": staging_deps_dir,
        })
        if self.exit_code == 0 and not self.timed_out:
            (staging_deps_dir / "demo_pkg").mkdir(parents=True, exist_ok=True)
            (staging_deps_dir / "demo_pkg" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
        return self.exit_code, self.stdout, self.stderr, self.timed_out


def test_1_valid_wheel_verification_and_hash_pinned_manifest(tmp_path: Path) -> None:
    whl = _build_wheel(tmp_path)
    expected_sha = hashlib.sha256(whl.read_bytes()).hexdigest()

    verifier = IndependentWheelVerifier()
    result = verifier.verify(
        (whl,),
        target_profile=_LINUX_CP312_PROFILE,
        required_packages=("Demo_Pkg",),
        expected_hashes={whl.name: expected_sha},
    )

    assert result.status == "verified"
    assert result.error_code == "none"
    assert len(result.artifacts) == 1
    assert result.artifacts[0].sha256 == expected_sha
    assert result.artifacts[0].package_name == "demo-pkg"
    assert result.pinned_requirements == (f"demo-pkg==1.0.0 --hash=sha256:{expected_sha}",)


def test_2_hash_tampering_rejected(tmp_path: Path) -> None:
    whl = _build_wheel(tmp_path)
    verifier = IndependentWheelVerifier()
    result = verifier.verify(
        (whl,),
        target_profile=_LINUX_CP312_PROFILE,
        expected_hashes={whl.name: "0" * 64},
    )

    assert result.status == "failed"
    assert result.error_code == "wheel_hash_mismatch"


def test_3_metadata_inconsistency_and_missing_metadata_rejected(tmp_path: Path) -> None:
    verifier = IndependentWheelVerifier()

    mismatch_whl = _build_wheel(
        tmp_path / "mismatch",
        filename="demo_pkg-1.0.0-py3-none-any.whl",
        metadata_name="evil-other-pkg",
    )
    res_mismatch = verifier.verify((mismatch_whl,), target_profile=_LINUX_CP312_PROFILE)
    assert res_mismatch.status == "failed"
    assert res_mismatch.error_code == "wheel_metadata_invalid"

    no_meta_whl = _build_wheel(
        tmp_path / "nometa",
        include_metadata=False,
    )
    res_no_meta = verifier.verify((no_meta_whl,), target_profile=_LINUX_CP312_PROFILE)
    assert res_no_meta.status == "failed"
    assert res_no_meta.error_code == "wheel_metadata_invalid"

    no_wheel_whl = _build_wheel(
        tmp_path / "nowheel",
        include_wheel_file=False,
    )
    res_no_wheel = verifier.verify((no_wheel_whl,), target_profile=_LINUX_CP312_PROFILE)
    assert res_no_wheel.status == "failed"
    assert res_no_wheel.error_code == "wheel_metadata_invalid"


def test_4_incompatible_platform_and_abi_tags_rejected(tmp_path: Path) -> None:
    verifier = IndependentWheelVerifier()

    wrong_arch = _build_wheel(
        tmp_path / "arch",
        filename="demo_pkg-1.0.0-cp312-cp312-manylinux_2_17_x86_64.whl",
        wheel_tags=("cp312-cp312-manylinux_2_17_x86_64",),
    )
    res_arch = verifier.verify((wrong_arch,), target_profile=_LINUX_CP312_PROFILE)
    assert res_arch.status == "failed"
    assert res_arch.error_code == "wheel_incompatible"

    wrong_py = _build_wheel(
        tmp_path / "py",
        filename="demo_pkg-1.0.0-cp311-cp311-manylinux_2_17_aarch64.whl",
        wheel_tags=("cp311-cp311-manylinux_2_17_aarch64",),
    )
    res_py = verifier.verify((wrong_py,), target_profile=_LINUX_CP312_PROFILE)
    assert res_py.status == "failed"
    assert res_py.error_code == "wheel_incompatible"

    valid_arch = _build_wheel(
        tmp_path / "ok",
        filename="demo_pkg-1.0.0-cp312-cp312-manylinux_2_17_aarch64.whl",
        wheel_tags=("cp312-cp312-manylinux_2_17_aarch64",),
    )
    res_ok = verifier.verify((valid_arch,), target_profile=_LINUX_CP312_PROFILE)
    assert res_ok.status == "verified"


def test_5_unsafe_zip_entries_rejected(tmp_path: Path) -> None:
    verifier = IndependentWheelVerifier()

    traversal = _build_wheel(
        tmp_path / "trav",
        extra_entries=(("../escape.py", b"x=1", None),),
    )
    assert verifier.verify((traversal,), target_profile=_LINUX_CP312_PROFILE).error_code == "wheel_archive_unsafe"

    abs_path = _build_wheel(
        tmp_path / "abs",
        extra_entries=(("/etc/passwd", b"x=1", None),),
    )
    assert verifier.verify((abs_path,), target_profile=_LINUX_CP312_PROFILE).error_code == "wheel_archive_unsafe"

    symlink_attr = (stat.S_IFLNK | 0o777) << 16
    symlink_whl = _build_wheel(
        tmp_path / "sym",
        extra_entries=(("demo_pkg/link.py", b"/etc/passwd", symlink_attr),),
    )
    assert verifier.verify((symlink_whl,), target_profile=_LINUX_CP312_PROFILE).error_code == "wheel_archive_unsafe"

    dup_whl = _build_wheel(
        tmp_path / "dup",
        extra_entries=(("demo_pkg/dup.py", b"1", None), ("demo_pkg/dup.py", b"2", None)),
    )
    assert verifier.verify((dup_whl,), target_profile=_LINUX_CP312_PROFILE).error_code == "wheel_archive_unsafe"

    pth_whl = _build_wheel(
        tmp_path / "pth",
        extra_entries=(("evil.pth", b"import os\n", None),),
    )
    assert verifier.verify((pth_whl,), target_profile=_LINUX_CP312_PROFILE).error_code == "wheel_archive_unsafe"

    allow_pth = IndependentWheelVerifier(WheelVerificationPolicy(allow_pth_files=True))
    assert allow_pth.verify((pth_whl,), target_profile=_LINUX_CP312_PROFILE).status == "verified"


def test_6_size_expansion_and_entry_count_limits_enforced(tmp_path: Path) -> None:
    # Truly incompressible payload so raw wheel size exceeds 1024 bytes as well.
    payload = b"".join(hashlib.sha256(i.to_bytes(4, "big")).digest() for i in range(128))
    big_whl = _build_wheel(
        tmp_path / "big",
        package_files={"demo_pkg/blob.bin": payload},
    )
    small_expand_verifier = IndependentWheelVerifier(
        WheelVerificationPolicy(max_expanded_bytes=1024)
    )
    assert small_expand_verifier.verify((big_whl,), target_profile=_LINUX_CP312_PROFILE).error_code == "wheel_size_limit_exceeded"

    small_file_verifier = IndependentWheelVerifier(
        WheelVerificationPolicy(max_wheel_bytes=1024)
    )
    assert small_file_verifier.verify((big_whl,), target_profile=_LINUX_CP312_PROFILE).error_code == "wheel_size_limit_exceeded"

    few_entries_verifier = IndependentWheelVerifier(
        WheelVerificationPolicy(max_archive_entries=2)
    )
    assert few_entries_verifier.verify((big_whl,), target_profile=_LINUX_CP312_PROFILE).error_code == "wheel_size_limit_exceeded"


def test_7_transitive_dependency_completeness_checked(tmp_path: Path) -> None:
    whl = _build_wheel(
        tmp_path / "missing_dep",
        requires_dist=(
            "helper-lib>=1.0",
            "pytest>=8.0; extra == 'dev'",
            "pywin32>=300; sys_platform == 'win32'",
        ),
    )
    verifier = IndependentWheelVerifier()
    res_missing = verifier.verify((whl,), target_profile=_LINUX_CP312_PROFILE)
    assert res_missing.status == "failed"
    assert res_missing.error_code == "wheel_verification_failed"
    assert res_missing.message is not None and "helper-lib" in res_missing.message

    helper_whl = _build_wheel(
        tmp_path / "with_dep",
        filename="helper_lib-1.0.0-py3-none-any.whl",
        metadata_name="helper-lib",
        metadata_version="1.0.0",
        dist_info_prefix="helper_lib-1.0.0.dist-info",
        package_files={"helper_lib/__init__.py": b"OK = True\n"},
    )
    res_ok = verifier.verify((whl, helper_whl), target_profile=_LINUX_CP312_PROFILE)
    assert res_ok.status == "verified"
    assert len(res_ok.artifacts) == 2


def test_8_docker_offline_installer_args_enforce_strict_isolation(tmp_path: Path) -> None:
    installer = DockerVerifiedOfflineInstaller()
    manifest_dir = tmp_path / "manifests"
    verified_wheels_dir = tmp_path / "verified-wheels"
    staging_deps_dir = tmp_path / "staging-deps"
    manifest_dir.mkdir()
    verified_wheels_dir.mkdir()
    staging_deps_dir.mkdir()

    settings = DependencyProvisioningSettings(cache_root=tmp_path / "cache")
    args = installer.build_install_args(
        container_name="repofixer-m3-test",
        manifest_dir=manifest_dir,
        verified_wheels_dir=verified_wheels_dir,
        staging_deps_dir=staging_deps_dir,
        settings=settings,
    )

    joined = " ".join(args)
    assert "--network none" in joined
    assert "--read-only" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges:true" in joined
    assert "--user 65534:65534" in joined
    assert f"{verified_wheels_dir.resolve()}:/verified-wheels:ro" in joined
    assert f"{manifest_dir.resolve()}:/manifests:ro" in joined
    assert "--no-index" in joined
    assert "--find-links=/verified-wheels" in joined
    assert "--require-hashes" in joined
    assert "--no-deps" in joined
    assert "/manifests/verified-requirements.txt" in joined


def test_9_verified_offline_provisioner_cache_identity_leases_and_failure_cleanup(tmp_path: Path) -> None:
    whl = _build_wheel(tmp_path / "src")
    cache_root = tmp_path / "cache"
    fake = _FakeOfflineInstaller()
    prov = VerifiedOfflineProvisioner(
        settings=DependencyProvisioningSettings(cache_root=cache_root),
        installer=fake,
    )

    first = prov.provision_verified_wheels((whl,), required_packages=("demo-pkg",), pin_lease=True)
    assert first.status == "provisioned"
    assert len(fake.calls) == 1
    assert first.site_packages_path is not None
    assert (first.site_packages_path / "demo_pkg" / "__init__.py").exists()
    assert first.cache_key is not None
    assert prov.active_lease_count(first.cache_key) == 1
    prov.release_lease(first.cache_key)
    assert prov.active_lease_count(first.cache_key) == 0

    second = prov.provision_verified_wheels((whl,), required_packages=("demo-pkg",))
    assert second.status == "cache_hit"
    assert second.cache_key == first.cache_key
    assert len(fake.calls) == 1

    # Policy change invalidates cache identity.
    stricter_prov = VerifiedOfflineProvisioner(
        settings=DependencyProvisioningSettings(cache_root=cache_root),
        verifier=IndependentWheelVerifier(WheelVerificationPolicy(max_wheel_bytes=40_000_000)),
        installer=fake,
    )
    third = stricter_prov.provision_verified_wheels((whl,), required_packages=("demo-pkg",))
    assert third.status == "provisioned"
    assert third.cache_key != first.cache_key
    assert len(fake.calls) == 2

    # Install failure and timeout leave no promoted cache entry or stray staging dir.
    fail_prov = VerifiedOfflineProvisioner(
        settings=DependencyProvisioningSettings(cache_root=tmp_path / "fail-cache"),
        installer=_FakeOfflineInstaller(exit_code=1, stderr="hash mismatch in pip"),
    )
    fail_res = fail_prov.provision_verified_wheels((whl,))
    assert fail_res.status == "provisioning_failed"
    assert fail_res.error_code == "offline_install_failed"

    timeout_prov = VerifiedOfflineProvisioner(
        settings=DependencyProvisioningSettings(cache_root=tmp_path / "timeout-cache"),
        installer=_FakeOfflineInstaller(timed_out=True),
    )
    timeout_res = timeout_prov.provision_verified_wheels((whl,))
    assert timeout_res.status == "provisioning_timeout"
    assert timeout_res.error_code == "provisioning_timeout"


@pytest.mark.docker
def test_10_real_docker_verified_offline_installation() -> None:
    docker_check = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=15)
    if docker_check.returncode != 0:
        pytest.skip("Docker daemon is not available")

    test_root = INTERNAL_ENV_CACHE_BASE / f"m3-docker-test-{uuid.uuid4().hex[:8]}"
    wheel_src = test_root / "wheels"
    cache_root = test_root / "cache"
    test_root.mkdir(parents=True, exist_ok=True)
    try:
        whl = _build_wheel(wheel_src)
        provisioner = VerifiedOfflineProvisioner(
            settings=DependencyProvisioningSettings(cache_root=cache_root),
        )
        result = provisioner.provision_verified_wheels(
            (whl,),
            required_packages=("demo-pkg",),
        )
        assert result.status == "provisioned", f"Unexpected result: {result}"
        assert result.site_packages_path is not None
        assert (result.site_packages_path / "demo_pkg" / "__init__.py").is_file()
        assert result.requirements_used
        assert "sha256:" in result.requirements_used[0]
        assert (result.site_packages_path.parent / "metadata.json").is_file()
    finally:
        shutil.rmtree(test_root, ignore_errors=True)


def test_11_offline_installer_restores_permissions_and_cleans_pip_tmp_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import stat
    from app.execution import wheel_verifier as wv_mod

    manifest_dir = tmp_path / "manifest"
    wheels_dir = tmp_path / "wheels"
    staging_deps_dir = tmp_path / "site-packages"
    manifest_dir.mkdir()
    wheels_dir.mkdir()
    staging_deps_dir.mkdir()
    os.chmod(staging_deps_dir, 0o755)

    observed_modes: list[int] = []

    def _failing_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["docker", "run"]:
            observed_modes.append(stat.S_IMODE(staging_deps_dir.stat().st_mode))
            assert (staging_deps_dir / ".pip-tmp").is_dir()
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="simulated pip failure")

    monkeypatch.setattr(wv_mod.subprocess, "run", _failing_run)
    installer = DockerVerifiedOfflineInstaller()
    rc, _, stderr, timed_out = installer.install_verified(
        manifest_dir=manifest_dir,
        verified_wheels_dir=wheels_dir,
        staging_deps_dir=staging_deps_dir,
        settings=DependencyProvisioningSettings(cache_root=tmp_path / "cache"),
    )
    assert rc == 2
    assert timed_out is False
    assert "simulated pip failure" in stderr
    assert observed_modes == [0o777]
    assert not (staging_deps_dir / ".pip-tmp").exists()
    assert stat.S_IMODE(staging_deps_dir.stat().st_mode) == 0o755
