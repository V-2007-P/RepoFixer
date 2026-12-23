"""Focused unit tests for Milestone 2B PythonEnvironmentProvisioner and DockerProvisioningRunner."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import pytest

from app.core.config import DEFAULT_PINNED_PYTHON_IMAGE, DependencyProvisioningSettings
from app.execution.dependencies import (
    DependencySpec,
    ManifestDiagnostic,
    ParsedDependencyManifest,
)
from app.execution.provisioner import (
    BuilderEnvironmentProfile,
    DockerProvisioningRunner,
    PythonEnvironmentProvisioner,
    compute_wheelhouse_identity,
)


def _parsed_with_reqs(reqs: tuple[str, ...], *, lock_hashes: dict[str, str] | None = None) -> ParsedDependencyManifest:
    specs = tuple(
        DependencySpec(
            name=r.split("==")[0].split(">=")[0],
            normalized_name=r.split("==")[0].split(">=")[0].lower(),
            specifier="",
            group="runtime",
            source_manifest="requirements.txt",
        )
        for r in reqs
    )
    return ParsedDependencyManifest(
        manifests_found=("requirements.txt",),
        lockfile_hashes=lock_hashes or {},
        runtime_deps=specs,
        resolved_requirements=reqs,
        is_provisionable=True,
        has_external_dependencies=bool(reqs),
    )


class _FakeProvisioningRunner:
    def __init__(
        self,
        *,
        exit_code: int = 0,
        stdout: str = "",
        stderr: str = "",
        timed_out: bool = False,
        delay: float = 0.0,
        profile: BuilderEnvironmentProfile | None = None,
        fail_probe: bool = False,
    ) -> None:
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out
        self.delay = delay
        self.profile = profile or BuilderEnvironmentProfile(
            python_abi="cp312-cp312",
            pip_version="24.3",
            cpu_arch="x86_64",
            sys_platform="linux",
            os_name="posix",
            python_version="3.12",
        )
        self.fail_probe = fail_probe
        self.probe_calls = 0
        self.calls: list[dict[str, object]] = []
        self._lock = threading.Lock()

    def probe_environment(self, settings: DependencyProvisioningSettings) -> BuilderEnvironmentProfile:
        with self._lock:
            self.probe_calls += 1
        if self.fail_probe:
            raise RuntimeError("docker probe failed: image unavailable")
        return self.profile

    def run(
        self,
        *,
        manifest_dir: Path,
        staging_deps_dir: Path,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        req_text = (manifest_dir / "resolved-requirements.txt").read_text(encoding="utf-8")
        with self._lock:
            self.calls.append({
                "manifest_files": [p.name for p in manifest_dir.iterdir()],
                "req_text": req_text,
                "staging_deps_dir": staging_deps_dir,
            })
        if self.delay > 0:
            time.sleep(self.delay)
        if self.exit_code == 0 and not self.timed_out:
            (staging_deps_dir / "dummy_pkg.py").write_text("VALUE = 42\n", encoding="utf-8")
        return self.exit_code, self.stdout, self.stderr, self.timed_out


def test_1_docker_provisioning_args_offline_default_and_network_opt_in(tmp_path: Path) -> None:
    manifest_dir = tmp_path / "manifests"
    staging_dir = tmp_path / "deps"
    wheelhouse = tmp_path / "wheelhouse"
    manifest_dir.mkdir()
    staging_dir.mkdir()
    wheelhouse.mkdir()

    runner = DockerProvisioningRunner()

    # Offline default -> --network none, --no-index, --only-binary=:all:, hardened flags
    offline_settings = DependencyProvisioningSettings(
        cache_root=tmp_path / "cache",
        trusted_wheelhouse_path=wheelhouse,
    )
    offline_args = runner.build_provisioning_args(
        container_name="prov-test",
        manifest_dir=manifest_dir,
        staging_deps_dir=staging_dir,
        settings=offline_settings,
    )
    joined = " ".join(offline_args)
    assert "--network none" in joined
    assert "--read-only" in offline_args
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges:true" in joined
    assert "--user 65534:65534" in joined
    assert "--only-binary=:all:" in offline_args
    assert "--no-index" in offline_args
    assert "/wheelhouse:ro" in joined
    assert "/manifests:ro" in joined
    assert "/deps:rw" in joined
    assert "/workspace" not in joined

    # Network opt-in -> --network bridge and restricted to https://pypi.org/simple
    net_settings = DependencyProvisioningSettings(
        cache_root=tmp_path / "cache",
        allow_network_provisioning=True,
    )
    net_args = runner.build_provisioning_args(
        container_name="prov-net",
        manifest_dir=manifest_dir,
        staging_deps_dir=staging_dir,
        settings=net_settings,
    )
    net_joined = " ".join(net_args)
    assert "--network bridge" in net_joined
    assert "--index-url https://pypi.org/simple" in net_joined
    assert "--only-binary=:all:" in net_args

    # Rejects non-PyPI index URL and /Volumes cache root
    with pytest.raises(ValueError, match="pypi.org"):
        runner.build_provisioning_args(
            container_name="prov-bad",
            manifest_dir=manifest_dir,
            staging_deps_dir=staging_dir,
            settings=DependencyProvisioningSettings(
                cache_root=tmp_path / "cache",
                allow_network_provisioning=True,
                allowed_index_url="https://evil.example.com/simple",
            ),
        )
    with pytest.raises(ValueError):
        DependencyProvisioningSettings(cache_root=Path("/Volumes/Untitled/cache"))


def test_2_cache_key_differentiation_and_cache_hits(tmp_path: Path) -> None:
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    settings = DependencyProvisioningSettings(
        cache_root=tmp_path / "cache",
        trusted_wheelhouse_path=wheelhouse,
    )
    fake = _FakeProvisioningRunner()
    prov = PythonEnvironmentProvisioner(settings=settings, runner=fake)

    k1 = prov.compute_cache_key(("numpy==1.26.4",), {"uv.lock": "aaa"})
    k2 = prov.compute_cache_key(("numpy==2.0.0",), {"uv.lock": "aaa"})
    k3 = prov.compute_cache_key(("numpy==1.26.4",), {"uv.lock": "bbb"})
    arm_profile = BuilderEnvironmentProfile(
        python_abi="cp312-cp312",
        pip_version="24.3",
        cpu_arch="arm64",
    )
    k_arm = prov.compute_cache_key(("numpy==1.26.4",), {"uv.lock": "aaa"}, builder_profile=arm_profile)
    assert len({k1, k2, k3, k_arm}) == 4

    parsed = _parsed_with_reqs(("numpy==1.26.4",), lock_hashes={"uv.lock": "aaa"})
    first = prov.provision(parsed)
    assert first.status == "provisioned"
    assert first.site_packages_path is not None and (first.site_packages_path / "dummy_pkg.py").exists()
    assert len(fake.calls) == 1
    assert fake.calls[0]["manifest_files"] == ["resolved-requirements.txt"]

    second = prov.provision(parsed)
    assert second.status == "cache_hit"
    assert second.cache_key == first.cache_key
    assert len(fake.calls) == 1


def test_3_single_flight_concurrency_and_independent_keys(tmp_path: Path) -> None:
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    settings = DependencyProvisioningSettings(
        cache_root=tmp_path / "cache",
        trusted_wheelhouse_path=wheelhouse,
    )
    fake = _FakeProvisioningRunner(delay=0.06)
    prov = PythonEnvironmentProvisioner(settings=settings, runner=fake)

    p_a = _parsed_with_reqs(("numpy==1.26.4",))
    p_b = _parsed_with_reqs(("flask==3.0.0",))

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures_a = [pool.submit(prov.provision, p_a) for _ in range(4)]
        future_b = pool.submit(prov.provision, p_b)
        res_a = [f.result() for f in futures_a]
        res_b = future_b.result()

    assert len(fake.calls) == 2
    assert sum(1 for r in res_a if r.status == "provisioned") == 1
    assert sum(1 for r in res_a if r.status == "cache_hit") == 3
    assert res_b.status == "provisioned"


def test_4_failure_timeout_cleanup_and_corrupt_cache_rejection(tmp_path: Path) -> None:
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    cache_root = tmp_path / "cache"
    settings = DependencyProvisioningSettings(
        cache_root=cache_root,
        trusted_wheelhouse_path=wheelhouse,
    )
    parsed = _parsed_with_reqs(("missingpkg==1.0.0",))

    # Missing distribution -> dependency_unavailable + no temp dirs left behind
    fake_missing = _FakeProvisioningRunner(exit_code=1, stderr="ERROR: No matching distribution found for missingpkg==1.0.0")
    res_missing = PythonEnvironmentProvisioner(settings=settings, runner=fake_missing).provision(parsed)
    assert res_missing.status == "dependency_unavailable"
    assert list(cache_root.iterdir()) == []

    # Timeout -> provisioning_timeout + cleanup
    fake_to = _FakeProvisioningRunner(exit_code=124, timed_out=True, stderr="timed out")
    res_to = PythonEnvironmentProvisioner(settings=settings, runner=fake_to).provision(parsed)
    assert res_to.status == "provisioning_timeout"
    assert list(cache_root.iterdir()) == []

    # Corrupt cache entry is rejected and re-provisioned cleanly
    fake_ok = _FakeProvisioningRunner()
    prov = PythonEnvironmentProvisioner(settings=settings, runner=fake_ok)
    ok = prov.provision(parsed)
    assert ok.status == "provisioned"
    assert ok.cache_key is not None
    (cache_root / ok.cache_key / "metadata.json").write_text("{corrupt", encoding="utf-8")

    reprov = prov.provision(parsed)
    assert reprov.status == "provisioned"
    assert len(fake_ok.calls) == 2


def test_5_cache_eviction_and_precheck_outcomes(tmp_path: Path) -> None:
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    cache_root = tmp_path / "cache"
    settings = DependencyProvisioningSettings(
        cache_root=cache_root,
        trusted_wheelhouse_path=wheelhouse,
        max_cache_entries=2,
    )
    fake = _FakeProvisioningRunner()
    prov = PythonEnvironmentProvisioner(settings=settings, runner=fake)

    prov.provision(_parsed_with_reqs(("pkg1==1.0",)))
    time.sleep(0.01)
    prov.provision(_parsed_with_reqs(("pkg2==1.0",)))
    time.sleep(0.01)
    prov.provision(_parsed_with_reqs(("pkg3==1.0",)))

    dirs = [d for d in cache_root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    assert len(dirs) == 2

    # Offline without wheelhouse -> dependency_unavailable
    no_wh = PythonEnvironmentProvisioner(
        settings=DependencyProvisioningSettings(cache_root=cache_root),
        runner=fake,
    ).provision(_parsed_with_reqs(("numpy==1.26.4",)))
    assert no_wh.status == "dependency_unavailable"

    # Conflict / unsupported pass-through
    conflict = prov.provision(
        ParsedDependencyManifest(
            conflicts=(
                ManifestDiagnostic(code="dependency_conflict", severity="blocking", message="conflict"),
            )
        )
    )
    assert conflict.status == "dependency_conflict"

    unsupported = prov.provision(
        ParsedDependencyManifest(
            unsupported_diagnostics=(
                ManifestDiagnostic(code="dynamic_setup_py", severity="blocking", message="dynamic"),
            )
        )
    )
    assert unsupported.status == "unsupported_dependency"


def test_6_active_lease_prevents_eviction_and_releases_on_exception(tmp_path: Path) -> None:
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    cache_root = tmp_path / "cache"
    settings = DependencyProvisioningSettings(
        cache_root=cache_root,
        trusted_wheelhouse_path=wheelhouse,
        max_cache_entries=2,
    )
    fake = _FakeProvisioningRunner()
    prov = PythonEnvironmentProvisioner(settings=settings, runner=fake)

    res1 = prov.provision(_parsed_with_reqs(("pkg1==1.0",)), pin_lease=True)
    assert res1.cache_key is not None
    assert prov.active_lease_count(res1.cache_key) == 1
    time.sleep(0.01)
    res2 = prov.provision(_parsed_with_reqs(("pkg2==1.0",)))
    assert res2.cache_key is not None
    time.sleep(0.01)

    # Provisioning pkg3 exceeds max_cache_entries=2; pkg1 is oldest but pinned, so pkg2 must be evicted.
    res3 = prov.provision(_parsed_with_reqs(("pkg3==1.0",)))
    assert res3.cache_key is not None
    assert (cache_root / res1.cache_key).exists()
    assert not (cache_root / res2.cache_key).exists()
    assert (cache_root / res3.cache_key).exists()

    # Release lease via context manager and verify cleanup even on exception.
    prov.release_lease(res1.cache_key)
    assert prov.active_lease_count(res1.cache_key) == 0

    with pytest.raises(RuntimeError, match="boom"):
        with prov.lease(res1.cache_key):
            assert prov.active_lease_count(res1.cache_key) == 1
            raise RuntimeError("boom")
    assert prov.active_lease_count(res1.cache_key) == 0

    # Concurrent provisioning while pkg1 is leased must never delete pkg1.
    prov.acquire_lease(res1.cache_key)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(prov.provision, _parsed_with_reqs((f"c_pkg_{i}==1.0",))) for i in range(6)]
            for f in futs:
                assert f.result().status in {"provisioned", "cache_hit"}
        assert (cache_root / res1.cache_key).exists()
    finally:
        prov.release_lease(res1.cache_key)


def test_7_builder_probe_args_caching_and_failure_diagnostic(tmp_path: Path) -> None:
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    settings = DependencyProvisioningSettings(
        cache_root=tmp_path / "cache",
        trusted_wheelhouse_path=wheelhouse,
    )
    docker_runner = DockerProvisioningRunner()
    probe_args = docker_runner.build_probe_args(container_name="probe-test", settings=settings)
    probe_joined = " ".join(probe_args)
    assert "--network none" in probe_joined
    assert "--read-only" in probe_args
    assert "--cap-drop ALL" in probe_joined
    assert "--security-opt no-new-privileges:true" in probe_joined
    assert "--user 65534:65534" in probe_joined
    assert DEFAULT_PINNED_PYTHON_IMAGE in probe_args
    assert "-v" not in probe_args

    # Successful probe is cached in memory by immutable builder image digest.
    fake = _FakeProvisioningRunner()
    prov = PythonEnvironmentProvisioner(settings=settings, runner=fake)
    assert prov.provision(_parsed_with_reqs(("pkg1==1.0",))).status == "provisioned"
    assert prov.provision(_parsed_with_reqs(("pkg2==1.0",))).status == "provisioned"
    assert fake.probe_calls == 1

    # Probe failure must fail cleanly instead of falling back to static defaults.
    failing_prov = PythonEnvironmentProvisioner(
        settings=settings,
        runner=_FakeProvisioningRunner(fail_probe=True),
    )
    failed = failing_prov.provision(_parsed_with_reqs(("pkg1==1.0",)))
    assert failed.status == "provisioning_failed"
    assert "probe" in (failed.message or "").lower()


def test_8_metadata_mismatch_and_escaping_symlink_rejection(tmp_path: Path) -> None:
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    cache_root = tmp_path / "cache"
    settings = DependencyProvisioningSettings(
        cache_root=cache_root,
        trusted_wheelhouse_path=wheelhouse,
    )
    fake = _FakeProvisioningRunner()
    prov = PythonEnvironmentProvisioner(settings=settings, runner=fake)
    parsed = _parsed_with_reqs(("numpy==1.26.4",))

    first = prov.provision(parsed)
    assert first.status == "provisioned"
    assert first.cache_key is not None
    meta_path = cache_root / first.cache_key / "metadata.json"

    for field_name, bad_val in (
        ("cpu_arch", "arm64"),
        ("os_platform", "win32"),
        ("pip_version", "23.0"),
        ("package_source_identity", "network:https://evil.example.com"),
    ):
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        data[field_name] = bad_val
        meta_path.write_text(json.dumps(data), encoding="utf-8")
        res = prov.provision(parsed)
        assert res.status == "provisioned", f"expected cache invalidation for {field_name}"

    # Escaping symlink inside site-packages/ must invalidate cache hit.
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")
    assert first.site_packages_path is not None
    (first.site_packages_path / "escape_link.py").symlink_to(outside_file)
    after_symlink = prov.provision(parsed)
    assert after_symlink.status == "provisioned"
    assert not (after_symlink.site_packages_path / "escape_link.py").exists()


def test_9_wheelhouse_content_hash_invalidates_cache_key(tmp_path: Path) -> None:
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    whl = wheelhouse / "numpy-1.26.4-cp312-cp312-linux_x86_64.whl"
    whl.write_bytes(b"wheel-bytes-v1")

    settings = DependencyProvisioningSettings(
        cache_root=tmp_path / "cache",
        trusted_wheelhouse_path=wheelhouse,
    )
    fake = _FakeProvisioningRunner()
    prov = PythonEnvironmentProvisioner(settings=settings, runner=fake)
    parsed = _parsed_with_reqs(("numpy==1.26.4",))

    id_v1 = compute_wheelhouse_identity(wheelhouse)
    res1 = prov.provision(parsed)
    assert res1.status == "provisioned"

    whl.write_bytes(b"wheel-bytes-v2-modified")
    id_v2 = compute_wheelhouse_identity(wheelhouse)
    assert id_v1 != id_v2

    res2 = prov.provision(parsed)
    assert res2.status == "provisioned"
    assert res2.cache_key != res1.cache_key


def test_10_m1_error_taxonomy_and_canonical_requirements(tmp_path: Path) -> None:
    from app.execution.dependencies import canonicalize_requirements

    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    cache_root = tmp_path / "cache"
    fake = _FakeProvisioningRunner()

    # 1. network_provisioning_disabled error_code when offline & no wheelhouse
    prov_no_wh = PythonEnvironmentProvisioner(
        settings=DependencyProvisioningSettings(cache_root=cache_root, allow_network_provisioning=False),
        runner=fake,
    )
    res_net_off = prov_no_wh.provision(_parsed_with_reqs(("pytest==8.3.5",)))
    assert res_net_off.status == "dependency_unavailable"
    assert res_net_off.error_code == "network_provisioning_disabled"

    # 2. invalid_manifest status & error_code for malformed_manifest or is_provisionable=False
    prov = PythonEnvironmentProvisioner(
        settings=DependencyProvisioningSettings(cache_root=cache_root, trusted_wheelhouse_path=wheelhouse),
        runner=fake,
    )
    res_mal = prov.provision(
        ParsedDependencyManifest(
            unsupported_diagnostics=(
                ManifestDiagnostic(code="malformed_manifest", severity="blocking", message="Malformed pyproject.toml"),
            ),
            is_provisionable=False,
        )
    )
    assert res_mal.status == "invalid_manifest"
    assert res_mal.error_code == "invalid_manifest"

    res_unprov = prov.provision(ParsedDependencyManifest(is_provisionable=False))
    assert res_unprov.status == "invalid_manifest"
    assert res_unprov.error_code == "invalid_manifest"

    # 3. Canonical requirements normalize names, extras, spacing, and order
    c1 = canonicalize_requirements(("Pytest_Repeat >= 0.9", "Docopt[Z,a] == 0.6.2", "pytest-repeat>=0.9"))
    c2 = canonicalize_requirements(("docopt[a,z]==0.6.2", "pytest.repeat>=0.9"))
    assert c1 == ("docopt[a,z]==0.6.2", "pytest-repeat>=0.9")
    assert c1 == c2
    assert prov.compute_cache_key(c1, {}) == prov.compute_cache_key(("Pytest_Repeat >= 0.9", "Docopt[Z,a] == 0.6.2"), {})
