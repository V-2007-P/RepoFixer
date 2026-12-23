"""Phase 1 security regression tests: per-wheel lockfile SHA-256 verification and --pull=never."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

import pytest

from app.core.config import DependencyProvisioningSettings
from app.execution.models import DockerExecutionConfig
from app.execution.command_selector import ALLOWED_TEST_COMMANDS, TestCommandSelection
from app.execution.dependencies import PythonDependencyManifestParser
from app.execution.docker_runner import DockerTestRunner
from app.execution.hybrid_provisioner import HybridDependencyProvisioner
from app.execution.provisioner import BuilderEnvironmentProfile, DockerProvisioningRunner
from app.execution.wheel_downloader import IsolatedWheelDownloader, WheelDownloadResult, DockerWheelDownloader
from app.execution.wheel_verifier import DockerVerifiedOfflineInstaller, IndependentWheelVerifier, VerifiedOfflineProvisioner


def _make_wheel(directory: Path, name: str, version: str, extra_content: str = "x = 1\n") -> tuple[Path, str]:
    filename = f"{name}-{version}-py3-none-any.whl"
    path = directory / filename
    dist_info = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{name}/__init__.py", extra_content)
        zf.writestr(f"{dist_info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        zf.writestr(f"{dist_info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        zf.writestr(f"{dist_info}/RECORD", "")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, digest


class _FakeDownloader(IsolatedWheelDownloader):
    def __init__(self, wheels: tuple[Path, ...]) -> None:
        self._wheels = wheels

    def download(self, parsed, *, extra_requirements=()) -> WheelDownloadResult:  # type: ignore[override]
        return WheelDownloadResult(
            status="downloaded",
            error_code="none",
            wheel_paths=self._wheels,
            requirements_used=parsed.resolved_requirements,
        )


class _FakeInstallRunner:
    def install_verified(self, *, manifest_dir, verified_wheels_dir, staging_deps_dir, settings):
        (staging_deps_dir / "demo_pkg").mkdir(parents=True, exist_ok=True)
        (staging_deps_dir / "demo_pkg" / "__init__.py").write_text("ok = True\n", encoding="utf-8")
        return 0, "installed", "", False


def _profile() -> BuilderEnvironmentProfile:
    return BuilderEnvironmentProfile(
        python_abi="cp312-cp312",
        python_version="3.12.0",
        cpu_arch="x86_64",
        sys_platform="linux",
        os_name="posix",
        pip_version="24.0",
    )


def _run_hybrid_with_repo(tmp_path: Path, repo: Path, wheel_path: Path) -> tuple[str, str]:
    settings = DependencyProvisioningSettings(
        allow_network_provisioning=True,
        cache_root=tmp_path / "cache",
        wheelhouse_cache_root=tmp_path / "wh_cache",
    )
    verifier = IndependentWheelVerifier()
    offline_prov = VerifiedOfflineProvisioner(
        settings=settings,
        verifier=verifier,
        installer=_FakeInstallRunner(),
    )
    offline_prov._probed_by_digest[settings.builder_image] = _profile()
    hybrid = HybridDependencyProvisioner(
        settings=settings,
        wheel_downloader=_FakeDownloader((wheel_path,)),
        verifier=verifier,
        verified_provisioner=offline_prov,
    )
    parsed = PythonDependencyManifestParser().parse(repo)
    assert parsed.is_provisionable, parsed
    outcome = hybrid.provision(parsed, repository_id="repo-1", commit_sha="deadbeef" * 5, pin_lease=False)
    return outcome.provisioning_result.status, outcome.provisioning_result.error_code


def test_uv_lock_per_wheel_hash_enforced_and_tampered_rejected(tmp_path: Path) -> None:
    wheels_dir = tmp_path / "dl"
    wheels_dir.mkdir()
    good_wheel, good_sha = _make_wheel(wheels_dir, "demo_pkg", "1.0.0", "ok = 1\n")
    alt_sha = hashlib.sha256(b"other-platform-wheel").hexdigest()

    repo = tmp_path / "repo_uv"
    repo.mkdir()
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "app"\nversion = "0.1.0"\ndependencies = ["demo-pkg==1.0.0"]\n',
        encoding="utf-8",
    )
    (repo / "uv.lock").write_text(
        "\n".join(
            [
                "version = 1",
                "[[package]]",
                'name = "app"',
                'version = "0.1.0"',
                'dependencies = [{ name = "demo-pkg" }]',
                "",
                "[[package]]",
                'name = "demo-pkg"',
                'version = "1.0.0"',
                'groups = ["main"]',
                'source = { registry = "https://pypi.org/simple" }',
                "wheels = [",
                f'  {{ url = "https://files.pythonhosted.org/a.whl", hash = "sha256:{alt_sha}" }},',
                f'  {{ url = "https://files.pythonhosted.org/b.whl", hash = "sha256:{good_sha}" }},',
                "]",
            ]
        ),
        encoding="utf-8",
    )

    # Matching one of multiple allowed hashes succeeds.
    status, err = _run_hybrid_with_repo(tmp_path / "run_ok", repo, good_wheel)
    assert status == "provisioned", (status, err)

    # Tampered wheel with different SHA-256 is rejected even if uv.lock file hash is unchanged.
    tampered_dir = tmp_path / "tampered"
    tampered_dir.mkdir()
    tampered_wheel, _ = _make_wheel(tampered_dir, "demo_pkg", "1.0.0", "evil = 1\n")
    status_bad, err_bad = _run_hybrid_with_repo(tmp_path / "run_bad", repo, tampered_wheel)
    assert status_bad == "provisioning_failed"
    assert err_bad == "wheel_hash_mismatch"


def test_poetry_lock_per_wheel_hash_enforced_and_tampered_rejected(tmp_path: Path) -> None:
    wheels_dir = tmp_path / "dl"
    wheels_dir.mkdir()
    good_wheel, good_sha = _make_wheel(wheels_dir, "demo_pkg", "1.0.0", "ok = 1\n")

    repo = tmp_path / "repo_poetry"
    repo.mkdir()
    (repo / "pyproject.toml").write_text(
        '[tool.poetry]\nname = "app"\nversion = "0.1.0"\n[tool.poetry.dependencies]\npython = "^3.12"\ndemo-pkg = "1.0.0"\n',
        encoding="utf-8",
    )
    (repo / "poetry.lock").write_text(
        "\n".join(
            [
                "[[package]]",
                'name = "demo-pkg"',
                'version = "1.0.0"',
                'groups = ["main"]',
                "files = [",
                f'  {{ file = "demo_pkg-1.0.0-py3-none-any.whl", hash = "sha256:{good_sha}" }},',
                "]",
                "[metadata]",
                'lock-version = "2.0"',
            ]
        ),
        encoding="utf-8",
    )

    status, err = _run_hybrid_with_repo(tmp_path / "run_ok", repo, good_wheel)
    assert status == "provisioned", (status, err)

    tampered_dir = tmp_path / "tampered"
    tampered_dir.mkdir()
    tampered_wheel, _ = _make_wheel(tampered_dir, "demo_pkg", "1.0.0", "evil = 1\n")
    status_bad, err_bad = _run_hybrid_with_repo(tmp_path / "run_bad", repo, tampered_wheel)
    assert status_bad == "provisioning_failed"
    assert err_bad == "wheel_hash_mismatch"


def test_pipfile_lock_per_wheel_hash_enforced_and_tampered_rejected(tmp_path: Path) -> None:
    wheels_dir = tmp_path / "dl"
    wheels_dir.mkdir()
    good_wheel, good_sha = _make_wheel(wheels_dir, "demo_pkg", "1.0.0", "ok = 1\n")

    repo = tmp_path / "repo_pipenv"
    repo.mkdir()
    (repo / "Pipfile").write_text('[packages]\ndemo-pkg = "==1.0.0"\n', encoding="utf-8")
    (repo / "Pipfile.lock").write_text(
        json.dumps(
            {
                "_meta": {"hash": {"sha256": "0" * 64}},
                "default": {"demo-pkg": {"version": "==1.0.0", "hashes": [f"sha256:{good_sha}"]}},
                "develop": {},
            }
        ),
        encoding="utf-8",
    )

    status, err = _run_hybrid_with_repo(tmp_path / "run_ok", repo, good_wheel)
    assert status == "provisioned", (status, err)

    tampered_dir = tmp_path / "tampered"
    tampered_dir.mkdir()
    tampered_wheel, _ = _make_wheel(tampered_dir, "demo_pkg", "1.0.0", "evil = 1\n")
    status_bad, err_bad = _run_hybrid_with_repo(tmp_path / "run_bad", repo, tampered_wheel)
    assert status_bad == "provisioning_failed"
    assert err_bad == "wheel_hash_mismatch"


def test_all_docker_run_commands_enforce_pull_never(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    manifest = tmp_path / "manifest"
    deps = tmp_path / "deps"
    wheels = tmp_path / "wheels"
    for d in (ws, manifest, deps, wheels):
        d.mkdir()

    runner = DockerTestRunner()
    exec_args = runner.build_docker_args(
        container_name="c1",
        workspace_path=ws,
        selection=TestCommandSelection(supported=True, framework="pytest", command=ALLOWED_TEST_COMMANDS["pytest"], command_id="pytest"),
        config=DockerExecutionConfig(),
    )
    assert "--pull" in exec_args and exec_args[exec_args.index("--pull") + 1] == "never"

    settings = DependencyProvisioningSettings(allow_network_provisioning=True)
    prov_runner = DockerProvisioningRunner()
    probe_args = prov_runner.build_probe_args(container_name="c2", settings=settings)
    assert "--pull" in probe_args and probe_args[probe_args.index("--pull") + 1] == "never"

    prov_args = prov_runner.build_provisioning_args(
        container_name="c3",
        manifest_dir=manifest,
        staging_deps_dir=deps,
        settings=settings,
    )
    assert "--pull" in prov_args and prov_args[prov_args.index("--pull") + 1] == "never"

    dl_runner = DockerWheelDownloader()
    proxy_args = dl_runner.build_proxy_args(container_name="c4", network_name="net", settings=settings)
    assert "--pull" in proxy_args and proxy_args[proxy_args.index("--pull") + 1] == "never"

    dl_args = dl_runner.build_download_args(
        container_name="c5",
        manifest_dir=manifest,
        staging_wheels_dir=wheels,
        proxy_url="http://127.0.0.1:8888",
        settings=settings,
    )
    assert "--pull" in dl_args and dl_args[dl_args.index("--pull") + 1] == "never"

    inst = DockerVerifiedOfflineInstaller()
    inst_args = inst.build_install_args(
        container_name="c6",
        manifest_dir=manifest,
        verified_wheels_dir=wheels,
        staging_deps_dir=deps,
        settings=settings,
    )
    assert "--pull" in inst_args and inst_args[inst_args.index("--pull") + 1] == "never"


def test_missing_docker_image_returns_actionable_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    runner = DockerTestRunner()
    monkeypatch.setattr(runner, "_is_docker_available", lambda: True)
    monkeypatch.setattr(runner, "_force_remove_container", lambda _n: True)

    def _fake_subproc(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=["docker", "run"],
            returncode=125,
            stdout="",
            stderr="docker: Unable to find image 'python:3.12-slim@sha256:abc' locally",
        )

    monkeypatch.setattr(subprocess, "run", _fake_subproc)
    res = runner.run(
        ws,
        TestCommandSelection(supported=True, framework="pytest", command=ALLOWED_TEST_COMMANDS["pytest"], command_id="pytest"),
        DockerExecutionConfig(),
    )
    assert res.status == "infrastructure_failure"
    assert res.failure_category == "infrastructure_failure"
    assert "--pull=never" in res.stderr
    assert "Pre-pull the pinned image explicitly" in res.stderr
