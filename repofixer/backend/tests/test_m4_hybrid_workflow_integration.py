"""M4 integration tests for hybrid dependency provisioning in PatchExecutionWorkflow."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid
import zipfile

import pytest

from app.agents.models import CandidatePatch, Evidence, FixPlan, IssueAnalysis, PlannedChange
from app.api.schemas import RunExecutionResponse
from app.core.config import (
    DependencyProvisioningSettings,
    ExecutionSettings,
    INTERNAL_ENV_CACHE_BASE,
    INTERNAL_EXECUTION_BASE,
)
from app.execution.docker_runner import DockerTestRunner
from app.execution.hybrid_provisioner import (
    DependencyResolutionRecord,
    HybridDependencyProvisioner,
)
from app.execution.models import DockerExecutionConfig, TestCommandSelection, TestExecutionResult
from app.execution.provisioner import BuilderEnvironmentProfile, PythonEnvironmentProvisioner
from app.execution.wheel_downloader import IsolatedWheelDownloader
from app.execution.wheel_verifier import (
    IndependentWheelVerifier,
    VerifiedOfflineProvisioner,
    WheelVerificationPolicy,
)
from app.execution.workflow import PatchExecutionWorkflow
from app.models.execution import SqliteExecutionStore


_LINUX_CP312_PROFILE = BuilderEnvironmentProfile(
    python_abi="cp312-cp312",
    pip_version="25.0.1",
    cpu_arch="aarch64",
    sys_platform="linux",
    os_name="posix",
    python_version="3.12",
)


def _init_repo(
    repo_dir: Path,
    *,
    requirements_content: str = "demo-pkg==1.0.0\n",
    test_content: str = "import pytest\nfrom src.calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
) -> str:
    (repo_dir / "src").mkdir(parents=True, exist_ok=True)
    (repo_dir / "tests").mkdir(parents=True, exist_ok=True)
    (repo_dir / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo_dir / "tests" / "test_calc.py").write_text(test_content, encoding="utf-8")
    if requirements_content:
        (repo_dir / "requirements.txt").write_text(requirements_content, encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout.strip()


def _context(commit_sha: str) -> tuple[IssueAnalysis, tuple[Evidence, ...], FixPlan]:
    issue = IssueAnalysis(outcome="actionable", summary="fix calc", category="bug", keywords=("add",))
    evidence = (
        Evidence(
            repository_id="repo",
            commit_sha=commit_sha,
            path="src/calc.py",
            symbol_name="add",
            line_start=1,
            line_end=2,
            content="def add(a, b):\n    return a - b\n",
            score=1.0,
            rank=1,
        ),
    )
    plan = FixPlan(
        proposed_change="fix add",
        changes=(PlannedChange(path="src/calc.py", symbol_name="add", reason="bug"),),
    )
    return issue, evidence, plan


def _calc_patch() -> CandidatePatch:
    return CandidatePatch(
        unified_diff=(
            "diff --git a/src/calc.py b/src/calc.py\n"
            "--- a/src/calc.py\n"
            "+++ b/src/calc.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def add(a, b):\n"
            "-    return a - b\n"
            "+    return a + b\n"
        ),
        rationale="Use addition",
    )


def _build_wheel(
    directory: Path,
    *,
    filename: str = "demo_pkg-1.0.0-py3-none-any.whl",
    metadata_name: str = "demo-pkg",
    metadata_version: str = "1.0.0",
    extra_entries: tuple[tuple[str, bytes], ...] = (),
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    wheel_path = directory / filename
    dist_info = f"{metadata_name.replace('-', '_')}-{metadata_version}.dist-info"
    pkg_dir = metadata_name.replace("-", "_")
    files: dict[str, bytes] = {
        f"{pkg_dir}/__init__.py": b"__version__ = '1.0.0'\n",
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\nName: {metadata_name}\nVersion: {metadata_version}\n"
        ).encode("utf-8"),
        f"{dist_info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: repofixer-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ).encode("utf-8"),
    }
    for name, content in extra_entries:
        files[name] = content

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        record_rows: list[str] = []
        for rel_path, content in files.items():
            zf.writestr(rel_path, content)
            b64 = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode("ascii")
            record_rows.append(f"{rel_path},sha256={b64},{len(content)}")
        record_rows.append(f"{dist_info}/RECORD,,")
        zf.writestr(f"{dist_info}/RECORD", ("\n".join(record_rows) + "\n").encode("utf-8"))
    return wheel_path


class _FakeOfflineRunner:
    def __init__(self, *, exit_code: int = 0, stderr: str = "") -> None:
        self.exit_code = exit_code
        self.stderr = stderr
        self.calls: list[dict[str, object]] = []

    def probe_environment(self, settings: DependencyProvisioningSettings) -> BuilderEnvironmentProfile:
        return _LINUX_CP312_PROFILE

    def run(
        self,
        *,
        manifest_dir: Path,
        staging_deps_dir: Path,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        self.calls.append({"allow_network": settings.allow_network_provisioning})
        if self.exit_code == 0:
            (staging_deps_dir / "demo_pkg").mkdir(parents=True, exist_ok=True)
            (staging_deps_dir / "demo_pkg" / "__init__.py").write_text("OK = True\n", encoding="utf-8")
        return self.exit_code, "", self.stderr, False


class _FakeDownloadRunner:
    def __init__(
        self,
        *,
        wheels: tuple[Path, ...] = (),
        exit_code: int = 0,
        stderr: str = "",
        timed_out: bool = False,
        raise_exc: Exception | None = None,
    ) -> None:
        self.wheels = wheels
        self.exit_code = exit_code
        self.stderr = stderr
        self.timed_out = timed_out
        self.raise_exc = raise_exc
        self.calls: list[dict[str, object]] = []

    def download(
        self,
        *,
        manifest_dir: Path,
        staging_wheels_dir: Path,
        proxy_url: str,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        self.calls.append({"proxy_url": proxy_url, "staging_wheels_dir": staging_wheels_dir})
        if self.raise_exc is not None:
            raise self.raise_exc
        if self.exit_code == 0 and not self.timed_out:
            for whl in self.wheels:
                dest = staging_wheels_dir / whl.name
                shutil.copy2(whl, dest)
                os.chmod(dest, 0o444)
        return self.exit_code, "", self.stderr, self.timed_out


class _FakeVerifiedInstallRunner:
    def __init__(
        self,
        *,
        exit_code: int = 0,
        stderr: str = "",
        timed_out: bool = False,
    ) -> None:
        self.exit_code = exit_code
        self.stderr = stderr
        self.timed_out = timed_out
        self.calls: list[dict[str, object]] = []

    def probe_environment(self, settings: DependencyProvisioningSettings) -> BuilderEnvironmentProfile:
        return _LINUX_CP312_PROFILE

    def install_verified(
        self,
        *,
        manifest_dir: Path,
        verified_wheels_dir: Path,
        staging_deps_dir: Path,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        self.calls.append({"verified_wheels": sorted(p.name for p in verified_wheels_dir.iterdir())})
        if self.exit_code == 0 and not self.timed_out:
            (staging_deps_dir / "demo_pkg").mkdir(parents=True, exist_ok=True)
            (staging_deps_dir / "demo_pkg" / "__init__.py").write_text("VERIFIED = True\n", encoding="utf-8")
        return self.exit_code, "", self.stderr, self.timed_out


class _RecordingTestRunner:
    def __init__(self, outcome: TestExecutionResult | None = None, *, raise_exc: Exception | None = None) -> None:
        self.outcome = outcome or TestExecutionResult(
            status="passed",
            exit_code=0,
            stdout="1 passed",
            duration_seconds=0.1,
            container_cleaned=True,
        )
        self.raise_exc = raise_exc
        self.calls: list[DockerExecutionConfig] = []

    def run(
        self,
        workspace_path: Path,
        selection: TestCommandSelection,
        config: DockerExecutionConfig,
    ) -> TestExecutionResult:
        assert config.network_mode == "none"
        self.calls.append(config)
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.outcome


def _make_hybrid_workflow(
    tmp_path: Path,
    *,
    allow_network: bool = True,
    with_wheelhouse: bool = False,
    offline_runner: _FakeOfflineRunner | None = None,
    download_runner: _FakeDownloadRunner | None = None,
    install_runner: _FakeVerifiedInstallRunner | None = None,
    test_runner: _RecordingTestRunner | None = None,
    policy: WheelVerificationPolicy | None = None,
) -> tuple[PatchExecutionWorkflow, HybridDependencyProvisioner, _RecordingTestRunner]:
    cache_root = tmp_path / "cache"
    wh = (tmp_path / "wheelhouse") if with_wheelhouse else None
    if wh is not None:
        wh.mkdir(parents=True, exist_ok=True)
    prov_settings = DependencyProvisioningSettings(
        cache_root=cache_root,
        trusted_wheelhouse_path=wh,
        allow_network_provisioning=allow_network,
    )
    off_prov = PythonEnvironmentProvisioner(
        settings=prov_settings.model_copy(update={"allow_network_provisioning": False}),
        runner=offline_runner or _FakeOfflineRunner(),
    )
    dl = IsolatedWheelDownloader(
        settings=prov_settings,
        runner=download_runner or _FakeDownloadRunner(),
    )
    ver_policy = policy or WheelVerificationPolicy()
    verifier = IndependentWheelVerifier(ver_policy)
    ver_prov = VerifiedOfflineProvisioner(
        settings=prov_settings,
        verifier=verifier,
        installer=install_runner or _FakeVerifiedInstallRunner(),
    )
    hybrid = HybridDependencyProvisioner(
        settings=prov_settings,
        offline_provisioner=off_prov,
        wheel_downloader=dl,
        verified_provisioner=ver_prov,
        verifier=verifier,
        policy=ver_policy,
    )
    tr = test_runner or _RecordingTestRunner()
    wf = PatchExecutionWorkflow(
        settings=ExecutionSettings(workspace_root=INTERNAL_EXECUTION_BASE / f"test-m4-{uuid.uuid4().hex[:8]}"),
        hybrid_provisioner=hybrid,
        provisioning_settings=prov_settings,
        runner=tr,
    )
    return wf, hybrid, tr


def test_1_network_enabled_cache_miss_and_subsequent_cache_hit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, ev, plan = _context(sha)

    whl = _build_wheel(tmp_path / "upstream")
    dl_runner = _FakeDownloadRunner(wheels=(whl,))
    inst_runner = _FakeVerifiedInstallRunner()
    wf, hybrid, tr = _make_hybrid_workflow(
        tmp_path,
        allow_network=True,
        with_wheelhouse=False,
        download_runner=dl_runner,
        install_runner=inst_runner,
    )

    # First run: cache miss -> M2 download -> M3 verify -> M3 offline install -> record persisted -> M4 test run
    rep1 = wf.run(
        repository_id="repo-1",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_calc_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=ev,
    )
    assert rep1.final_status == "success"
    assert rep1.execution_status == "passed"
    assert len(dl_runner.calls) == 1
    assert len(inst_runner.calls) == 1
    assert len(tr.calls) == 1
    assert tr.calls[0].network_mode == "none"
    assert tr.calls[0].provisioned_env_path is not None
    assert rep1.dependency_resolution_record is not None
    assert rep1.dependency_resolution_record["provisioning_mode"] == "hybrid_verified_download"
    assert rep1.dependency_resolution_record["resolved_packages"][0]["package_name"] == "demo-pkg"
    assert len(rep1.dependency_resolution_record["resolved_packages"][0]["sha256"]) == 64
    assert hybrid.active_lease_count(rep1.dependency_resolution_record["cache_key"]) == 0

    # Staging dir from M2 download was cleaned up.
    dl_staging = dl_runner.calls[0]["staging_wheels_dir"]
    assert isinstance(dl_staging, Path) and not dl_staging.exists()

    # Second run: valid cache hit -> NO download, NO reinstall!
    rep2 = wf.run(
        repository_id="repo-1",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_calc_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=ev,
    )
    assert rep2.final_status == "success"
    assert rep2.provisioning_status == "cache_hit"
    assert len(dl_runner.calls) == 1
    assert len(inst_runner.calls) == 1
    assert len(tr.calls) == 2


def test_2_offline_wheelhouse_cache_miss_skips_network_download(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, ev, plan = _context(sha)

    off_runner = _FakeOfflineRunner(exit_code=0)
    dl_runner = _FakeDownloadRunner()
    wf, _, tr = _make_hybrid_workflow(
        tmp_path,
        allow_network=True,
        with_wheelhouse=True,
        offline_runner=off_runner,
        download_runner=dl_runner,
    )

    rep = wf.run(
        repository_id="repo-wh",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_calc_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=ev,
    )
    assert rep.final_status == "success"
    assert len(off_runner.calls) == 1
    assert off_runner.calls[0]["allow_network"] is False
    assert len(dl_runner.calls) == 0
    assert len(tr.calls) == 1
    assert rep.dependency_resolution_record is not None
    assert rep.dependency_resolution_record["provisioning_mode"] == "offline_wheelhouse"


def test_3_network_disabled_cache_miss_returns_typed_blocked_outcome(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, ev, plan = _context(sha)

    dl_runner = _FakeDownloadRunner()
    wf, _, tr = _make_hybrid_workflow(
        tmp_path,
        allow_network=False,
        with_wheelhouse=False,
        download_runner=dl_runner,
    )

    rep = wf.run(
        repository_id="repo-off",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_calc_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=ev,
    )
    assert rep.final_status == "blocked"
    assert rep.failure_category == "dependency_unavailable"
    assert rep.provisioning_error_code == "network_provisioning_disabled"
    assert rep.execution_status == "not_run"
    assert len(dl_runner.calls) == 0
    assert len(tr.calls) == 0


def test_4_corrupted_resolution_record_rejected_and_safely_rebuilt(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, ev, plan = _context(sha)

    whl = _build_wheel(tmp_path / "upstream")
    dl_runner = _FakeDownloadRunner(wheels=(whl,))
    inst_runner = _FakeVerifiedInstallRunner()
    wf, _, _ = _make_hybrid_workflow(
        tmp_path,
        allow_network=True,
        download_runner=dl_runner,
        install_runner=inst_runner,
    )

    rep1 = wf.run(
        repository_id="repo-corrupt",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_calc_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=ev,
    )
    assert rep1.final_status == "success"

    # Tamper with persisted resolution record digest.
    record_files = list((tmp_path / "cache" / "resolution-records").glob("*.json"))
    assert len(record_files) == 1
    data = json.loads(record_files[0].read_text(encoding="utf-8"))
    data["record_digest"] = "0" * 64
    record_files[0].write_text(json.dumps(data), encoding="utf-8")

    # Next run rejects tampered record and rebuilds cleanly.
    rep2 = wf.run(
        repository_id="repo-corrupt",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_calc_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=ev,
    )
    assert rep2.final_status == "success"
    assert rep2.provisioning_status in {"provisioned", "cache_hit"}
    assert len(dl_runner.calls) == 2
    rebuilt_record = DependencyResolutionRecord.model_validate_json(record_files[0].read_text(encoding="utf-8"))
    assert rebuilt_record.verify_digest() is True

    # Policy change invalidates resolution record & rebuilds.
    wf_strict, _, _ = _make_hybrid_workflow(
        tmp_path,
        allow_network=True,
        download_runner=dl_runner,
        install_runner=inst_runner,
        policy=WheelVerificationPolicy(max_wheel_bytes=10_000_000),
    )
    rep3 = wf_strict.run(
        repository_id="repo-corrupt",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_calc_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=ev,
    )
    assert rep3.final_status == "success"
    assert len(dl_runner.calls) == 3


def test_5_verification_and_install_failures_prevent_test_execution_and_propagate_to_api(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, ev, plan = _context(sha)

    # 1. Verification failure (.pth file in wheel) blocks installer & M4 test runner.
    unsafe_whl = _build_wheel(
        tmp_path / "unsafe",
        extra_entries=(("evil.pth", b"import os\n"),),
    )
    dl_unsafe = _FakeDownloadRunner(wheels=(unsafe_whl,))
    inst_unsafe = _FakeVerifiedInstallRunner()
    wf_unsafe, _, tr_unsafe = _make_hybrid_workflow(
        tmp_path / "c1",
        allow_network=True,
        download_runner=dl_unsafe,
        install_runner=inst_unsafe,
    )
    rep_unsafe = wf_unsafe.run(
        repository_id="repo-unsafe",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_calc_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=ev,
    )
    assert rep_unsafe.final_status == "blocked"
    assert rep_unsafe.failure_category == "dependency_unavailable"
    assert rep_unsafe.provisioning_error_code == "wheel_archive_unsafe"
    assert rep_unsafe.execution_status == "not_run"
    assert len(inst_unsafe.calls) == 0
    assert len(tr_unsafe.calls) == 0

    # 2. Offline install failure prevents M4 test runner and promotes no cache entry.
    good_whl = _build_wheel(tmp_path / "good")
    wf_inst_fail, _, tr_inst_fail = _make_hybrid_workflow(
        tmp_path / "c2",
        allow_network=True,
        download_runner=_FakeDownloadRunner(wheels=(good_whl,)),
        install_runner=_FakeVerifiedInstallRunner(exit_code=1, stderr="pip hash check failed"),
    )
    rep_inst_fail = wf_inst_fail.run(
        repository_id="repo-inst-fail",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_calc_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=ev,
    )
    assert rep_inst_fail.final_status == "blocked"
    assert rep_inst_fail.provisioning_error_code == "offline_install_failed"
    assert rep_inst_fail.execution_status == "not_run"
    assert len(tr_inst_fail.calls) == 0

    # 3. API/store propagation does NOT misclassify provisioning failure as test failure.
    store = SqliteExecutionStore(tmp_path / "exec.db")
    rec = store.claim_execution(
        run_id=uuid.uuid4(),
        repository_id=uuid.uuid4(),
        commit_sha=sha,
        patch_sha256="a" * 64,
    )
    completed = store.complete_execution(rec.run_id, rep_inst_fail)
    api_resp = RunExecutionResponse.from_record(completed)
    assert api_resp.status == "failed"
    assert api_resp.execution_status == "not_run"
    assert api_resp.error_code == "offline_install_failed"
    assert api_resp.error_message is not None
    assert "test execution not_run" not in api_resp.error_message


def test_6_all_error_codes_and_cleanup_on_timeout_and_exception(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, ev, plan = _context(sha)

    # No compatible wheel from M2 downloader
    wf_nw, _, _ = _make_hybrid_workflow(
        tmp_path / "nw",
        allow_network=True,
        download_runner=_FakeDownloadRunner(
            exit_code=1,
            stderr="ERROR: Could not find a version that satisfies the requirement demo-pkg==1.0.0",
        ),
    )
    rep_nw = wf_nw.run(
        repository_id="repo-nw", expected_commit_sha=sha, source_workspace=repo,
        patch=_calc_patch(), plan=plan, issue_analysis=issue, evidence=ev,
    )
    assert rep_nw.final_status == "blocked"
    assert rep_nw.provisioning_error_code == "no_compatible_wheel"

    # Provisioning timeout during M2 download
    wf_to, _, _ = _make_hybrid_workflow(
        tmp_path / "to",
        allow_network=True,
        download_runner=_FakeDownloadRunner(timed_out=True),
    )
    rep_to = wf_to.run(
        repository_id="repo-to", expected_commit_sha=sha, source_workspace=repo,
        patch=_calc_patch(), plan=plan, issue_analysis=issue, evidence=ev,
    )
    assert rep_to.final_status == "failed"
    assert rep_to.failure_category == "timeout"
    assert rep_to.provisioning_error_code == "provisioning_timeout"

    # Runner exception during M4 test run releases lease and cleans workspace
    whl = _build_wheel(tmp_path / "exc_whl")
    wf_exc, hybrid_exc, _ = _make_hybrid_workflow(
        tmp_path / "exc",
        allow_network=True,
        download_runner=_FakeDownloadRunner(wheels=(whl,)),
        test_runner=_RecordingTestRunner(raise_exc=RuntimeError("docker boom")),
    )
    rep_exc = wf_exc.run(
        repository_id="repo-exc", expected_commit_sha=sha, source_workspace=repo,
        patch=_calc_patch(), plan=plan, issue_analysis=issue, evidence=ev,
    )
    assert rep_exc.final_status == "failed"
    assert rep_exc.cleanup_status == "cleaned"
    rec_files = list((tmp_path / "exc" / "cache" / "resolution-records").glob("*.json"))
    assert rec_files
    rec_obj = DependencyResolutionRecord.model_validate_json(rec_files[0].read_text(encoding="utf-8"))
    assert rec_obj.cache_key is not None
    assert hybrid_exc.active_lease_count(rec_obj.cache_key) == 0


def test_7_concurrent_hybrid_provisioning_and_m4_docker_network_none(tmp_path: Path) -> None:
    whl = _build_wheel(tmp_path / "conc_whl")
    dl_runner = _FakeDownloadRunner(wheels=(whl,))
    inst_runner = _FakeVerifiedInstallRunner()
    wf, hybrid, _ = _make_hybrid_workflow(
        tmp_path / "conc",
        allow_network=True,
        download_runner=dl_runner,
        install_runner=inst_runner,
    )
    from app.execution.dependencies import DependencySpec, ParsedDependencyManifest

    parsed = ParsedDependencyManifest(
        manifests_found=("requirements.txt",),
        runtime_deps=(
            DependencySpec(
                name="demo-pkg",
                normalized_name="demo-pkg",
                specifier="==1.0.0",
                group="runtime",
                source_manifest="requirements.txt",
            ),
        ),
        resolved_requirements=("demo-pkg==1.0.0",),
        is_provisionable=True,
        has_external_dependencies=True,
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(hybrid.provision, parsed, repository_id="conc-repo", commit_sha="abc123", pin_lease=False)
        f2 = pool.submit(hybrid.provision, parsed, repository_id="conc-repo", commit_sha="abc123", pin_lease=False)
        r1 = f1.result()
        r2 = f2.result()

    assert {r1.provisioning_result.status, r2.provisioning_result.status} == {"provisioned", "cache_hit"}
    assert len(dl_runner.calls) == 1
    assert len(inst_runner.calls) == 1

    # Verify M4 DockerTestRunner always enforces --network none and :ro env mount.
    from app.execution.command_selector import ALLOWED_TEST_COMMANDS

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    deps_dir = r1.provisioning_result.site_packages_path
    assert deps_dir is not None
    docker_args = DockerTestRunner().build_docker_args(
        container_name="m4-verify",
        workspace_path=ws_dir,
        selection=TestCommandSelection(
            supported=True,
            command_id="pytest",
            command=ALLOWED_TEST_COMMANDS["pytest"],
        ),
        config=DockerExecutionConfig(provisioned_env_path=deps_dir),
    )
    joined = " ".join(docker_args)
    assert "--network none" in joined
    assert f"{deps_dir.resolve()}:/opt/repofixer-deps:ro" in joined


@pytest.mark.docker
def test_8_real_docker_end_to_end_hybrid_m2_m3_m4_pipeline() -> None:
    docker_check = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=15)
    if docker_check.returncode != 0:
        pytest.skip("Docker daemon is not available")

    cache_root = INTERNAL_ENV_CACHE_BASE / f"m4-hybrid-e2e-{uuid.uuid4().hex[:8]}"
    exec_root = INTERNAL_EXECUTION_BASE / f"m4-hybrid-e2e-{uuid.uuid4().hex[:8]}"
    repo = INTERNAL_EXECUTION_BASE / f"m4-hybrid-repo-{uuid.uuid4().hex[:8]}"
    cache_root.mkdir(parents=True, exist_ok=True)
    exec_root.mkdir(parents=True, exist_ok=True)
    try:
        sha = _init_repo(
            repo,
            requirements_content="six==1.17.0\n",
            test_content=(
                "import six\n"
                "from src.calc import add\n\n"
                "def test_add_with_six():\n"
                "    assert isinstance(six.__version__, str)\n"
                "    assert add(2, 3) == 5\n"
            ),
        )
        # Note: six is installed via M2+M3, and pytest is not in six's requirements so use unittest discovery
        # or include pytest? Using unittest with `import six` tests real M2 PyPI download + M3 verify/install + M4 --network none!
        (repo / "tests" / "test_calc.py").write_text(
            "import unittest\n"
            "import six\n"
            "from src.calc import add\n\n"
            "class TestCalc(unittest.TestCase):\n"
            "    def test_add_with_six(self):\n"
            "        self.assertIsInstance(six.__version__, str)\n"
            "        self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "use unittest with six"], cwd=repo, check=True, capture_output=True)
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()

        issue, ev, plan = _context(sha)
        prov_settings = DependencyProvisioningSettings(
            cache_root=cache_root,
            allow_network_provisioning=True,
        )
        wf = PatchExecutionWorkflow(
            settings=ExecutionSettings(workspace_root=exec_root),
            provisioning_settings=prov_settings,
        )
        report = wf.run(
            repository_id="real-m4-e2e",
            expected_commit_sha=sha,
            source_workspace=repo,
            patch=_calc_patch(),
            plan=plan,
            issue_analysis=issue,
            evidence=ev,
        )
        assert report.final_status == "success", f"Unexpected report: {report}"
        assert report.execution_status == "passed"
        assert report.dependency_resolution_record is not None
        assert report.dependency_resolution_record["provisioning_mode"] == "hybrid_verified_download"
        pkgs = {p["package_name"] for p in report.dependency_resolution_record["resolved_packages"]}
        assert "six" in pkgs
    finally:
        shutil.rmtree(cache_root, ignore_errors=True)
        shutil.rmtree(exec_root, ignore_errors=True)
        shutil.rmtree(repo, ignore_errors=True)
