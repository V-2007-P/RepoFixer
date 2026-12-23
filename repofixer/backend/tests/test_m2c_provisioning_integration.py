"""Focused integration tests for Milestone 2C: M4 provisioning workflow integration."""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from uuid import uuid4

import pytest

from app.agents.models import CandidatePatch, Evidence, FixPlan, IssueAnalysis, PlannedChange
from app.core.config import (
    DEFAULT_PINNED_PYTHON_IMAGE,
    DependencyProvisioningSettings,
    ExecutionSettings,
    INTERNAL_EXECUTION_BASE,
)
from app.execution.command_selector import ALLOWED_TEST_COMMANDS, PythonTestCommandSelector
from app.execution.dependencies import PythonDependencyManifestParser
from app.execution.docker_runner import DockerTestRunner
from app.execution.models import DockerExecutionConfig, TestCommandSelection, TestExecutionResult
from app.execution.provisioner import BuilderEnvironmentProfile, PythonEnvironmentProvisioner
from app.execution.workflow import PatchExecutionWorkflow


def _git_env() -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": "/var/empty",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": "RepoFixer Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "RepoFixer Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }


def _init_repo(
    repo_dir: Path,
    *,
    test_content: str | None = None,
    requirements_content: str | None = None,
) -> str:
    env = _git_env()
    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True, env=env)
    (repo_dir / "src").mkdir()
    (repo_dir / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    if test_content is not None:
        (repo_dir / "tests").mkdir()
        (repo_dir / "tests" / "test_calc.py").write_text(test_content, encoding="utf-8")
    if requirements_content is not None:
        (repo_dir / "requirements.txt").write_text(requirements_content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, capture_output=True, env=env)
    return subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _context(sha: str, allowed_paths: tuple[str, ...] = ("src/calc.py",)):
    issue = IssueAnalysis(outcome="actionable", summary="fix calc", category="bug", keywords=("add",))
    evidence = (
        Evidence(
            repository_id="repo",
            commit_sha=sha,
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
        changes=tuple(PlannedChange(path=p, symbol_name="add", reason="bug") for p in allowed_paths),
    )
    return issue, evidence, plan


def _calc_patch(body: str = "    return a + b") -> CandidatePatch:
    return CandidatePatch(
        unified_diff=(
            "diff --git a/src/calc.py b/src/calc.py\n"
            "--- a/src/calc.py\n"
            "+++ b/src/calc.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def add(a, b):\n"
            "-    return a - b\n"
            f"+{body}\n"
        ),
        rationale="fix add",
    )


class _RecordingProvisioningRunner:
    def __init__(self, *, exit_code: int = 0, stderr: str = "", timed_out: bool = False) -> None:
        self.exit_code = exit_code
        self.stderr = stderr
        self.timed_out = timed_out
        self.calls: list[dict[str, object]] = []
        self.events: list[str] = []
        self._lock = threading.Lock()

    def probe_environment(self, settings: DependencyProvisioningSettings) -> BuilderEnvironmentProfile:
        return BuilderEnvironmentProfile(
            python_abi="cp312-cp312",
            pip_version="24.3",
            cpu_arch="x86_64",
        )

    def run(
        self,
        *,
        manifest_dir: Path,
        staging_deps_dir: Path,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        req_text = (manifest_dir / "resolved-requirements.txt").read_text(encoding="utf-8")
        manifest_files = sorted(p.name for p in manifest_dir.iterdir())
        with self._lock:
            self.calls.append({"manifest_files": manifest_files, "req_text": req_text})
            self.events.append("provision_run")
        if self.exit_code == 0 and not self.timed_out:
            (staging_deps_dir / "pytest.py").write_text("# stub pytest\n", encoding="utf-8")
        return self.exit_code, "", self.stderr, self.timed_out


class _RecordingTestRunner:
    def __init__(
        self,
        *,
        outcome: TestExecutionResult | None = None,
        raise_error: Exception | None = None,
        provisioner: PythonEnvironmentProvisioner | None = None,
        events: list[str] | None = None,
    ) -> None:
        self.outcome = outcome or TestExecutionResult(
            status="passed", exit_code=0, stdout="1 passed", duration_seconds=0.1, container_cleaned=True
        )
        self.raise_error = raise_error
        self.provisioner = provisioner
        self.events = events if events is not None else []
        self.calls: list[tuple[Path, TestCommandSelection, DockerExecutionConfig]] = []
        self.observed_lease_counts: list[int] = []

    def run(
        self,
        workspace_path: Path,
        selection: TestCommandSelection,
        config: DockerExecutionConfig,
    ) -> TestExecutionResult:
        self.events.append("run_tests")
        self.calls.append((workspace_path, selection, config))
        if self.provisioner is not None and config.provisioned_env_path is not None:
            cache_key = config.provisioned_env_path.parent.name
            self.observed_lease_counts.append(self.provisioner.active_lease_count(cache_key))
        if self.raise_error is not None:
            raise self.raise_error
        return self.outcome


class _RecordingSelector(PythonTestCommandSelector):
    def __init__(self, events: list[str]) -> None:
        self._events = events

    def detect_framework(self, workspace_path: Path):
        self._events.append("detect_framework")
        return super().detect_framework(workspace_path)

    def finalize_selection(self, framework, config, *, provisioned_env_path=None, has_external_dependencies=False):
        self._events.append("finalize_command")
        return super().finalize_selection(
            framework,
            config,
            provisioned_env_path=provisioned_env_path,
            has_external_dependencies=has_external_dependencies,
        )


def _make_workflow(
    tmp_path: Path,
    *,
    prov_runner: _RecordingProvisioningRunner,
    test_runner: _RecordingTestRunner,
    events: list[str] | None = None,
    with_wheelhouse: bool = True,
) -> tuple[PatchExecutionWorkflow, PythonEnvironmentProvisioner]:
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir(parents=True, exist_ok=True)
    prov_settings = DependencyProvisioningSettings(
        cache_root=tmp_path / "cache",
        trusted_wheelhouse_path=wheelhouse if with_wheelhouse else None,
        builder_image=DEFAULT_PINNED_PYTHON_IMAGE,
    )
    provisioner = PythonEnvironmentProvisioner(settings=prov_settings, runner=prov_runner)
    test_runner.provisioner = provisioner
    exec_settings = ExecutionSettings(workspace_root=INTERNAL_EXECUTION_BASE / f"test-m2c-{uuid4().hex[:8]}")
    selector = _RecordingSelector(events) if events is not None else PythonTestCommandSelector()
    wf = PatchExecutionWorkflow(
        settings=exec_settings,
        command_selector=selector,
        dependency_parser=PythonDependencyManifestParser(),
        provisioner=provisioner,
        provisioning_settings=prov_settings,
        runner=test_runner,
    )
    return wf, provisioner


def test_1_end_to_end_ordering_pytest_provisioning_and_lease_lifecycle(tmp_path: Path) -> None:
    events: list[str] = []
    repo = tmp_path / "repo"
    sha = _init_repo(
        repo,
        test_content="import pytest\nfrom src.calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        requirements_content="pytest==8.3.0\n",
    )
    issue, evidence, plan = _context(sha)
    prov_runner = _RecordingProvisioningRunner()
    prov_runner.events = events
    test_runner = _RecordingTestRunner(events=events)
    wf, provisioner = _make_workflow(tmp_path, prov_runner=prov_runner, test_runner=test_runner, events=events)

    report = wf.run(
        repository_id="repo",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_calc_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=evidence,
    )

    assert report.final_status == "success"
    assert report.test_command_id == "pytest"
    assert events == ["detect_framework", "provision_run", "finalize_command", "run_tests"]
    assert len(prov_runner.calls) == 1
    assert prov_runner.calls[0]["manifest_files"] == ["resolved-requirements.txt"]
    assert "pytest==8.3.0" in str(prov_runner.calls[0]["req_text"])

    _, selection, exec_cfg = test_runner.calls[0]
    assert selection.command == ALLOWED_TEST_COMMANDS["pytest"]
    assert exec_cfg.provisioned_env_path is not None
    assert test_runner.observed_lease_counts == [1]

    cache_key = exec_cfg.provisioned_env_path.parent.name
    assert provisioner.active_lease_count(cache_key) == 0


def test_2_patch_added_dependencies_are_detected_and_provisioned(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(
        repo,
        test_content="import pytest\nfrom src.calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        requirements_content="pytest==8.3.0\n",
    )
    issue, evidence, plan = _context(sha, allowed_paths=("src/calc.py", "requirements.txt"))
    patch = CandidatePatch(
        unified_diff=(
            "diff --git a/src/calc.py b/src/calc.py\n"
            "--- a/src/calc.py\n"
            "+++ b/src/calc.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def add(a, b):\n"
            "-    return a - b\n"
            "+    return a + b\n"
            "diff --git a/requirements.txt b/requirements.txt\n"
            "--- a/requirements.txt\n"
            "+++ b/requirements.txt\n"
            "@@ -1,1 +1,2 @@\n"
            " pytest==8.3.0\n"
            "+requests==2.32.3\n"
        ),
        rationale="fix add and declare requests",
    )
    prov_runner = _RecordingProvisioningRunner()
    test_runner = _RecordingTestRunner()
    wf, _ = _make_workflow(tmp_path, prov_runner=prov_runner, test_runner=test_runner)

    report = wf.run(
        repository_id="repo",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=patch,
        plan=plan,
        issue_analysis=issue,
        evidence=evidence,
    )
    assert report.final_status == "success"
    assert "requests==2.32.3" in str(prov_runner.calls[0]["req_text"])
    assert "pytest==8.3.0" in str(prov_runner.calls[0]["req_text"])


def test_3_stdlib_unittest_fast_path_skips_provisioning(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(
        repo,
        test_content=(
            "import unittest\nfrom src.calc import add\n\n"
            "class TestCalc(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add(1, 2), 3)\n"
        ),
        requirements_content=None,
    )
    issue, evidence, plan = _context(sha)
    prov_runner = _RecordingProvisioningRunner()
    test_runner = _RecordingTestRunner()
    wf, _ = _make_workflow(tmp_path, prov_runner=prov_runner, test_runner=test_runner, with_wheelhouse=False)

    report = wf.run(
        repository_id="repo",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_calc_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=evidence,
    )
    assert report.final_status == "success"
    assert report.test_command_id == "python_unittest"
    assert len(prov_runner.calls) == 0
    assert len(test_runner.calls) == 1
    assert test_runner.calls[0][2].provisioned_env_path is None


def test_4_provisioning_failures_block_test_execution_and_no_unnecessary_retry(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(
        repo,
        test_content="import pytest\n\ndef test_ok():\n    assert True\n",
        requirements_content="missingpkg==1.0.0\n",
    )
    issue, evidence, plan = _context(sha)

    # Missing wheel -> dependency_unavailable -> blocked, tests never executed
    prov_missing = _RecordingProvisioningRunner(
        exit_code=1,
        stderr="ERROR: No matching distribution found for missingpkg==1.0.0",
    )
    test_runner_1 = _RecordingTestRunner()
    wf_1, _ = _make_workflow(tmp_path / "m", prov_runner=prov_missing, test_runner=test_runner_1)
    r1 = wf_1.run(
        repository_id="repo", expected_commit_sha=sha, source_workspace=repo,
        patch=_calc_patch(), plan=plan, issue_analysis=issue, evidence=evidence,
    )
    assert r1.final_status == "blocked"
    assert r1.failure_category == "dependency_unavailable"
    assert r1.execution_status == "not_run"
    assert len(test_runner_1.calls) == 0

    # Builder timeout -> failed/timeout, tests never executed
    prov_to = _RecordingProvisioningRunner(exit_code=124, timed_out=True, stderr="timed out")
    test_runner_2 = _RecordingTestRunner()
    wf_2, _ = _make_workflow(tmp_path / "t", prov_runner=prov_to, test_runner=test_runner_2)
    r2 = wf_2.run(
        repository_id="repo", expected_commit_sha=sha, source_workspace=repo,
        patch=_calc_patch(), plan=plan, issue_analysis=issue, evidence=evidence,
    )
    assert r2.final_status == "failed"
    assert r2.failure_category == "timeout"
    assert r2.execution_status == "not_run"
    assert len(test_runner_2.calls) == 0

    # Unsupported dependency declaration -> unsupported, builder & tests never executed
    bad_repo = tmp_path / "bad_repo"
    bad_sha = _init_repo(
        bad_repo,
        test_content="import pytest\n\ndef test_ok():\n    assert True\n",
        requirements_content="git+https://github.com/example/repo.git#egg=repo\n",
    )
    issue_b, ev_b, plan_b = _context(bad_sha)
    prov_bad = _RecordingProvisioningRunner()
    test_runner_3 = _RecordingTestRunner()
    wf_3, _ = _make_workflow(tmp_path / "u", prov_runner=prov_bad, test_runner=test_runner_3)
    r3 = wf_3.run(
        repository_id="repo", expected_commit_sha=bad_sha, source_workspace=bad_repo,
        patch=_calc_patch(), plan=plan_b, issue_analysis=issue_b, evidence=ev_b,
    )
    assert r3.final_status == "unsupported"
    assert r3.failure_category == "unsupported_repository"
    assert r3.execution_status == "not_run"
    assert len(prov_bad.calls) == 0
    assert len(test_runner_3.calls) == 0


def test_5_lease_released_on_test_timeout_and_runner_exception(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(
        repo,
        test_content="import pytest\n\ndef test_ok():\n    assert True\n",
        requirements_content="pytest==8.3.0\n",
    )
    issue, evidence, plan = _context(sha)

    # Timeout during M4 test run
    prov_runner_1 = _RecordingProvisioningRunner()
    to_res = TestExecutionResult(
        status="timeout", stderr="timed out", duration_seconds=5.0, container_cleaned=True, failure_category="timeout"
    )
    tr_1 = _RecordingTestRunner(outcome=to_res)
    wf_1, prov_1 = _make_workflow(tmp_path / "to", prov_runner=prov_runner_1, test_runner=tr_1)
    r_to = wf_1.run(
        repository_id="repo", expected_commit_sha=sha, source_workspace=repo,
        patch=_calc_patch(), plan=plan, issue_analysis=issue, evidence=evidence,
    )
    assert r_to.execution_status == "timeout"
    assert tr_1.observed_lease_counts == [1]
    cache_key_1 = tr_1.calls[0][2].provisioned_env_path.parent.name
    assert prov_1.active_lease_count(cache_key_1) == 0

    # Exception raised by runner
    prov_runner_2 = _RecordingProvisioningRunner()
    tr_2 = _RecordingTestRunner(raise_error=RuntimeError("unexpected runner crash"))
    wf_2, prov_2 = _make_workflow(tmp_path / "ex", prov_runner=prov_runner_2, test_runner=tr_2)
    r_ex = wf_2.run(
        repository_id="repo", expected_commit_sha=sha, source_workspace=repo,
        patch=_calc_patch(), plan=plan, issue_analysis=issue, evidence=evidence,
    )
    assert r_ex.final_status == "failed"
    assert r_ex.failure_category == "infrastructure_failure"
    assert tr_2.observed_lease_counts == [1]
    cache_key_2 = tr_2.calls[0][2].provisioned_env_path.parent.name
    assert prov_2.active_lease_count(cache_key_2) == 0


def test_6_m4_docker_args_mount_deps_readonly_and_preserve_sandbox_security(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    deps_dir = tmp_path / "site-packages"
    workspace.mkdir()
    deps_dir.mkdir()

    cfg = DockerExecutionConfig(
        cpus=1.0,
        memory_mb=512,
        pids_limit=64,
        timeout_seconds=30,
        provisioned_env_path=deps_dir,
    )
    sel = TestCommandSelection(supported=True, command_id="pytest", command=ALLOWED_TEST_COMMANDS["pytest"])
    args = DockerTestRunner().build_docker_args(
        container_name="repofixer-m2c-sec",
        workspace_path=workspace,
        selection=sel,
        config=cfg,
    )
    joined = " ".join(args)

    # Read-only dependency mount + PYTHONPATH
    assert f"{deps_dir.resolve()}:/opt/repofixer-deps:ro" in args
    assert "PYTHONPATH=/opt/repofixer-deps" in args
    assert "/opt/repofixer-deps:rw" not in joined

    # Existing M4 sandbox controls preserved
    assert "--network none" in joined
    assert "--read-only" in args
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges:true" in joined
    assert "--user 65534:65534" in joined
    assert "--cpus 1.0" in joined
    assert "--memory 512m" in joined
    assert "--pids-limit 64" in joined
    assert "--tmpfs /tmp:rw,noexec,nosuid,size=64m" in joined
    assert "PYTHONDONTWRITEBYTECODE=1" in args
    assert "HOME=/tmp" in args
    assert "TMPDIR=/tmp" in args


def test_7_selector_separation_and_backward_compatibility(tmp_path: Path) -> None:
    repo = tmp_path / "pytest_repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_app.py").write_text("import pytest\n\ndef test_ok():\n    assert True\n", encoding="utf-8")
    (repo / "requirements.txt").write_text("pytest==8.3.0\nrequests==2.32.3\n", encoding="utf-8")

    deps_dir = tmp_path / "site-packages"
    deps_dir.mkdir()

    selector = PythonTestCommandSelector()
    slim_cfg = DockerExecutionConfig()

    # Detection succeeds before provisioning even on python:3.12-slim
    detection = selector.detect_framework(repo)
    assert detection.supported is True
    assert detection.framework == "pytest"
    assert detection.requires_pytest is True

    # Finalization succeeds once provisioned_env_path is provided
    final_ok = selector.finalize_selection(
        detection,
        slim_cfg,
        provisioned_env_path=deps_dir,
        has_external_dependencies=True,
    )
    assert final_ok.supported is True
    assert final_ok.command_id == "pytest"

    # Backward-compatible select() still rejects unprovisioned external deps on slim
    legacy_res = selector.select(repo, slim_cfg)
    assert legacy_res.supported is False
    assert legacy_res.failure_category == "dependency_unavailable"
