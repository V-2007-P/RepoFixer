"""Functional, workflow, and optional Docker integration tests for Milestone 4."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from app.agents.models import CandidatePatch, Evidence, FixPlan, IssueAnalysis, PlannedChange
from app.core.config import ExecutionSettings, INTERNAL_EXECUTION_BASE
from app.execution.docker_runner import DockerTestRunner
from app.execution.models import DockerExecutionConfig, FinalExecutionReport, TestCommandSelection, TestExecutionResult
from app.execution.workflow import PatchExecutionWorkflow


def _init_repo(repo_dir: Path, *, with_tests: bool = True, with_deps: bool = False) -> str:
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": "/var/empty",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": "RepoFixer Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "RepoFixer Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True, env=env)
    (repo_dir / "src").mkdir()
    (repo_dir / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    if with_tests:
        (repo_dir / "tests").mkdir()
        (repo_dir / "tests" / "test_calc.py").write_text(
            "from src.calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
            encoding="utf-8",
        )
    if with_deps:
        (repo_dir / "requirements.txt").write_text("numpy==2.0.0\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, capture_output=True, env=env)
    return subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _patch(new_body: str = "    return a + b") -> CandidatePatch:
    return CandidatePatch(
        unified_diff=(
            "diff --git a/src/calc.py b/src/calc.py\n"
            "--- a/src/calc.py\n"
            "+++ b/src/calc.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def add(a, b):\n"
            "-    return a - b\n"
            f"+{new_body}\n"
        ),
        rationale="fix add",
    )


def _context(sha: str):
    issue = IssueAnalysis(outcome="actionable", summary="add subtracts", category="bug", keywords=("add",))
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
        proposed_change="change - to +",
        changes=(PlannedChange(path="src/calc.py", symbol_name="add", reason="wrong operator"),),
    )
    return issue, evidence, plan


class _FakeRunner:
    def __init__(self, outcomes: tuple[TestExecutionResult, ...]) -> None:
        self._outcomes = outcomes
        self.calls = 0

    def run(self, workspace_path: Path, selection: TestCommandSelection, config: DockerExecutionConfig) -> TestExecutionResult:
        res = self._outcomes[min(self.calls, len(self._outcomes) - 1)]
        self.calls += 1
        return res


class _FakeModel:
    def __init__(self, patches: tuple[CandidatePatch, ...]) -> None:
        self._patches = patches
        self.calls = 0
        self.feedbacks: list[tuple[str, ...]] = []

    def analyze_issue(self, issue): raise NotImplementedError
    def analyze_context(self, issue, evidence): raise NotImplementedError
    def plan_fix(self, issue, investigation, evidence): raise NotImplementedError

    def generate_patch(self, issue, plan, evidence, feedback):
        self.feedbacks.append(feedback)
        patch = self._patches[min(self.calls, len(self._patches) - 1)]
        self.calls += 1
        return patch


def _workflow(runner, model=None) -> PatchExecutionWorkflow:
    settings = ExecutionSettings(workspace_root=INTERNAL_EXECUTION_BASE / f"test-wf-{uuid4().hex[:8]}")
    return PatchExecutionWorkflow(model=model, runner=runner, settings=settings)


def test_successful_patch_application_and_python_test_execution(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, evidence, plan = _context(sha)
    ok = TestExecutionResult(status="passed", exit_code=0, stdout="1 passed", duration_seconds=0.1, container_cleaned=True)
    report = _workflow(_FakeRunner((ok,))).run(
        repository_id="repo",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=evidence,
    )
    assert isinstance(report, FinalExecutionReport)
    assert report.final_status == "success"
    assert report.patch_application_status == "applied"
    assert report.execution_status == "passed"
    assert report.cleanup_status == "cleaned"
    assert report.attempt == 1


def test_failing_tests_trigger_reflection_and_succeed_on_retry(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, evidence, plan = _context(sha)
    fail = TestExecutionResult(status="failed", exit_code=1, stdout="AssertionError", duration_seconds=0.1, container_cleaned=True, failure_category="test_failure")
    ok = TestExecutionResult(status="passed", exit_code=0, stdout="1 passed", duration_seconds=0.1, container_cleaned=True)
    model = _FakeModel((_patch("    return a + b"),))
    runner = _FakeRunner((fail, ok))
    report = _workflow(runner, model).run(
        repository_id="repo",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_patch("    return a * b"),
        plan=plan,
        issue_analysis=issue,
        evidence=evidence,
    )
    assert report.final_status == "success"
    assert report.attempt == 2
    assert len(report.attempts) == 2
    assert report.attempts[0].failure is not None
    assert "AssertionError" in "\n".join(model.feedbacks[0])


def test_max_three_attempts_and_retry_exhaustion(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, evidence, plan = _context(sha)
    fail = TestExecutionResult(status="failed", exit_code=1, stdout="fail", duration_seconds=0.1, container_cleaned=True, failure_category="test_failure")
    model = _FakeModel((_patch("    return 0"), _patch("    return 1"), _patch("    return 2")))
    runner = _FakeRunner((fail,))
    report = _workflow(runner, model).run(
        repository_id="repo",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_patch("    return -1"),
        plan=plan,
        issue_analysis=issue,
        evidence=evidence,
    )
    assert report.final_status == "retry_exhausted"
    assert report.attempt == 3
    assert len(report.attempts) == 3
    assert runner.calls == 3


def test_permanent_failures_stop_immediately_without_retrying(tmp_path: Path) -> None:
    repo_notests = tmp_path / "notests"
    sha1 = _init_repo(repo_notests, with_tests=False)
    issue1, ev1, plan1 = _context(sha1)
    model1 = _FakeModel((_patch(),))
    r_unsupported = _workflow(_FakeRunner(()), model1).run(
        repository_id="repo", expected_commit_sha=sha1, source_workspace=repo_notests,
        patch=_patch(), plan=plan1, issue_analysis=issue1, evidence=ev1,
    )
    assert r_unsupported.final_status == "unsupported"
    assert r_unsupported.failure_category == "unsupported_repository"
    assert model1.calls == 0

    repo_deps = tmp_path / "deps"
    sha2 = _init_repo(repo_deps, with_deps=True)
    issue2, ev2, plan2 = _context(sha2)
    r_blocked = _workflow(_FakeRunner(()), _FakeModel((_patch(),))).run(
        repository_id="repo", expected_commit_sha=sha2, source_workspace=repo_deps,
        patch=_patch(), plan=plan2, issue_analysis=issue2, evidence=ev2,
    )
    assert r_blocked.final_status == "blocked"
    assert r_blocked.failure_category == "dependency_unavailable"

    repo = tmp_path / "repo"
    sha3 = _init_repo(repo)
    issue3, ev3, plan3 = _context(sha3)
    docker_down = TestExecutionResult(status="docker_unavailable", stderr="no daemon", duration_seconds=0.0, container_cleaned=True, failure_category="docker_unavailable")
    model3 = _FakeModel((_patch(),))
    r_docker = _workflow(_FakeRunner((docker_down,)), model3).run(
        repository_id="repo", expected_commit_sha=sha3, source_workspace=repo,
        patch=_patch(), plan=plan3, issue_analysis=issue3, evidence=ev3,
    )
    assert r_docker.final_status == "failed"
    assert r_docker.failure_category == "docker_unavailable"
    assert model3.calls == 0

    infra = TestExecutionResult(status="infrastructure_failure", exit_code=125, stderr="container error", duration_seconds=0.1, container_cleaned=True, failure_category="infrastructure_failure")
    r_infra = _workflow(_FakeRunner((infra,)), _FakeModel((_patch(),))).run(
        repository_id="repo", expected_commit_sha=sha3, source_workspace=repo,
        patch=_patch(), plan=plan3, issue_analysis=issue3, evidence=ev3,
    )
    assert r_infra.final_status == "failed"
    assert r_infra.failure_category == "infrastructure_failure"
    assert r_infra.attempt == 1


def test_timeout_and_malformed_correction_patch_handling(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, evidence, plan = _context(sha)
    timeout_res = TestExecutionResult(status="timeout", stderr="timed out", duration_seconds=5.0, container_cleaned=True, failure_category="timeout")
    bad_patch = CandidatePatch(unified_diff="not a valid diff", rationale="broken")
    report = _workflow(_FakeRunner((timeout_res,)), _FakeModel((bad_patch,))).run(
        repository_id="repo",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=evidence,
    )
    assert report.final_status == "failed"
    assert report.failure_category == "patch_validation_failed"
    assert len(report.attempts) == 1


@pytest.mark.docker
def test_docker_integration_when_daemon_available(tmp_path: Path) -> None:
    runner = DockerTestRunner()
    if not runner._is_docker_available():
        pytest.skip("Docker daemon is not running in this environment")
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, evidence, plan = _context(sha)
    report = _workflow(runner).run(
        repository_id="repo",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_patch(),
        plan=plan,
        issue_analysis=issue,
        evidence=evidence,
    )
    assert report.final_status in {"success", "failed"}
    assert report.cleanup_status == "cleaned"


def test_workflow_validates_execution_request_and_sanitizes_reflection_summary(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    issue, evidence, plan = _context(sha)
    with pytest.raises(ValueError, match="expected_commit_sha"):
        _workflow(_FakeRunner(())).run(
            repository_id="repo",
            expected_commit_sha="--bad-flag",
            source_workspace=repo,
            patch=_patch(),
            plan=plan,
            issue_analysis=issue,
            evidence=evidence,
        )

    leaky_fail = TestExecutionResult(
        status="failed",
        exit_code=1,
        stderr="token = 'synthetic-secret-leak'",
        duration_seconds=0.1,
        container_cleaned=True,
        failure_category="test_failure",
    )
    ok = TestExecutionResult(status="passed", exit_code=0, stdout="ok", duration_seconds=0.1, container_cleaned=True)
    model = _FakeModel((_patch(),))
    report = _workflow(_FakeRunner((leaky_fail, ok)), model).run(
        repository_id="repo",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_patch("    return 0"),
        plan=plan,
        issue_analysis=issue,
        evidence=evidence,
    )
    assert report.final_status == "success"
    assert "synthetic-secret-leak" not in "\n".join(model.feedbacks[0])


def test_execution_settings_image_selection_and_trusted_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import ValidationError
    from app.core.config import DEFAULT_PINNED_PYTHON_IMAGE, ExecutionSettings

    monkeypatch.delenv("EXECUTION_DOCKER_IMAGE", raising=False)
    assert ExecutionSettings().docker_image == DEFAULT_PINNED_PYTHON_IMAGE

    trusted_pytest_image = (
        "repofixer-python-test@sha256:a8d36e3b60bb83810b23a7ac4a0256ad719edd42aef8b356bac948683333a500"
    )
    assert ExecutionSettings(docker_image=trusted_pytest_image).docker_image == trusted_pytest_image

    monkeypatch.setenv("EXECUTION_DOCKER_IMAGE", trusted_pytest_image)
    resolved_settings = ExecutionSettings()
    assert resolved_settings.docker_image == trusted_pytest_image
    wf = PatchExecutionWorkflow(settings=resolved_settings)
    assert wf._docker_config.image == trusted_pytest_image

    for bad_image in (
        "ubuntu:latest",
        "repofixer-python-test:latest",
        "evil.registry/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016",
    ):
        with pytest.raises((ValueError, ValidationError)):
            ExecutionSettings(docker_image=bad_image)
        monkeypatch.setenv("EXECUTION_DOCKER_IMAGE", bad_image)
        with pytest.raises((ValueError, ValidationError)):
            ExecutionSettings()


def test_command_selector_detects_tox_pytest_and_preserves_unittest_fallback(tmp_path: Path) -> None:
    from app.execution.command_selector import ALLOWED_TEST_COMMANDS, PythonTestCommandSelector
    from app.execution.models import DockerExecutionConfig

    pytest_cfg = DockerExecutionConfig(
        image="repofixer-python-test@sha256:a8d36e3b60bb83810b23a7ac4a0256ad719edd42aef8b356bac948683333a500"
    )
    slim_cfg = DockerExecutionConfig()
    selector = PythonTestCommandSelector()

    # 1. python-atomicwrites tox.ini pattern
    tox_repo = tmp_path / "atomicwrites_like"
    (tox_repo / "tests").mkdir(parents=True)
    (tox_repo / "tests" / "test_atomicwrites.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (tox_repo / "tox.ini").write_text(
        "[tox]\nenvlist = py{27,py,34,35,36,37,38}-{test,stylecheck}\n\n"
        "[testenv]\ndeps =\n    test: pytest\n    stylecheck: flake8\n"
        "commands =\n    test: py.test []\n    stylecheck: flake8 []\n",
        encoding="utf-8",
    )
    sel_ok = selector.select(tox_repo, pytest_cfg)
    assert sel_ok.supported is True
    assert sel_ok.command_id == "pytest"
    assert sel_ok.command == ALLOWED_TEST_COMMANDS["pytest"]

    sel_slim = selector.select(tox_repo, slim_cfg)
    assert sel_slim.supported is False
    assert sel_slim.failure_category == "dependency_unavailable"

    # 2. Direct import pytest in test file
    import_repo = tmp_path / "import_pytest"
    (import_repo / "tests").mkdir(parents=True)
    (import_repo / "tests" / "test_mod.py").write_text("import pytest\n\ndef test_x():\n    assert True\n", encoding="utf-8")
    sel_imp = selector.select(import_repo, pytest_cfg)
    assert sel_imp.supported is True
    assert sel_imp.command_id == "pytest"

    # 3. Unittest repo mentioning 'pytest' only in comments/docstrings stays unittest
    unittest_repo = tmp_path / "unittest_only"
    (unittest_repo / "tests").mkdir(parents=True)
    (unittest_repo / "tests" / "test_unit.py").write_text(
        "\"\"\"Do not confuse this comment about pytest with a pytest dependency.\"\"\"\n"
        "# pytest is not used here\n"
        "import unittest\n\n"
        "class TestUnit(unittest.TestCase):\n"
        "    def test_ok(self):\n"
        "        self.assertEqual(1, 1)\n",
        encoding="utf-8",
    )
    (unittest_repo / "tox.ini").write_text(
        "[tox]\nenvlist = py312\n[testenv]\n# not using pytest\ncommands = python -m unittest discover -s tests\n",
        encoding="utf-8",
    )
    sel_unit = selector.select(unittest_repo, pytest_cfg)
    assert sel_unit.supported is True
    assert sel_unit.command_id == "python_unittest"
