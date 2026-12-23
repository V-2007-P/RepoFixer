"""Phase 2 tests: adaptive validation execution, differential base-vs-patched verification, and reflection lock."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import subprocess

import pytest

from app.agents.models import CandidatePatch, Evidence, FixPlan, IssueAnalysis, PlannedChange
from app.core.config import ExecutionSettings
from app.execution.docker_runner import DockerTestRunner, TestExecutionResult
from app.execution.models import DockerExecutionConfig
from app.execution.strategy import split_candidate_patch
from app.execution.workflow import PatchExecutionWorkflow


def _init_repo(path: Path, files: dict[str, str]) -> str:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True, capture_output=True)
    for rel, content in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=path, check=True, capture_output=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, check=True, capture_output=True, text=True).stdout.strip()


def _issue(category: str = "bug", summary: str = "Fix bug in add()") -> IssueAnalysis:
    return IssueAnalysis(outcome="actionable", summary=summary, category=category, keywords=("add",))


def _plan_bug_with_test() -> FixPlan:
    return FixPlan(
        proposed_change="Fix add() and add regression test",
        changes=(
            PlannedChange(path="app.py", change_type="modify", symbol_name="add", reason="fix"),
            PlannedChange(path="tests/test_app.py", change_type="create_test", symbol_name="test_add", reason="regression"),
        ),
    )


def _evidence(commit: str) -> tuple[Evidence, ...]:
    return (
        Evidence(
            repository_id="repo-1",
            commit_sha=commit,
            path="app.py",
            symbol_name="add",
            line_start=1,
            line_end=2,
            content="def add(a, b):\n    return a - b",
            score=1.0,
            rank=1,
        ),
    )


class _PythonUnittestRunner:
    """Executes targeted unittest directly via python3 in tests without Docker, recording configs."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], DockerExecutionConfig]] = []

    def run(self, workspace_path: Path, selection, config: DockerExecutionConfig) -> TestExecutionResult:
        self.calls.append((selection.command, config))
        proc = subprocess.run(
            list(selection.command),
            cwd=workspace_path,
            capture_output=True,
            text=True,
        )
        return TestExecutionResult(
            status="passed" if proc.returncode == 0 else "failed",
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            duration_seconds=0.05,
            container_cleaned=True,
            failure_category="none" if proc.returncode == 0 else "test_failure",
        )


class _ScriptedRunner:
    def __init__(self, outcomes: list[TestExecutionResult]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[tuple[tuple[str, ...], DockerExecutionConfig]] = []

    def run(self, workspace_path: Path, selection, config: DockerExecutionConfig) -> TestExecutionResult:
        self.calls.append((selection.command, config))
        return self._outcomes.pop(0)


class _FakeReflectionModel:
    def __init__(self, patches: list[CandidatePatch]) -> None:
        self._patches = list(patches)
        self.calls: list[tuple[str, ...]] = []

    def analyze_issue(self, issue):  # pragma: no cover
        raise NotImplementedError

    def analyze_context(self, issue, evidence):  # pragma: no cover
        raise NotImplementedError

    def plan_fix(self, issue, investigation, evidence):  # pragma: no cover
        raise NotImplementedError

    def generate_patch(self, issue, plan, evidence, feedback):
        self.calls.append(tuple(feedback))
        return self._patches.pop(0)


def test_differential_base_failure_and_patched_success_with_hash_consistency(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    commit = _init_repo(repo, {"app.py": "def add(a, b):\n    return a - b\n"})
    diff = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
        "diff --git a/tests/test_app.py b/tests/test_app.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_app.py\n"
        "@@ -0,0 +1,5 @@\n"
        "+import unittest\n"
        "+from app import add\n"
        "+class TestAdd(unittest.TestCase):\n"
        "+    def test_add(self):\n"
        "+        self.assertEqual(add(2, 3), 5)\n"
    )
    split = split_candidate_patch(diff)
    runner = _PythonUnittestRunner()
    wf = PatchExecutionWorkflow(
        runner=runner,
        settings=ExecutionSettings(),
    )
    report = wf.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=diff),
        plan=_plan_bug_with_test(),
        issue_analysis=_issue(),
        evidence=_evidence(commit),
    )
    assert report.final_status == "success"
    assert report.execution_status == "passed"
    assert report.validation_strategy is not None
    assert report.validation_strategy.strategy == "differential_regression"
    assert report.differential_check is not None
    assert report.differential_check.reproduced_on_base is True
    assert report.differential_check.passed_on_patched is True
    assert report.differential_check.expected_failure_classification == "reproduced"
    assert report.differential_check.base_commit_sha == commit
    assert report.differential_check.production_patch_sha256 == sha256(split.production_diff.encode()).hexdigest()
    assert report.differential_check.test_patch_sha256 == sha256(split.generated_test_diff.encode()).hexdigest()
    # Both base and patched workspaces used the exact same targeted command and DockerExecutionConfig
    assert len(runner.calls) >= 2
    assert runner.calls[0][0] == runner.calls[1][0]
    assert runner.calls[0][1] == runner.calls[1][1]


def test_differential_rejects_tautological_test_that_passes_on_base(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    commit = _init_repo(repo, {"app.py": "def add(a, b):\n    return a - b\n"})
    diff = (
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"
        "diff --git a/tests/test_app.py b/tests/test_app.py\nnew file mode 100644\n--- /dev/null\n+++ b/tests/test_app.py\n@@ -0,0 +1,4 @@\n+import unittest\n+class TestTautology(unittest.TestCase):\n+    def test_ok(self):\n+        self.assertTrue(True)\n"
    )
    wf = PatchExecutionWorkflow(
        runner=_PythonUnittestRunner(),
        settings=ExecutionSettings(),
    )
    report = wf.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=diff),
        plan=_plan_bug_with_test(),
        issue_analysis=_issue(),
        evidence=_evidence(commit),
    )
    assert report.final_status == "failed"
    assert report.differential_check is not None
    assert report.differential_check.reproduced_on_base is False
    assert report.differential_check.expected_failure_classification == "not_reproduced"


def test_differential_rejects_unrelated_base_syntax_and_infra_errors(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    commit = _init_repo(repo, {"app.py": "def add(a, b):\n    return a - b\n"})
    diff = (
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"
        "diff --git a/tests/test_app.py b/tests/test_app.py\nnew file mode 100644\n--- /dev/null\n+++ b/tests/test_app.py\n@@ -0,0 +1,4 @@\n+import unittest\n+class T(unittest.TestCase):\n+    def test_x(self):\n+        self.assertEqual(1, 2)\n"
    )
    # 1. SyntaxError / unrelated missing module -> invalid_base_failure
    wf_syn = PatchExecutionWorkflow(
        runner=_ScriptedRunner(
            [
                TestExecutionResult(
                    status="failed",
                    exit_code=1,
                    stderr="SyntaxError: invalid syntax",
                    duration_seconds=0.05,
                    container_cleaned=True,
                    failure_category="test_failure",
                )
            ]
        ),
        settings=ExecutionSettings(),
    )
    rep_syn = wf_syn.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=diff),
        plan=_plan_bug_with_test(),
        issue_analysis=_issue(),
        evidence=_evidence(commit),
    )
    assert rep_syn.final_status == "failed"
    assert rep_syn.differential_check is not None
    assert rep_syn.differential_check.reproduced_on_base is False
    assert rep_syn.differential_check.expected_failure_classification == "invalid_base_failure"

    # 2. Docker infrastructure failure -> infrastructure_error
    wf_infra = PatchExecutionWorkflow(
        runner=_ScriptedRunner(
            [
                TestExecutionResult(
                    status="docker_unavailable",
                    exit_code=None,
                    stderr="Docker daemon unavailable",
                    duration_seconds=0.0,
                    container_cleaned=True,
                    failure_category="docker_unavailable",
                )
            ]
        ),
        settings=ExecutionSettings(),
    )
    rep_infra = wf_infra.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=diff),
        plan=_plan_bug_with_test(),
        issue_analysis=_issue(),
        evidence=_evidence(commit),
    )
    assert rep_infra.final_status == "failed"
    assert rep_infra.differential_check is not None
    assert rep_infra.differential_check.expected_failure_classification == "infrastructure_error"


def test_reflection_locks_test_patch_and_allows_production_only_retry(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    commit = _init_repo(repo, {"app.py": "def add(a, b):\n    return a - b\n"})
    test_hunk = (
        "diff --git a/tests/test_app.py b/tests/test_app.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_app.py\n"
        "@@ -0,0 +1,5 @@\n"
        "+import unittest\n"
        "+from app import add\n"
        "+class TestAdd(unittest.TestCase):\n"
        "+    def test_add(self):\n"
        "+        self.assertEqual(add(2, 3), 5)\n"
    )
    bad_prod = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a * b\n"
    good_prod = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"
    weakened_test = (
        "diff --git a/tests/test_app.py b/tests/test_app.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_app.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+import unittest\n"
        "+class TestAdd(unittest.TestCase):\n"
        "+    def test_add(self):\n"
        "+        self.assertTrue(True)\n"
    )

    # 1. Reflection modifies production code only while keeping locked test intact -> passes on attempt 2
    wf_ok = PatchExecutionWorkflow(
        model=_FakeReflectionModel([CandidatePatch(unified_diff=good_prod + test_hunk)]),
        runner=_PythonUnittestRunner(),
        settings=ExecutionSettings(),
    )
    rep_ok = wf_ok.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=bad_prod + test_hunk),
        plan=_plan_bug_with_test(),
        issue_analysis=_issue(),
        evidence=_evidence(commit),
    )
    assert rep_ok.final_status == "success"
    assert rep_ok.attempt == 2
    assert rep_ok.differential_check is not None
    assert rep_ok.differential_check.reproduced_on_base is True
    assert rep_ok.differential_check.passed_on_patched is True

    # 2. Reflection weakens test assertions -> rejected immediately
    wf_cheat = PatchExecutionWorkflow(
        model=_FakeReflectionModel([CandidatePatch(unified_diff=bad_prod + weakened_test)]),
        runner=_PythonUnittestRunner(),
        settings=ExecutionSettings(),
    )
    rep_cheat = wf_cheat.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=bad_prod + test_hunk),
        plan=_plan_bug_with_test(),
        issue_analysis=_issue(),
        evidence=_evidence(commit),
    )
    assert rep_cheat.final_status == "failed"
    assert rep_cheat.failure_category == "patch_validation_failed"

    # 3. Reflection exhaustion -> retry_exhausted
    wf_ex = PatchExecutionWorkflow(
        model=_FakeReflectionModel(
            [
                CandidatePatch(unified_diff=bad_prod + test_hunk),
                CandidatePatch(unified_diff=bad_prod + test_hunk),
            ]
        ),
        runner=_PythonUnittestRunner(),
        settings=ExecutionSettings(),
    )
    rep_ex = wf_ex.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=bad_prod + test_hunk),
        plan=_plan_bug_with_test(),
        issue_analysis=_issue(),
        evidence=_evidence(commit),
    )
    assert rep_ex.final_status == "retry_exhausted"
    assert rep_ex.attempt == 3


def test_doc_only_validation_without_tests_and_missing_test_generation_error(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    commit = _init_repo(repo, {"README.md": "# Demo\n", "app.py": "x = 1\n"})
    doc_diff = "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n@@ -1,1 +1,2 @@\n # Demo\n+Setup: `python3 app.py`\n"

    wf = PatchExecutionWorkflow(settings=ExecutionSettings())
    rep_doc = wf.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=doc_diff),
        plan=FixPlan(
            proposed_change="Update README",
            changes=(PlannedChange(path="README.md", change_type="modify", symbol_name="README", reason="docs"),),
        ),
        issue_analysis=_issue(category="documentation", summary="Update README setup"),
        evidence=_evidence(commit),
    )
    assert rep_doc.final_status == "success"
    assert rep_doc.test_command_id == "doc_static_validation"
    assert rep_doc.validation_strategy is not None
    assert rep_doc.validation_strategy.strategy == "doc_static_validation"

    # Missing generated test on repo without tests -> explicit targeted_test_generation_required
    prod_only = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n"
    rep_missing = wf.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=prod_only),
        plan=FixPlan(
            proposed_change="Fix x",
            changes=(PlannedChange(path="app.py", change_type="modify", symbol_name="x", reason="bug"),),
        ),
        issue_analysis=_issue(category="bug", summary="Fix x bug"),
        evidence=_evidence(commit),
    )
    assert rep_missing.final_status == "unsupported"
    assert rep_missing.provisioning_error_code == "targeted_test_generation_required"


@pytest.mark.docker
def test_differential_regression_real_docker(tmp_path: Path) -> None:
    runner = DockerTestRunner()
    if not runner._is_docker_available():
        pytest.skip("Docker daemon is not running in this environment")
    repo = tmp_path / "repo"
    commit = _init_repo(repo, {"app.py": "def add(a, b):\n    return a - b\n"})
    diff = (
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"
        "diff --git a/tests/test_app.py b/tests/test_app.py\nnew file mode 100644\n--- /dev/null\n+++ b/tests/test_app.py\n@@ -0,0 +1,5 @@\n+import unittest\n+from app import add\n+class TestAdd(unittest.TestCase):\n+    def test_add(self):\n+        self.assertEqual(add(2, 3), 5)\n"
    )
    wf = PatchExecutionWorkflow(
        runner=runner,
        settings=ExecutionSettings(),
    )
    report = wf.run(
        repository_id="repo-docker",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=diff),
        plan=_plan_bug_with_test(),
        issue_analysis=_issue(),
        evidence=_evidence(commit),
    )
    assert report.final_status == "success"
    assert report.differential_check is not None
    assert report.differential_check.reproduced_on_base is True
    assert report.differential_check.passed_on_patched is True
