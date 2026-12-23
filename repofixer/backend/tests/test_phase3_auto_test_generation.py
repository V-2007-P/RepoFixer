"""Phase 3 tests: automatic Python regression test generation, grounding, differential verification, and UI/API exposure."""

from __future__ import annotations

from pathlib import Path
import subprocess
from uuid import uuid4

import pytest

from app.agents.models import CandidatePatch, Evidence, FixPlan, IssueAnalysis, PlannedChange
from app.agents.review_service import ReviewExecutionCoordinator
from app.api.action_approvals import ActionApprovalService
from app.api.approval import ApprovalService
from app.api.schemas import RunExecutionResponse
from app.core.config import ApprovalSettings, DependencyProvisioningSettings, ExecutionSettings
from app.execution.dependencies import PythonDependencyManifestParser
from app.execution.docker_runner import DockerTestRunner, TestExecutionResult
from app.execution.hybrid_provisioner import HybridDependencyProvisioner
from app.execution.models import DockerExecutionConfig, FinalExecutionReport
from app.execution.workflow import PatchExecutionWorkflow
from app.models.action_approval import SqliteActionApprovalStore
from app.models.approval import SqliteApprovalStore
from app.models.execution import RunExecutionRecord, SqliteExecutionStore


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


class _PythonRunner:
    def __init__(self) -> None:
        self.commands: list[tuple[str, ...]] = []

    def run(self, workspace_path: Path, selection, config: DockerExecutionConfig) -> TestExecutionResult:
        self.commands.append(selection.command)
        proc = subprocess.run(list(selection.command), cwd=workspace_path, capture_output=True, text=True)
        return TestExecutionResult(
            status="passed" if proc.returncode == 0 else "failed",
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            duration_seconds=0.05,
            container_cleaned=True,
            failure_category="none" if proc.returncode == 0 else "test_failure",
        )


class _ModelSequence:
    def __init__(self, patches: list[CandidatePatch]) -> None:
        self._patches = list(patches)
        self.feedbacks: list[tuple[str, ...]] = []

    def analyze_issue(self, issue):  # pragma: no cover
        raise NotImplementedError

    def analyze_context(self, issue, evidence):  # pragma: no cover
        raise NotImplementedError

    def plan_fix(self, issue, investigation, evidence):  # pragma: no cover
        raise NotImplementedError

    def generate_patch(self, issue, plan, evidence, feedback):
        self.feedbacks.append(tuple(feedback))
        return self._patches.pop(0)


def _ev(commit: str, path: str = "app.py", symbol: str = "fn") -> tuple[Evidence, ...]:
    return (
        Evidence(
            repository_id="repo-1",
            commit_sha=commit,
            path=path,
            symbol_name=symbol,
            line_start=1,
            line_end=2,
            content="def fn(): pass",
            score=1.0,
            rank=1,
        ),
    )


def test_1_bug_fix_no_existing_tests_generates_unittest_and_passes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    commit = _init_repo(repo, {"calc.py": "def sub(a, b):\n    return a + b\n"})
    prod_diff = "diff --git a/calc.py b/calc.py\n--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def sub(a, b):\n-    return a + b\n+    return a - b\n"
    gen_test = (
        "diff --git a/tests/test_regression.py b/tests/test_regression.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_regression.py\n"
        "@@ -0,0 +1,5 @@\n"
        "+import unittest\n"
        "+from calc import sub\n"
        "+class TestSub(unittest.TestCase):\n"
        "+    def test_sub(self):\n"
        "+        self.assertEqual(sub(5, 3), 2)\n"
    )
    model = _ModelSequence([CandidatePatch(unified_diff=gen_test)])
    runner = _PythonRunner()
    wf = PatchExecutionWorkflow(model=model, runner=runner, settings=ExecutionSettings())
    rep = wf.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=prod_diff),
        plan=FixPlan(proposed_change="Fix sub", changes=(PlannedChange(path="calc.py", change_type="modify", symbol_name="sub", reason="bug"),)),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="Fix sub() bug", category="bug"),
        evidence=_ev(commit, "calc.py", "sub"),
        auto_generate_regression_tests=True,
    )
    assert rep.final_status == "success"
    assert rep.differential_check is not None
    assert rep.differential_check.reproduced_on_base is True
    assert rep.differential_check.passed_on_patched is True
    assert rep.differential_check.generated_test_paths == ("tests/test_regression.py",)
    assert any("preferred_test_runner=unittest" in f for f in model.feedbacks[0])


def test_2_3_4_new_function_input_validation_and_error_handling(tmp_path: Path) -> None:
    # New function + input validation + error handling in repo with no tests
    repo = tmp_path / "repo"
    commit = _init_repo(repo, {"README.md": "# Utils\n"})
    prod_diff = (
        "diff --git a/validator.py b/validator.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/validator.py\n"
        "@@ -0,0 +1,7 @@\n"
        "+def parse_port(raw: str) -> int:\n"
        "+    if not raw or not raw.strip():\n"
        "+        raise ValueError('empty port')\n"
        "+    port = int(raw)\n"
        "+    if port < 1 or port > 65535:\n"
        "+        raise ValueError('out of range')\n"
        "+    return port\n"
    )
    gen_test = (
        "diff --git a/tests/test_regression.py b/tests/test_regression.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_regression.py\n"
        "@@ -0,0 +1,12 @@\n"
        "+import unittest\n"
        "+from validator import parse_port\n"
        "+class TestParsePort(unittest.TestCase):\n"
        "+    def test_valid(self):\n"
        "+        self.assertEqual(parse_port('8080'), 8080)\n"
        "+    def test_empty_and_malformed(self):\n"
        "+        with self.assertRaises(ValueError):\n"
        "+            parse_port('')\n"
        "+        with self.assertRaises(ValueError):\n"
        "+            parse_port('99999')\n"
        "+        with self.assertRaises(ValueError):\n"
        "+            parse_port('abc')\n"
    )
    wf = PatchExecutionWorkflow(
        model=_ModelSequence([CandidatePatch(unified_diff=gen_test)]),
        runner=_PythonRunner(),
        settings=ExecutionSettings(),
    )
    rep = wf.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=prod_diff),
        plan=FixPlan(
            proposed_change="Add parse_port with input validation and error handling",
            changes=(PlannedChange(path="validator.py", change_type="create_file", symbol_name="parse_port", reason="validation"),),
        ),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="Add parse_port validation", category="feature"),
        evidence=(),
        auto_generate_regression_tests=True,
    )
    assert rep.final_status == "success"
    assert rep.differential_check is not None
    assert rep.differential_check.reproduced_on_base is True
    assert rep.differential_check.passed_on_patched is True


def test_5_6_7_8_existing_tests_insufficient_tests_and_framework_preference(tmp_path: Path) -> None:
    # Repo with existing pytest config + existing insufficient test
    repo = tmp_path / "repo_pytest"
    commit = _init_repo(
        repo,
        {
            "pyproject.toml": "[tool.pytest.ini_options]\ntestpaths = ['tests']\n",
            "math_ops.py": "def clamp(x):\n    return x\n",
            "tests/test_smoke.py": "import pytest\ndef test_smoke():\n    assert 1 + 1 == 2\n",
        },
    )
    prod_diff = "diff --git a/math_ops.py b/math_ops.py\n--- a/math_ops.py\n+++ b/math_ops.py\n@@ -1,2 +1,2 @@\n def clamp(x):\n-    return x\n+    return max(0, x)\n"
    gen_test = (
        "diff --git a/tests/test_regression.py b/tests/test_regression.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_regression.py\n"
        "@@ -0,0 +1,5 @@\n"
        "+import unittest\n"
        "+from math_ops import clamp\n"
        "+class TestClamp(unittest.TestCase):\n"
        "+    def test_clamp_negative(self):\n"
        "+        self.assertEqual(clamp(-5), 0)\n"
    )
    # 1. With pytest image available -> preferred_test_runner is pytest
    model_pytest = _ModelSequence([CandidatePatch(unified_diff=gen_test)])
    wf_pytest = PatchExecutionWorkflow(
        model=model_pytest,
        runner=_PythonRunner(),
        settings=ExecutionSettings(docker_image="repofixer-python-test@sha256:" + "a" * 64),
    )
    # Simulate running with python3 -m unittest for test runner while checking feedback preference
    rep_pytest = wf_pytest.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=prod_diff),
        plan=FixPlan(proposed_change="Clamp negative", changes=(PlannedChange(path="math_ops.py", change_type="modify", symbol_name="clamp", reason="bug"),)),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="Clamp negative values", category="bug"),
        evidence=_ev(commit, "math_ops.py", "clamp"),
        auto_generate_regression_tests=True,
    )
    assert any("preferred_test_runner=pytest" in f for f in model_pytest.feedbacks[0])

    # 2. Without pytest image (default python:3.12-slim) -> prefers unittest
    repo_no_pytest = tmp_path / "repo_no_pytest"
    commit2 = _init_repo(repo_no_pytest, {"math_ops.py": "def clamp(x):\n    return x\n"})
    model_unit = _ModelSequence([CandidatePatch(unified_diff=gen_test)])
    wf_unit = PatchExecutionWorkflow(model=model_unit, runner=_PythonRunner(), settings=ExecutionSettings())
    rep_unit = wf_unit.run(
        repository_id="repo-2",
        expected_commit_sha=commit2,
        source_workspace=repo_no_pytest,
        patch=CandidatePatch(unified_diff=prod_diff),
        plan=FixPlan(proposed_change="Clamp negative", changes=(PlannedChange(path="math_ops.py", change_type="modify", symbol_name="clamp", reason="bug"),)),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="Clamp negative values", category="bug"),
        evidence=_ev(commit2, "math_ops.py", "clamp"),
        auto_generate_regression_tests=True,
    )
    assert rep_unit.final_status == "success"
    assert any("preferred_test_runner=unittest" in f for f in model_unit.feedbacks[0])


def test_9_10_11_13_hallucinated_imports_tautologies_base_pass_and_exhaustion(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    commit = _init_repo(repo, {"app.py": "def f(x):\n    return x\n"})
    prod_diff = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def f(x):\n-    return x\n+    return x + 1\n"

    # 9. Hallucinated external import -> invalid_base_failure & test_generation_invalid
    bad_import_test = (
        "diff --git a/tests/test_regression.py b/tests/test_regression.py\nnew file mode 100644\n--- /dev/null\n+++ b/tests/test_regression.py\n"
        "@@ -0,0 +1,5 @@\n+import unittest\n+import nonexistent_magic_lib\n+class T(unittest.TestCase):\n+    def test_x(self):\n+        self.assertEqual(1, 2)\n"
    )
    wf_imp = PatchExecutionWorkflow(model=_ModelSequence([CandidatePatch(unified_diff=bad_import_test)]), runner=_PythonRunner(), settings=ExecutionSettings())
    rep_imp = wf_imp.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=prod_diff),
        plan=FixPlan(proposed_change="Fix f", changes=(PlannedChange(path="app.py", change_type="modify", symbol_name="f", reason="bug"),)),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="Fix f", category="bug"),
        evidence=_ev(commit),
        auto_generate_regression_tests=True,
    )
    assert rep_imp.final_status == "failed"
    assert rep_imp.provisioning_error_code == "test_generation_invalid"
    assert rep_imp.differential_check is not None
    assert rep_imp.differential_check.expected_failure_classification == "invalid_base_failure"

    # 10 & 13. Tautological generated tests exhaust retries -> test_generation_invalid
    tautology = (
        "diff --git a/tests/test_regression.py b/tests/test_regression.py\nnew file mode 100644\n--- /dev/null\n+++ b/tests/test_regression.py\n"
        "@@ -0,0 +1,4 @@\n+import unittest\n+class T(unittest.TestCase):\n+    def test_x(self):\n+        self.assertTrue(True)\n"
    )
    wf_taut = PatchExecutionWorkflow(
        model=_ModelSequence([CandidatePatch(unified_diff=tautology)] * 3),
        runner=_PythonRunner(),
        settings=ExecutionSettings(),
    )
    rep_taut = wf_taut.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=prod_diff),
        plan=FixPlan(proposed_change="Fix f", changes=(PlannedChange(path="app.py", change_type="modify", symbol_name="f", reason="bug"),)),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="Fix f", category="bug"),
        evidence=_ev(commit),
        auto_generate_regression_tests=True,
    )
    assert rep_taut.final_status == "failed"
    assert rep_taut.provisioning_error_code == "test_generation_invalid"

    # 11. Base test passes unexpectedly -> not_reproduced & test_generation_invalid
    base_pass_test = (
        "diff --git a/tests/test_regression.py b/tests/test_regression.py\nnew file mode 100644\n--- /dev/null\n+++ b/tests/test_regression.py\n"
        "@@ -0,0 +1,5 @@\n+import unittest\n+from app import f\n+class T(unittest.TestCase):\n+    def test_x(self):\n+        self.assertEqual(f(0), 0)\n"
    )
    wf_bp = PatchExecutionWorkflow(model=_ModelSequence([CandidatePatch(unified_diff=base_pass_test)]), runner=_PythonRunner(), settings=ExecutionSettings())
    rep_bp = wf_bp.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=prod_diff),
        plan=FixPlan(proposed_change="Fix f", changes=(PlannedChange(path="app.py", change_type="modify", symbol_name="f", reason="bug"),)),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="Fix f", category="bug"),
        evidence=_ev(commit),
        auto_generate_regression_tests=True,
    )
    assert rep_bp.final_status == "failed"
    assert rep_bp.provisioning_error_code == "test_generation_invalid"
    assert rep_bp.differential_check is not None
    assert rep_bp.differential_check.expected_failure_classification == "not_reproduced"


def test_14_15_16_reflection_weakening_hitl_block_and_doc_only_no_test_gen(tmp_path: Path) -> None:
    # 15. Dependency HITL blocks unapproved external deps even during auto-generated test run
    repo = tmp_path / "repo_deps"
    commit = _init_repo(
        repo,
        {
            "requirements.txt": "demo-pkg==1.0.0\n",
            "app.py": "def f(x):\n    return x\n",
        },
    )
    prod_diff = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def f(x):\n-    return x\n+    return x + 1\n"
    gen_test = (
        "diff --git a/tests/test_regression.py b/tests/test_regression.py\nnew file mode 100644\n--- /dev/null\n+++ b/tests/test_regression.py\n"
        "@@ -0,0 +1,5 @@\n+import unittest\n+from app import f\n+class T(unittest.TestCase):\n+    def test_x(self):\n+        self.assertEqual(f(1), 2)\n"
    )
    from app.execution.provisioner import BuilderEnvironmentProfile, PythonEnvironmentProvisioner

    class _DockerProbeStub:
        def probe_environment(self, *_args: object, **_kwargs: object) -> BuilderEnvironmentProfile:
            return BuilderEnvironmentProfile(
                python_abi="cp312-cp312",
                pip_version="24.0",
                cpu_arch="aarch64",
            )

    hitl = ActionApprovalService(SqliteActionApprovalStore(tmp_path / "repofixer.db"))
    prov_settings = DependencyProvisioningSettings(
        allow_network_provisioning=True,
        cache_root=tmp_path / "cache",
        wheelhouse_cache_root=tmp_path / "wh",
    )
    offline_prov = PythonEnvironmentProvisioner(
        settings=prov_settings.model_copy(update={"allow_network_provisioning": False}),
        runner=_DockerProbeStub(),  # type: ignore[arg-type]
    )
    hybrid = HybridDependencyProvisioner(
        settings=prov_settings,
        offline_provisioner=offline_prov,
        action_approval_service=hitl,
    )
    wf_hitl = PatchExecutionWorkflow(
        model=_ModelSequence([CandidatePatch(unified_diff=gen_test)]),
        hybrid_provisioner=hybrid,
        provisioning_settings=prov_settings,
        runner=_PythonRunner(),
        settings=ExecutionSettings(),
    )
    rep_hitl = wf_hitl.run(
        repository_id=str(uuid4()),
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=prod_diff),
        plan=FixPlan(proposed_change="Fix f", changes=(PlannedChange(path="app.py", change_type="modify", symbol_name="f", reason="bug"),)),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="Fix f", category="bug"),
        evidence=_ev(commit),
        auto_generate_regression_tests=True,
    )
    assert rep_hitl.final_status == "blocked"
    assert "HITL approval required" in rep_hitl.stderr or rep_hitl.failure_category == "dependency_unavailable"

    # 16. Doc-only change never triggers regression test generation
    repo_doc = tmp_path / "repo_doc"
    commit_doc = _init_repo(repo_doc, {"README.md": "# App\n"})
    doc_diff = "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n@@ -1,1 +1,2 @@\n # App\n+Run: `python3 -V`\n"
    model_doc = _ModelSequence([])
    wf_doc = PatchExecutionWorkflow(model=model_doc, settings=ExecutionSettings())
    rep_doc = wf_doc.run(
        repository_id="repo-doc",
        expected_commit_sha=commit_doc,
        source_workspace=repo_doc,
        patch=CandidatePatch(unified_diff=doc_diff),
        plan=FixPlan(proposed_change="Update README", changes=(PlannedChange(path="README.md", change_type="modify", symbol_name="README", reason="docs"),)),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="Update README", category="documentation"),
        evidence=(),
    )
    assert rep_doc.final_status == "success"
    assert rep_doc.test_command_id == "doc_static_validation"
    assert model_doc.feedbacks == []

    # API schema exposes generated test and strategy fields cleanly
    from datetime import datetime, timezone
    rec = RunExecutionRecord(
        run_id=uuid4(),
        repository_id=uuid4(),
        commit_sha=commit_doc,
        patch_sha256="0" * 64,
        status="succeeded",
        report=rep_doc,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    api_resp = RunExecutionResponse.from_record(rec)
    assert api_resp.tests_already_existed is False
    assert api_resp.generated_tests_created is False
    assert api_resp.selected_test_framework == "none"


@pytest.mark.docker
def test_12_auto_generated_unittest_real_docker_differential(tmp_path: Path) -> None:
    runner = DockerTestRunner()
    if not runner._is_docker_available():
        pytest.skip("Docker daemon is not running in this environment")
    repo = tmp_path / "repo"
    commit = _init_repo(repo, {"calc.py": "def mul(a, b):\n    return a + b\n"})
    prod_diff = "diff --git a/calc.py b/calc.py\n--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def mul(a, b):\n-    return a + b\n+    return a * b\n"
    gen_test = (
        "diff --git a/tests/test_regression.py b/tests/test_regression.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_regression.py\n"
        "@@ -0,0 +1,5 @@\n"
        "+import unittest\n"
        "+from calc import mul\n"
        "+class TestMul(unittest.TestCase):\n"
        "+    def test_mul(self):\n"
        "+        self.assertEqual(mul(3, 4), 12)\n"
    )
    wf = PatchExecutionWorkflow(
        model=_ModelSequence([CandidatePatch(unified_diff=gen_test)]),
        runner=runner,
        settings=ExecutionSettings(),
    )
    rep = wf.run(
        repository_id="repo-docker",
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=prod_diff),
        plan=FixPlan(proposed_change="Fix mul", changes=(PlannedChange(path="calc.py", change_type="modify", symbol_name="mul", reason="bug"),)),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="Fix mul() bug", category="bug"),
        evidence=_ev(commit, "calc.py", "mul"),
        auto_generate_regression_tests=True,
    )
    assert rep.final_status == "success"
    assert rep.differential_check is not None
    assert rep.differential_check.reproduced_on_base is True
    assert rep.differential_check.passed_on_patched is True
