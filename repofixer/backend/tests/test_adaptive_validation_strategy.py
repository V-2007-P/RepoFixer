"""Phase 1 unit tests: AdaptiveValidationSelector, StaticDocValidator, split_candidate_patch, and command allowlist."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from app.agents.models import CandidatePatch, FixPlan, IssueAnalysis, PlannedChange
from app.execution.command_selector import (
    ALLOWED_TEST_COMMANDS,
    build_targeted_unittest_command,
    is_allowed_test_command,
)
from app.execution.dependencies import DependencySpec, ParsedDependencyManifest
from app.execution.models import (
    DifferentialCheckResult,
    DockerExecutionConfig,
    FinalExecutionReport,
    FrameworkDetectionResult,
    ValidationStrategy,
)
from app.execution.strategy import (
    AdaptiveValidationSelector,
    StaticDocValidator,
    split_candidate_patch,
)


def _issue(category: str, summary: str) -> IssueAnalysis:
    return IssueAnalysis(outcome="actionable", summary=summary, category=category, keywords=("test",))


def _plan(paths: tuple[tuple[str, str], ...], proposed: str = "Update code") -> FixPlan:
    return FixPlan(
        proposed_change=proposed,
        changes=tuple(
            PlannedChange(path=p, change_type=ct, symbol_name="fn", reason="fix")  # type: ignore[arg-type]
            for p, ct in paths
        ),
    )


def test_selector_behavior_changing_cases_and_existing_vs_missing_tests() -> None:
    sel = AdaptiveValidationSelector()
    fw_unittest = FrameworkDetectionResult(supported=True, framework="unittest", command_id="python_unittest", requires_pytest=False)
    fw_none = FrameworkDetectionResult(supported=False, framework="none", command_id=None, requires_pytest=False)

    # 1. Bug fix with existing tests -> still requires differential_regression (never assumes existing tests cover it)
    s_bug = sel.select(
        issue_analysis=_issue("bug", "Fix off-by-one bug in total()"),
        plan=_plan((("app.py", "modify"),)),
        changed_paths=("app.py",),
        framework=fw_unittest,
    )
    assert s_bug.strategy == "differential_regression"
    assert s_bug.run_existing_tests is True
    assert s_bug.requires_targeted_test_generation is True
    assert s_bug.require_base_failure is True
    assert s_bug.preferred_test_runner == "unittest"

    # 2. New Python function without existing tests -> not unsupported; marks targeted test generation required
    s_new_fn = sel.select(
        issue_analysis=_issue("feature", "Add slugify helper function"),
        plan=_plan((("slugs.py", "create_file"),)),
        changed_paths=("slugs.py",),
        framework=fw_none,
    )
    assert s_new_fn.strategy == "differential_regression"
    assert s_new_fn.run_existing_tests is False
    assert s_new_fn.requires_targeted_test_generation is True

    # 3. Input validation with generated test already included -> no extra test generation required
    test_patch = CandidatePatch(
        unified_diff=(
            "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,2 @@\n def f(x):\n+    if x < 0: raise ValueError()\n"
            "diff --git a/tests/test_app.py b/tests/test_app.py\nnew file mode 100644\n--- /dev/null\n+++ b/tests/test_app.py\n@@ -0,0 +1,2 @@\n+def test_neg():\n+    pass\n"
        )
    )
    s_val = sel.select(
        issue_analysis=_issue("bug", "Add input validation for negative numbers"),
        plan=_plan((("app.py", "modify"), ("tests/test_app.py", "create_test"))),
        patch=test_patch,
        changed_paths=("app.py", "tests/test_app.py"),
        framework=fw_none,
    )
    assert s_val.strategy == "differential_regression"
    assert s_val.requires_targeted_test_generation is False
    assert s_val.require_base_failure is True

    # 4. Error handling
    s_err = sel.select(
        issue_analysis=_issue("error_handling", "Handle empty JSON payload without KeyError"),
        plan=_plan((("parser.py", "modify"),)),
        changed_paths=("parser.py",),
        framework=fw_unittest,
    )
    assert s_err.strategy == "differential_regression"
    assert s_err.require_base_failure is True


def test_selector_refactoring_doc_only_and_missing_deps() -> None:
    sel = AdaptiveValidationSelector()
    fw_pytest = FrameworkDetectionResult(supported=True, framework="pytest", command_id="pytest", requires_pytest=True)
    fw_none = FrameworkDetectionResult(supported=False, framework="none", command_id=None, requires_pytest=False)

    # 5a. Refactoring with existing tests -> existing_tests, require_base_failure=False
    s_ref_existing = sel.select(
        issue_analysis=_issue("refactor", "Refactor helper module structure"),
        plan=_plan((("helpers.py", "modify"),), proposed="Simplify helper names"),
        changed_paths=("helpers.py",),
        framework=fw_pytest,
        docker_config=DockerExecutionConfig(image="repofixer-python-test@sha256:" + "a" * 64),
    )
    assert s_ref_existing.strategy == "existing_tests"
    assert s_ref_existing.run_existing_tests is True
    assert s_ref_existing.require_base_failure is False

    # 5b. Refactoring without tests -> python_compile_smoke
    s_ref_none = sel.select(
        issue_analysis=_issue("refactor", "Cleanup internal module layout"),
        plan=_plan((("helpers.py", "modify"),), proposed="Reorganize helpers"),
        changed_paths=("helpers.py",),
        framework=fw_none,
    )
    assert s_ref_none.strategy == "python_compile_smoke"
    assert s_ref_none.require_base_failure is False

    # 6. Documentation-only -> doc_static_validation
    s_doc = sel.select(
        issue_analysis=_issue("documentation", "Update README setup steps"),
        plan=_plan((("README.md", "modify"),)),
        changed_paths=("README.md",),
        framework=fw_none,
    )
    assert s_doc.strategy == "doc_static_validation"
    assert s_doc.run_existing_tests is False

    # 7. Missing test dependencies -> explicit missing_test_dependencies
    parsed = ParsedDependencyManifest(
        manifests_found=("requirements.txt",),
        runtime_deps=(DependencySpec(name="requests", normalized_name="requests", specifier="==2.32.0", group="runtime", source_manifest="requirements.txt"),),
        resolved_requirements=("requests==2.32.0",),
        has_external_dependencies=True,
    )
    s_deps = sel.select(
        issue_analysis=_issue("bug", "Fix HTTP timeout"),
        plan=_plan((("client.py", "modify"),)),
        changed_paths=("client.py",),
        framework=fw_pytest,
        parsed_dependencies=parsed,
        docker_config=DockerExecutionConfig(),  # default python:3.12-slim, no provisioned env
    )
    assert "requests==2.32.0" in s_deps.missing_test_dependencies
    assert "pytest" in s_deps.missing_test_dependencies
    assert s_deps.preferred_test_runner == "unittest"


def test_static_doc_validator_cases(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    (repo / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (repo / "README.md").write_text("# Demo\n\nSee [app](app.py).\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    validator = StaticDocValidator()

    # Valid Markdown diff
    good_diff = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1,3 +1,6 @@\n"
        " # Demo\n"
        " \n"
        " See [app](app.py).\n"
        "+```bash\n"
        "+python app.py\n"
        "+```\n"
    )
    res_ok = validator.validate(repo, good_diff)
    assert res_ok.valid is True, res_ok.errors

    # Unbalanced code fences
    bad_fence = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1,3 +1,5 @@\n"
        " # Demo\n"
        " \n"
        " See [app](app.py).\n"
        "+```bash\n"
        "+python app.py\n"
    )
    res_fence = validator.validate(repo, bad_fence)
    assert res_fence.valid is False
    assert any("Unbalanced Markdown code fences" in e for e in res_fence.errors)

    # Broken internal reference
    bad_link = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1,3 +1,4 @@\n"
        " # Demo\n"
        " \n"
        " See [app](app.py).\n"
        "+See [missing](does_not_exist.py).\n"
    )
    res_link = validator.validate(repo, bad_link)
    assert res_link.valid is False
    assert any("Broken internal Markdown reference" in e for e in res_link.errors)

    # Traversal link
    trav_link = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1,3 +1,4 @@\n"
        " # Demo\n"
        " \n"
        " See [app](app.py).\n"
        "+See [secret](../etc/passwd).\n"
    )
    res_trav = validator.validate(repo, trav_link)
    assert res_trav.valid is False

    # Python source smuggled into doc-only patch
    smuggled_py = good_diff + (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-print('hi')\n"
        "+print('evil')\n"
    )
    res_py = validator.validate(repo, smuggled_py)
    assert res_py.valid is False
    assert any("Non-documentation path 'app.py'" in e for e in res_py.errors)


def test_split_candidate_patch_and_safety_checks() -> None:
    prod = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )
    test = (
        "diff --git a/tests/test_app.py b/tests/test_app.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_app.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+def test_add():\n"
        "+    assert True\n"
    )

    # Production-only
    s_prod = split_candidate_patch(prod)
    assert s_prod.production_diff == prod
    assert s_prod.generated_test_diff == ""
    assert s_prod.production_paths == ("app.py",)
    assert s_prod.test_paths == ()

    # Test-only
    s_test = split_candidate_patch(test)
    assert s_test.production_diff == ""
    assert s_test.generated_test_diff == test
    assert s_test.test_paths == ("tests/test_app.py",)

    # Mixed + exact reconstruction
    s_mixed = split_candidate_patch(prod + test)
    assert s_mixed.production_diff == prod
    assert s_mixed.generated_test_diff == test
    assert s_mixed.production_diff + s_mixed.generated_test_diff == prod + test

    # Malformed hunk count
    with pytest.raises(ValueError):
        split_candidate_patch(
            "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,5 +1,2 @@\n-a\n+b\n"
        )

    # Path traversal
    with pytest.raises(ValueError):
        split_candidate_patch(
            "diff --git a/../evil.py b/../evil.py\n--- a/../evil.py\n+++ b/../evil.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"
        )

    # Binary diff
    with pytest.raises(ValueError):
        split_candidate_patch(
            "diff --git a/a.bin b/a.bin\nGIT binary patch\nliteral 0\n"
        )

    # Rename diff
    with pytest.raises(ValueError):
        split_candidate_patch(
            "diff --git a/old.py b/new.py\nrename from old.py\nrename to new.py\n--- a/old.py\n+++ b/new.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"
        )


def test_command_selector_allowlist_and_targeted_unittest() -> None:
    assert "python_compile_smoke" in ALLOWED_TEST_COMMANDS
    assert is_allowed_test_command(ALLOWED_TEST_COMMANDS["python_compile_smoke"])
    assert is_allowed_test_command(ALLOWED_TEST_COMMANDS["python_unittest"])

    cmd = build_targeted_unittest_command("tests/test_slugs.py")
    assert cmd == ("python3", "-m", "unittest", "tests/test_slugs.py")
    assert is_allowed_test_command(cmd)
    assert is_allowed_test_command(build_targeted_unittest_command("tests.test_slugs"))

    for bad in ("tests/test_x.py; rm -rf /", "-c", "app.py", "tests/../secret.py", "tests/test a.py", "tests/.hidden.py"):
        with pytest.raises(ValueError):
            build_targeted_unittest_command(bad)

    assert not is_allowed_test_command(("python3", "-c", "import os"))
    assert not is_allowed_test_command(("python3", "-m", "unittest", "tests/a.py;id"))


def test_final_execution_report_backward_compatibility() -> None:
    legacy = FinalExecutionReport(
        repository_id="repo-1",
        expected_commit_sha="a" * 40,
        patch_id="p1",
        attempt=1,
        patch_application_status="applied",
        test_command_id="pytest",
        test_exit_code=0,
        execution_status="passed",
        duration_seconds=0.1,
        resource_limits=DockerExecutionConfig(),
        cleanup_status="cleaned",
        final_status="success",
    )
    roundtrip = FinalExecutionReport.model_validate_json(legacy.model_dump_json())
    assert roundtrip.validation_strategy is None
    assert roundtrip.differential_check is None

    extended = legacy.model_copy(
        update={
            "validation_strategy": ValidationStrategy(strategy="differential_regression", require_base_failure=True),
            "differential_check": DifferentialCheckResult(
                base_status="failed",
                base_exit_code=1,
                patched_status="passed",
                patched_exit_code=0,
                reproduced_on_base=True,
                passed_on_patched=True,
                generated_test_paths=("tests/test_bug.py",),
            ),
        }
    )
    assert extended.differential_check is not None
    assert extended.differential_check.reproduced_on_base is True
