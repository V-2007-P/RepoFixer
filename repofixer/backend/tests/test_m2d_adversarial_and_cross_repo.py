"""Milestone 2D: Adversarial dependency, security, M4 integration, and cross-repository tests."""

from __future__ import annotations

import os
import subprocess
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
from app.execution.command_selector import PythonTestCommandSelector
from app.execution.dependencies import PythonDependencyManifestParser
from app.execution.docker_runner import DockerTestRunner
from app.execution.models import DockerExecutionConfig, TestCommandSelection, TestExecutionResult
from app.execution.provisioner import BuilderEnvironmentProfile, PythonEnvironmentProvisioner
from app.execution.workflow import PatchExecutionWorkflow
from app.ingestion.compatibility import RepositoryCompatibilityDetector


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


def _init_git_repo(repo_dir: Path, files: dict[str, str]) -> str:
    env = _git_env()
    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True, env=env)
    for rel, content in files.items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, capture_output=True, env=env)
    return subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _patch(path: str, old: str, new: str, *, header_line: str = "def fn(a, b):", start_line: int = 1) -> CandidatePatch:
    return CandidatePatch(
        unified_diff=(
            f"diff --git a/{path} b/{path}\n"
            f"--- a/{path}\n"
            f"+++ b/{path}\n"
            f"@@ -{start_line},2 +{start_line},2 @@\n"
            f" {header_line}\n"
            f"-{old}\n"
            f"+{new}\n"
        ),
        rationale="test patch",
    )


def _context(sha: str, path: str, content: str):
    issue = IssueAnalysis(outcome="actionable", summary="fix bug", category="bug", keywords=("fix",))
    evidence = (
        Evidence(
            repository_id="repo",
            commit_sha=sha,
            path=path,
            symbol_name="fn",
            line_start=1,
            line_end=1,
            content=content,
            score=1.0,
            rank=1,
        ),
    )
    plan = FixPlan(
        proposed_change="fix",
        changes=(PlannedChange(path=path, symbol_name="fn", reason="bug"),),
    )
    return issue, evidence, plan


class _FakeProvRunner:
    def __init__(self) -> None:
        self.calls = 0

    def probe_environment(self, settings: DependencyProvisioningSettings) -> BuilderEnvironmentProfile:
        return BuilderEnvironmentProfile(python_abi="cp312-cp312", pip_version="24.3", cpu_arch="x86_64")

    def run(self, *, manifest_dir: Path, staging_deps_dir: Path, settings: DependencyProvisioningSettings):
        self.calls += 1
        (staging_deps_dir / "pytest.py").write_text("# stub\n", encoding="utf-8")
        return 0, "", "", False


class _FakeTestRunner:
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

    def analyze_issue(self, issue): raise NotImplementedError
    def analyze_context(self, issue, evidence): raise NotImplementedError
    def plan_fix(self, issue, investigation, evidence): raise NotImplementedError

    def generate_patch(self, issue, plan, evidence, feedback):
        p = self._patches[min(self.calls, len(self._patches) - 1)]
        self.calls += 1
        return p


def test_1_adversarial_requirements_includes_urls_vcs_editable_and_indexes(tmp_path: Path) -> None:
    parser = PythonDependencyManifestParser()

    # Cyclic -r includes terminate cleanly without infinite recursion or duplicates
    cyc = tmp_path / "cyclic"
    cyc.mkdir()
    (cyc / "requirements.txt").write_text("-r requirements-b.txt\n", encoding="utf-8")
    (cyc / "requirements-b.txt").write_text("-r requirements.txt\npytest==8.3.0\n", encoding="utf-8")
    res_cyc = parser.parse(cyc)
    assert res_cyc.is_provisionable is True
    assert res_cyc.resolved_requirements == ("pytest==8.3.0",)

    # Path traversal in -r include
    trav = tmp_path / "trav" / "repo"
    trav.mkdir(parents=True)
    (tmp_path / "trav" / "secret.txt").write_text("requests==2.32.3\n", encoding="utf-8")
    (trav / "requirements.txt").write_text("-r ../secret.txt\n", encoding="utf-8")
    res_trav = parser.parse(trav)
    assert res_trav.is_provisionable is False
    assert any(d.severity == "blocking" for d in res_trav.unsupported_diagnostics)

    # Excessively deep -r include chain (>10)
    deep = tmp_path / "deep"
    deep.mkdir()
    for i in range(13):
        nxt = f"-r req_{i + 1}.txt\n" if i < 12 else "pytest==8.3.0\n"
        fname = "requirements.txt" if i == 0 else f"req_{i}.txt"
        (deep / fname).write_text(nxt, encoding="utf-8")
    res_deep = parser.parse(deep)
    assert res_deep.is_provisionable is False

    # VCS, direct URL, local path, editable, custom index
    for bad_line in (
        "git+https://github.com/org/pkg.git#egg=pkg",
        "https://evil.example.com/pkg-1.0-py3-none-any.whl",
        "file:///tmp/localpkg",
        "./localpkg",
        "-e .",
        "--index-url https://evil.example.com/simple\npytest==8.3.0",
        "--extra-index-url https://evil.example.com/simple\npytest==8.3.0",
    ):
        case_dir = tmp_path / f"bad_{uuid4().hex[:6]}"
        case_dir.mkdir()
        (case_dir / "requirements.txt").write_text(bad_line + "\n", encoding="utf-8")
        parsed = parser.parse(case_dir)
        assert parsed.is_provisionable is False, f"Expected blocking diagnostic for: {bad_line}"
        assert parsed.unsupported_diagnostics


def test_2_adversarial_malformed_manifests_conflicts_and_non_executing_setup_py(tmp_path: Path) -> None:
    parser = PythonDependencyManifestParser()

    # Dynamic setup.py must NEVER be executed
    dyn = tmp_path / "dyn_setup"
    dyn.mkdir()
    pwn_marker = dyn / "pwned.txt"
    (dyn / "setup.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(pwn_marker)!r}).write_text('executed')\n"
        "from setuptools import setup\n"
        "setup(name='x', install_requires=get_deps())\n",
        encoding="utf-8",
    )
    res_dyn = parser.parse(dyn)
    assert not pwn_marker.exists()
    assert res_dyn.is_provisionable is False
    assert any(d.code == "dynamic_setup_py" for d in res_dyn.unsupported_diagnostics)

    # Malformed pyproject.toml, Pipfile.lock, poetry.lock, uv.lock
    for fname, bad_content in (
        ("pyproject.toml", "[project\nbroken = "),
        ("Pipfile.lock", "{not valid json"),
        ("poetry.lock", "[[package]\nbroken"),
        ("uv.lock", "[[package]\nbroken"),
    ):
        mdir = tmp_path / f"mal_{uuid4().hex[:6]}"
        mdir.mkdir()
        (mdir / fname).write_text(bad_content, encoding="utf-8")
        res_mal = parser.parse(mdir)
        assert res_mal.is_provisionable is False, f"Expected failure for malformed {fname}"

    # PEP 440 strict boundary conflicts
    conf_dir = tmp_path / "conflict"
    conf_dir.mkdir()
    (conf_dir / "requirements.txt").write_text("numpy>2.0\nnumpy<=2.0\n", encoding="utf-8")
    res_conf = parser.parse(conf_dir)
    assert res_conf.is_provisionable is False
    assert res_conf.conflicts

    # Unsupported marker variable
    mark_dir = tmp_path / "bad_marker"
    mark_dir.mkdir()
    (mark_dir / "requirements.txt").write_text("pytest==8.3.0; unknown_env_var == '1'\n", encoding="utf-8")
    res_mark = parser.parse(mark_dir)
    assert res_mark.is_provisionable is False
    assert res_mark.unsupported_diagnostics


def test_3_pythonpath_and_minimal_host_env_isolation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PYTHONPATH", "/host/evil/site-packages")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFakeSecret123456789012345")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_FakeSecretToken123456789012345")

    host_env = DockerTestRunner._minimal_host_env()
    assert "PYTHONPATH" not in host_env
    assert "GEMINI_API_KEY" not in host_env
    assert "GITHUB_TOKEN" not in host_env

    ws = tmp_path / "ws"
    deps = tmp_path / "deps"
    ws.mkdir()
    deps.mkdir()
    sel = TestCommandSelection(supported=True, command_id="pytest", command=("python3", "-m", "pytest", "-q", "-o", "cache_dir=/tmp/pytest_cache"))
    args = DockerTestRunner().build_docker_args(
        container_name="m2d-env-test",
        workspace_path=ws,
        selection=sel,
        config=DockerExecutionConfig(provisioned_env_path=deps),
    )
    assert "PYTHONPATH=/opt/repofixer-deps" in args
    assert "/host/evil/site-packages" not in " ".join(args)
    assert f"{deps.resolve()}:/opt/repofixer-deps:ro" in args
    assert "PYTHONDONTWRITEBYTECODE=1" in args
    assert "HOME=/tmp" in args
    assert "TMPDIR=/tmp" in args


def test_4_reflection_retry_preserved_for_test_failure_and_skipped_for_dep_failure(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = _init_git_repo(
        repo,
        {
            "src/calc.py": "def fn(a, b):\n    return a - b\n",
            "tests/test_calc.py": "import pytest\nfrom src.calc import fn\n\ndef test_fn():\n    assert fn(1, 2) == 3\n",
            "requirements.txt": "pytest==8.3.0\n",
        },
    )
    issue, evidence, plan = _context(sha, "src/calc.py", "def fn(a, b):\n    return a - b\n")
    wheelhouse = tmp_path / "wh"
    wheelhouse.mkdir()

    # 1. Retryable test_failure triggers reflection; provisioner hits cache on attempt 2 and releases lease.
    prov_runner = _FakeProvRunner()
    prov_settings = DependencyProvisioningSettings(cache_root=tmp_path / "cache1", trusted_wheelhouse_path=wheelhouse)
    provisioner = PythonEnvironmentProvisioner(settings=prov_settings, runner=prov_runner)
    fail = TestExecutionResult(status="failed", exit_code=1, stdout="fail", duration_seconds=0.1, container_cleaned=True, failure_category="test_failure")
    ok = TestExecutionResult(status="passed", exit_code=0, stdout="1 passed", duration_seconds=0.1, container_cleaned=True)
    model = _FakeModel((_patch("src/calc.py", "    return a - b", "    return a + b"),))
    wf = PatchExecutionWorkflow(
        model=model,
        settings=ExecutionSettings(workspace_root=INTERNAL_EXECUTION_BASE / f"test-m2d-{uuid4().hex[:8]}"),
        provisioner=provisioner,
        provisioning_settings=prov_settings,
        runner=_FakeTestRunner((fail, ok)),
    )
    report = wf.run(
        repository_id="repo",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_patch("src/calc.py", "    return a - b", "    return a * b"),
        plan=plan,
        issue_analysis=issue,
        evidence=evidence,
    )
    assert report.final_status == "success"
    assert report.attempt == 2
    assert prov_runner.calls == 1  # Attempt 2 reused cache!
    assert model.calls == 1

    # 2. Deterministic dependency_unavailable must NOT trigger reflection/retry.
    no_wh_settings = DependencyProvisioningSettings(cache_root=tmp_path / "cache2", trusted_wheelhouse_path=None)
    model_blocked = _FakeModel((_patch("src/calc.py", "    return a - b", "    return a + b"),))
    wf_blocked = PatchExecutionWorkflow(
        model=model_blocked,
        settings=ExecutionSettings(workspace_root=INTERNAL_EXECUTION_BASE / f"test-m2d-{uuid4().hex[:8]}"),
        provisioner=PythonEnvironmentProvisioner(settings=no_wh_settings, runner=_FakeProvRunner()),
        provisioning_settings=no_wh_settings,
        runner=_FakeTestRunner((ok,)),
    )
    rep_blocked = wf_blocked.run(
        repository_id="repo",
        expected_commit_sha=sha,
        source_workspace=repo,
        patch=_patch("src/calc.py", "    return a - b", "    return a + b"),
        plan=plan,
        issue_analysis=issue,
        evidence=evidence,
    )
    assert rep_blocked.final_status == "blocked"
    assert rep_blocked.failure_category == "dependency_unavailable"
    assert model_blocked.calls == 0


def test_5_cross_repository_validation_three_representative_repos(tmp_path: Path) -> None:
    detector = RepositoryCompatibilityDetector()
    parser = PythonDependencyManifestParser()

    # A. python-atomicwrites-like repo (tox.ini py.test + tests/test_atomicwrites.py)
    atomic_repo = tmp_path / "atomicwrites"
    sha_a = _init_git_repo(
        atomic_repo,
        {
            "atomicwrites/__init__.py": "def write_atomic():\n    return False\n",
            "tests/test_atomicwrites.py": "import pytest\nfrom atomicwrites import write_atomic\n\ndef test_empty():\n    assert write_atomic() is True\n",
            "tox.ini": "[testenv]\ndeps =\n    test: pytest\ncommands =\n    test: py.test []\n",
            "requirements-test.txt": "pytest==8.3.5\n",
        },
    )
    _, compat_a = detector.analyze(atomic_repo, execution_image=DEFAULT_PINNED_PYTHON_IMAGE)
    assert compat_a.detected_execution_strategy == "pytest"
    parsed_a = parser.parse(atomic_repo)
    assert parsed_a.is_provisionable is True
    assert "pytest==8.3.5" in parsed_a.resolved_requirements

    wh = tmp_path / "wh"
    wh.mkdir()
    prov_settings = DependencyProvisioningSettings(cache_root=tmp_path / "cache", trusted_wheelhouse_path=wh)
    wf_a = PatchExecutionWorkflow(
        settings=ExecutionSettings(workspace_root=INTERNAL_EXECUTION_BASE / f"test-m2d-{uuid4().hex[:8]}"),
        provisioner=PythonEnvironmentProvisioner(settings=prov_settings, runner=_FakeProvRunner()),
        provisioning_settings=prov_settings,
        runner=_FakeTestRunner((TestExecutionResult(status="passed", exit_code=0, stdout="1 passed", duration_seconds=0.1, container_cleaned=True),)),
    )
    issue_a, ev_a, plan_a = _context(sha_a, "atomicwrites/__init__.py", "    return False")
    rep_a = wf_a.run(
        repository_id="atomicwrites",
        expected_commit_sha=sha_a,
        source_workspace=atomic_repo,
        patch=_patch("atomicwrites/__init__.py", "    return False", "    return True", header_line="def write_atomic():"),
        plan=plan_a,
        issue_analysis=issue_a,
        evidence=ev_a,
    )
    assert rep_a.final_status == "success"
    assert rep_a.test_command_id == "pytest"

    # B. House_price_Prediction-like repo (no requirements.txt, util.py imports numpy, no tests)
    house_repo = tmp_path / "house"
    sha_b = _init_git_repo(
        house_repo,
        {
            "util.py": "import numpy as np\n\ndef predict(x):\n    return np.array([x])\n",
        },
    )
    prof_b, compat_b = detector.analyze(house_repo, execution_image=DEFAULT_PINNED_PYTHON_IMAGE)
    assert "NumPy" in prof_b.frameworks
    assert compat_b.m4_ready is False
    parsed_b = parser.parse(house_repo)
    assert parsed_b.manifests_found == ()
    assert parsed_b.inferred_dependencies_used is True
    assert [d.normalized_name for d in parsed_b.runtime_deps] == ["numpy"]
    assert parsed_b.runtime_deps[0].provenance == "ast_inference"
    assert parser.parse(house_repo, infer_ast_dependencies=False).has_external_dependencies is False
    issue_b, ev_b, plan_b = _context(sha_b, "util.py", "import numpy as np")
    rep_b = wf_a.run(
        repository_id="house",
        expected_commit_sha=sha_b,
        source_workspace=house_repo,
        patch=_patch("util.py", "    return np.array([x])", "    return np.array([x], dtype=float)", header_line="def predict(x):", start_line=3),
        plan=plan_b,
        issue_analysis=issue_b,
        evidence=ev_b,
    )
    assert rep_b.final_status == "unsupported"
    assert rep_b.execution_status == "not_run"

    # C. Resume-Analyzer-like repo (empty requirements.txt, top-level nltk.download, no tests)
    resume_repo = tmp_path / "resume"
    sha_c = _init_git_repo(
        resume_repo,
        {
            "requirements.txt": "\n",
            "app.py": "import nltk\nnltk.download('stopwords')\n\ndef run():\n    return 1\n",
        },
    )
    prof_c, compat_c = detector.analyze(resume_repo, execution_image=DEFAULT_PINNED_PYTHON_IMAGE)
    assert compat_c.m4_ready is False
    assert any(r.code == "top_level_network_call" for r in prof_c.risk_indicators)
    parsed_c = parser.parse(resume_repo)
    assert parsed_c.manifests_found == ("requirements.txt",)
    assert parsed_c.resolved_requirements == ()
    issue_c, ev_c, plan_c = _context(sha_c, "app.py", "    return 1")
    rep_c = wf_a.run(
        repository_id="resume",
        expected_commit_sha=sha_c,
        source_workspace=resume_repo,
        patch=_patch("app.py", "    return 1", "    return 2", header_line="def run():", start_line=4),
        plan=plan_c,
        issue_analysis=issue_c,
        evidence=ev_c,
    )
    assert rep_c.final_status == "unsupported"
    assert rep_c.execution_status == "not_run"
