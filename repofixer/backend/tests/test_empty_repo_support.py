"""Focused regression tests for empty-repository indexing, compatibility, and safe new Python source files."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import pytest

from app.agents.models import (
    CandidatePatch,
    FixPlan,
    IssueAnalysis,
    IssueInput,
    PlannedChange,
)
from app.agents.patch_validator import is_approved_new_source_path, validate_patch
from app.agents.workflow import IssueToPatchWorkflow
from app.core.config import (
    AgentGenerationSettings,
    DEFAULT_PINNED_PYTHON_IMAGE,
    ExecutionSettings,
    INTERNAL_EXECUTION_BASE,
    IndexingSettings,
)
from app.execution.models import TestExecutionResult
from app.execution.workflow import PatchExecutionWorkflow
from app.ingestion.compatibility import RepositoryCompatibilityDetector
from app.ingestion.models import IngestionRecord, RepositoryRequest
from app.models.repository import SingleInstanceLock, SqliteRepositoryStore
from app.rag.indexing import RepositoryIndexingCoordinator
from app.rag.retrieval import HybridRetrievalService, RetrievalResponse


def _init_readme_repo(repo_dir: Path) -> str:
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
    (repo_dir / "README.md").write_text("# repofixer-pr-test\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, capture_output=True, env=env)
    return subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


class _FakeIngestion:
    def __init__(self, workspace: Path, sha: str) -> None:
        self._workspace = workspace
        self._sha = sha

    def ingest(self, request: RepositoryRequest) -> IngestionRecord:
        return IngestionRecord(
            repository_url=request.repository_url,
            resolved_commit_sha=self._sha,
            branch=request.branch,
            workspace_path=self._workspace,
            operation_id=uuid4(),
        )

    def cleanup(self, record: IngestionRecord) -> None:
        return None


class _NoOpVectors:
    def initialize(self) -> None:
        raise AssertionError("Qdrant upsert should not be called for empty repo")

    def upsert(self, chunks, vectors) -> None:
        raise AssertionError("Qdrant upsert should not be called for empty repo")

    def delete(self, repository_id: str, commit_sha: str) -> None:
        return None

    def health_check(self) -> bool:
        return True


def test_1_readme_only_repository_indexing_completes_with_empty_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    ws = tmp_path / "readme_repo"
    sha = _init_readme_repo(ws)

    store = SqliteRepositoryStore(tmp_path / "repofixer.db")
    repo, _ = store.register_repository(
        full_name="V-2007-P/repofixer-pr-test",
        canonical_url="https://github.com/V-2007-P/repofixer-pr-test.git",
        default_branch="main",
    )
    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "repofixer.lock"),
        settings=IndexingSettings(qdrant_url="http://127.0.0.1:6333"),
        ingestion_service=_FakeIngestion(ws, sha),  # type: ignore[arg-type]
        vector_backend=_NoOpVectors(),  # type: ignore[arg-type]
        allow_external_embedding=True,
    )
    coord.startup()
    try:
        job = coord.enqueue_indexing(repo.repository_id, branch="main")
        deadline = time.monotonic() + 10.0
        updated_job = store.get_job(job.job_id)
        while time.monotonic() < deadline and updated_job is not None and updated_job.status not in {"ready", "failed"}:
            time.sleep(0.05)
            updated_job = store.get_job(job.job_id)
    finally:
        coord.shutdown()

    updated_repo = store.get_repository(repo.repository_id)
    assert updated_repo is not None and updated_repo.status == "ready"
    assert updated_repo.current_commit_sha == sha
    assert updated_job is not None and updated_job.status == "ready"
    assert updated_job.chunks_count == 0
    assert updated_job.files_selected == 0
    assert coord.snapshot.active_commits[str(repo.repository_id)] == sha


def test_2_empty_repo_compatibility_vs_non_python_repo(tmp_path: Path) -> None:
    detector = RepositoryCompatibilityDetector()

    empty_ws = tmp_path / "empty"
    empty_ws.mkdir()
    (empty_ws / "README.md").write_text("# Test\n", encoding="utf-8")
    _, empty_report = detector.analyze(empty_ws, execution_image=DEFAULT_PINNED_PYTHON_IMAGE)
    assert empty_report.status == "partially_supported"
    assert empty_report.patch_generation == "supported"
    assert empty_report.m4_ready is False

    go_ws = tmp_path / "go_repo"
    go_ws.mkdir()
    (go_ws / "go.mod").write_text("module example.com/app\n", encoding="utf-8")
    (go_ws / "main.go").write_text("package main\nfunc main() {}\n", encoding="utf-8")
    _, go_report = detector.analyze(go_ws, execution_image=DEFAULT_PINNED_PYTHON_IMAGE)
    assert go_report.status == "unsupported"
    assert go_report.patch_generation == "unsupported"


def test_3_new_python_source_validation_and_unsafe_path_rejection() -> None:
    assert is_approved_new_source_path("greetings.py") is True
    assert is_approved_new_source_path("pkg/greetings.py") is True

    for unsafe in (
        "",
        "../escape.py",
        "/abs/greetings.py",
        ".env",
        ".env.local",
        ".git/hooks/pre-commit.py",
        ".github/workflows/ci.yml",
        "node_modules/pkg.py",
        "credentials.json",
        "README.md",
        "script.sh",
        "tests/test_greetings.py",
    ):
        assert is_approved_new_source_path(unsafe) is False, f"Expected rejection for {unsafe}"

    good_diff = (
        "diff --git a/greetings.py b/greetings.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/greetings.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+def greet(name: str) -> str:\n"
        "+    if not name:\n"
        "+        return 'Hello, World!'\n"
        "+    return f'Hello, {name}!'\n"
        "diff --git a/tests/test_greetings.py b/tests/test_greetings.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_greetings.py\n"
        "@@ -0,0 +1,3 @@\n"
        "+from greetings import greet\n"
        "+def test_greet():\n"
        "+    assert greet('') == 'Hello, World!'\n"
    )
    res_ok = validate_patch(
        good_diff,
        {"greetings.py", "tests/test_greetings.py"},
        allowed_new_test_paths={"tests/test_greetings.py"},
        allowed_new_source_paths={"greetings.py"},
    )
    assert res_ok.valid is True

    bad_diff = (
        "diff --git a/.env b/.env\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/.env\n"
        "@@ -0,0 +1,1 @@\n"
        "+SECRET=123\n"
    )
    res_bad = validate_patch(
        bad_diff,
        {".env"},
        allowed_new_source_paths={".env"},
    )
    assert res_bad.valid is False


class _EmptyRepoFakeModel:
    def analyze_issue(self, issue: IssueInput) -> IssueAnalysis:
        return IssueAnalysis(
            outcome="actionable",
            summary="Create greetings.py and pytest tests",
            category="feature",
            keywords=("greetings", "greet", "pytest"),
        )

    def analyze_context(self, issue, evidence):
        raise AssertionError("analyze_context should not be called when evidence is empty")

    def plan_fix(self, issue, investigation, evidence) -> FixPlan:
        return FixPlan(
            proposed_change="Create greetings.py and tests/test_greetings.py",
            changes=(
                PlannedChange(path="greetings.py", symbol_name="greet", reason="implement greet", change_type="create_file"),
                PlannedChange(path="tests/test_greetings.py", symbol_name="test_greet", reason="add pytest tests", change_type="create_test"),
            ),
        )

    def generate_patch(self, issue, plan, evidence, feedback) -> CandidatePatch:
        return CandidatePatch(
            unified_diff=(
                "diff --git a/greetings.py b/greetings.py\n"
                "new file mode 100644\n"
                "--- /dev/null\n"
                "+++ b/greetings.py\n"
                "@@ -0,0 +1,4 @@\n"
                "+def greet(name: str) -> str:\n"
                "+    if not name:\n"
                "+        return 'Hello, World!'\n"
                "+    return f'Hello, {name}!'\n"
                "diff --git a/tests/test_greetings.py b/tests/test_greetings.py\n"
                "new file mode 100644\n"
                "--- /dev/null\n"
                "+++ b/tests/test_greetings.py\n"
                "@@ -0,0 +1,4 @@\n"
                "+from greetings import greet\n"
                "+def test_greet():\n"
                "+    assert greet('Alice') == 'Hello, Alice!'\n"
                "+    assert greet('') == 'Hello, World!'\n"
            ),
            rationale="Implement greet and unit tests",
        )


class _EmptyRetrieval:
    def retrieve(self, query: str, repository_id: str, commit_sha: str) -> RetrievalResponse:
        return RetrievalResponse(hits=(), failures=(), degraded=False)


class _FakeM4Runner:
    def run(self, workspace_path, selection, config) -> TestExecutionResult:
        assert (workspace_path / "tests" / "test_greetings.py").is_file()
        if not (workspace_path / "greetings.py").is_file():
            return TestExecutionResult(
                status="failed",
                exit_code=1,
                stderr="ModuleNotFoundError: No module named 'greetings'",
                duration_seconds=0.05,
                container_cleaned=True,
                failure_category="test_failure",
            )
        return TestExecutionResult(status="passed", exit_code=0, stdout="1 passed", duration_seconds=0.1, container_cleaned=True)


def test_4_empty_repo_issue_driven_generation_and_m4_execution(tmp_path: Path) -> None:
    repo_dir = tmp_path / "empty_git"
    sha = _init_readme_repo(repo_dir)
    issue = IssueInput(title="Add greeting function", description="Create greetings.py with greet(name) and pytest tests")

    # Default allow_empty_repository=False preserves insufficient_evidence
    wf = IssueToPatchWorkflow(
        _EmptyRepoFakeModel(),
        _EmptyRetrieval(),  # type: ignore[arg-type]
        settings=AgentGenerationSettings(patch_strategy="edits"),
    )
    res_default = wf.run(issue, "repo-1", sha)
    assert res_default.status == "insufficient_evidence"

    # allow_empty_repository=True permits issue-driven creation of greetings.py + tests/test_greetings.py
    res_empty = wf.run(issue, "repo-1", sha, allow_empty_repository=True)
    assert res_empty.status == "success"
    assert res_empty.patch is not None
    assert res_empty.plan is not None

    m4 = PatchExecutionWorkflow(
        settings=ExecutionSettings(workspace_root=INTERNAL_EXECUTION_BASE / f"test-empty-{uuid4().hex[:8]}"),
        runner=_FakeM4Runner(),
    )
    report = m4.run(
        repository_id="repo-1",
        expected_commit_sha=sha,
        source_workspace=repo_dir,
        patch=res_empty.patch,
        plan=res_empty.plan,
        issue_analysis=res_empty.issue_analysis,
        evidence=(),
    )
    assert report.final_status == "success"
    assert report.patch_application_status == "applied"
