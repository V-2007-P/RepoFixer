"""Phase 2 tests: ReviewExecutionCoordinator M4 reflection wiring, consent/quota gating, and bounded retries."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import subprocess
from uuid import uuid4

from app.agents.models import (
    CandidatePatch,
    Evidence,
    FixPlan,
    IssueAnalysis,
    IssueInput,
    PatchRunRecord,
    PatchValidation,
    PlannedChange,
    WorkflowResult,
)
from app.agents.quota import GenerationQuotaSettings, GenerationRateLimiter, SqliteGenerationQuotaStore
from app.agents.review_service import ReviewExecutionCoordinator
from app.agents.workflow import GeminiAgentModel
from app.api.approval import ApprovalService
from app.core.config import AgentGenerationSettings, ApprovalSettings, ExecutionSettings
from app.execution.docker_runner import TestExecutionResult
from app.execution.workflow import PatchExecutionWorkflow
from app.ingestion.models import IngestionRecord, RepositoryRequest
from app.models.approval import SqliteApprovalStore
from app.models.execution import SqliteExecutionStore
from app.models.patch_run import SqlitePatchRunStore
from app.models.repository import RepositoryRecord, SqliteRepositoryStore


def _init_repo(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True, capture_output=True)
    (path / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (path / "test_app.py").write_text("from app import add\n\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=path, check=True, capture_output=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, check=True, capture_output=True, text=True).stdout.strip()


class _FakeIngestion:
    def __init__(self, repo_path: Path, commit_sha: str) -> None:
        self._repo_path = repo_path
        self._commit_sha = commit_sha

    def ingest(self, request: RepositoryRequest) -> IngestionRecord:
        return IngestionRecord(
            operation_id=uuid4(),
            repository_url=request.repository_url,
            workspace_path=self._repo_path,
            resolved_commit_sha=self._commit_sha,
            branch=request.branch,
        )

    def cleanup(self, ingested: IngestionRecord) -> bool:
        return True


class _FakeReflectionModel:
    def __init__(self, fixed_diff: str) -> None:
        self.fixed_diff = fixed_diff
        self.calls: list[tuple[str, ...]] = []

    def analyze_issue(self, issue):  # pragma: no cover
        raise NotImplementedError

    def analyze_context(self, issue, evidence):  # pragma: no cover
        raise NotImplementedError

    def plan_fix(self, issue, investigation, evidence):  # pragma: no cover
        raise NotImplementedError

    def generate_patch(self, issue, plan, evidence, feedback):
        self.calls.append(tuple(feedback))
        return CandidatePatch(unified_diff=self.fixed_diff, rationale="fixed after test failure")


class _FailThenPassRunner:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, workspace_path: Path, selection, config) -> TestExecutionResult:
        self.calls += 1
        app_text = (workspace_path / "app.py").read_text(encoding="utf-8")
        if "return a + b" in app_text:
            return TestExecutionResult(
                status="passed",
                exit_code=0,
                stdout="1 passed",
                stderr="",
                duration_seconds=0.1,
                container_cleaned=True,
                failure_category="none",
            )
        return TestExecutionResult(
            status="failed",
            exit_code=1,
            stdout="",
            stderr="AssertionError: assert -1 == 3",
            duration_seconds=0.1,
            container_cleaned=True,
            failure_category="test_failure",
        )


class _AlwaysFailRunner:
    def run(self, workspace_path: Path, selection, config) -> TestExecutionResult:
        return TestExecutionResult(
            status="failed",
            exit_code=1,
            stdout="",
            stderr="AssertionError: always fails",
            duration_seconds=0.1,
            container_cleaned=True,
            failure_category="test_failure",
        )


def _seed_coordinator(
    tmp_path: Path,
    *,
    commit_sha: str,
    repo_dir: Path,
    initial_diff: str,
    model_factory=None,
    allow_external: bool | None = None,
    gemini_key: str = "",
    quota_settings: GenerationQuotaSettings | None = None,
    execution_settings: ExecutionSettings | None = None,
    runner=None,
):
    db_path = tmp_path / "repofixer.db"
    repo_store = SqliteRepositoryStore(db_path)
    patch_store = SqlitePatchRunStore(db_path)
    exec_store = SqliteExecutionStore(db_path)
    approval_store = SqliteApprovalStore(db_path)
    approval_service = ApprovalService(store=approval_store, settings=ApprovalSettings(db_path=db_path))
    limiter = GenerationRateLimiter(
        settings=quota_settings or GenerationQuotaSettings(),
        store=SqliteGenerationQuotaStore(db_path),
    )

    repo_rec, _ = repo_store.register_repository(
        full_name="owner/repo",
        canonical_url="https://github.com/owner/repo.git",
    )
    repo_id = repo_rec.repository_id
    with repo_store._connect() as conn:
        row = conn.execute(
            "SELECT payload_json FROM repositories WHERE repository_id = ?",
            (str(repo_id),),
        ).fetchone()
        import json as _json
        payload = _json.loads(row[0])
        payload["status"] = "ready"
        payload["current_commit_sha"] = commit_sha
        conn.execute(
            "UPDATE repositories SET status = 'ready', current_commit_sha = ?, payload_json = ? WHERE repository_id = ?",
            (commit_sha, _json.dumps(payload), str(repo_id)),
        )

    run_rec, _ = patch_store.enqueue_run(
        repository_id=repo_id,
        commit_sha=commit_sha,
        issue=IssueInput(title="Fix add", description="add should add"),
        max_pending_runs=10,
    )
    run_id = run_rec.run_id
    patch_store.complete_run(
        run_id,
        WorkflowResult(
            status="success",
            issue_analysis=IssueAnalysis(outcome="actionable", summary="Fix add", category="bug", keywords=("add",)),
            evidence=(
                Evidence(
                    repository_id=str(repo_id),
                    commit_sha=commit_sha,
                    path="app.py",
                    symbol_name="add",
                    line_start=1,
                    line_end=2,
                    content="def add(a, b):\n    return a - b",
                    score=1.0,
                    rank=1,
                ),
            ),
            plan=FixPlan(
                proposed_change="Fix add",
                changes=(PlannedChange(path="app.py", change_type="modify", symbol_name="add", reason="fix"),),
            ),
            patch=CandidatePatch(unified_diff=initial_diff, rationale="initial"),
            validation=PatchValidation(valid=True, changed_paths=("app.py",)),
            attempts=1,
        ),
    )

    coord = ReviewExecutionCoordinator(
        patch_run_store=patch_store,
        repository_store=repo_store,
        execution_store=exec_store,
        approval_service=approval_service,
        approval_store=approval_store,
        ingestion_service=_FakeIngestion(repo_dir, commit_sha),  # type: ignore[arg-type]
        execution_settings=execution_settings or ExecutionSettings(max_attempts=2),
        agent_settings=AgentGenerationSettings(),
        rate_limiter=limiter,
        model_factory=model_factory,
        allow_external_generation=allow_external,
        gemini_api_key_provider=lambda: gemini_key,
    )
    if runner is not None:
        def _with_fake_runner() -> PatchExecutionWorkflow:
            return PatchExecutionWorkflow(
                model=coord._resolve_reflection_model(),
                settings=coord._execution_settings,
                runner=runner,
            )

        coord._execution_workflow_factory = _with_fake_runner  # type: ignore[method-assign]
    return coord, run_id, limiter


def test_reflection_model_respects_consent_key_and_quota(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    commit = _init_repo(repo_dir)
    diff = "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a * b\n"

    # 1. Consent disabled -> model=None even if key is present
    c1, _, _ = _seed_coordinator(tmp_path / "c1", commit_sha=commit, repo_dir=repo_dir, initial_diff=diff, allow_external=False, gemini_key="AIzaDummyKey")
    assert c1._resolve_reflection_model() is None

    # 2. Consent enabled + key present + quota available -> GeminiAgentModel
    c2, _, lim2 = _seed_coordinator(tmp_path / "c2", commit_sha=commit, repo_dir=repo_dir, initial_diff=diff, allow_external=True, gemini_key="AIzaDummyKey")
    assert isinstance(c2._resolve_reflection_model(), GeminiAgentModel)

    # 3. Exhausted daily quota -> model=None
    c3, _, lim3 = _seed_coordinator(
        tmp_path / "c3",
        commit_sha=commit,
        repo_dir=repo_dir,
        initial_diff=diff,
        allow_external=True,
        gemini_key="AIzaDummyKey",
        quota_settings=GenerationQuotaSettings(max_requests_per_day=1),
    )
    lim3.reserve_prompt("exhaust daily quota")
    assert c3._resolve_reflection_model() is None


def test_coordinator_execute_run_retries_with_reflection_and_passes(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    commit = _init_repo(repo_dir)
    bad_diff = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a * b\n"
    good_diff = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"

    fake_model = _FakeReflectionModel(good_diff)
    runner = _FailThenPassRunner()
    coord, run_id, _ = _seed_coordinator(
        tmp_path / "pass",
        commit_sha=commit,
        repo_dir=repo_dir,
        initial_diff=bad_diff,
        model_factory=lambda: fake_model,
        allow_external=True,
        execution_settings=ExecutionSettings(max_attempts=3),
        runner=runner,
    )

    rec = coord.execute_run(run_id)
    assert rec.status == "succeeded"
    assert rec.report is not None
    assert rec.report.final_status == "success"
    assert rec.report.execution_status == "passed"
    assert rec.report.attempt == 2
    assert runner.calls == 2
    assert len(fake_model.calls) == 1
    assert any("AssertionError" in part for part in fake_model.calls[0])


def test_coordinator_execute_run_never_reports_pass_when_retries_exhausted(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    commit = _init_repo(repo_dir)
    bad_diff = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a * b\n"

    fake_model = _FakeReflectionModel(bad_diff)
    coord, run_id, _ = _seed_coordinator(
        tmp_path / "fail",
        commit_sha=commit,
        repo_dir=repo_dir,
        initial_diff=bad_diff,
        model_factory=lambda: fake_model,
        allow_external=True,
        execution_settings=ExecutionSettings(max_attempts=2),
        runner=_AlwaysFailRunner(),
    )

    rec = coord.execute_run(run_id)
    assert rec.status == "failed"
    assert rec.report is not None
    assert rec.report.final_status == "retry_exhausted"
    assert rec.report.execution_status == "failed"
    assert rec.report.attempt == 3
    assert len(fake_model.calls) == 2
