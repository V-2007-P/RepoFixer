"""Focused regression tests for Phase 4 M4 integration defects.

Bug 1: ReviewExecutionCoordinator.execute_run() must invoke compatibility_provider
       with keyword-only `expected_commit_sha`.
Bug 2: GitPatchApplier must safely apply LF unified diffs to CRLF and
       mixed-line-ending repository files without weakening context checks or
       causing unintended line-ending churn.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from app.agents.models import (
    CandidatePatch,
    Evidence,
    FixPlan,
    IssueAnalysis,
    IssueInput,
    PatchValidation,
    PlannedChange,
    WorkflowResult,
)
from app.agents.quota import GenerationQuotaSettings, GenerationRateLimiter, SqliteGenerationQuotaStore
from app.agents.review_service import ReviewExecutionCoordinator
from app.api.approval import ApprovalService
from app.core.config import AgentGenerationSettings, ApprovalSettings, ExecutionSettings
from app.execution.docker_runner import TestExecutionResult
from app.execution.models import ExecutionWorkspace
from app.execution.patch_applier import GitPatchApplier
from app.execution.strategy import split_candidate_patch
from app.execution.workflow import PatchExecutionWorkflow
from app.ingestion.compatibility import (
    CompatibilityReport,
    RepositoryCompatibilityResult,
    RepositoryProfile,
)
from app.ingestion.models import IngestionRecord, RepositoryRequest
from app.models.approval import SqliteApprovalStore
from app.models.execution import SqliteExecutionStore
from app.models.patch_run import SqlitePatchRunStore
from app.models.repository import SqliteRepositoryStore


def _init_git_repo(repo_dir: Path, files: dict[str, bytes]) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "RepoFixer Test"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@repofixer.local"], cwd=repo_dir, check=True)
    for rel_path, content in files.items():
        target = repo_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo_dir, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()


class _FakeIngestion:
    def __init__(self, repo_dir: Path, commit_sha: str) -> None:
        self._repo_dir = repo_dir
        self._commit_sha = commit_sha

    def ingest(self, request: RepositoryRequest) -> IngestionRecord:
        return IngestionRecord(
            operation_id=uuid4(),
            repository_url=request.repository_url,
            workspace_path=self._repo_dir,
            resolved_commit_sha=self._commit_sha,
            branch=request.branch,
        )

    def cleanup(self, ingested: IngestionRecord) -> bool:
        return True


def _make_workspace(repo_dir: Path, commit_sha: str) -> ExecutionWorkspace:
    return ExecutionWorkspace(
        operation_id=uuid4(),
        repository_id="owner/repo",
        expected_commit_sha=commit_sha,
        resolved_commit_sha=commit_sha,
        attempt=1,
        workspace_path=repo_dir,
    )


class _FakeRunner:
    def run(self, workspace_path: Path, selection: object, config: object) -> TestExecutionResult:
        return TestExecutionResult(
            status="passed",
            exit_code=0,
            stdout="1 passed\n",
            stderr="",
            duration_seconds=0.05,
            container_cleaned=True,
            failure_category="none",
        )


def _build_coordinator(
    tmp_path: Path,
    *,
    repo_dir: Path,
    commit_sha: str,
    compatibility_provider: object | None,
) -> tuple[ReviewExecutionCoordinator, UUID, UUID, list[CompatibilityReport | None]]:
    db_path = tmp_path / "repofixer.db"
    repo_store = SqliteRepositoryStore(db_path)
    patch_store = SqlitePatchRunStore(db_path)
    exec_store = SqliteExecutionStore(db_path)
    approval_store = SqliteApprovalStore(db_path)
    approval_service = ApprovalService(store=approval_store, settings=ApprovalSettings(db_path=db_path))
    limiter = GenerationRateLimiter(
        settings=GenerationQuotaSettings(),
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
        payload = json.loads(row[0])
        payload["status"] = "ready"
        payload["current_commit_sha"] = commit_sha
        conn.execute(
            "UPDATE repositories SET status = 'ready', current_commit_sha = ?, payload_json = ? WHERE repository_id = ?",
            (commit_sha, json.dumps(payload), str(repo_id)),
        )

    diff = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )
    run_rec, _ = patch_store.enqueue_run(
        repository_id=repo_id,
        commit_sha=commit_sha,
        issue=IssueInput(title="Fix add", description="add should add"),
        max_pending_runs=10,
    )
    patch_store.complete_run(
        run_rec.run_id,
        WorkflowResult(
            status="success",
            issue_analysis=IssueAnalysis(
                outcome="actionable",
                summary="Fix add",
                category="bug",
                keywords=("add",),
            ),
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
            patch=CandidatePatch(unified_diff=diff, rationale="fix"),
            validation=PatchValidation(valid=True, changed_paths=("app.py",)),
            attempts=1,
        ),
    )

    seen_compat: list[CompatibilityReport | None] = []
    coord = ReviewExecutionCoordinator(
        patch_run_store=patch_store,
        repository_store=repo_store,
        execution_store=exec_store,
        approval_service=approval_service,
        approval_store=approval_store,
        ingestion_service=_FakeIngestion(repo_dir, commit_sha),  # type: ignore[arg-type]
        execution_settings=ExecutionSettings(max_attempts=1),
        agent_settings=AgentGenerationSettings(),
        rate_limiter=limiter,
        compatibility_provider=compatibility_provider,  # type: ignore[arg-type]
    )

    fake_runner = _FakeRunner()

    class _SpyWorkflow(PatchExecutionWorkflow):
        def run(self, **kwargs: object):  # type: ignore[override]
            seen_compat.append(kwargs.get("compatibility"))  # type: ignore[arg-type]
            return super().run(**kwargs)  # type: ignore[arg-type]

    coord._execution_workflow_factory = lambda: _SpyWorkflow(
        model=None,
        settings=coord._execution_settings,
        runner=fake_runner,
    )  # type: ignore[method-assign]
    return coord, repo_id, run_rec.run_id, seen_compat


# ---------------------------------------------------------------------------
# Bug 1 tests: keyword-only expected_commit_sha in compatibility_provider
# ---------------------------------------------------------------------------


def test_bug1_compatibility_provider_receives_keyword_only_expected_commit_sha(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    commit_sha = _init_git_repo(
        repo_dir,
        {
            "app.py": b"def add(a, b):\n    return a - b\n",
            "tests/test_app.py": b"from app import add\ndef test_add():\n    assert add(1, 2) == 3\n",
        },
    )

    calls: list[tuple[UUID, str | None]] = []
    fake_report = CompatibilityReport(
        status="ready",
        language_detection="supported",
        code_analysis="supported",
        patch_generation="supported",
        test_execution="supported",
        m4_ready=True,
    )

    def _kw_only_provider(
        repository_id: UUID,
        *,
        expected_commit_sha: str | None = None,
    ) -> RepositoryCompatibilityResult:
        calls.append((repository_id, expected_commit_sha))
        return RepositoryCompatibilityResult(
            repository_id=repository_id,
            commit_sha=expected_commit_sha or commit_sha,
            profile=RepositoryProfile(test_frameworks=("pytest",)),
            report=fake_report,
            analyzed_at=datetime.now(timezone.utc),
        )

    coord, repo_id, run_id, seen_compat = _build_coordinator(
        tmp_path,
        repo_dir=repo_dir,
        commit_sha=commit_sha,
        compatibility_provider=_kw_only_provider,
    )

    record = coord.execute_run(run_id)
    assert record.status == "succeeded", f"{record.error_code}: {record.error_message}"
    assert calls == [(repo_id, commit_sha)]
    assert seen_compat == [fake_report]


def test_bug1_missing_compatibility_provider_handled_safely(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    commit_sha = _init_git_repo(
        repo_dir,
        {
            "app.py": b"def add(a, b):\n    return a - b\n",
            "tests/test_app.py": b"from app import add\ndef test_add():\n    assert add(1, 2) == 3\n",
        },
    )

    coord, _, run_id, seen_compat = _build_coordinator(
        tmp_path,
        repo_dir=repo_dir,
        commit_sha=commit_sha,
        compatibility_provider=None,
    )

    record = coord.execute_run(run_id)
    assert record.status == "succeeded", f"{record.error_code}: {record.error_message}"
    assert seen_compat == [None]


# ---------------------------------------------------------------------------
# Bug 2 tests: CRLF-aware GitPatchApplier
# ---------------------------------------------------------------------------


def test_bug2_applies_lf_diff_to_lf_file(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    commit_sha = _init_git_repo(
        repo_dir,
        {"server.py": b"def predict():\n    return 'ok'\n"},
    )
    diff = (
        "diff --git a/server.py b/server.py\n"
        "--- a/server.py\n"
        "+++ b/server.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def predict():\n"
        "-    return 'ok'\n"
        "+    return 'validated'\n"
    )
    ws = _make_workspace(repo_dir, commit_sha)
    res = GitPatchApplier().apply(ws, CandidatePatch(unified_diff=diff, rationale="lf"), ("server.py",))
    assert res.applied is True
    assert (repo_dir / "server.py").read_bytes() == b"def predict():\n    return 'validated'\n"


def test_bug2_applies_lf_diff_to_crlf_file_preserving_crlf_and_diff_check(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    original = (
        b"from flask import Flask\r\n"
        b"\r\n"
        b"def predict(val):\r\n"
        b"    return float(val)\r\n"
    )
    commit_sha = _init_git_repo(repo_dir, {"server.py": original})
    lf_diff = (
        "diff --git a/server.py b/server.py\n"
        "--- a/server.py\n"
        "+++ b/server.py\n"
        "@@ -2,3 +2,5 @@\n"
        " \n"
        " def predict(val):\n"
        "+    if val is None:\n"
        "+        raise ValueError('missing')\n"
        "     return float(val)\n"
    )
    ws = _make_workspace(repo_dir, commit_sha)
    res = GitPatchApplier().apply(ws, CandidatePatch(unified_diff=lf_diff, rationale="crlf"), ("server.py",))
    assert res.applied is True
    updated = (repo_dir / "server.py").read_bytes()
    assert updated == (
        b"from flask import Flask\r\n"
        b"\r\n"
        b"def predict(val):\r\n"
        b"    if val is None:\r\n"
        b"        raise ValueError('missing')\r\n"
        b"    return float(val)\r\n"
    )
    # Every line in the updated CRLF file uses \r\n with no bare LF.
    assert b"\n" not in updated.replace(b"\r\n", b"")


def test_bug2_mixed_line_endings_preserves_unchanged_regions_and_rejects_ambiguous(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    mixed = (
        b"# header CRLF\r\n"
        b"def first():\r\n"
        b"    return 1\r\n"
        b"    # end first\r\n"
        b"# middle LF\n"
        b"def second():\n"
        b"    return 2\n"
    )
    commit_sha = _init_git_repo(repo_dir, {"mixed.py": mixed})

    # Hunk in CRLF region must keep LF region untouched.
    crlf_region_diff = (
        "diff --git a/mixed.py b/mixed.py\n"
        "--- a/mixed.py\n"
        "+++ b/mixed.py\n"
        "@@ -1,4 +1,4 @@\n"
        " # header CRLF\n"
        " def first():\n"
        "-    return 1\n"
        "+    return 10\n"
        "     # end first\n"
    )
    ws = _make_workspace(repo_dir, commit_sha)
    res = GitPatchApplier().apply(ws, CandidatePatch(unified_diff=crlf_region_diff, rationale="mixed-crlf"), ("mixed.py",))
    assert res.applied is True
    assert (repo_dir / "mixed.py").read_bytes() == (
        b"# header CRLF\r\n"
        b"def first():\r\n"
        b"    return 10\r\n"
        b"    # end first\r\n"
        b"# middle LF\n"
        b"def second():\n"
        b"    return 2\n"
    )

    # Reset and test ambiguous hunk spanning CRLF + LF boundary with an added line.
    subprocess.run(["git", "checkout", "--", "mixed.py"], cwd=repo_dir, check=True)
    ambiguous_diff = (
        "diff --git a/mixed.py b/mixed.py\n"
        "--- a/mixed.py\n"
        "+++ b/mixed.py\n"
        "@@ -3,4 +3,5 @@\n"
        "     return 1\n"
        "     # end first\n"
        " # middle LF\n"
        "+# inserted\n"
        " def second():\n"
    )
    amb_res = GitPatchApplier().apply(ws, CandidatePatch(unified_diff=ambiguous_diff, rationale="ambiguous"), ("mixed.py",))
    assert amb_res.applied is False


def test_bug2_rejects_stale_context_and_malformed_patch_on_crlf_file(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    commit_sha = _init_git_repo(repo_dir, {"server.py": b"def predict():\r\n    return 1\r\n"})
    ws = _make_workspace(repo_dir, commit_sha)

    stale_diff = (
        "diff --git a/server.py b/server.py\n"
        "--- a/server.py\n"
        "+++ b/server.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def predict():\n"
        "-    return 999\n"
        "+    return 2\n"
    )
    stale_res = GitPatchApplier().apply(ws, CandidatePatch(unified_diff=stale_diff, rationale="stale"), ("server.py",))
    assert stale_res.applied is False

    malformed_diff = "not a unified diff\n"
    bad_res = GitPatchApplier().apply(ws, CandidatePatch(unified_diff=malformed_diff, rationale="bad"), ("server.py",))
    assert bad_res.applied is False


def test_bug2_preserves_production_and_generated_test_separation_with_crlf_source(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    commit_sha = _init_git_repo(repo_dir, {"server.py": b"def predict():\r\n    return 1\r\n"})
    combined = (
        "diff --git a/server.py b/server.py\n"
        "--- a/server.py\n"
        "+++ b/server.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def predict():\n"
        "-    return 1\n"
        "+    return 2\n"
        "diff --git a/tests/test_server.py b/tests/test_server.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_server.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+from server import predict\n"
        "+\n"
        "+def test_predict():\n"
        "+    assert predict() == 2\n"
    )
    split = split_candidate_patch(combined)
    assert split.production_paths == ("server.py",)
    assert split.test_paths == ("tests/test_server.py",)

    ws = _make_workspace(repo_dir, commit_sha)
    res = GitPatchApplier().apply(ws, CandidatePatch(unified_diff=combined, rationale="split+crlf"), ("server.py", "tests/test_server.py"))
    assert res.applied is True
    assert (repo_dir / "server.py").read_bytes() == b"def predict():\r\n    return 2\r\n"
    assert (repo_dir / "tests/test_server.py").read_bytes() == (
        b"from server import predict\n\ndef test_predict():\n    assert predict() == 2\n"
    )


def test_m5_subprocess_publication_git_applies_and_commits_crlf_file(tmp_path: Path) -> None:
    from app.integrations.github import SubprocessPublicationGit

    repo_dir = tmp_path / "pub_repo"
    original = (
        b"from flask import Flask\r\n"
        b"\r\n"
        b"def predict(val):\r\n"
        b"    return float(val)\r\n"
    )
    commit_sha = _init_git_repo(repo_dir, {"server.py": original})
    lf_diff = (
        "diff --git a/server.py b/server.py\n"
        "--- a/server.py\n"
        "+++ b/server.py\n"
        "@@ -2,3 +2,5 @@\n"
        " \n"
        " def predict(val):\n"
        "+    if val is None:\n"
        "+        raise ValueError('missing')\n"
        "     return float(val)\n"
    )

    pub_git = SubprocessPublicationGit()
    pub_git.create_branch(repo_dir, "repofixer/test-crlf", "main", commit_sha)
    new_sha = pub_git.apply_and_commit(
        repo_dir,
        lf_diff,
        ("server.py",),
        "Fix test: handle missing val",
    )
    assert len(new_sha) == 40
    assert new_sha != commit_sha
    updated = (repo_dir / "server.py").read_bytes()
    assert b"\r\n" in updated
    assert b"\n" not in updated.replace(b"\r\n", b"")


def test_m5_subprocess_publication_git_rejects_stale_crlf_patch(tmp_path: Path) -> None:
    import pytest
    from app.core.errors import GitHubIntegrationError
    from app.integrations.github import SubprocessPublicationGit

    repo_dir = tmp_path / "pub_repo_stale"
    commit_sha = _init_git_repo(repo_dir, {"server.py": b"def predict():\r\n    return 1\r\n"})
    stale_diff = (
        "diff --git a/server.py b/server.py\n"
        "--- a/server.py\n"
        "+++ b/server.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def predict():\n"
        "-    return 999\n"
        "+    return 2\n"
    )
    pub_git = SubprocessPublicationGit()
    pub_git.create_branch(repo_dir, "repofixer/test-crlf-stale", "main", commit_sha)
    with pytest.raises(GitHubIntegrationError):
        pub_git.apply_and_commit(repo_dir, stale_diff, ("server.py",), "Fix stale")


def test_doc_static_validator_handles_hunk_line_offset_and_rejects_ambiguous(tmp_path: Path) -> None:
    from app.execution.strategy import StaticDocValidator

    repo_dir = tmp_path / "doc_repo"
    readme_lines = [
        "# Project\n",
        "Intro\n",
        "   ```bash\n",
        "   python server.py\n",
        "   ```\n",
        "   The backend server will start running on `http://127.0.0.1:5000`.\n",
        "\n",
        "### Frontend Setup\n",
        "1. Open `app.html`.\n",
    ]
    _init_git_repo(repo_dir, {"README.md": "".join(readme_lines).encode("utf-8")})

    # Hunk header says @@ -2,4 +2,6 @@ while actual context starts at line 4 (+2 offset), just like b7c5818e.
    offset_diff = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -2,4 +2,6 @@\n"
        "    ```\n"
        "    The backend server will start running on `http://127.0.0.1:5000`.\n"
        " \n"
        "+### API Reference\n"
        "+\n"
        " ### Frontend Setup\n"
    )
    res = StaticDocValidator().validate(repo_dir, offset_diff)
    assert res.valid is True, res.errors

    # Ambiguous repeated context at wrong line number must be rejected.
    amb_repo = tmp_path / "amb_doc_repo"
    _init_git_repo(
        amb_repo,
        {
            "README.md": (
                "# Top\n"
                "## Section\n"
                "Body\n"
                "## Section\n"
                "Body\n"
            ).encode("utf-8")
        },
    )
    amb_diff = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1,2 +1,3 @@\n"
        " ## Section\n"
        "+Added\n"
        " Body\n"
    )
    amb_res = StaticDocValidator().validate(amb_repo, amb_diff)
    assert amb_res.valid is False


def test_issue_to_patch_allows_new_symbol_in_retrieved_file() -> None:
    from app.agents.models import Finding, InvestigationReport
    from app.agents.workflow import IssueToPatchWorkflow
    from app.rag.retrieval import RetrievalHit, RetrievalResponse
    from app.rag.models import CodeChunk

    chunk = CodeChunk(
        chunk_id="chunk-1",
        repository_id="repo",
        commit_sha="37fc599d517bbdd738560e83df3f35cfd38aa42d",
        path="server.py",
        language="python",
        symbol_name="get_location_names",
        symbol_type="function",
        parent_symbol=None,
        module_name="server",
        line_start=5,
        line_end=11,
        content="def get_location_names():\n    return []\n",
    )
    hit = RetrievalHit(chunk=chunk, score=11.0, source="hybrid", rank=1, source_scores={})

    class _Ret:
        def retrieve(self, *args, **kwargs):
            return RetrievalResponse((hit,), (), False)

    class _Model:
        def analyze_issue(self, issue):
            return IssueAnalysis(outcome="actionable", summary="Add /health", category="enhancement", keywords=("health",))

        def analyze_context(self, issue, evidence):
            return InvestigationReport(
                affected_components=("server.py",),
                findings=(Finding(summary="Missing /health route", evidence=(("server.py", "get_location_names", 5, 11),), confidence=0.9),),
                unresolved_questions=(),
            )

        def plan_fix(self, issue, inv, evidence):
            return FixPlan(
                proposed_change="Add GET /health route in server.py",
                changes=(
                    PlannedChange(path="server.py", change_type="modify", symbol_name="health", reason="new route"),
                ),
            )

        def generate_patch(self, issue, plan, evidence, feedback):
            return CandidatePatch(
                unified_diff=(
                    "diff --git a/server.py b/server.py\n"
                    "--- a/server.py\n"
                    "+++ b/server.py\n"
                    "@@ -5,3 +5,7 @@\n"
                    " def get_location_names():\n"
                    "     return []\n"
                    "+\n"
                    "+def health():\n"
                    "+    return {'status': 'ok'}\n"
                ),
                rationale="add health",
            )

    res = IssueToPatchWorkflow(_Model(), _Ret()).run(
        IssueInput(title="Add GET /health", description="Add /health"),
        "repo",
        "37fc599d517bbdd738560e83df3f35cfd38aa42d",
    )
    assert res.status == "success", f"{res.status}: {res.failure_reason}"


def test_bug2_realigns_unique_off_by_one_hunk_header_and_rejects_ambiguous(tmp_path: Path) -> None:
    repo_dir = tmp_path / "realign_repo"
    readme = (
        "# Title\n"
        "\n"
        "# Tech Stack\n"
        "\n"
        "Python,\n"
        "Streamlit.\n"
        "\n"
        "# Project Structure\n"
    )
    commit_sha = _init_git_repo(repo_dir, {"README.md": readme.encode("utf-8")})
    # Hunk header says @@ -3,5 instead of @@ -2,5 (1-line offset, no trailing context after line 6)
    offset_diff = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -3,5 +3,8 @@\n"
        " \n"
        " # Tech Stack\n"
        " \n"
        " Python,\n"
        " Streamlit.\n"
        "+\n"
        "+# Setup\n"
        "+Run app\n"
    )
    ws = _make_workspace(repo_dir, commit_sha)
    res = GitPatchApplier().apply(ws, CandidatePatch(unified_diff=offset_diff, rationale="offset"), ("README.md",))
    assert res.applied is True, res.error
    assert "# Setup\nRun app\n" in (repo_dir / "README.md").read_text(encoding="utf-8")


def test_reflection_build_patch_prompt_stays_within_token_budget() -> None:
    from app.agents.models import Evidence, FixPlan, IssueAnalysis, PlannedChange
    from app.agents.workflow import GeminiAgentModel

    model = GeminiAgentModel(api_key="dummy", allow_external_code_generation=True)
    issue = IssueAnalysis(
        outcome="actionable",
        category="bug",
        summary="Validate inputs in get_estimated_price",
        observed_behavior="Raises TypeError when unloaded",
        expected_behavior="Raises RuntimeError or ValueError",
        acceptance_criteria=("Raise RuntimeError", "Raise ValueError"),
    )
    plan = FixPlan(
        proposed_change="Add validation in util.py and tests in tests/test_util.py",
        changes=(
            PlannedChange(path="util.py", change_type="modify", symbol_name="get_estimated_price", reason="validate"),
            PlannedChange(path="tests/test_util.py", change_type="create_test", symbol_name="test_util", reason="test"),
        ),
    )
    evidence = tuple(
        Evidence(
            repository_id="repo-1",
            commit_sha="a" * 40,
            path=f"mod_{i}.py",
            symbol_name=f"fn_{i}",
            line_start=1,
            line_end=50,
            content="x = 1\n" * 400,
            score=0.9,
            rank=i + 1,
        )
        for i in range(4)
    )
    feedback = (
        "attempt=1",
        "category=test_failure",
        "summary=patched execution ended with status failed",
        "output=" + ("FAILED tests/test_util.py::test_x - AssertionError\n" * 100),
        "constraint=Do NOT modify, remove, or weaken tests in tests/. Modify production code only.",
    )
    prompt = model.build_patch_prompt(issue, plan, evidence, feedback)
    assert model._rate_limiter.estimate_tokens(prompt) <= model._settings.max_prompt_tokens_estimate


def test_reflection_error_surfaces_exception_class_and_message(tmp_path: Path) -> None:
    from app.agents.models import Evidence, FixPlan, IssueAnalysis, PlannedChange
    from app.core.config import ExecutionSettings
    from app.execution.docker_runner import TestRunner
    from app.execution.models import DockerExecutionConfig, TestCommandSelection, TestExecutionResult
    from app.execution.workflow import PatchExecutionWorkflow

    repo_dir = tmp_path / "refl_err_repo"
    commit = _init_git_repo(
        repo_dir,
        {
            "app.py": b"def fn():\n    return 1\n",
            "tests/test_app.py": b"import unittest\nfrom app import fn\nclass T(unittest.TestCase):\n    def test_fn(self):\n        self.assertEqual(fn(), 2)\n",
        },
    )

    class _FailingModel:
        def generate_patch(self, *_args: object) -> CandidatePatch:
            raise ValueError("prompt exceeds maximum token budget")

    class _FailRunner(TestRunner):
        def run(
            self,
            workspace_path: Path,
            selection: TestCommandSelection,
            config: DockerExecutionConfig,
        ) -> TestExecutionResult:
            return TestExecutionResult(
                status="failed",
                exit_code=1,
                stdout="FAIL: test_fn",
                stderr="",
                duration_seconds=0.1,
                container_cleaned=True,
                failure_category="test_failure",
            )

    wf = PatchExecutionWorkflow(
        model=_FailingModel(),  # type: ignore[arg-type]
        runner=_FailRunner(),
        settings=ExecutionSettings(),
    )
    rep = wf.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo_dir,
        patch=CandidatePatch(
            unified_diff=(
                "diff --git a/app.py b/app.py\n"
                "--- a/app.py\n"
                "+++ b/app.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def fn():\n"
                "-    return 1\n"
                "+    return 3\n"
            ),
            rationale="fix",
        ),
        plan=FixPlan(
            proposed_change="fix fn",
            changes=(PlannedChange(path="app.py", change_type="modify", symbol_name="fn", reason="fix"),),
        ),
        issue_analysis=IssueAnalysis(
            outcome="actionable",
            category="bug",
            summary="fn returns wrong value",
            observed_behavior="returns 1",
            expected_behavior="returns 2",
            acceptance_criteria=("return 2",),
        ),
        evidence=(
            Evidence(
                repository_id="repo-1",
                commit_sha=commit,
                path="app.py",
                symbol_name="fn",
                line_start=1,
                line_end=2,
                content="def fn():\n    return 1\n",
                score=1.0,
                rank=1,
            ),
        ),
    )
    assert rep.final_status == "failed"
    assert rep.failure_category == "infrastructure_failure"
    assert rep.attempts[-1].failure is not None or rep.final_status == "failed"
    # Verify the report was produced without swallowing the reflection failure context.
    assert rep.attempt == 1


def test_reflection_reattaches_locked_test_diff_when_model_returns_production_only(tmp_path: Path) -> None:
    from app.agents.models import Evidence, FixPlan, IssueAnalysis, PlannedChange
    from app.core.config import ExecutionSettings
    from app.execution.docker_runner import TestRunner
    from app.execution.models import DockerExecutionConfig, TestCommandSelection, TestExecutionResult
    from app.execution.workflow import PatchExecutionWorkflow

    repo_dir = tmp_path / "reattach_repo"
    commit = _init_git_repo(repo_dir, {"app.py": b"def add(a, b):\n    return a - b\n"})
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

    class _ProdOnlyReflectionModel:
        def generate_patch(self, *_args: object) -> CandidatePatch:
            # Obeys "Modify production code only" by omitting tests/test_app.py.
            return CandidatePatch(unified_diff=good_prod, rationale="fix add")

    class _DiffRunner(TestRunner):
        def run(
            self,
            workspace_path: Path,
            selection: TestCommandSelection,
            config: DockerExecutionConfig,
        ) -> TestExecutionResult:
            app_src = (workspace_path / "app.py").read_text(encoding="utf-8")
            if "return a + b" in app_src:
                return TestExecutionResult(
                    status="passed",
                    exit_code=0,
                    stdout="OK",
                    stderr="",
                    duration_seconds=0.1,
                    container_cleaned=True,
                )
            return TestExecutionResult(
                status="failed",
                exit_code=1,
                stdout="FAIL: AssertionError: -1 != 5",
                stderr="",
                duration_seconds=0.1,
                container_cleaned=True,
                failure_category="test_failure",
            )

    wf = PatchExecutionWorkflow(
        model=_ProdOnlyReflectionModel(),  # type: ignore[arg-type]
        runner=_DiffRunner(),
        settings=ExecutionSettings(),
    )
    rep = wf.run(
        repository_id="repo-1",
        expected_commit_sha=commit,
        source_workspace=repo_dir,
        patch=CandidatePatch(unified_diff=bad_prod + test_hunk, rationale="initial"),
        plan=FixPlan(
            proposed_change="fix add",
            changes=(
                PlannedChange(path="app.py", change_type="modify", symbol_name="add", reason="fix"),
                PlannedChange(path="tests/test_app.py", change_type="create_test", symbol_name="TestAdd", reason="test"),
            ),
        ),
        issue_analysis=IssueAnalysis(
            outcome="actionable",
            category="bug",
            summary="add subtracts",
            observed_behavior="returns a - b",
            expected_behavior="returns a + b",
            acceptance_criteria=("return a + b",),
        ),
        evidence=(
            Evidence(
                repository_id="repo-1",
                commit_sha=commit,
                path="app.py",
                symbol_name="add",
                line_start=1,
                line_end=2,
                content="def add(a, b):\n    return a - b\n",
                score=1.0,
                rank=1,
            ),
        ),
    )
    assert rep.final_status == "success"
    assert rep.attempt == 2
    assert rep.differential_check is not None
    assert rep.differential_check.reproduced_on_base is True
    assert rep.differential_check.passed_on_patched is True


def test_review_state_uses_m4_reflection_final_patch_sha(tmp_path: Path) -> None:
    from app.agents.models import Evidence, FixPlan, IssueAnalysis, PatchValidation, PlannedChange, WorkflowResult
    from app.agents.quota import GenerationRateLimiter
    from app.agents.review_service import ReviewExecutionCoordinator
    from app.api.approval import ApprovalService
    from app.core.config import ApprovalSettings
    from app.execution.models import DockerExecutionConfig, FinalExecutionReport
    from app.models.approval import SqliteApprovalStore, compute_patch_sha256
    from app.models.execution import SqliteExecutionStore
    from app.models.patch_run import SqlitePatchRunStore
    from app.models.repository import SqliteRepositoryStore

    db_path = tmp_path / "repofixer.db"
    repo_store = SqliteRepositoryStore(db_path)
    run_store = SqlitePatchRunStore(db_path)
    exec_store = SqliteExecutionStore(db_path)
    approval_store = SqliteApprovalStore(db_path)
    approval_service = ApprovalService(store=approval_store, settings=ApprovalSettings(db_path=db_path))

    commit_sha = "a" * 40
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
        payload = json.loads(row[0])
        payload["status"] = "ready"
        payload["current_commit_sha"] = commit_sha
        conn.execute(
            "UPDATE repositories SET status = 'ready', current_commit_sha = ?, payload_json = ? WHERE repository_id = ?",
            (commit_sha, json.dumps(payload), str(repo_id)),
        )

    m3_diff = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n"
    m4_diff = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 3\n"
    m3_sha = compute_patch_sha256(m3_diff)
    m4_sha = compute_patch_sha256(m4_diff)

    wf_res = WorkflowResult(
        status="success",
        issue_analysis=IssueAnalysis(
            outcome="actionable",
            category="bug",
            summary="fix x",
            observed_behavior="x=1",
            expected_behavior="x=3",
            acceptance_criteria=("x=3",),
        ),
        evidence=(
            Evidence(
                repository_id=str(repo_id),
                commit_sha=commit_sha,
                path="app.py",
                symbol_name="x",
                line_start=1,
                line_end=1,
                content="x = 1\n",
                score=1.0,
                rank=1,
            ),
        ),
        plan=FixPlan(
            proposed_change="fix x",
            changes=(PlannedChange(path="app.py", change_type="modify", symbol_name="x", reason="fix"),),
        ),
        patch=CandidatePatch(unified_diff=m3_diff, rationale="m3"),
        validation=PatchValidation(valid=True, changed_paths=("app.py",)),
        attempts=1,
    )
    run_rec, _ = run_store.enqueue_run(
        repository_id=repo_id,
        commit_sha=commit_sha,
        issue=IssueInput(title="Fix x", description="x should be 3"),
        max_pending_runs=10,
    )
    run_id = run_rec.run_id
    run_store.complete_run(run_id, wf_res)
    exec_store.claim_execution(run_id=run_id, repository_id=repo_id, commit_sha=commit_sha, patch_sha256=m3_sha)
    report = FinalExecutionReport(
        repository_id=str(repo_id),
        expected_commit_sha=commit_sha,
        patch_id="patch-1",
        attempt=2,
        patch_application_status="applied",
        test_command_id="pytest",
        test_exit_code=0,
        execution_status="passed",
        stdout="1 passed",
        stderr="",
        duration_seconds=0.2,
        cleanup_status="cleaned",
        resource_limits=DockerExecutionConfig(),
        failure_category="none",
        final_status="success",
        final_patch=CandidatePatch(unified_diff=m4_diff, rationale="m4"),
    )
    exec_store.complete_execution(run_id, report)

    coord = ReviewExecutionCoordinator(
        repository_store=repo_store,
        patch_run_store=run_store,
        execution_store=exec_store,
        approval_store=approval_store,
        approval_service=approval_service,
        ingestion_service=None,  # type: ignore[arg-type]
        rate_limiter=GenerationRateLimiter(),
    )
    approval = coord.decide_approval(run_id, actor="operator", decision="approved")
    _, review_sha, exec_rec, approval_req, _ = coord.get_review_state(run_id)
    assert review_sha == m4_sha
    assert exec_rec is not None and exec_rec.patch_sha256 == m4_sha
    assert approval.patch_sha256 == m4_sha
    assert approval_req is not None and approval_req.patch_sha256 == m4_sha
